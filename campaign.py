"""Sequential, resumable training and evaluation."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, subprocess, sys, time
from pathlib import Path
from contextlib import contextmanager
from protocol import *
from benchmark_core import save_json, write_rows

@contextmanager
def campaign_lock(out):
    # OS releases advisory lock on process termination. Windows lock prevents duplicate launchers.
    p=Path(out)/'.campaign.lock';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+b') as f:
        f.seek(0,2)
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:raise RuntimeError('Another campaign coordinator is active')
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)

def validate_done(cfg,rec,p):
    rd=run_dir(cfg,rec,p);d=read_json(rd/'TRAIN_DONE.json')
    if d['protocol_id']!=rec['protocol_id'] or sha_file(rd/d['best_file'])!=d['best_sha256'] or sha_file(rd/'metrics_val.json')!=d['val_sha256'] or sha_file(rd/'threshold_selection.json')!=d['threshold_sha256']:raise RuntimeError(f'Invalid train completion: {rd}')
    for name,digest in d["artifact_hashes"].items():
        if sha_file(rd/name)!=digest:raise RuntimeError(f"Training artifact mismatch: {rd/name}")
    return d

def validate_test_done(cfg, rec, plan):
    rd = run_dir(cfg, rec, plan)
    cdir = campaign_dir(cfg, rec)
    lockpath = cdir / 'selection_lock.json'
    selsha = sha_file(lockpath)
    lock = read_json(lockpath)
    trainpath = rd / 'TRAIN_DONE.json'
    train_hashes = {key.replace('\\', '/'): value for key, value in lock['train_done_hashes'].items()}
    if (lock['protocol_id'] != rec['protocol_id']
            or train_hashes.get(rd.relative_to(cdir).as_posix()) != sha_file(trainpath)):
        raise RuntimeError(f'Training completion changed after selection: {rd}')
    trained = read_json(trainpath)
    done = read_json(rd / 'TEST_DONE.json')
    if done['protocol_id'] != rec['protocol_id'] or done['selection_sha256'] != selsha:
        raise RuntimeError(f'Evaluation completion mismatch: {rd}')
    for target in DATASETS:
        dest = rd / 'test' / target
        marker = read_json(dest / 'DONE.json')
        if (marker['selection_sha256'] != selsha or done['targets'][target] != sha_file(dest / 'DONE.json')
                or marker['metrics_sha256'] != sha_file(dest / 'metrics.json')
                or marker['rows_sha256'] != sha_file(dest / 'per_image.csv')):
            raise RuntimeError(f'Evaluation artifact mismatch: {dest}')
    if (done['profile_sha256'] != sha_file(rd / 'model_profile.json')
            or done['profile_marker_sha256'] != sha_file(rd / 'PROFILE_DONE.json')):
        raise RuntimeError(f'Profile artifact mismatch: {rd}')
    if read_json(rd / 'PROFILE_DONE.json') != dict(profile_sha256=done['profile_sha256'], best_sha256=trained['best_sha256']):
        raise RuntimeError(f'Profile checkpoint mismatch: {rd}')
    return done


def sequential(cfg,rec,items,stage,config_path):
    import shutil
    out=campaign_dir(cfg,rec);fail=[];t0=time.monotonic()
    for i,p in enumerate(items,1):
        h,d,m,s=p;rd=run_dir(cfg,rec,p);rd.mkdir(parents=True,exist_ok=True)
        if (rd/('TRAIN_DONE.json' if stage=='train' else 'TEST_DONE.json')).exists():
            (validate_done if stage=='train' else validate_test_done)(cfg,rec,p);print(f'[SKIP {i}/{len(items)}] {h}/{d}/{m}/{s}',flush=True)
            save_json(dict(stage=stage,attempted=i,total=len(items),failures=fail,elapsed_seconds=time.monotonic()-t0),out/f'{stage}_progress.json');continue
        if stage=='train' and (out/'selection_lock.json').exists():
            raise RuntimeError(f'Missing training completion after selection was frozen: {rd}')
        if shutil.disk_usage(out).free < 5*2**30:
            raise RuntimeError('Insufficient disk space: need at least 5 GiB free to start a job')
        cmd=[sys.executable,str(HERE/('train_run.py' if stage=='train' else 'evaluate_run.py')),'--host',h,'--dataset',d,'--module',m,'--seed',str(s),'--config',str(config_path),'--protocol-id',rec['protocol_id']]
        print(f'\n[{i}/{len(items)}] {stage}: {h} | {d} | {m} | {s}',flush=True)
        with (rd/f'{stage}.log').open('a',encoding='utf-8',errors='replace') as f:
            f.write(f'\n--- attempt {time.strftime("%Y-%m-%d %H:%M:%S")} ---\n');f.flush()
            env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8',PYTHONHASHSEED=str(s))
            proc=subprocess.Popen(cmd,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env)
            try:
                for line in proc.stdout:
                    print(line,end='',flush=True);f.write(line);f.flush()
                rc=proc.wait()
            except KeyboardInterrupt:
                proc.terminate();proc.wait();raise
        if rc:
            fail.append(dict(host=h,dataset=d,module=m,seed=s,exit_code=rc,log=str(rd/f'{stage}.log')))
            write_rows(fail,out/f'{stage}_failures.csv')
            # Fail closed: never continue after an unclassified training/evaluation failure.
            save_json(dict(stage=stage,attempted=i,total=len(items),failures=fail,elapsed_seconds=time.monotonic()-t0),out/f'{stage}_progress.json')
            raise RuntimeError(f'Job failed (exit {rc}); campaign stopped. Fix cause and relaunch; completed runs preserved.')
        (validate_done if stage=='train' else validate_test_done)(cfg,rec,p)
        save_json(dict(stage=stage,attempted=i,total=len(items),failures=fail,elapsed_seconds=time.monotonic()-t0),out/f'{stage}_progress.json')
    old=out/f'{stage}_failures.csv'
    if old.exists():old.unlink()

def selection_lock(cfg,rec):
    out=campaign_dir(cfg,rec);rows=[];hashes={}
    for p in plans(cfg):
        d=validate_done(cfg,rec,p);rd=run_dir(cfg,rec,p);h,ds,m,s=p
        hashes[rd.relative_to(out).as_posix()]=sha_file(rd/'TRAIN_DONE.json')
        rows.append(dict(host=h,source=ds,module=m,seed=s,val_dice=d['validation_dice'],threshold=d['threshold']))
    # Shared initialization must match across all paired host/source/seed runs.
    for h in HOSTS:
        for ds in DATASETS:
            for s in SEEDS:
                fps={read_json(run_dir(cfg,rec,(h,ds,m,s))/'config.json')['host_initialization_sha256'] for m in MODULES}
                if len(fps)!=1:raise RuntimeError(f'Paired host initialization mismatch: {h}/{ds}/{s}')
    for h in HOSTS:
        fps={read_json(run_dir(cfg,rec,p)/"config.json")["encoder_initialization_sha256"] for p in plans(cfg) if p[0]==h}
        if len(fps)!=1:raise RuntimeError(f"Pretrained encoder differs: {h}")
    choices=[]
    for h in HOSTS:
        for ds in DATASETS:
            scores={m:sum(r['val_dice'] for r in rows if r['host']==h and r['source']==ds and r['module']==m)/len(SEEDS) for m in MODULES}
            selected=min(MODULES,key=lambda m:(-round(scores[m],12),IDS[m]))
            choices.append(dict(host=h,source=ds,selected=selected,mean_validation_dice=scores[selected],candidate_scores=scores))
    lock=dict(protocol_id=rec['protocol_id'],n_runs=len(rows),candidate_set=list(MODULES),selection_rule='mean seed validation Dice; ties rounded 12 decimals then C-ID ascending',choices=choices,train_done_hashes=hashes)
    path=out/'selection_lock.json'
    if path.exists() and read_json(path)!=lock:raise RuntimeError('Existing selection lock differs; no silent reselection')
    if not path.exists():
        save_json(lock,path)
    write_rows(rows,out/'validation_summary.csv');print(f'Selection frozen: {path}')
    return path

def main():
    parser = argparse.ArgumentParser(description="Crack segmentation benchmark")
    parser.add_argument('action', choices=['train', 'test', 'all', 'analyze', 'status'])
    parser.add_argument('--config', type=Path, default=CONFIG, help='Path to a local configuration JSON')
    args = parser.parse_args()
    action = args.action
    config_path = args.config.resolve()
    cfg = load_config(config_path)
    out = Path(cfg['output_root'])
    out.mkdir(parents=True, exist_ok=True)
    with campaign_lock(out):
        rec = protocol_record(cfg)
        cdir = campaign_dir(cfg, rec)
        cdir.mkdir(parents=True, exist_ok=True)
        record_path = cdir / 'protocol.json'
        if record_path.exists() and read_json(record_path) != rec:
            raise RuntimeError('Campaign configuration mismatch')
        if not record_path.exists():
            save_json(rec, record_path)
        print('Campaign ID:', rec['protocol_id'][:16], flush=True)
        if action == 'status':
            items = plans(cfg)
            n = sum((run_dir(cfg, rec, p) / 'TRAIN_DONE.json').exists() for p in items)
            t = sum((run_dir(cfg, rec, p) / 'TEST_DONE.json').exists() for p in items)
            print(f'Training: {n}/{len(items)} | Evaluation: {t}/{len(items)} models (3 targets each)')
            return
        if action in ('train', 'test', 'all'):
            check_dataset_files(cfg)
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA GPU required for training and evaluation')
            # Child jobs use a snapshot of the resolved configuration for this launch.
            config_path = cdir / 'benchmark_config.local.json'
            save_json(cfg, config_path)
        if action in ('train', 'all'):
            sequential(cfg, rec, plans(cfg), 'train', config_path)
            selection_lock(cfg, rec)
        if action in ('test', 'all'):
            if action == 'test':
                selection_lock(cfg, rec)
            else:
                check_dataset_files(cfg)
            sequential(cfg, rec, plans(cfg), 'test', config_path)
        if action in ('test', 'all', 'analyze'):
            from analyze_results import analyze
            analyze(cfg, rec)

if __name__ == '__main__':
    main()
