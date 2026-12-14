from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from pathlib import Path
import torch
from protocol import *
from benchmark_core import load_checkpoint_model,evaluate_full_images,save_json,profile_model
from campaign import validate_done

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',choices=HOSTS,required=True);p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--module',choices=MODULES,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--protocol-id',required=True);a=p.parse_args()
    cfg=load_config(a.config);rec=protocol_record(cfg)
    if rec['protocol_id'] != a.protocol_id: raise RuntimeError('Campaign configuration changed')
    cdir=campaign_dir(cfg,rec);lockpath=cdir/'selection_lock.json'
    selection_sha256=sha_file(lockpath)
    lock=read_json(lockpath);plan=(a.host,a.dataset,a.module,a.seed);rd=run_dir(cfg,rec,plan);d=validate_done(cfg,rec,plan)
    if lock['protocol_id']!=rec['protocol_id']:raise RuntimeError('Selection protocol mismatch')
    from campaign import campaign_lock
    with campaign_lock(rd):
        if lock['train_done_hashes'][rd.relative_to(cdir).as_posix()]!=sha_file(rd/'TRAIN_DONE.json'):raise RuntimeError('Run changed after lock')
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        device=torch.device('cuda:0');model=None;targets={}
        for f in rd.rglob('*.tmp'): f.unlink()
        profile=rd/'model_profile.json'
        profile_marker=rd/'PROFILE_DONE.json'
        if profile_marker.exists():
            if read_json(profile_marker) != dict(profile_sha256=sha_file(profile),best_sha256=d['best_sha256']):raise RuntimeError('Profile artifact mismatch')
        else:
            model=load_checkpoint_model(rd/d['best_file'],a.host,a.module,device)
            prof=profile_model(model,device,cfg['tile_size']);prof.update(additional_parameters=read_json(rd/'config.json')['additional_parameters'],gpu=torch.cuda.get_device_name(0),precision='FP32',batch_size=1)
            save_json(prof,profile);save_json(dict(profile_sha256=sha_file(profile),best_sha256=d['best_sha256']),profile_marker)
            del model;model=None;torch.cuda.empty_cache()
        for target in DATASETS:
            dest=rd/'test'/target;marker=dest/'DONE.json';dest.mkdir(parents=True,exist_ok=True)
            if marker.exists():
                old=read_json(marker)
                if old['selection_sha256']!=selection_sha256 or old['metrics_sha256']!=sha_file(dest/'metrics.json') or old['rows_sha256']!=sha_file(dest/'per_image.csv'):raise RuntimeError('Test artifact mismatch')
                print(f'[SKIP TARGET] {target}',flush=True)
            else:
                if model is None:model=load_checkpoint_model(rd/d['best_file'],a.host,a.module,device)
                samples=[s for s in samples_from(cfg,target) if s.split=='test']
                metrics=evaluate_full_images(model,samples,cfg['mask_encoding'][target],device,cfg['tile_size'],cfg['tile_overlap'],threshold=d['threshold'],tile_batch_size=4,amp=True,advanced=True,desc=f'{a.dataset}->{target}',rows_path=dest/'per_image.csv',boundary_radius=cfg['boundary_radius'])
                metrics.update(host=a.host,source=a.dataset,target=target,module=a.module,seed=a.seed,domain='ID' if a.dataset==target else 'OOD')
                save_json(metrics,dest/'metrics.json');save_json(dict(selection_sha256=selection_sha256,metrics_sha256=sha_file(dest/'metrics.json'),rows_sha256=sha_file(dest/'per_image.csv')),marker)
            targets[target]=sha_file(marker)
        if sha_file(lockpath)!=selection_sha256:raise RuntimeError('Selection changed during evaluation')
        save_json(dict(protocol_id=rec['protocol_id'],selection_sha256=selection_sha256,targets=targets,profile_sha256=sha_file(profile),profile_marker_sha256=sha_file(profile_marker)),rd/'TEST_DONE.json')

if __name__=='__main__':main()
