from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from benchmark_core import (ContextSegmentationModel,TrainPatchDataset,BCEDiceLoss,set_global_seed,train_one_epoch,evaluate_full_images,choose_validation_threshold,save_json,write_rows,split_samples)
from protocol import load_config,protocol_record,run_dir,samples_from,sha_file,read_json,HOSTS,MODULES,DATASETS,SEEDS

def atomic_torch(obj,path):
    import shutil
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    # Reserve at least 2 GiB plus space for the next atomic copy.
    if shutil.disk_usage(path.parent).free < 2*2**30 + (path.stat().st_size if path.exists() else 0):raise RuntimeError("Insufficient disk space for checkpoint")
    with tmp.open("wb") as f:
        torch.save(obj,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def state_fingerprint(state):
    h=hashlib.sha256()
    for k,v in state.items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def fingerprint(model):return state_fingerprint(model.base.state_dict())

def restore_training_state(path,config,model,optim,sched,scaler):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if ck['config']!=config:raise RuntimeError('Checkpoint configuration mismatch')
    model.load_state_dict(ck['model'],strict=True)
    optim.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
    return ck

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',choices=HOSTS,required=True);p.add_argument('--dataset',choices=DATASETS,required=True);p.add_argument('--module',choices=MODULES,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--protocol-id',required=True);a=p.parse_args()
    cfg=load_config(a.config); rec=protocol_record(cfg)
    if rec['protocol_id'] != a.protocol_id: raise RuntimeError('Campaign configuration changed')
    plan=(a.host,a.dataset,a.module,a.seed); out=run_dir(cfg,rec,plan);out.mkdir(parents=True,exist_ok=True)
    from campaign import campaign_lock
    with campaign_lock(out):
        for f in out.glob('*.tmp'): f.unlink()
        done=out/'TRAIN_DONE.json'
        if done.exists():
            from campaign import validate_done
            validate_done(cfg,rec,plan)
            print(f'[SKIP] {out}',flush=True);return
        if not torch.cuda.is_available():raise RuntimeError('CUDA required. No CPU fallback or batch reduction.')
        device=torch.device('cuda:0');torch.set_num_threads(2)
        settings=cfg['model_settings'][a.host];set_global_seed(a.seed)
        model=ContextSegmentationModel(a.host,a.module,pretrained=True)
        host_hash=fingerprint(model);model.to(device)
        config=dict(protocol_id=rec['protocol_id'],host=a.host,dataset=a.dataset,module=a.module,seed=a.seed,host_initialization_sha256=host_hash,encoder_initialization_sha256=state_fingerprint(model.base.encoder.state_dict()),additional_parameters=sum(p.numel() for p in model.context.parameters()),batch_size=4,epochs=cfg['epochs'])
        if (out/'config.json').exists() and read_json(out/'config.json')!=config:raise RuntimeError('Run metadata changed; do not overwrite')
        save_json(config,out/'config.json')
        tr,val,_=split_samples(samples_from(cfg,a.dataset));ds=TrainPatchDataset(tr,cfg['mask_encoding'][a.dataset],cfg['tile_size'],a.seed,cfg['crops_per_image'],cfg['positive_crop_probability'])
        optim=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=cfg['epochs'],eta_min=settings['learning_rate']*.01)
        scaler=torch.amp.GradScaler('cuda');criterion=BCEDiceLoss();last=out/'last.pt'
        epoch0=0;best=-1.;best_file=None;history=[]
        if last.exists():
            ck=restore_training_state(last,config,model,optim,sched,scaler)
            epoch0=ck['epoch'];best=ck['best'];best_file=ck['best_file'];history=ck['history'];del ck
            if best_file and not (out/best_file).is_file():raise RuntimeError('Committed best checkpoint missing')
            print(f'[RESUME] {out} from epoch {epoch0+1}',flush=True)
        # Per-epoch RNG reset + independent generator makes restart replay the interrupted epoch.
        for epoch in range(epoch0+1,cfg['epochs']+1):
            set_global_seed(a.seed+epoch*100003);ds.set_epoch(epoch)
            g=torch.Generator().manual_seed(a.seed+epoch*100003)
            loader=DataLoader(ds,batch_size=4,shuffle=True,num_workers=cfg['num_workers'],pin_memory=True,persistent_workers=False,generator=g,drop_last=True)
            loss,skipped,steps=train_one_epoch(model,loader,optim,criterion,device,scaler,True);sched.step();v=None
            if epoch%cfg['val_every']==0 or epoch==cfg['epochs']:
                metrics=evaluate_full_images(model,val,cfg['mask_encoding'][a.dataset],device,cfg['tile_size'],cfg['tile_overlap'],threshold=.5,tile_batch_size=4,amp=True,desc=f'val {epoch}')
                v=metrics['dice_f1'];save_json(metrics,out/f'val_epoch_{epoch:03d}.json')
                if v>best+1e-12:
                    best=v;best_file=f'best_epoch_{epoch:04d}.pt'
                    atomic_torch(dict(model=model.state_dict(),epoch=epoch,config=config,best_val=best),out/best_file)
            history.append(dict(epoch=epoch,train_loss=loss,lr=optim.param_groups[0]['lr'],val_dice_at_0_5=v,dropped_crops=len(ds)%4,amp_skipped_steps=skipped,optimizer_steps=steps-skipped))
            # Commit last first; only then prune obsolete best files. Crash before commit replays epoch.
            atomic_torch(dict(config=config,epoch=epoch,model=model.state_dict(),optimizer=optim.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),best=best,best_file=best_file,history=history),last)
            for f in out.glob('best_epoch_*.pt'):
                if f.name!=best_file:f.unlink()
            write_rows(history,out/'history.csv')
            print(f'{a.host} {a.dataset} {a.module} seed={a.seed} epoch={epoch}/{cfg["epochs"]} loss={loss:.6f} val={v}',flush=True)
        write_rows(history,out/'history.csv')
        if not best_file:raise RuntimeError('Missing best checkpoint')
        ck=torch.load(out/best_file,map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True);best_epoch=ck['epoch'];del ck
        t,table=choose_validation_threshold(model,val,cfg['mask_encoding'][a.dataset],device,cfg['tile_size'],cfg['tile_overlap'],cfg['thresholds'],tile_batch_size=4,amp=True)
        save_json(dict(chosen_threshold=t,table=table),out/'threshold_selection.json')
        m=evaluate_full_images(model,val,cfg['mask_encoding'][a.dataset],device,cfg['tile_size'],cfg['tile_overlap'],threshold=t,tile_batch_size=4,amp=True,advanced=True,rows_path=out/'per_image_val.csv',boundary_radius=cfg['boundary_radius'],desc='final val')
        save_json(m,out/'metrics_val.json')
        save_json(dict(protocol_id=rec['protocol_id'],best_epoch=best_epoch,best_val_at_0_5=best,threshold=t,validation_dice=m['dice_f1'],best_file=best_file,best_sha256=sha_file(out/best_file),val_sha256=sha_file(out/'metrics_val.json'),threshold_sha256=sha_file(out/'threshold_selection.json'),artifact_hashes={name:sha_file(out/name) for name in ('config.json','history.csv','per_image_val.csv')}),done)
        print(f'[COMPLETE] {out}',flush=True)

if __name__=='__main__':main()
