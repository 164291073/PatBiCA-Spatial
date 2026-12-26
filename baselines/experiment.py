"""Training and locked evaluation for the five paired-image baselines."""
import argparse
import gc
import itertools
import random
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time
import uuid

import numpy as np
import pandas as pd
from importlib import metadata
import torch
from sklearn.metrics import average_precision_score

from inputs import load_data, loader, EXPECTED_SPLIT, EXPECTED_LABELS, env_path
from networks import BACKBONES, LABELS, SEEDS, MeanBaseline, set_seed, weight_file

def train_precision(device,requested):
    if device!='cuda' or requested=='fp32':
        return 'fp32'
    return 'bf16' if torch.cuda.is_bf16_supported() else 'fp32'


def autocast_context(device,precision):
    # Explicitly disable autocast in validation, testing and the FP32 retry.
    return torch.autocast(device_type=device,dtype=torch.bfloat16,
                          enabled=(device=='cuda' and precision=='bf16'))


def check_tensor(t,where):
    bad=~torch.isfinite(t)
    if bad.any().item():
        # No patient identifiers in logs.
        pos=bad.nonzero()[0].tolist()
        raise FloatingPointError(f'{where}: {t[tuple(pos)].item()} at index {pos} dtype={t.dtype}')


@torch.no_grad()
def check_model(model,where):
    checks=[]
    for name,t in itertools.chain(model.named_parameters(),model.named_buffers()):
        if t.is_floating_point():
            ok=torch.isfinite(t).all()
            if name.endswith('running_var'):
                ok=ok & (t>=0).all()
            checks.append((name,ok))
    if checks:
        oks=torch.stack([ok for _,ok in checks]).tolist()
        invalid=[name for (name,_),flag in zip(checks,oks) if not flag]
        if invalid:
            raise FloatingPointError(f'{where}: invalid weights/buffers: {invalid[:8]}')


@torch.inference_mode()
def predict(model,batches,args,check_swap=False,stage='validation'):
    model.eval()
    check_model(model,stage)
    ids,probs,ys=[],[],[]
    swap_max=0.
    for i,(left,right,y,pid) in enumerate(batches):
        context=f'{stage} batch={i} precision=fp32'
        check_tensor(left,context+' input_left')
        check_tensor(right,context+' input_right')
        left=left.to(args.device,dtype=torch.float32)
        right=right.to(args.device,dtype=torch.float32)
        def infer(l,r,view):
            with autocast_context(args.device,'fp32'):
                z=model.logits(l,r).float()
                check_tensor(z,context+' '+view+' logits')
                return z.sigmoid()
        p=infer(left,right,'original')
        if check_swap:
            swap_max=max(swap_max,(p-infer(right,left,'swap')).abs().max().item())
        if args.tta:
            p=(p+infer(left.flip(3),right.flip(3),'tta_flip'))*.5
        check_tensor(p,context+' probabilities')
        probs.append(p.cpu().numpy())
        ids.append(pid.numpy())
        ys.append(y.numpy())
    p=np.concatenate(probs).astype('float64')
    if not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise FloatingPointError(f'{stage}: probabilities outside [0,1]')
    if check_swap:
        print("Validation max absolute probability change on swapping aligned eyes",swap_max,flush=True)
    return (np.concatenate(ids),np.concatenate(ys).astype(int),p),swap_max


def train_epoch(model,batches,optimizer,scheduler,args,frozen,precision):
    model.train()
    model.encoder.requires_grad_(not frozen)
    if frozen:
        model.encoder.eval()
    optimizer.zero_grad(set_to_none=True)
    total=0.
    for i,batch in enumerate(batches):
        l,r,y=[t.to(args.device,non_blocking=True) for t in batch[:3]]
        start=i//args.accum*args.accum
        n=min(args.accum,len(batches)-start)
        with autocast_context(args.device,precision):
            loss=model(l,r,y)
        if not torch.isfinite(loss):
            check_tensor(l,f'train batch={i} input_left')
            check_tensor(r,f'train batch={i} input_right')
            check_model(model,f'train batch={i}')
            raise FloatingPointError(f'Non-finite loss at batch={i}, precision={precision}')
        total+=loss.detach().item()
        (loss/n).backward()
        if i==start+n-1:
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f'Invalid gradient norm at batch={i}, precision={precision}')
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return total/len(batches)


def save(path,data):
    temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def store_predictions(path,triplet):
    ids,y,p=triplet
    df=pd.DataFrame({'ID':ids})
    for k,lab in enumerate(LABELS):
        df['GT_'+lab]=y[:,k]
        df['Prob_'+lab]=p[:,k]
    tmp=path.with_suffix('.csv.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(path)


def spec(key,seed,args):
    return dict(variant='mean_logit_bce_v1',model=key,seed=seed,backbone=BACKBONES[key],
                split=EXPECTED_SPLIT,labels=EXPECTED_LABELS,size=384,tta=True,
                epochs=args.epochs,patience=args.patience,freeze=args.freeze,batch=args.batch,accum=args.accum,
                optimizer='AdamW',encoder_lr=1e-5,head_lr=3e-4,weight_decay=.05,
                workers=args.workers,warmup=.08)


def resources():
    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None
    return dict(torch=str(torch.__version__),timm=version('timm'),torchvision=version('torchvision'),
                python=platform.python_version(),cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')


RESUME='resume-v2.pt'


def save_checkpoint(path,state):
    tmp=path.with_suffix('.writing')
    torch.save(state,tmp)
    tmp.replace(path)


def snapshot(path,model,optimizer,scheduler,args,key,seed,history,best,best_epoch,precision):
    # Store only tensors and simple Python containers so weights_only=True works.
    name,keys,idx,has_gauss,cached=np.random.get_state()
    state=dict(version=2,config=spec(key,seed,args),model=model.state_dict(),
               optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
               history=history,best=best,best_epoch=best_epoch,precision=precision,
               rng_python=random.getstate(),rng_cpu=torch.get_rng_state(),
               rng_numpy=(name,keys.tolist(),idx,has_gauss,cached),
               rng_cuda=torch.cuda.get_rng_state() if args.device=='cuda' else None)
    save_checkpoint(path/RESUME,state)


def restore_training(path,model,optimizer,scheduler,args,key,seed):
    ck=torch.load(path/RESUME,map_location='cpu',weights_only=True)
    if ck.get('version')!=2 or ck.get('config')!=spec(key,seed,args):
        raise ValueError('Cannot resume: checkpoint and training protocol differ')
    model.load_state_dict(ck['model'],strict=True)
    optimizer.load_state_dict(ck['optimizer'])
    scheduler.load_state_dict(ck['scheduler'])
    optimizer.zero_grad(set_to_none=True)
    random.setstate(ck['rng_python'])
    name,keys,idx,has_gauss,cached=ck['rng_numpy']
    np.random.set_state((name,np.asarray(keys,dtype='uint32'),idx,has_gauss,cached))
    torch.set_rng_state(ck['rng_cpu'])
    if args.device=='cuda' and ck['rng_cuda'] is not None:
        torch.cuda.set_rng_state(ck['rng_cuda'])
    return ck['history'],ck['best'],ck['best_epoch'],ck['precision']


def commit_best(path,key,seed,model,history,best_epoch):
    # Authoritative resume state is committed first. Replaying this block after
    # an interruption between writes repairs best.pt and history.json.
    if history and len(history)==best_epoch:
        save_checkpoint(path/'best.pt',dict(model=model.state_dict(),seed=seed,
                                            epoch=best_epoch,key=key))
    save(path/'history.json',history)


def fit(model,train,valid,args,path,key,seed):
    groups=[dict(params=model.encoder.parameters(),lr=1e-5),
            dict(params=model.head.parameters(),lr=3e-4)]
    optimizer=torch.optim.AdamW(groups,weight_decay=.05)
    batches=loader(train,args,train=True)
    num_steps = math.ceil(len(batches)/args.accum)*args.epochs
    warm = max(1,int(num_steps*.08))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,[
        torch.optim.lr_scheduler.LinearLR(optimizer,start_factor=.1,total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(1,num_steps-warm))],
        milestones=[warm])
    precision=train_precision(args.device,args.precision)
    resume=path/RESUME
    if resume.is_file():
        history,best,best_epoch,old_precision=restore_training(path,model,optimizer,scheduler,args,key,seed)
        if old_precision=='fp32':
            precision='fp32'
        commit_best(path,key,seed,model,history,best_epoch)
        print(f'Restored {key} seed={seed} completed_epochs={len(history)}',flush=True)
    else:
        history=[]
        best,best_epoch=-1.,0
        check_model(model,'initialization')
        snapshot(path,model,optimizer,scheduler,args,key,seed,history,best,best_epoch,precision)
    print(f'{key} seed={seed} train={precision}, validation=fp32',flush=True)
    while len(history)<args.epochs and len(history)-best_epoch<args.patience:
        epoch=len(history)+1
        start=time.monotonic()
        where=f'{key} seed={seed} epoch={epoch}'
        try:
            loss=train_epoch(model,batches,optimizer,scheduler,args,epoch<=args.freeze,precision)
            (_,y,p),_=predict(model,valid,args,stage=where+' validation')
            score=float(average_precision_score(y,p,average='macro'))
            if not np.isfinite(score):
                raise FloatingPointError('Invalid validation mAP')
        except FloatingPointError as error:
            info=dict(model=key,seed=seed,epoch=epoch,precision=precision,
                      failure=str(error),last_good_epoch=epoch-1)
            save(path/f'numeric_epoch_{epoch:02d}_{precision}.json',info)
            if precision=='fp32':
                raise FloatingPointError(f'{where}: {error}; rollback checkpoint retained at {resume}') from error
            print(f'{where}: {error}. Restoring previous state, retrying in FP32.',flush=True)
            history,best,best_epoch,_=restore_training(path,model,optimizer,scheduler,args,key,seed)
            precision='fp32'
            continue
        history.append(dict(epoch=epoch,loss=loss,val_mAP=score,seconds=time.monotonic()-start,
                            train_precision=precision,eval_precision='fp32'))
        if score>best+1e-4:
            best,best_epoch=score,epoch
        snapshot(path,model,optimizer,scheduler,args,key,seed,history,best,best_epoch,precision)
        commit_best(path,key,seed,model,history,best_epoch)
        print(f'{key} seed={seed} epoch={epoch:02d} loss={loss:.5f} val_mAP={score:.6f} '
              f'train={precision} val=fp32 checkpoint=ok',flush=True)
    save(path/'selected.json',dict(epoch=best_epoch,mAP=best,epochs=len(history),
                                   seconds=sum(r['seconds'] for r in history)))


def checkpoint(model,path,key,seed):
    ck=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
    if (ck['key'],ck['seed'],ck['epoch'])!=(key,seed,read(path/'selected.json')['epoch']):
        raise ValueError(f'Wrong checkpoint in {path}')
    model.load_state_dict(ck['model'],strict=True)


def run_path(args,key,seed):
    path=args.out/key/f'seed_{seed}'
    if path.exists() and any(path.iterdir()):
        if not (path/'config.json').exists() or read(path/'config.json')!=spec(key,seed,args):
            raise RuntimeError(f'Existing run has different settings at {path}. Choose a new BASELINE_OUT.')
    return path


def train_one(args,parts,key,seed):
    path=run_path(args,key,seed)
    selected=(path/'selected.json').is_file() and (path/'best.pt').is_file()
    if selected and (path/'ready.json').is_file() and (path/'val_predictions.csv').is_file():
        print('Keeping completed training',key,seed,flush=True)
        return
    if (path/'test_ready.json').exists():
        raise RuntimeError(f'Inconsistent completed run: {path}')
    resuming=(path/RESUME).is_file()
    if not selected and not resuming and (path/'config.json').is_file():
        backup=path.with_name(path.name+'.unfinished.'+uuid.uuid4().hex[:8])
        path.rename(backup)
        print(f'Restarting interrupted seed. Previous attempt kept at {backup}',flush=True)
    path.mkdir(parents=True,exist_ok=True)
    save(path/'config.json',spec(key,seed,args))
    set_seed(seed)
    if not selected and not resuming:
        save(path/'environment.json',dict(**resources(),initialization='local safetensors' if weight_file(key) else 'timm pretrained',
             training_precision_requested=args.precision,revision='finite-v2'))
    model=MeanBaseline(key,pretrained=not selected and not resuming).to(args.device)
    valid=loader(parts['val'],args)
    if not selected:
        fit(model,parts['train'],valid,args,path,key,seed)
    checkpoint(model,path,key,seed)
    triplet,swap=predict(model,valid,args,check_swap=True)
    _,truth,prob=triplet
    ap=float(average_precision_score(truth,prob))
    legacy=read(path/'environment.json').get('revision')!='finite-v2'
    if swap>1e-4 or (not legacy and abs(ap-read(path/'selected.json')['mAP'])>1e-4):
        raise RuntimeError(f'Best checkpoint verification failed in {path}, swap={swap}, AP={ap}')
    store_predictions(path/'val_predictions.csv',triplet)
    save(path/'ready.json',dict(swap=swap,val_mAP=ap,parameters=sum(p.numel() for p in model.parameters()),
                                validation_precision='fp32',prior_selection=legacy))
    # Only release this patch's temporary training state once the seed is verified.
    if not legacy and (path/RESUME).is_file():
        (path/RESUME).unlink()


def test_one(args,parts,key,seed):
    path=run_path(args,key,seed)
    if (path/'test_ready.json').is_file() and (path/'test_predictions.csv').is_file():
        print('Keeping completed inference',key,seed,flush=True)
        return
    set_seed(seed)
    model=MeanBaseline(key,pretrained=False).to(args.device)
    checkpoint(model,path,key,seed)
    print('Test inference',key,seed,flush=True)
    result,_=predict(model,loader(parts['test'],args),args,stage=f'{key} seed={seed} test')
    store_predictions(path/'test_predictions.csv',result)
    save(path/'test_ready.json',dict(precision='fp32',n=len(result[0]),selected_epoch=read(path/'selected.json')['epoch']))


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_reference(pred):
    if not pred.is_dir():
        print('WARNING: previous predictions missing. Set BICA_PRED to the v6 predictions '
              'directory for the eight-model comparison. Training can proceed with the original split.',flush=True)
        return
    from report import OLD
    for folder in OLD.values():
        for seed in SEEDS:
            base=pred/('screen_42' if seed==42 else 'screen_43_44')/folder
            for f in ['config.json','split_seed_42.json',f'seed_{seed}/val_predictions.csv',
                      f'seed_{seed}/test_predictions.csv']:
                if not (base/f).is_file():
                    raise FileNotFoundError(f'Incomplete reference folder. Check BICA_PRED: {base/f}')
    print('Reference files found for all 9 existing checkpoints.',flush=True)


def smoke(args,parts,key):
    # No download, no checkpoints and no test images.
    set_seed(42)
    model=MeanBaseline(key,pretrained=False).to(args.device).train()
    subset=parts['train']
    subset=subset[subset[LABELS].sum(1)>1].iloc[:args.batch]
    left,right,y,_=next(iter(loader(subset,args,train=True)))
    left,right,y=[t.to(args.device) for t in (left,right,y)]
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
    precision=train_precision(args.device,args.precision)
    with autocast_context(args.device,precision):
        loss=model(left,right,y)
    if not torch.isfinite(loss):
        raise FloatingPointError('Smoke loss is not finite')
    loss.backward()
    if not any(p.grad is not None for p in model.encoder.parameters()) or any(
        p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError(f'Invalid {key} smoke gradients')
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    valid=loader(parts['val'].iloc[:args.batch],args)
    (_,_,p),err=predict(model,valid,args,True)
    if p.shape!=(args.batch,8) or err>1e-4:
        raise AssertionError((p.shape,err))
    print(f'Smoke OK {key}, train={precision} val=fp32, loss={loss.item():.5f}, output={p.shape}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','smoke','prepare','train','test','report','all'])
    parser.add_argument('--models',choices=list(BACKBONES),nargs='+',default=list(BACKBONES))
    parser.add_argument('--seeds',choices=SEEDS,nargs='+',type=int,default=list(SEEDS))
    parser.add_argument('--workers',type=int,default=int(os.getenv('BASELINE_WORKERS','4')))
    parser.add_argument('--device',choices=['cpu','cuda'],default=os.getenv('BASELINE_DEVICE','cuda'))
    parser.add_argument('--precision',choices=['auto','fp32'],default=os.getenv('BASELINE_PRECISION','auto'))
    args=parser.parse_args()
    if args.workers<0 or len(set(args.models))!=len(args.models) or len(set(args.seeds))!=len(args.seeds):
        parser.error('Use nonnegative workers and unique models/seeds')
    if args.action in ['all','report','test'] and (args.models!=list(BACKBONES) or args.seeds!=list(SEEDS)):
        parser.error('Use train for a partial run. Test and report cover all five baselines.')
    args.batch=int(os.getenv('BASELINE_BATCH','2'))
    if args.batch not in (1,2):
        parser.error('BASELINE_BATCH must be 2 or 1')
    args.accum=16//args.batch
    args.freeze,args.epochs,args.patience,args.tta=5,55,12,True
    args.out=env_path('BASELINE_OUT',Path('runs')/'paper')
    parts,args.images,pred=load_data()
    if args.action=='report':
        from report import generate
        generate(args.out,parts,pred)
        return
    import timm
    print('Environment',resources(),flush=True)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use your existing BiCA-v6 CUDA environment.')
    if args.device=='cpu':
        torch.set_num_threads(3)
    for key in args.models:
        cfg=timm.get_pretrained_cfg(BACKBONES[key])
        if not cfg or not cfg.has_weights:
            raise RuntimeError(f'Unsupported pretrained model {BACKBONES[key]}. Check your timm version')
        print(key,BACKBONES[key],weight_file(key) or 'timm cache/download',flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    print('Disk free GiB',round(shutil.disk_usage(args.out).free/2**30,1),flush=True)
    if args.action=='check':
        print('Training precision',train_precision(args.device,args.precision),'validation and test fp32',flush=True)
        check_reference(pred)
        for key in args.models:
            for seed in args.seeds:
                path=run_path(args,key,seed)
                if (path/'ready.json').is_file():
                    print(key,seed,'completed training, will reuse')
                elif (path/'selected.json').is_file() and (path/'best.pt').is_file():
                    print(key,seed,'will verify saved selection')
                elif (path/RESUME).is_file():
                    print(key,seed,'will resume from last complete epoch')
                elif (path/'config.json').is_file():
                    print(key,seed,'old partial seed: will archive and restart from epoch 1')
        print('Preflight OK. No weights downloaded.')
        return
    if args.action in ['prepare','smoke']:
        for key in args.models:
            if args.action=='prepare':
                model=MeanBaseline(key,True)
                print('Pretrained weights ready',key,flush=True)
                del model
            else:
                smoke(args,parts,key)
            release()
        return
    if args.action in ['train','all']:
        for key in args.models:
            for seed in args.seeds:
                train_one(args,parts,key,seed)
                release()
    if args.action in ['test','all']:
        for key in args.models:
            for seed in args.seeds:
                path=run_path(args,key,seed)
                for filename in ['config.json','ready.json','val_predictions.csv','selected.json','best.pt']:
                    if not (path/filename).is_file():
                        raise FileNotFoundError(f'Finish training before test: {path/filename}')
        for key in args.models:
            for seed in args.seeds:
                test_one(args,parts,key,seed)
                release()
        from report import generate
        generate(args.out,parts,pred)


if __name__=='__main__':
    main()
