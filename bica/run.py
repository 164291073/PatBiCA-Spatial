"""Train and evaluate patient-level paired fundus models on the original fixed split."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import average_precision_score
from evaluation import LABELS, save, evaluate
from data import load_data
from joint import EyeModel
import transforms


class Pairs(Dataset):
    def __init__(self, df, args, train=False, obs=None, condition="clean"):
        self.ids = df.index.to_numpy(int)
        self.images = df[['Left-Fundus','Right-Fundus']].values
        self.y = df[LABELS].to_numpy('float32')
        self.obs = obs
        self.root = args.images
        self.size = args.size
        self.train = train
        self.transform = None if args.backbone=='debug' else transforms.PairTransform(self.size, train)
        self.condition = condition

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        with Image.open(self.root/self.images[i,0]) as l, Image.open(self.root/self.images[i,1]) as r:
            if self.condition=='blur_left':
                l = transforms.pad_resize(l,self.size).filter(ImageFilter.GaussianBlur(self.size/128))
            elif self.condition=='blur_right':
                r = transforms.pad_resize(r,self.size).filter(ImageFilter.GaussianBlur(self.size/128))
            if self.transform is not None:
                l,r = self.transform(l,r)
            else:
                def tensor(im):
                    return torch.from_numpy(np.array(transforms.pad_resize(im,self.size))).permute(2,0,1).float()/127.5-1
                l,r=tensor(l),tensor(ImageOps.mirror(r))
        if self.condition=='mask_left':
            l = torch.zeros_like(l)
        elif self.condition=='mask_right':
            r = torch.zeros_like(r)
        last = self.obs[i] if self.train else self.ids[i]
        return l,r,self.y[i],last


def loader(df,args,obs=None,condition='clean'):
    train = obs is not None
    return DataLoader(Pairs(df,args,train,obs,condition), batch_size=args.batch,
                      shuffle=train, num_workers=args.workers,
                      pin_memory=args.device=='cuda',persistent_workers=args.workers>0,
                      drop_last=False)


@torch.inference_mode()
def predict(model, batches, args, check_swap=False):
    model.eval()
    ids, probs, ys = [], [], []
    swap_max = 0.
    def infer(l,r):
        with torch.autocast(device_type=args.device,enabled=args.device=='cuda',dtype=torch.float16):
            out = model(l,r)
        return out.float()
    for left,right,y,pid in batches:
        left,right=left.to(args.device),right.to(args.device)
        p=infer(left,right)
        if check_swap:
            swap_max=max(swap_max,(p-infer(right,left)).abs().max().item())
        if args.tta:
            p=(p+infer(left.flip(3),right.flip(3)))*.5
        probs.append(p.cpu().numpy())
        ids.append(pid.numpy())
        ys.append(y.numpy())
    p=np.concatenate(probs).astype('float64')
    if not np.isfinite(p).all() or p.min() < -1e-5 or p.max()>1+1e-5:
        raise FloatingPointError('Invalid predicted probability')
    if check_swap:
        print("Validation max absolute probability change on swapping aligned eyes",swap_max,flush=True)
    return (np.concatenate(ids),np.concatenate(ys).astype(int),np.clip(p,0,1)),swap_max


def train_epoch(model,batches,optimizer,scheduler,scaler,args,frozen):
    model.train()
    model.encoder.requires_grad_(not frozen)
    if frozen:
        model.encoder.eval()
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for i, batch in enumerate(batches):
        l,r,y,obs = [t.to(args.device,non_blocking=True) for t in batch]
        start = i//args.accum * args.accum
        n = min(args.accum, len(batches)-start)
        with torch.autocast(device_type=args.device,dtype=torch.float16,enabled=args.device=='cuda'):
            loss=model(l,r,y,obs)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Non-finite training loss at batch {i}')
        total += loss.detach().item()
        if scaler is None:
            (loss/n).backward()
        else:
            scaler.scale(loss/n).backward()
        if i==start+n-1:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if scaler is None:
                optimizer.step()
                scheduler.step()
            else:
                prev=scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale()>=prev:
                    scheduler.step()
            optimizer.zero_grad(set_to_none=True)
    return total/len(batches)

def train_model(model,train,obs,val_loader,args,path,seed):
    groups=[dict(params=model.encoder.parameters(),lr=1e-5),
            dict(params=model.head.parameters(),lr=3e-4)]
    if model.joint is not None:
        groups.append(dict(params=model.joint.parameters(),lr=.003,weight_decay=.03))
    optimizer = torch.optim.AdamW(groups,weight_decay=.05)
    batches = loader(train,args,obs)
    num_steps = math.ceil(len(batches)/args.accum)*args.epochs
    warm = max(1,int(num_steps*.08))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,[
        torch.optim.lr_scheduler.LinearLR(optimizer,start_factor=.1,total_iters=warm),
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(1,num_steps-warm))],
        milestones=[warm])
    scaler = None
    if args.device=='cuda':
        try:
            scaler=torch.amp.GradScaler('cuda')
        except (AttributeError,TypeError):
            scaler=torch.cuda.amp.GradScaler()
    best,best_epoch,history=-1,0,[]
    for epoch in range(1,args.epochs+1):
        start = time.monotonic()
        frozen = epoch<=args.freeze
        loss=train_epoch(model,batches,optimizer,scheduler,scaler,args,frozen)
        (_,y,p),_=predict(model,val_loader,args)
        ap=float(average_precision_score(y,p,average='macro'))
        history.append(dict(epoch=epoch,loss=loss,val_mAP=ap,seconds=time.monotonic()-start))
        save(path/'history.json',history)
        print(f"{args.variant} seed={seed} epoch={epoch} loss={loss:.5f} val_mAP={ap:.5f}",flush=True)
        if ap>best+1e-4:
            best,best_epoch=ap,epoch
            torch.save(dict(model=model.state_dict(),epoch=epoch,seed=seed),path/'best.tmp')
            (path/'best.tmp').replace(path/'best.pt')
        elif epoch-best_epoch>=args.patience:
            break
    save(path/'selection.json',dict(seed=seed,best_epoch=best_epoch,val_mAP=best))


def restore(model, source, seed):
    ckpt=torch.load(source,map_location='cpu',weights_only=True)
    if int(ckpt['seed'])!=seed:
        raise ValueError(f'Seed mismatch at {source}')
    model.load_state_dict(ckpt['model'],strict=True)


def check_source(path, parts, seeds):
    config=json.loads((path/'config.json').read_text())
    if not set(seeds).issubset(set(config['seeds'])):
        raise ValueError(f'Seeds not available in {path}')
    if config['variant'] not in ('max_no_text','patient_no_text','spatial_no_text'):
        raise ValueError('Use the v6 patient-label-only runs.')
    f=pd.read_csv(path/'ensemble'/'val_predictions.csv').sort_values('ID')
    df=parts['val'].sort_index()
    if not np.array_equal(f.ID.values,df.index.values) or not np.array_equal(
            f[['GT_'+k for k in LABELS]].values,df[LABELS].values):
        raise ValueError('Source has different validation data')
    for seed in seeds:
        f=path/f'seed_{seed}'/'best.pt'
        if not f.is_file():
            raise FileNotFoundError(f'Checkpoint missing: {f}')
    return config


def launch(args):
    if args.source:
        if not args.split:
            args.split=args.source/'split_seed_42.json'
    if args.split is None:
        raise ValueError('Provide the original split_seed_42.json with --split')
    parts = load_data(args.csv,args.split)
    if args.source:
        cfg=check_source(args.source,parts,args.seeds)
        args.variant=cfg['variant']
        args.backbone,args.size=cfg['backbone'],cfg['size']
        if json.loads((args.source/'split_seed_42.json').read_text()) != json.loads(args.split.read_text()):
            raise ValueError('Source split differs from requested split.')
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check your 4090 environment.')
    if args.device=='cpu':
        torch.set_num_threads(3)
    if args.backbone=='debug':
        args.size=64
    if len(set(args.seeds))!=len(args.seeds):
        raise ValueError('Duplicate seed')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f'Choose a new output directory. Already populated: {args.out}')
    args.out.mkdir(parents=True,exist_ok=True)
    save(args.out/'config.json',vars(args))
    save(args.out/'split_seed_42.json',json.loads(args.split.read_text()))
    # All three study models ignore eye-level text. Use unknown locations throughout.
    obs=np.full((len(parts['train']),2,7),-1,dtype=np.int8) if not args.source else None
    val_loader = loader(parts['val'],args)
    results=[]
    for seed in args.seeds:
        path=args.out/f'seed_{seed}'
        path.mkdir()
        transforms.set_seed(seed)
        model=EyeModel(args.variant,args.backbone,pretrained=not args.source).to(args.device)
        if not args.source:
            train_model(model,parts['train'],obs,val_loader,args,path,seed)
        ckpt=(args.source/f'seed_{seed}' if args.source else path)/'best.pt'
        restore(model,ckpt,seed)
        val,err=predict(model,val_loader,args,True)
        save(path/'swap_audit.json',dict(validation_max_abs_error=err,applies_to='aligned images before TTA'))
        if err > 1e-4:
            raise RuntimeError(f'Unexpected eye order dependence {err}')
        sets={}
        if args.test:
            sets['test']=predict(model, loader(parts['test'],args),args)[0]
        if args.robust:
            for condition in ['blur_left','blur_right','mask_left','mask_right']:
                for part in (['val','test'] if args.test else ['val']):
                    sets[part+'_'+condition]=predict(model,loader(parts[part],args,condition=condition),args)[0]
        evaluate(path,val,sets)
        results.append({'val':val,**sets})
        del model
    def average(name):
        ids, y, _ = results[0][name]
        if any(not np.array_equal(r[name][0],ids) or not np.array_equal(r[name][1],y) for r in results):
            raise ValueError('Ensemble patient or label mismatch')
        return ids,y,np.mean([r[name][2] for r in results],axis=0)
    evaluate(args.out/'ensemble',average('val'),{key:average(key) for key in results[0] if key!='val'})


def options():
    p=argparse.ArgumentParser()
    p.add_argument('--csv',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--split',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,help='Existing v6 training run, inference only')
    p.add_argument('--variant',choices=['max_no_text','patient_no_text','spatial_no_text'],
                   default='spatial_no_text')
    p.add_argument('--seeds',type=int,nargs='+',default=[42])
    p.add_argument('--epochs',type=int,default=55)
    p.add_argument('--freeze',type=int,default=5)
    p.add_argument('--patience',type=int,default=12)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--accum',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--backbone',default='swin_large_patch4_window12_384')
    p.add_argument('--size',type=int,default=384)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--test',action='store_true',help='Also evaluate on the original exploratory test set')
    p.add_argument('--robust',action='store_true')
    p.add_argument('--tta',action=argparse.BooleanOptionalAction,default=True)
    return p.parse_args()


if __name__=='__main__':
    launch(options())
