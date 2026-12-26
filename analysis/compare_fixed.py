"""Matched internal comparison. No tuning on test labels."""
import argparse
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve

LABELS = list("NDGCAHMO")
MODELS = ["max_no_text","patient_no_text","spatial_no_text"]
NAMES = ["Max","Patient","Spatial"]
SEEDS = [42,43,44]
LEGAL = np.array([[int(not any(b)), *b] for b in itertools.product([0,1],repeat=7)])

def matrix(f,prefix):
    return f[[prefix+"_"+c for c in LABELS]].values


def threshold(ys,p,target=None):
    t=[]
    for y,x in zip(ys.T,p.T):
        pr,rc,s=precision_recall_curve(y,x)
        pr,rc=pr[:-1],rc[:-1]
        if target is None:
            k=np.argmax(2*pr*rc/np.maximum(1e-15,pr+rc))
        else:
            ok=np.flatnonzero(rc>=target)
            k=ok[np.argmax(pr[ok])]
        t.append(s[k])
    return np.array(t)


def project(p,t):
    # Independently enumerate all 128 valid patient label sets.
    gap=logit(p.clip(1e-12,1-1e-12))-logit(t.clip(1e-12,1-1e-12))
    # Match the run's >= convention when a label is exactly on its threshold.
    legal=LEGAL[::-1]
    return legal[(gap@legal.T).argmax(1)]



def ap_samples(y,p,w):
    """Multinomial patient multiplicities and tied-score average precision."""
    a=[]
    for label,score in zip(y.T,p.T):
        idx=np.argsort(-score,kind="stable")
        starts=np.r_[0,np.flatnonzero(np.diff(score[idx]))+1]
        counts=w[:,idx]
        positive=np.add.reduceat(counts*label[idx],starts,axis=1)
        tot=np.add.reduceat(counts,starts,axis=1).cumsum(axis=1)
        num=positive.cumsum(axis=1)
        area=(positive*num/np.maximum(tot,1)).sum(axis=1)
        a.append(area/np.where(num[:,-1]>0,num[:,-1],np.nan))
    return np.array(a).T



def read_input(source, parts):
    z=zipfile.ZipFile(source) if source.is_file() else None
    def read(n):
        return z.read('results/'+n) if z else (source/n).read_bytes()
    out={}
    split=None
    try:
        if z is not None:
            assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        for part in parts:
            chunks=[]
            truth=None
            for key in MODELS:
                runs=[]
                for s in SEEDS:
                    group='42' if s==42 else '43_44'
                    folder=f'screen_{group}/{key}/'
                    cfg=json.loads(read(folder+'config.json'))
                    assert cfg['variant']==key and s in cfg['seeds'] and cfg['tta']
                    assert cfg['size']==384 and cfg['backbone']=='swin_large_patch4_window12_384'
                    sp=json.loads(read(folder+'split_seed_42.json'))
                    if split is None:
                        split=sp
                        sets=[sp[k+'_ids'] for k in ('train','val','test')]
                        assert list(map(len,sets))==[2018,437,430] and len(set(sum(sets,[])))==2885
                    assert split==sp
                    df=pd.read_csv(io.BytesIO(read(folder+f'seed_{s}/{part}_predictions.csv')),
                                   float_precision='round_trip').sort_values('ID')
                    assert df.ID.is_unique and df.ID.tolist()==sorted(sp[part+'_ids'])
                    y=matrix(df,'GT')
                    assert np.isin(y,[0,1]).all() and np.array_equal(y[:,0],~y[:,1:].any(1))
                    if truth is None:
                        truth=y.astype(int)
                    np.testing.assert_array_equal(y,truth)
                    scores=matrix(df,'Prob')
                    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
                    runs.append(scores)
                chunks.append(runs)
            out[part]=(truth,np.asarray(chunks))
    finally:
        if z: z.close()
    return out


def combine(x,rule):
    if rule=='prob':
        return x.mean(0)
    if rule=='logit':
        return expit(logit(x.clip(1e-6,1-1e-6)).mean(0))
    if rule=='conditional':
        # Exploratory validation control, never used to choose a test threshold.
        abnormal=np.maximum(1-x[:,:,:1],x[:,:,1:].max(-1,keepdims=True))
        given=x[:,:,1:]/abnormal.clip(1e-10,None)
        return np.column_stack([1-abnormal.mean(0),abnormal.mean(0)*given.mean(0)])
    raise ValueError(rule)


def metrics(y,p,t):
    q=(p>=t).astype(int)
    c=project(p,t)
    m=y.sum(1)>1
    return dict(mAP=average_precision_score(y,p),macro_AUROC=roc_auc_score(y,p),
                macro_F1=f1_score(y,q,average='macro'),macro_F1_constrained=f1_score(y,c,average='macro'),
                exact_n=(c==y).all(1).sum(),n=len(y),multi_n=m.sum(),
                multi_exact_n=(c[m]==y[m]).all(1).sum(),
                multi_all_n=((y[m]*c[m]).sum(1)==y[m].sum(1)).sum())


def paired(y,methods,draws):
    rng=np.random.default_rng(9067)
    values={}
    points={}
    weights=[rng.multinomial(len(y),np.full(len(y),1/len(y)),size=min(draws-i,200))
             for i in range(0,draws,200)]
    for key,preds in methods.items():
        estimates=[]
        scores=[]
        for p in preds:
            scores.append(average_precision_score(y,p))
            np.testing.assert_allclose(ap_samples(y,p,np.ones((1,len(y)),int)).mean(),scores[-1])
            estimates.append(np.concatenate([ap_samples(y,p,w).mean(1) for w in weights]))
        values[key]=np.mean(estimates,axis=0)
        points[key]=np.mean(scores)
    records=[]
    for key in methods:
        if key=='Spatial_logit':
            continue
        v=values['Spatial_logit']-values[key]
        lo,hi=np.nanquantile(v,[.025,.975])
        records.append(dict(candidate='Spatial_logit',comparison=key,
            diff=points['Spatial_logit']-points[key],
            low=lo,high=hi,valid=np.isfinite(v).sum()))
    return records


def analyze(src,out,mode,draws=10000):
    parts=['val'] if mode=='val' else ['val','test']
    inputs=read_input(src,parts)
    val_y,val=inputs['val']
    y,x=inputs[mode]
    out.mkdir(exist_ok=False,parents=True)
    tab=[]; labels=[]; methods={}
    for i,name in enumerate(NAMES):
        for j,s in enumerate(SEEDS):
            p=x[i,j]
            tab.append(dict(model=name,rule='single',seed=s,**metrics(y,p,threshold(val_y,val[i,j]))))
        for rule in ['prob','logit']:
            p=combine(x[i],rule)
            t=threshold(val_y,combine(val[i],rule))
            methods[name+'_'+rule]=[p]
            tab.append(dict(model=name,rule=rule,seed='42+43+44',**metrics(y,p,t)))
            for k,label in enumerate(LABELS):
                labels.append(dict(model=name,rule=rule,label=label,n=y[:,k].sum(),threshold=t[k],
                                   AP=average_precision_score(y[:,k],p[:,k])))
    df=pd.DataFrame(tab)
    df.to_csv(out/'summary.csv',index=False)
    pd.DataFrame(labels).to_csv(out/'labels.csv',index=False)
    # Every three-checkpoint allocation uses seeds 42, 43, 44 once each.
    # Compare with both prespecified mixed non-Spatial logit controls using
    # the mean of mAP over assignments, never their best result or a 6-model pool.
    rows=[]
    for ids in itertools.product(range(3),repeat=3):
        design=''.join('MPS'[i] for i in sorted(ids))
        for rule in ['prob','logit','conditional']:
            if mode=='test' and (rule!='logit' or design not in ['MMP','MPP']):
                continue
            p=combine(x[list(ids),range(3)],rule)
            if rule=='logit' and design in ['MMP','MPP']:
                methods.setdefault(design+'_logit_mean',[]).append(p)
            t=threshold(val_y,combine(val[list(ids),range(3)],rule))
            rows.append(dict(composition=design,order_42_43_44=''.join('MPS'[i] for i in ids),
                             rule=rule,**metrics(y,p,t)))
    f=pd.DataFrame(rows)
    f.to_csv(out/('validation_controls.csv' if mode=='val' else 'test_controls.csv'),index=False)
    f.groupby(['composition','rule']).mAP.agg(['mean','min','max','size']).reset_index().to_csv(
        out/'control_means.csv',index=False)
    pairs=pd.DataFrame(paired(y,methods,draws))
    pairs.to_csv(out/'paired.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(mode=mode,seeds=SEEDS,draws=draws,
        candidate='Spatial_logit',controls=list(pairs.comparison),
        threshold_source='val',eps=1e-6,primary='8-label mAP',test_used_in_past_work=True),indent=2))
    print(df[df.rule!='single'].round(6).to_string(index=False))
    print(pairs.round(6).to_string(index=False))


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('source',type=Path)
    arg.add_argument('--mode',choices=['val','test'],default='val')
    arg.add_argument('--out',required=True,type=Path)
    args=arg.parse_args()
    analyze(args.source,args.out,args.mode)
