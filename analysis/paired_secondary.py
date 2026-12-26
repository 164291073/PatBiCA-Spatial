"""Optional CPU-only follow-up. Use frozen thresholds from baseline_8models_tables.zip."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

import argparse, io, itertools, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, f1_score

LABELS=list('NDGCAHMO')
OLD={'Max':'max_no_text','Patient':'patient_no_text','Spatial':'spatial_no_text'}
LEGAL=np.array([[int(not any(b)),*b] for b in itertools.product([0,1],repeat=7)])[::-1]
SEEDS=[42,43,44]
NBOOT=10000

def locate():
    if 'BICA_PRED' in os.environ:
        return Path(os.environ['BICA_PRED']).expanduser()
    return Path(__file__).resolve().parents[1]/'runs'/'predictions'


def load(root,old):
    def table(z,stem):
        return pd.read_csv(io.BytesIO(z.read(stem+'.csv')),float_precision='round_trip')
    with zipfile.ZipFile(root/'baseline_8models_tables.zip') as z:
        cfg=json.loads(z.read('protocol.json'))
        totals=table(z,'test_logit').set_index('model')
        c=table(z,'classes')
    if not (cfg['complete_comparison'] and cfg['seeds']==SEEDS and cfg['labels']==LABELS
            and len(totals)==8 and set(totals.index)==set(cfg['models']) and set(OLD)<=set(totals.index)):
        raise ValueError('Expected complete 8-model protocol')
    meta=c[(c['mode']=='logit')&(c.split=='test')&(c.rule=='constrained')]
    truth=None
    models={}
    for k,r in totals.iterrows():
        runs=[]
        for seed in SEEDS:
            if k in OLD:
                folder=old/('screen_42' if seed==42 else 'screen_43_44')/OLD[k]
            else:
                folder=root/k
            f=pd.read_csv(folder/f'seed_{seed}'/'test_predictions.csv',float_precision='round_trip')
            if f.ID.isna().any() or not f.ID.is_unique or len(f)!=430:
                raise ValueError('Invalid or duplicate patient identifier or unexpected sample size')
            f=f.set_index('ID').sort_index()
            gt=f[['GT_'+l for l in LABELS]]
            if truth is None:
                truth=gt.copy()
                y=truth.to_numpy(dtype=float)
                if not (np.isin(y,[0,1]).all() and (y[:,0]==(y[:,1:].sum(1)==0)).all()
                        and (y.sum(1)>1).sum()==88):
                    raise ValueError('Unexpected label structure')
            if not (gt.index.equals(truth.index) and np.array_equal(gt.values,y)):
                raise ValueError('Test patient or ground truth mismatch')
            p=f[['Prob_'+l for l in LABELS]].to_numpy(dtype=float)
            if not ((p>=0)&(p<=1)).all():
                raise ValueError('Invalid probability')
            runs.append(p)
        p=expit(logit(np.clip(np.stack(runs),1e-6,1-1e-6)).mean(0))
        per=meta[meta.model==k].set_index('label').loc[LABELS]
        t=per.threshold.to_numpy()
        gap=logit(p.clip(1e-12,1-1e-12))-logit(t.clip(1e-12,1-1e-12))
        q=LEGAL[(gap@LEGAL.T).argmax(1)]
        m=y.sum(1)>1
        hits=(q[m]*y[m]).sum(1)
        ok=(q==y).all(1)
        def same(x,z):
            np.testing.assert_allclose(x,z,rtol=0,atol=1e-10)
        ap=average_precision_score(y,p,average=None)
        same(ap,per.AP)
        same([ap.mean(),ap[1:].mean(),f1_score(y,q,average='macro'),ok.sum(),ok[m].sum(),
              (hits==y[m].sum(1)).sum(),(hits==0).sum()],
             [r.mAP,r.disease_mAP,r.macro_F1_constrained,r.exact_n,r.multi_exact_n,r.multi_all_n,r.multi_no_hit_n])
        same((q*y).sum(0),per.tp)
        same((q*(1-y)).sum(0),per.fp)
        same(((1-q)*y).sum(0),per.fn)
        models[k]=(p,q)
    return y,models

def ap_weighted(y,p,w):
    # Score ties form a single precision-recall step.
    result=np.zeros(len(w))
    for label,score in zip(y.T,p.T):
        order=np.argsort(-score,kind='stable')
        starts=np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
        count=w[:,order]
        pos=np.add.reduceat(count*label[order],starts,axis=1)
        seen=np.add.reduceat(count,starts,axis=1).cumsum(1)
        tp=pos.cumsum(1)
        mass=(pos*tp/np.maximum(seen,1)).sum(1)
        result+=mass/np.where(tp[:,-1]>0,tp[:,-1],np.nan)
    return result/y.shape[1]

def binary_outcomes(y,q):
    m=y.sum(1)>1
    hits=(q[m]*y[m]).sum(1)
    ok=(q==y).all(1)
    return dict(exact=ok,multi_exact=ok[m],multi_all=(hits==y[m].sum(1)),multi_any=(hits>0))

def compute(y,models,draws=NBOOT):
    rng=np.random.default_rng(41872)
    n=len(y)
    m=int((y.sum(1)>1).sum())
    outs={k:binary_outcomes(y,q) for k,(_,q) in models.items()}
    vs='Spatial'
    fields=['seven_mAP','macro_F1_constrained','FP_per_patient','FN_per_patient',*outs[vs]]
    saved={k:np.zeros((draws+1,len(fields))) for k in models}
    for a in itertools.chain([0],range(1,draws+1,200)):
        b=1 if a==0 else min(draws+1,a+200)
        w=rng.multinomial(n,np.full(n,1/n),size=b-a).astype(float)
        wm=rng.multinomial(m,np.full(m,1/m),size=b-a).astype(float)
        if a==0:
            w[0]=1
            wm[0]=1
        for k,(p,q) in models.items():
            tp=w@(y*q)
            fp=w@((1-y)*q)
            fn=w@(y*(1-q))
            den=2*tp+fp+fn
            mf=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0).mean(1)
            vals=[ap_weighted(y[:,1:],p[:,1:],w),mf,fp[:,1:].sum(1)/n,fn[:,1:].sum(1)/n]
            for col,ind in outs[k].items():
                vals.append(w@ind/n if col=='exact' else wm@ind/m)
            saved[k][a:b]=np.column_stack(vals)
        if a>0 and ((b-1)%2000==0 or b==draws+1) and draws>=2000:
            print('Paired draws completed',b-1,'/',draws,flush=True)
    intervals=[]
    discord=[]
    for k,arr in saved.items():
        p,q=models[k]
        np.testing.assert_allclose(arr[0,:2],[average_precision_score(y[:,1:],p[:,1:]),f1_score(y,q,average='macro')])
        if k==vs:
            continue
        for j,col in enumerate(fields):
            diff=saved[vs][:,j]-arr[:,j]
            lo,hi=np.nanquantile(diff[1:],[.025,.975])
            unit='labels per patient' if col.endswith('_patient') else 'proportion'
            intervals.append(dict(control=k,endpoint=col,unit=unit,Spatial=saved[vs][0,j],baseline=arr[0,j],
                                  diff=diff[0],low95=lo,high95=hi,valid=int(np.isfinite(diff[1:]).sum())))
        for col,x in outs[vs].items():
            z=outs[k][col]
            win=int((x&~z).sum())
            loss=int((z&~x).sum())
            pval=binomtest(win,win+loss).pvalue if win+loss else 1.
            discord.append(dict(control=k,endpoint=col,n=len(x),only_Spatial=win,only_control=loss,
                                both=int((x&z).sum()),neither=int((~x&~z).sum()),exact_two_sided_p=pval))
    d=pd.DataFrame(discord)
    order=d.exact_two_sided_p.sort_values().index
    d.loc[order,'holm_all']=np.minimum(1,np.maximum.accumulate(d.loc[order,'exact_two_sided_p'].values*np.arange(len(d),0,-1)))
    return pd.DataFrame(intervals),d

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(os.environ.get('BASELINE_OUT','runs/paper')))
    parser.add_argument('--previous',type=Path,default=locate())
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=args.root.expanduser()
    path=args.output or root/'secondary_8models.zip'
    if path.exists():
        raise FileExistsError(f'{path} exists. Use --output with a new file name to keep both runs.')
    y,models=load(root,args.previous.expanduser())
    print('Verified all 24 prediction files against archived ensemble results.',flush=True)
    a,b=compute(y,models)
    path.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.zip',delete=False) as f:
        tmp=Path(f.name)
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('secondary_intervals.csv',a.to_csv(index=False))
        z.writestr('paired_counts.csv',b.to_csv(index=False))
        z.writestr('notes.txt','Exploratory. Spatial minus control. Lower FP/FN is better. Frozen models and thresholds. '
                   '10,000 paired resamples at patient level, separately within 88 for multi outcomes. '
                   'Intervals are marginal percentile intervals. AP draws missing a positive class are undefined. '
                   'F1 for zero denominator is zero. Exact two-sided McNemar p with Holm over all 28 binary comparisons. '
                   'No individual predictions or patient IDs included.')
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError('Archive check failed')
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()
    print('Saved',path.resolve())

if __name__=='__main__':
    main()
