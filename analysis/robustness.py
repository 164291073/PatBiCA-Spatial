"""Validation only. Use probability means for the historical unilateral stress tests."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                             precision_recall_curve)

LABELS = list("NDGCAHMO")
MODELS = ["max_no_text","patient_no_text","spatial_no_text"]
NAMES = ["Max","Patient","Spatial"]
SEEDS = [42,43,44]
PAIRS = [(2,1),(2,0),(1,0)]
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


def one(y,q):
    return 2*(y*q).sum(1)/(y.sum(1)+q.sum(1))


def stats(y,q):
    exact=(y==q).all(1)
    disease=y[:,1:]
    pred=q[:,1:]
    return dict(macro_F1=f1_score(y,q,average="macro"),micro_F1=f1_score(y,q,average="micro"),
                sample_F1=one(y,q).mean(),exact=exact.mean(),exact_n=int(exact.sum()),
                conflicts=int((q[:,0].astype(bool)&pred.any(1)).sum()), empty=int((q.sum(1)==0).sum()),
                disease_tp=int((disease*pred).sum()),disease_fp=int(((1-disease)*pred).sum()),
                N_and_O=int((q[:,0]*q[:,-1]).sum()),
                avg_labels=q.sum(1).mean(),all_disease_FN=int(((1-pred)*disease).sum()),
                diseased_called_N_alone=int(((y[:,0]==0)&(q[:,0]==1)&~pred.any(1)).sum()))


def class_rows(name,y,p,q,rule):
    rows=[]
    for k,c in enumerate(LABELS):
        tp=int((q[:,k]*y[:,k]).sum())
        fp=int(q[:,k].sum())-tp
        n=int(y[:,k].sum())
        rows.append(dict(model=name,label=c,rule=rule,support=n,tp=tp,fp=fp,fn=n-tp,
                         precision=tp/max(tp+fp,1),recall=tp/n,f1=2*tp/(n+tp+fp),
                         AP=average_precision_score(y[:,k],p[:,k]),AUROC=roc_auc_score(y[:,k],p[:,k]),
                         Brier=((p[:,k]-y[:,k])**2).mean()))
    return rows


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


CONDITIONS=['clean','blur_left','blur_right','mask_left','mask_right']
RUNS=SEEDS+['ensemble']
MODES=['seed_mean','ensemble']
EFFECTS={'blur':[1,2],'mask':[3,4]}


def percentiles(v):
    good=np.isfinite(v)
    lo,hi=np.quantile(v[good],[.025,.975])
    return dict(low=lo,high=hi,valid=good.sum())


def ap_intervals(y,data,draws):
    # Dimensions are patient resample, model, run, perturbation. Score both eyes
    # separately, then average the two mAPs. Never pool two rows per patient.
    rng=np.random.default_rng(6713)
    res=np.empty((draws+1,3,4,5))
    for a in range(0,draws+1,200):
        b=min(draws+1,a+200)
        w=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=b-a)
        if a==0:
            w[0]=1
        for i,j,l in np.ndindex(3,4,5):
            res[a:b,i,j,l]=ap_samples(y,data[i,j,l],w).mean(1)
    for i,j,l in np.ndindex(3,4,5):
        np.testing.assert_allclose(res[0,i,j,l],average_precision_score(y,data[i,j,l]))
    rows=[]
    def save(x,mode,condition,name,metric):
        rows.append(dict(mode=mode,condition=condition,model_or_contrast=name,metric=metric,
                         estimate=x[0],**percentiles(x[1:])))
    for mode,v in zip(MODES,[res[:,:,:3].mean(2),res[:,:,3]]):
        for cond,cols in {**{c:[i] for i,c in enumerate(CONDITIONS)},**EFFECTS}.items():
            score=v[:,:,cols].mean(2)
            delta=score-v[:,:,0]
            for i,name in enumerate(NAMES):
                save(score[:,i],mode,cond,name,'mAP')
                if cond!='clean':
                    save(delta[:,i],mode,cond,name,'change_from_clean')
            for i,j in PAIRS:
                pair=NAMES[i]+' - '+NAMES[j]
                save(score[:,i]-score[:,j],mode,cond,pair,'difference')
                if cond!='clean':
                    save(delta[:,i]-delta[:,j],mode,cond,pair,'difference_in_change')
    return pd.DataFrame(rows)


def evaluate(y,data):
    overall=[]; classes=[]; decoder=[]
    raw=np.empty_like(data,dtype=int)
    con=np.empty_like(data,dtype=int)
    for i,name in enumerate(NAMES):
        for j,s in enumerate(RUNS):
            t=threshold(y,data[i,j,0])
            for l,condition in enumerate(CONDITIONS):
                key=dict(model=name,seed=s,condition=condition)
                p=data[i,j,l]
                r=raw[i,j,l]=(p>=t).astype(int)
                q=con[i,j,l]=project(p,t)
                aps=average_precision_score(y,p,average=None)
                for rule,v in [('raw',r),('constrained',q)]:
                    overall.append(dict(**key,rule=rule,mAP=aps.mean(),disease_mAP=aps[1:].mean(),
                                       macro_AUROC=roc_auc_score(y,p),**stats(y,v)))
                    classes.extend(dict(seed=s,condition=condition,threshold=t[LABELS.index(row['label'])],**row)
                                   for row in class_rows(name,y,p,v,rule))
                neg=y[:,3]==0
                empty=r.sum(1)==0
                add=(r[:,3]==0)&(q[:,3]==1)
                lose=(r[:,3]==1)&(q[:,3]==0)
                assert not (add&~empty).any()
                decoder.append(dict(**key,C_negatives=neg.sum(),C_score_negative_median=np.median(p[neg,3]),
                                    C_threshold=t[3],raw_empty=empty.sum(),raw_C_fp=r[neg,3].sum(),
                                    added_C_fp=(add&neg).sum(),removed_C_fp=(lose&neg).sum(),
                                    added_C_tp=(add&~neg).sum(),removed_C_tp=(lose&~neg).sum(),
                                    final_C_fp=q[neg,3].sum(),final_C_tp=q[~neg,3].sum(),
                                    normal_called_C=q[y[:,0]==1,3].sum(),normal_called_C_raw=r[y[:,0]==1,3].sum(),
                                    empty_to_exact=((q==y).all(1)&empty).sum(),empty_to_normal=q[empty,0].sum(),
                                    empty_to_wrong_N=(q[empty,0]*(1-y[empty,0])).sum(),
                                    empty_added_disease_TP=(q[empty,1:]*y[empty,1:]).sum(),
                                    empty_added_disease_FP=(q[empty,1:]*(1-y[empty,1:])).sum()))
    return overall,classes,decoder



def load(root):
    truth = None
    data = np.empty((3, 4, 5, 437, 8))
    for i, model in enumerate(MODELS):
        for j, seed in enumerate(SEEDS):
            base = root / ('screen_42' if seed == 42 else 'screen_43_44') / model
            cfg = json.loads((base / 'config.json').read_text())
            if not (cfg['variant'] == model and cfg['robust'] and not cfg['test'] and
                    cfg['tta'] and seed in cfg['seeds'] and cfg['size'] == 384):
                raise ValueError('Expected validation-only v6 perturbation outputs.')
            ids = sorted(json.loads((base / 'split_seed_42.json').read_text())['val_ids'])
            for k, condition in enumerate(CONDITIONS):
                name = 'val' if k == 0 else 'val_' + condition
                path = base / f'seed_{seed}' / (name + '_predictions.csv')
                f = pd.read_csv(path, float_precision='round_trip').sort_values('ID')
                if not f.ID.is_unique or f.ID.tolist() != ids or len(ids) != 437:
                    raise ValueError('Unexpected validation rows.')
                y = matrix(f, 'GT')
                if truth is None:
                    truth = (ids, y)
                if truth[0] != ids or not np.array_equal(truth[1], y):
                    raise ValueError('Unpaired validation predictions.')
                p = matrix(f, 'Prob')
                if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
                    raise ValueError('Invalid scores.')
                data[i,j,k] = p
    data[:,3] = data[:,:3].mean(axis=1)
    return truth[1], data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    y, data = load(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    for rows, name in zip(evaluate(y, data), ['overall', 'per_class', 'decoder_C'], strict=True):
        pd.DataFrame(rows).to_csv(args.out / (name + '.csv'), index=False)
    print('Computing 10,000 patient-level validation resamples...', flush=True)
    ap_intervals(y, data, 10000).to_csv(args.out / 'paired_mAP.csv', index=False)
