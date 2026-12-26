"""Produce aggregate results only. Match thresholds, constraints and TTA with v6."""
import itertools
import json
from pathlib import Path
import zipfile
import uuid

import numpy as np
import pandas as pd
from scipy.special import logit,expit
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve

from networks import LABELS, SEEDS, BACKBONES
from inputs import EXPECTED_SPLIT, EXPECTED_LABELS

OLD={'Max':'max_no_text','Patient':'patient_no_text','Spatial':'spatial_no_text'}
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




def read(path):
    return json.loads(path.read_text())


def fetch(path,df,part):
    f=pd.read_csv(path/f'{part}_predictions.csv',float_precision='round_trip').sort_values('ID')
    ref=df.sort_index()
    if not f.ID.is_unique or not np.array_equal(f.ID,ref.index):
        raise ValueError(f'Patient mismatch {path} {part}')
    np.testing.assert_array_equal(matrix(f,'GT'),ref[LABELS].to_numpy())
    p=matrix(f,'Prob')
    if not (np.isfinite(p).all() and ((p>=0)&(p<=1)).all()):
        raise ValueError(f'Invalid probabilities {path}')
    return p


def stats(y,p,t):
    r=(p>=t).astype(int)
    q=project(p,t)
    m=y.sum(1)>1
    ap=average_precision_score(y,p,average=None)
    hits=(q[m]*y[m]).sum(1)
    return dict(mAP=ap.mean(),disease_mAP=ap[1:].mean(),macro_AUROC=roc_auc_score(y,p,average='macro'),
                macro_F1=f1_score(y,r,average='macro'),macro_F1_constrained=f1_score(y,q,average='macro'),
                micro_F1_constrained=f1_score(y,q,average='micro'),
                sample_F1_constrained=f1_score(y,q,average='samples'),
                n=len(y),exact_n=(q==y).all(1).sum(),multi_n=m.sum(),
                multi_exact_n=(q[m]==y[m]).all(1).sum(),multi_all_n=(hits==y[m].sum(1)).sum(),
                multi_no_hit_n=(hits==0).sum(),disease_tp=(y[:,1:]*q[:,1:]).sum(),
                disease_fp=((1-y[:,1:])*q[:,1:]).sum(),disease_fn=(y[:,1:]*(1-q[:,1:])).sum())


def classes(y,p,t):
    for rule,q in [('raw',(p>=t).astype(int)),('constrained',project(p,t))]:
        for k,lab in enumerate(LABELS):
            tp=(q[:,k]*y[:,k]).sum()
            support=y[:,k].sum()
            pred=q[:,k].sum()
            yield dict(rule=rule,label=lab,n=support,threshold=t[k],
                       AP=average_precision_score(y[:,k],p[:,k]),tp=tp,fp=pred-tp,fn=support-tp,
                       precision=tp/pred if pred else None,recall=tp/support,f1=2*tp/(support+pred))


def collect(root,parts,previous):
    orig=previous.is_dir()
    keys=list(BACKBONES)+(list(OLD) if orig else [])
    data={}; logs=[]; curves=[]
    configs=[]
    for k in keys:
        streams={'val':[],'test':[]}
        for seed in SEEDS:
            if k in OLD:
                tag='42' if seed==42 else '43_44'
                parent=previous/f'screen_{tag}'/OLD[k]
                cfg=read(parent/'config.json')
                if not (cfg['variant']==OLD[k] and seed in cfg['seeds'] and cfg['tta'] and cfg['size']==384
                        and cfg['backbone']=='swin_large_patch4_window12_384' and cfg['test']):
                    raise ValueError(f'Unexpected original model config at {parent}')
                split=read(parent/'split_seed_42.json')
                if any(sorted(split[part+'_ids'])!=sorted(parts[part].index.tolist()) for part in parts):
                    raise ValueError('Original prediction split mismatch')
                path=parent/f'seed_{seed}'
            else:
                path=root/k/f'seed_{seed}'
                cfg=read(path/'config.json')
                if (cfg['seed']!=seed or cfg['model']!=k or not cfg['tta'] or cfg['backbone']!=BACKBONES[k]
                    or cfg['split']!=EXPECTED_SPLIT or cfg['labels']!=EXPECTED_LABELS or cfg['size']!=384):
                    raise ValueError(f'Bad configuration at {path}')
                if not (path/'test_ready.json').is_file():
                    raise ValueError(f'Test incomplete at {path}')
                info=read(path/'selected.json')
                logs.append(dict(model=k,seed=seed,**info,**read(path/'ready.json'),**read(path/'environment.json'),
                                 test_precision=read(path/'test_ready.json').get('precision','legacy-fp16')))
                curves.extend(dict(model=k,seed=seed,**r) for r in read(path/'history.json'))
                configs.append(cfg)
            for part in streams:
                streams[part].append(fetch(path,parts[part],part))
        data[k]={part:np.stack(values) for part,values in streams.items()}
    if len({(c['batch'],c['accum']) for c in configs})!=1:
        raise ValueError('Inconsistent baseline batches')
    return data,logs,curves,configs


def fusion(x,mode):
    if mode=='logit':
        return expit(logit(x.clip(1e-6,1-1e-6)).mean(0))
    if mode=='prob':
        return x.mean(0)
    return x[SEEDS.index(mode)]


def paired(y,data,draws):
    # The same draw indices apply to every model and seed.
    rng=np.random.default_rng(9067)
    probs={k:[*d['test'],fusion(d['test'],'logit')] for k,d in data.items()}
    samples={k:np.empty((draws+1,4)) for k in probs}
    for a in range(0,draws+1,200):
        b=min(draws+1,a+200)
        w=rng.multinomial(len(y),np.full(len(y),1/len(y)),size=b-a)
        if a==0:
            w[0]=1
        for k,ps in probs.items():
            for j,p in enumerate(ps):
                samples[k][a:b,j]=ap_samples(y,p,w).mean(1)
    rows=[]
    for k,ps in probs.items():
        np.testing.assert_allclose(samples[k][0],[average_precision_score(y,p) for p in ps])
        if k=='Spatial': continue
        dif=samples['Spatial']-samples[k]
        for mode,diff in [('logit',dif[:,3]),('seed_mean',dif[:,:3].mean(1))]:
            lo,hi=np.nanquantile(diff[1:],[.025,.975])
            rows.append(dict(endpoint='8-label mAP',mode=mode,candidate='Spatial',control=k,
                             diff=diff[0],low=lo,high=hi,valid=int(np.isfinite(diff[1:]).sum())))
    return rows


def generate(root,parts,previous,draws=10000):
    data,logs,curves,configs=collect(root,parts,previous)
    complete='Spatial' in data
    if not complete:
        print('Original predictions not found. Only the five new baselines will be summarized. '
              'Set BICA_PRED to internal_v6/predictions and rerun report for paired comparisons.',flush=True)
    y={key:parts[key].sort_index()[LABELS].to_numpy(int) for key in ['val','test']}
    rows=[]; lab=[]
    for k,d in data.items():
        for mode in [*SEEDS,'prob','logit']:
            v=fusion(d['val'],mode)
            t=threshold(y['val'],v)
            for part in ('val','test'):
                p=fusion(d[part],mode)
                row=dict(model=k,split=part,mode=str(mode))
                rows.append(dict(**row,**stats(y[part],p,t)))
                lab.extend(dict(**row,**c) for c in classes(y[part],p,t))
    all_rows=pd.DataFrame(rows)
    test=all_rows[all_rows.split=='test']
    summary=test[test['mode']=='logit'].sort_values('mAP',ascending=False)
    print(summary[['model','mAP','macro_AUROC','macro_F1','macro_F1_constrained','multi_exact_n']].to_string(index=False),flush=True)
    single=test[test['mode'].isin([str(s) for s in SEEDS])]
    single=single.drop(columns=['split','mode']).groupby('model').agg(['mean','std'])
    single.columns=['_'.join(c) for c in single.columns]
    tables={'test_logit':summary,'test_single_mean_sd':single.reset_index(),'all_metrics':all_rows,
            'classes':lab,'training':logs,'epochs':curves,'settings':configs}
    if complete:
        print(f'Running {draws} paired patient bootstrap draws...',flush=True)
        tables['paired_mAP']=paired(y['test'],data,draws)
    # Assemble from an allowlist. No individual predictions, IDs, paths or checkpoints.
    directory=root/'tables'
    directory.mkdir(exist_ok=True)
    tag='baseline_8models' if complete else 'baseline_5models'
    target=root/(tag+'_tables.zip')
    token=uuid.uuid4().hex[:10]
    tmp=root/(tag+'.'+token+'.tmp')
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for key,values in tables.items():
            body=pd.DataFrame(values).to_csv(index=False)
            name=key+'.csv'
            z.writestr(name,body)
            temp=directory/(name+'.'+token+'.tmp')
            temp.write_text(body)
            temp.replace(directory/name)
        z.writestr('protocol.json',json.dumps(dict(models=list(data),seeds=SEEDS,backbones=BACKBONES,
                   primary='eight-label mAP',labels=LABELS,averaging='logit, clip 1e-6',
                   thresholds='per-class F1 on validation only',bootstrap_draws=draws if complete else 0,
                   split='historically used internal test set',complete_comparison=complete),indent=2))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError('ZIP validation failed')
    tmp.replace(target)
    print('Results archive',target.resolve(),flush=True)
