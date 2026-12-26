"""Verify the two aggregate BiCA exports and derive paired subgroup results.
Run python audit.py baseline_8models_tables.zip secondary_8models.zip --out results
Python 3 with numpy, pandas, matplotlib. No patient predictions or network access.
"""
from pathlib import Path
from math import comb
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd

NAMES=dict(Spatial='Spatial',Patient='Patient',Max='Max',swin_large='Swin-L + Mean',
           convnext_base='ConvNeXt-B',efficientnet_b3='EfficientNet-B3',
           densenet121='DenseNet-121',resnet50='ResNet-50')
BINARY=['exact','multi_exact','multi_all','multi_any']
CONTROL=list(NAMES)[1:]
CELLS=['only_Spatial','only_control','both','neither']
def eq(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=1e-10)

def tables(path,names):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        return [pd.read_csv(io.BytesIO(z.read(k+'.csv')),float_precision='round_trip') for k in names]

def mcnemar(w,l):
    # Exact two-sided test, conditional on discordance.
    k=int(w+l)
    return min(1.,2*sum(comb(k,j) for j in range(int(min(w,l))+1))/2**k)

def holm(raw):
    # Rank all 28 two-sided tests as a single family.
    order=np.argsort(raw)
    ans=np.zeros(len(order))
    mx=0
    for j,i in enumerate(order):
        mx=max(mx,min(1.,(len(order)-j)*raw[i]))
        ans[i]=mx
    return ans

def paired_law(w,l,n):
    # Empirical bootstrap distribution. Each resampled patient scores -1, 0, or +1.
    score=np.arange(-n,n+1)/n
    prob=np.array([1.])
    base=np.array([l,n-w-l,w],dtype=float)/n
    for _ in range(n):
        prob=np.convolve(prob,base)
    eq(prob.sum(),1)
    eq(prob@score,(w-l)/n)
    return score,prob/prob.sum()

def interval(x,p):
    order=np.argsort(x)
    cdf=p[order].cumsum()
    return x[order][np.searchsorted(cdf,[.025,.975])]

def derive(a,b,out):
    main,primary,cl=tables(a,['test_logit','paired_mAP','classes'])
    v,d=tables(b,['secondary_intervals','paired_counts'])
    with zipfile.ZipFile(a) as z:
        cfg=json.loads(z.read('protocol.json'))
    assert cfg['complete_comparison'] and cfg['labels']==list('NDGCAHMO')
    assert cfg['seeds']==[42,43,44] and cfg['bootstrap_draws']==10000
    assert cfg['primary']=='eight-label mAP' and cfg['averaging']=='logit, clip 1e-6'
    assert len(main)==8 and set(main.model)==set(NAMES)
    m=main.set_index('model').loc[list(NAMES)].copy()
    assert (m['mode']=='logit').all() and (m.split=='test').all()
    assert (m.n==430).all() and (m.multi_n==88).all()
    assert not v.duplicated(['control','endpoint']).any() and not d.duplicated(['control','endpoint']).any()
    assert len(v)==56 and len(d)==28 and set(v.control)==set(d.control)==set(CONTROL)
    assert (v.valid==10000).all() and np.isfinite(v.select_dtypes('number')).all().all()
    assert (v.low95<=v.high95).all()
    assert set(d.endpoint)==set(BINARY) and (d[CELLS]>=0).all().all()
    eq(d[CELLS].sum(axis=1),d.n)
    g=cl[(cl['mode']=='logit')&(cl.split=='test')&(cl.rule=='constrained')]
    assert len(g)==64 and not g.duplicated(['model','label']).any()
    assert g.groupby('label').n.nunique().eq(1).all()
    normal=g[g.label=='N'].set_index('model').loc[m.index]
    dis=g[g.label!='N'].groupby('model')[['tp','fp','fn','n']].sum().loc[m.index]
    assert (normal.n==170).all() and (dis.n==350).all()
    eq(dis[['tp','fp','fn']],m[['disease_tp','disease_fp','disease_fn']])
    eq(m.mAP,g.groupby('model').AP.mean().loc[m.index])
    eq(m.disease_mAP,g[g.label!='N'].groupby('model').AP.mean().loc[m.index])
    eq(m.macro_F1_constrained,g.groupby('model').f1.mean().loc[m.index])
    m['multi_any_n']=m.multi_n-m.multi_no_hit_n
    m['normal_exact']=normal.tp
    m['one_disease_exact']=m.exact_n-normal.tp-m.multi_exact_n
    m['nonmulti_exact']=m.exact_n-m.multi_exact_n
    assert (m.one_disease_exact.between(0,172)).all()
    values=pd.DataFrame(dict(seven_mAP=m.disease_mAP,macro_F1_constrained=m.macro_F1_constrained,
      FP_per_patient=m.disease_fp/m.n,FN_per_patient=m.disease_fn/m.n,
      exact=m.exact_n/m.n,multi_exact=m.multi_exact_n/m.multi_n,
      multi_all=m.multi_all_n/m.multi_n,multi_any=m.multi_any_n/m.multi_n))
    assert set(v.endpoint)==set(values.columns)
    for r in v.itertuples():
        eq([r.Spatial,r.baseline,r.diff],[values.loc['Spatial',r.endpoint],values.loc[r.control,r.endpoint],
                                         r.Spatial-r.baseline])
        assert r.unit==('labels per patient' if r.endpoint.endswith('_patient') else 'proportion')
    prim=primary[primary['mode']=='logit'].copy()
    assert len(prim)==7 and set(prim.control)==set(CONTROL) and (prim.valid==10000).all()
    assert (prim.candidate=='Spatial').all()
    eq(prim['diff'].values,m.at['Spatial','mAP']-m.loc[prim.control,'mAP'].values)
    raw=[mcnemar(r.only_Spatial,r.only_control) for r in d.itertuples()]
    eq(raw,d.exact_two_sided_p)
    eq(holm(raw),d.holm_all)
    np.testing.assert_allclose(raw,d.exact_two_sided_p,rtol=1e-10,atol=0)
    np.testing.assert_allclose(holm(raw),d.holm_all,rtol=1e-10,atol=0)
    source=v.set_index(['control','endpoint'])
    diagnostic=[]
    for r in d.itertuples():
        n=r.n
        assert n==(430 if r.endpoint=='exact' else 88)
        ref=source.loc[r.control,r.endpoint]
        eq([r.both+r.only_Spatial,r.both+r.only_control,r.only_Spatial-r.only_control],
           [ref.Spatial*n,ref.baseline*n,ref['diff']*n])
        lo,hi=interval(*paired_law(r.only_Spatial,r.only_control,n))
        diagnostic.append(dict(control=r.control,endpoint=r.endpoint,n=n,
            input_low=ref.low95,input_high=ref.high95,empirical_bootstrap_low=lo,
            empirical_bootstrap_high=hi,low_displacement_count=round(n*(ref.low95-lo),6),
            high_displacement_count=round(n*(ref.high95-hi),6)))
    check=pd.DataFrame(diagnostic)
    shifts=check[['low_displacement_count','high_displacement_count']].abs().max(axis=1)
    vv=v.merge(d,how='left',on=['control','endpoint'],validate='one_to_one')
    vv['unit_for_display']=np.where(vv.unit=='proportion','percentage points','labels per 100 patients')
    for k in ['diff','low95','high95']:
        vv[k+'_x100']=100*vv[k]
    vv['excludes_zero_unadjusted']=(vv.low95>0)|(vv.high95<0)
    vv['holm_below_0.05']=vv.holm_all.lt(.05).astype('boolean').where(vv.holm_all.notna())
    # Exact-set outcomes use the same definition across both disjoint groups.
    split=[]
    effect=[]
    overlap=[]
    for name in CONTROL:
        q=d[d.control==name].set_index('endpoint')
        n0=q.loc['exact',CELLS].astype(int)-q.loc['multi_exact',CELLS].astype(int)
        n1=q.loc['multi_exact',CELLS].astype(int)
        assert (n0>=0).all() and n0.sum()==342 and n1.sum()==88
        laws=[]
        for label,y,col in [('normal_or_single',n0,'nonmulti_exact'),('multiple',n1,'multi_exact_n')]:
            w,l,y2,y0=y.tolist()
            n=int(y.sum())
            eq([w+y2,l+y2],[m.at['Spatial',col],m.at[name,col]])
            x,p=paired_law(w,l,n)
            laws.append((x,p))
            lo,hi=interval(x,p)
            split.append(dict(control=name,group=label,n=n,only_Spatial=w,only_control=l,both=y2,neither=y0,
                 Spatial_exact=w+y2,control_exact=l+y2,delta_n=w-l,delta_pp=100*(w-l)/n,
                 empirical_low_pp=100*lo,empirical_high_pp=100*hi))
        (x,p),(y,r)=laws
        lo,hi=interval((x[:,None]-y[None,:]).ravel(),np.outer(p,r).ravel())
        effect.append(dict(control=name,normal_or_single_pp=split[-2]['delta_pp'],multiple_pp=split[-1]['delta_pp'],
                 difference_of_differences_pp=split[-2]['delta_pp']-split[-1]['delta_pp'],
                 post_hoc_low_pp=lo*100,post_hoc_high_pp=hi*100))
        lost=int(q.at['multi_all','only_control'])
        miss=int(q.at['multi_any','only_control'])
        only=int(q.at['multi_all','only_Spatial'])
        fail=int(q.at['multi_any','only_Spatial'])
        overlap.append(dict(control=name,only_control_full=lost,only_control_any=miss,
              min_Spatial_partial_among_only_control_full=max(0,lost-miss),
              only_Spatial_full=only,only_Spatial_any=fail,
              min_control_partial_among_only_Spatial_full=max(0,only-fail)))
    # A patient with k>=2 diseases and h hits contributes min(h,1)+I(h==k)
    # plus a remainder in [0,k-2]. No patient-level overlap assumption is needed.
    n_single=430-170-88
    total_multi=350-n_single
    slack=total_multi-2*88
    assert slack==2
    z=pd.DataFrame(index=m.index)
    z['any_n']=m.multi_any_n
    z['all_n']=m.multi_all_n
    z['multi_labels']=total_multi
    z['multi_TP_lo']=z.any_n+z.all_n
    z['multi_TP_hi']=z.multi_TP_lo+slack
    z['single_TP_lo']=m.disease_tp-z.multi_TP_hi
    z['single_TP_hi']=m.disease_tp-z.multi_TP_lo
    z['single_exact']=m.one_disease_exact
    z['single_TP_with_extra_lo']=z.single_TP_lo-z.single_exact
    z['single_TP_with_extra_hi']=z.single_TP_hi-z.single_exact
    z['total_TP_delta']=m.at['Spatial','disease_tp']-m.disease_tp
    for key in ['multi_TP','single_TP','single_TP_with_extra']:
        z[key+'_delta_lo']=z.at['Spatial',key+'_lo']-z[key+'_hi']
        z[key+'_delta_hi']=z.at['Spatial',key+'_hi']-z[key+'_lo']
        z.loc['Spatial',[key+'_delta_lo',key+'_delta_hi']]=0
    assert z.single_TP_with_extra_lo.ge(0).all() and z.single_TP_hi.le(n_single).all()
    out.mkdir(exist_ok=True,parents=True)
    def save(data,n): data.to_csv(out/(n+'.csv'),index=False)
    save(m.reset_index(),'models')
    save(prim,'primary_mAP')
    save(vv,'secondary_checked')
    save(check,'bootstrap_crosscheck')
    save(pd.DataFrame(split),'strata_exact')
    save(pd.DataFrame(effect),'strata_contrast')
    save(pd.DataFrame(overlap),'partial_bounds')
    save(z.reset_index(),'TP_bounds')
    audit=dict(files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (a,b)},
       n_patients=430,n_normal=170,n_one_disease=172,n_multiple_diseases=88,
       secondary_effects=len(v),draws_per_comparison=int(v.valid.min()),tests=len(raw),
       exact_p_recomputed=True,holm_recomputed=True,holm_below_005=int((d.holm_all<.05).sum()),
       binary_intervals_identical_count=int((shifts==0).sum()),max_bootstrap_endpoint_difference_in_patients=float(shifts.max()),
       patient_level_data_available=False,continuous_intervals='Read from server, point estimates checked against primary tables.',
       notes='strata_contrast is post hoc and unadjusted. TP_bounds and partial_bounds are deterministic bounds, not confidence intervals.')
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
    return m,prim,vv,pd.DataFrame(split)

def figures(m,prim,v,split,out):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    navy='#15334D'
    muted='#4D6378'
    teal='#00786A'
    orange='#B75323'
    line='#DBE6EC'
    blue='#376594'
    mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':navy,
        'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':navy,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
    def save(fig,name):
        for ext in ['png','pdf']:
            fig.savefig(out/(name+'.'+ext),bbox_inches='tight',pad_inches=.16,dpi=150,facecolor='white')
        plt.close(fig)
    def text(ax,x,y,st,**kw):
        ax.text(x,y,st,transform=ax.transAxes,**kw)
    def axes(ax,names):
        ax.set_ylim(len(names)-.45,-.55)
        ax.set_yticks(range(len(names)),names)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=line,lw=.7)
        ax.axvline(0,c=muted,lw=1,ls='--')
        ax.tick_params(pad=6)
        for j in [0,3]:
            ax.axhspan(j-.47,j+.47,color='#F0F5F8',zorder=0)
    fig,ax=plt.subplots(1,2,figsize=(12.8,4.9))
    fig.subplots_adjust(left=.125,right=.813,bottom=.24,top=.79,wspace=.92)
    for k,(edge,title,desc) in enumerate([
           ('exact','A    Exact label-set match','All 430 patients'),
           ('multi_all','B    All diseases detected','88 patients with multiple diseases')]):
        a=ax[k]
        axes(a,[NAMES[u] for u in CONTROL])
        if k: a.tick_params(labelleft=False)
        a.set(xlim=(-26,32),xticks=[-20,-10,0,10,20,30])
        text(a,0,1.19,title,fontsize=12.5,weight='bold')
        text(a,0,1.085,desc,fontsize=10,color=muted)
        text(a,1.04,1.07,'Difference [95% CI]',fontsize=9.5,weight='bold')
        text(a,1.66,1.07,'Holm p',fontsize=9.5,weight='bold')
        data=v[v.endpoint==edge].set_index('control').loc[CONTROL]
        for i,(_,r) in enumerate(data.iterrows()):
            est,lo,hi=r.diff_x100,r.low95_x100,r.high95_x100
            solid=r.holm_all<.05
            c=teal if solid else blue
            a.plot([lo,hi],[i,i],c=c,lw=2)
            a.plot([lo,hi],[i,i],'|',color=c,ms=8)
            a.plot(est,i,'o',mec=c,mfc=c if solid else 'white',mew=1.6,ms=6)
            a.text(1.04,i,f'{est:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]',transform=a.get_yaxis_transform(),
                   fontfamily='DejaVu Sans Mono',fontsize=9,va='center')
            a.text(1.67,i,'<0.001' if r.holm_all<.001 else f'{r.holm_all:.3f}',transform=a.get_yaxis_transform(),
                   fontsize=9.5,weight='bold' if solid else 'normal',color=teal if solid else navy,va='center')
        a.set_xlabel('Spatial minus control (percentage points)',labelpad=9,fontsize=9.5)
    fig.text(.51,.035,'Bars show unadjusted 95% paired bootstrap intervals. Filled markers indicate Holm-adjusted McNemar p < 0.05 across 28 tests.',
          color=muted,ha='center',fontsize=9.5)
    save(fig,'paired_effects')
    fig,axs=plt.subplots(1,2,figsize=(11.8,4.55))
    fig.subplots_adjust(left=.188,right=.99,top=.77,bottom=.21,wspace=.24)
    labels=['All patients','Normal or one disease','Multiple diseases','All diseases detected','Any disease detected']
    for j,(c,limit,steps) in enumerate([('Patient',19,5),('convnext_base',88,20)]):
        a=axs[j]
        rows=v[v.control==c].set_index('endpoint')
        sub=split[split.control==c].set_index('group')
        entries=[(rows.loc['exact'],0),(sub.loc['normal_or_single'],1),(sub.loc['multiple'],2),
                 (rows.loc['multi_all'],3.9),(rows.loc['multi_any'],4.9)]
        text(a,0,1.18,'AB'[j]+'    Spatial vs '+NAMES[c],fontsize=12.5,weight='bold')
        text(a,0,1.061,'Exact matches by group (number of patients)',fontsize=10,color=muted)
        a.set_xlim(-limit,limit)
        a.set_ylim(5.5,-.5)
        a.set_yticks([y for r,y in entries],labels)
        a.set_xticks(np.arange(-(limit//steps)*steps,(limit//steps)*steps+1,steps))
        a.set_xticklabels([abs(round(z)) for z in a.get_xticks()])
        a.tick_params(pad=6)
        if j: a.tick_params(labelleft=False)
        a.axvline(0,color=muted,lw=.8,zorder=0)
        a.axhspan(2.5,3.4,color='#F0F5F8',zorder=1)
        a.text(-limit*.96,2.95,'Outcomes among 88 patients with multiple diseases',va='center',color=muted,fontsize=9)
        for r,i in entries:
            w,l=int(r.only_Spatial),int(r.only_control)
            for val,side,col in [(w,1,teal),(l,-1,orange)]:
                a.barh(i,side*val,height=.58,color=col)
                a.text(side*(val+.03*limit),i,str(val),ha='left' if side==1 else 'right',va='center',
                       color=col,fontsize=10,weight='bold')
    fig.legend(handles=[Patch(color=orange,label='Only the control meets the criterion'),
                Patch(color=teal,label='Only Spatial meets the criterion')],loc='lower center',
                bbox_to_anchor=(.565,.004),frameon=False,ncol=2,fontsize=10,columnspacing=2.5)
    save(fig,'discordant_pairs')

def write_tex(m,v,out):
    a=[r'% Requires booktabs. Counts are paired at the patient level.',
       r'\begin{table*}[t]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
       r'\caption{Spatial versus seven comparators on the internal test set. For each endpoint the pair gives the number meeting the criterion only with Spatial and only with the comparator, respectively. Differences are percentage points for Spatial minus the comparator. Intervals are unadjusted 95\% paired percentile bootstrap intervals. Exact two-sided McNemar tests were Holm-adjusted across all 28 binary comparisons. Full detection permits additional predicted diseases.}',
       r'\label{tab:bica-paired-secondary}',r'\begin{tabular}{lrrr rrr}',r'\toprule',
       r'& \multicolumn{3}{c}{Exact match ($n=430$)} & \multicolumn{3}{c}{Full detection ($n=88$)} \\',
       r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
       r'Control & Pair & $\Delta$ [95\% CI] & $p_{\rm Holm}$ & Pair & $\Delta$ [95\% CI] & $p_{\rm Holm}$ \\',r'\midrule']
    vv=v.set_index(['control','endpoint'])
    for k in CONTROL:
        row=[NAMES[k]]
        for endpoint in ['exact','multi_all']:
            r=vv.loc[k,endpoint]
            row.extend([f'{int(r.only_Spatial)}/{int(r.only_control)}',
                '$'+f'{r.diff_x100:+.2f}~[{r.low95_x100:+.2f},{r.high95_x100:+.2f}]'+'$',
                '$<0.001$' if r.holm_all<.001 else f'{r.holm_all:.3f}'])
        a.append(' & '.join(row)+r' \\')
    a.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}'])
    (out/'paired_results.tex').write_text('\n'.join(a)+'\n')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Python -O disables required assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('secondary',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    m,primary,v,split=derive(args.original,args.secondary,args.out)
    figures(m,primary,v,split,args.out)
    write_tex(m,v,args.out)
