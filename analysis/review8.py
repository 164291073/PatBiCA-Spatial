"""Audit eight-model result tables. Does not execute or extract archive contents."""
from pathlib import Path
import argparse, zipfile, hashlib, io, json
import numpy as np
import pandas as pd

LABELS=list("NDGCAHMO")
TITLES=dict(Spatial="Spatial",Patient="Patient",Max="Max",swin_large="Swin-L + Mean",
            convnext_base="ConvNeXt-B",efficientnet_b3="EfficientNet-B3",
            densenet121="DenseNet-121",resnet50="ResNet-50")
SEEDS=['42','43','44']
MODES=SEEDS+['logit','prob']
SPLITS={'test':(430,88),'val':(437,79)}
KEYS=['model','split','mode']
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-10,equal_nan=True)

def read(z,stem):
    return pd.read_csv(io.BytesIO(z.read(stem+'.csv')),float_precision='round_trip')

def audit(src,old,out):
    with zipfile.ZipFile(src) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())==9
        main,single,metrics,cls,tr,ep,settings,paired=[read(z,n) for n in [
            'test_logit','test_single_mean_sd','all_metrics','classes','training','epochs','settings','paired_mAP']]
        cfg=json.loads(z.read('protocol.json'))
    assert cfg['labels']==LABELS and cfg['complete_comparison'] and cfg['bootstrap_draws']==10000
    assert set(cfg['models'])==set(TITLES) and cfg['seeds']==[42,43,44]
    assert cfg['primary']=='eight-label mAP' and cfg['averaging']=='logit, clip 1e-6'
    assert len(metrics)==80 and len(cls)==1280 and len(main)==8 and len(single)==8
    assert not metrics.duplicated(KEYS).any() and not cls.duplicated(KEYS+['rule','label']).any()
    assert set(cls.rule)=={'raw','constrained'}
    assert cls.groupby(['split','label']).n.nunique().eq(1).all()
    assert (cls.tp+cls.fn==cls.n).all() and (cls[['tp','fp','fn']]>=0).all().all()
    assert cls.precision.isna().equals((cls.tp+cls.fp)==0)
    check(cls.precision,cls.tp/(cls.tp+cls.fp))
    check(cls.f1,2*cls.tp/(2*cls.tp+cls.fp+cls.fn))
    check(cls.recall,cls.tp/cls.n)
    assert cls.threshold.between(0,1).all() and cls.AP.between(0,1).all()
    thresh=cls.groupby(['model','mode','label']).threshold
    assert len(thresh)==320 and thresh.nunique().eq(1).all()
    assert cls.groupby(KEYS+['label']).AP.nunique().eq(1).all()
    indexed=metrics.set_index(KEYS)
    for name in TITLES:
        for split,(n,m) in SPLITS.items():
            for mode in MODES:
                row=indexed.loc[name,split,mode]
                assert (row.n,row.multi_n)==(n,m)
                assert 0<=row.multi_exact_n<=row.multi_all_n<=m-row.multi_no_hit_n<=m
                assert 0<=row.exact_n-row.multi_exact_n<=n-m
                block=cls[(cls.model==name)&(cls.split==split)&(cls['mode']==mode)]
                raw=block[block.rule=='raw'].set_index('label').loc[LABELS]
                q=block[block.rule=='constrained'].set_index('label').loc[LABELS]
                check(row.mAP,q.AP.mean())
                check(row.disease_mAP,q.AP.iloc[1:].mean())
                check(row.macro_F1,raw.f1.mean())
                check(row.macro_F1_constrained,q.f1.mean())
                check(row.micro_F1_constrained,2*q.tp.sum()/(2*q.tp.sum()+q.fp.sum()+q.fn.sum()))
                check([row.disease_tp,row.disease_fp,row.disease_fn],
                      q[['tp','fp','fn']].iloc[1:].sum().values)
                assert 0<=row.exact_n-row.multi_exact_n-q.loc['N','tp']<=n-m-q.loc['N','n']
    s=main.set_index('model').sort_values('mAP',ascending=False)
    names=s.index
    test=metrics[metrics.split=='test']
    for col in metrics.columns.difference(KEYS):
        check(s[col],test[test['mode']=='logit'].set_index('model').loc[names,col])
    seeds=test[test['mode'].isin(SEEDS)]
    single=single.set_index('model').loc[names]
    for col in metrics.columns.difference(KEYS):
        g=seeds.groupby('model')[col]
        check(g.mean().loc[names],single[col+'_mean'])
        check(g.std().loc[names],single[col+'_std'])
    assert len(paired)==14 and (paired.candidate=='Spatial').all()
    assert not paired.duplicated(['control','mode']).any()
    assert (paired.valid==10000).all() and (paired.high>=paired.low).all()
    for mode,values in [('logit',s.mAP),('seed_mean',single.mAP_mean)]:
        p=paired[paired['mode']==mode].set_index('control')
        assert set(p.index)==set(names)-{'Spatial'}
        check(p['diff'],values.Spatial-values.loc[p.index])
    assert len(tr)==len(settings)==15 and not tr.duplicated(['model','seed']).any()
    assert tr[['model','seed']].merge(settings,on=['model','seed'],validate='one_to_one').shape[0]==15
    assert settings.groupby('model').size().eq(3).all()
    assert set(tr.model)==set(cfg['backbones'])
    assert (settings.drop(columns=['model','backbone','seed']).nunique()==1).all()
    assert (settings.epochs==55).all() and (settings.patience==12).all() and (settings.freeze==5).all()
    assert settings.tta.all() and (settings['size']==384).all() and (settings.batch==2).all() and (settings.accum==8).all()
    assert ep.shape[0]==tr.epochs.sum() and np.isfinite(ep[['loss','val_mAP','seconds']]).all().all()
    diagnostics=[]
    for rec in tr.itertuples():
        h=ep[(ep.model==rec.model)&(ep.seed==rec.seed)].sort_values('epoch')
        assert list(h.epoch)==list(range(1,rec.epochs+1))
        best,k=-1.,0
        for r in h.itertuples():
            if r.val_mAP>best+1e-4: best,k=r.val_mAP,r.epoch
            if r.epoch-k>=12: break
        assert rec.epochs==r.epoch and k==rec.epoch and (r.epoch==55 or r.epoch-k==12)
        check([rec.mAP,rec.val_mAP,rec.seconds],[best,indexed.loc[(rec.model,'val',str(rec.seed)),'mAP'],h.seconds.sum()])
        diagnostics.append(dict(model=rec.model,seed=rec.seed,best_epoch=k,epochs=len(h),
            logged_hours=rec.seconds/3600,epoch5=h.iloc[4].val_mAP,epoch6=h.iloc[5].val_mAP,
            delta_pp=100*(h.iloc[5].val_mAP-h.iloc[4].val_mAP),best_mAP=rec.mAP))
    if old:
        with zipfile.ZipFile(old) as z:
            prior=read(z,'summary')
            prior_l=read(z,'labels')
        for row in prior.itertuples():
            mode=row.seed if row.rule=='single' else row.rule
            now=indexed.loc[row.model,'test',mode]
            for col in set(prior.columns)-{'model','rule','seed'}:
                check(now[col],getattr(row,col))
        ranks=cls[(cls.split=='test')&(cls.rule=='raw')].set_index(['model','mode','label'])
        for row in prior_l.itertuples():
            curr=ranks.loc[row.model,row.rule,row.label]
            check([row.AP,row.threshold,row.n],[curr.AP,curr.threshold,curr.n])
    out.mkdir(parents=True,exist_ok=True)
    def save(frame,name,index=False):
        frame.to_csv(out/(name+'.csv'),index=index)
    mainlabels=cls[(cls['mode']=='logit')&(cls.split=='test')]
    c=mainlabels[mainlabels.rule=='constrained']
    by_label=c.pivot(index='model',columns='label',values='AP').loc[names,LABELS]
    support=c.groupby('label').n.first().loc[LABELS]
    summary=s.copy().drop(columns=['mode','split'])
    summary.insert(0,'rank',np.arange(1,9))
    summary.insert(1,'seed_mAP_mean',single.mAP_mean)
    summary.insert(2,'seed_mAP_sd',single.mAP_std)
    summary['val_mAP']=metrics.query("split=='val' and mode=='logit'").set_index('model').mAP
    summary['prob_mAP']=metrics.query("split=='test' and mode=='prob'").set_index('model').mAP
    summary['exact_rate']=s.exact_n/s.n
    summary['normal_exact']=c[c.label=='N'].set_index('model').tp
    summary['diseased_predicted_N']=c[c.label=='N'].set_index('model').fp
    summary['one_disease_exact']=s.exact_n-s.multi_exact_n-summary.normal_exact
    summary['multi_all_plus_extra']=s.multi_all_n-s.multi_exact_n
    summary['multi_partial']=s.multi_n-s.multi_all_n-s.multi_no_hit_n
    summary['multi_all_rate']=s.multi_all_n/s.multi_n
    summary['multi_exact_rate']=s.multi_exact_n/s.multi_n
    summary['disease_precision']=s.disease_tp/(s.disease_tp+s.disease_fp)
    summary['disease_recall']=s.disease_tp/(s.disease_tp+s.disease_fn)
    summary['seven_micro_F1']=2*s.disease_tp/(2*s.disease_tp+s.disease_fp+s.disease_fn)
    summary['delta_macroF1_pp']=100*(s.macro_F1_constrained-s.macro_F1)
    summary['multi_any_n']=s.multi_n-s.multi_no_hit_n
    for col in ['tp','fp','fn']:
        rawcounts=mainlabels.query("rule=='raw' and label!='N'").groupby('model')[col].sum()
        summary['raw_disease_'+col]=rawcounts
        summary['delta_disease_'+col]=s['disease_'+col]-rawcounts
    summary['predicted_disease_labels']=s.disease_tp+s.disease_fp
    summary['predicted_non_normal']=s.n-summary.normal_exact-summary.diseased_predicted_N
    summary['extra_labels_beyond_first']=summary.predicted_disease_labels-summary.predicted_non_normal
    assert (support.values==[170,79,32,32,24,12,26,145]).all()
    assert (summary.extra_labels_beyond_first>=0).all()
    save(summary,'main',True)
    save(seeds.pivot(index='model',columns='mode',values='mAP').loc[names].join(single),'seeds',True)
    save(by_label,'class_AP',True)
    save(mainlabels,'class_metrics')
    save(pd.DataFrame(diagnostics),'training_check')
    paired=paired.copy()
    for k in ['diff','low','high']: paired[k+'_pp']=100*paired[k]
    save(paired,'paired_checks')
    d=by_label.T.copy()
    d.insert(0,'support',support)
    for control in ['Patient','Max','swin_large','convnext_base']:
        d['vs_'+control+'_pp']=(d.Spatial-d[control])*100
        d['contribution_vs_'+control+'_pp']=d['vs_'+control+'_pp']/8
    save(d,'class_deltas',True)
    findings=dict(input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),patient_level_predictions=False,
                  checked_against_previous=bool(old),models=names.tolist(),runs_new=len(tr),epochs=len(ep),
                  logged_hours=ep.seconds.sum()/3600,train_precision=ep.train_precision.value_counts().to_dict(),
                  eval_precision=ep.eval_precision.value_counts().to_dict(),undefined_precision=int(cls.precision.isna().sum()),
                  checked_thresholds=len(thresh),paired_intervals='Provided by server. Point differences checked here.',
                  protocol=cfg)
    (out/'checks.json').write_text(json.dumps(findings,indent=2)+'\n')
    print('Audit OK',len(metrics),'metric rows,',len(cls),'class rows,',len(ep),'training epochs')
    draw(summary,paired,ep,tr,out)
    latex(summary,paired,by_label,out)

def draw(s,pairs,ep,tr,out):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch,Rectangle
    ink="#18324B"
    green="#00796F"
    sky="#94CCBF"
    blue="#395F94"
    amber="#AE4C23"
    pale="#DCE6EF"
    muted="#52677C"
    mpl.rcParams.update({'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':ink,
                         'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
                         'axes.titleweight':'bold','axes.titlecolor':ink,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,
                         'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
    def save(fig,name):
        for fmt in ['pdf','png']:
            fig.savefig(out/(name+'.'+fmt),dpi=160,facecolor='white',bbox_inches='tight',pad_inches=.12)
        plt.close(fig)
    def rows(ax):
        ax.set_ylim(7.6,-.6)
        ax.set_yticks(np.arange(8),[TITLES[k] for k in s.index])
        ax.get_yticklabels()[0].set(color=green,weight='bold')
        ax.tick_params(pad=6)
        ax.grid(axis='x',color=pale,lw=.7)
        ax.set_axisbelow(True)
    def title(ax,cap,sub):
        ax.text(0,1.145,cap,transform=ax.transAxes,weight='bold',fontsize=12)
        ax.text(0,1.05,sub,transform=ax.transAxes,fontsize=9,color=muted)
    fig,(a,b)=plt.subplots(1,2,figsize=(11.7,4.65),gridspec_kw=dict(width_ratios=[1,1.12]))
    fig.subplots_adjust(left=.125,bottom=.16,top=.81,wspace=.43,right=.81)
    rows(a)
    rows(b)
    b.tick_params(labelleft=False)
    title(a,"A    Eight-label test mAP","Three seeds per method   /   430 patients")
    title(b,"B    Spatial minus each control","Paired patient bootstrap   /   95% intervals")
    a.set(xticks=[45,50,55,60,65,70],xlim=(44,71))
    b.set(xticks=[0,5,10,15,20],xlim=(-2.7,24))
    a.set_xlabel("mAP (%)",labelpad=8)
    b.set_xlabel("Difference (percentage points)",labelpad=8)
    b.axvline(0,lw=1.1,color=muted,ls="--")
    p=pairs[pairs['mode']=='logit'].set_index('control')
    for ax in (a,b):
        ax.axhspan(-.46,.46,color='#E6F4F0',zorder=0)
    for i,(name,r) in enumerate(s.iterrows()):
        a.plot([r.seed_mAP_mean*100,r.mAP*100],[i,i],color='#87A0AE',lw=2.2)
        a.plot(r.seed_mAP_mean*100,i,'o',ms=5.7,mfc='white',mew=1.5,mec=blue,label='Single-model mean' if i==0 else None)
        a.plot(r.mAP*100,i,'D',ms=5.3,mfc=green,mec=green,label='Logit ensemble' if i==0 else None)
        a.text(1.025,i,f"{r.mAP*100:.3f}",transform=a.get_yaxis_transform(),va='center',fontsize=9.5,
               color=green if not i else ink,weight='bold' if not i else 'normal')
        if i:
            d=p.loc[name]
            col=green if d.low>0 else blue
            b.plot([d.low_pp,d.high_pp],[i,i],lw=2,color=col)
            b.plot([d.low_pp,d.high_pp],[i,i],'|',ms=8,color=col)
            b.plot(d.diff_pp,i,'o',ms=6,color=col)
            b.text(1.03,i,f"{d.diff_pp:+6.2f}  [{d.low_pp:+6.2f}, {d.high_pp:+6.2f}]",va='center',
                   transform=b.get_yaxis_transform(),fontsize=9.2,fontfamily='DejaVu Sans Mono')
    b.text(1.035,0,"Reference",transform=b.get_yaxis_transform(),va='center',weight='bold',color=green)
    a.legend(loc='upper left',frameon=True,framealpha=1,edgecolor='white',fontsize=9,bbox_to_anchor=(.01,.86),handlelength=1)
    save(fig,"comparison")
    fig,(a,b)=plt.subplots(1,2,figsize=(11.8,4.7),gridspec_kw=dict(width_ratios=[1,1.37]))
    fig.subplots_adjust(left=.127,right=.99,bottom=.14,top=.8,wspace=.095)
    rows(a)
    rows(b)
    title(a,"A    Exact matches by patient group","Correct sets / patients in each group")
    title(b,"B    Outcomes in 88 patients with multiple diseases","Counts for mutually exclusive outcomes")
    a.set_xlim(0,4)
    a.set_xticks(np.arange(4)+.5,['Normal','One disease','Multiple','Overall'],fontsize=9)
    a.grid(False)
    cols=['normal_exact','one_disease_exact','multi_exact_n','exact_n']
    for j,(col,total) in enumerate(zip(cols,[170,172,88,430])):
        for i,n in enumerate(s[col]):
            leader=(n==s[col].max())
            a.add_patch(Rectangle((j+.02,i-.47),.96,.94,fc=green if leader else '#F0F4F8',lw=0))
            a.text(j+.5,i,f"{n}/{total}",ha='center',va='center',weight='bold' if leader else 'normal',
                   color='white' if leader else ink,fontsize=9.5)
    b.tick_params(labelleft=False)
    b.set(xlim=(0,88),xticks=[])
    colors=[green,sky,pale,'#E7AF88']
    leg=['Exact','All + extra','Partial','None found']
    left=np.zeros(len(s))
    for k,col in enumerate(['multi_exact_n','multi_all_plus_extra','multi_partial','multi_no_hit_n']):
        vals=s[col].values
        b.barh(np.arange(len(s)),vals,left=left,height=.77,color=colors[k],edgecolor='white',linewidth=1)
        for i,n in enumerate(vals):
            b.text(left[i]+n/2,i,str(n),color='white' if not k else ink,fontsize=10,ha='center',va='center')
        left+=vals
    check(left,s.multi_n)
    b.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,leg)],frameon=False,loc='upper center',
             ncol=4,fontsize=9,bbox_to_anchor=(.5,.02),handlelength=1.1,columnspacing=1.55)
    save(fig,'patient_groups')
    fig,axes=plt.subplots(1,5,figsize=(12.2,3.9),sharey=True)
    fig.subplots_adjust(left=.055,right=.99,bottom=.25,top=.77,wspace=.14)
    for name,ax in zip(reversed(list(TITLES)[3:]),axes):
        frame=ep[(ep.model==name)&(ep.epoch<=15)].pivot(index='epoch',columns='seed',values='val_mAP')*100
        ax.set(xlim=(.7,15.4),xticks=[1,5,10,15],ylim=(10,75),yticks=np.arange(10,71,10))
        ax.grid(axis='y',color=pale,lw=.7)
        ax.set_axisbelow(True)
        ax.axvspan(.7,5.5,color='#EFF3F7',zorder=-1)
        ax.axvline(5.5,lw=.9,color=muted,ls='--')
        delta=frame.loc[6].mean()-frame.loc[5].mean()
        c=green if delta>0 else amber
        ax.plot(frame.index,frame,lw=1,alpha=.35,color=c)
        ax.plot(frame.index,frame.mean(1),color=c,lw=2.2)
        ax.plot([5,6],frame.loc[[5,6]].mean(1),'o',ms=4.5,color=c)
        ax.set_title(TITLES[name],fontsize=11,pad=23)
        ax.text(.5,1.026,f"{delta:+.2f} pp",ha="center",transform=ax.transAxes,color=c,weight='bold')
        ax.tick_params(pad=5)
    axes[0].set_ylabel('Validation mAP (%)')
    fig.text(.52,.085,'Epoch   /   Shading marks the frozen encoder. Bold curves show means over three seeds. Changes are from epoch 5 to 6.',
             ha='center',fontsize=9.5,color=muted)
    save(fig,'training')

def latex(s,paired,ap,out):
    w=[]
    def begin(caption,tag,spec,head):
        w.extend([r'\begin{table*}[t]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
                  r'\caption{'+caption+'}',r'\label{tab:bica-'+tag+'}',
                  r'\begin{tabular}{'+spec+'}',r'\toprule',head+r' \\',r'\midrule'])
    def end():
        w.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])
    def bold(x,flag):
        return r'\textbf{'+x+'}' if flag else x
    def row(cells):
        w.append(' & '.join(cells)+r' \\')
    begin('Internal test results for 430 patients. Single-model mAP is the mean $\\pm$ sample SD across three seeds. Other columns use logit averaging. AP and AUROC use continuous scores. Raw and constrained F1 are macro-averaged. Exact matches use constrained decoding. Bold values denote column maxima.',
          'main','lccccccc',r'Method & Single mAP & mAP (8) & mAP (7 diseases) & Macro-AUROC & Raw F1 & Constr. F1 & Exact')
    for name,r in s.iterrows():
        a=[TITLES[name],bold(f'{r.seed_mAP_mean:.4f} $\\pm$ {r.seed_mAP_sd:.4f}',r.seed_mAP_mean==s.seed_mAP_mean.max())]
        for col in ['mAP','disease_mAP','macro_AUROC','macro_F1','macro_F1_constrained','exact_n']:
            val=f'{int(r[col])}/430' if col=='exact_n' else f'{r[col]:.4f}'
            a.append(bold(val,r[col]==s[col].max()))
        row(a)
    end()
    begin('Eight-label mAP differences for Spatial minus each comparator in percentage points. Each interval is an unadjusted 95\\% percentile interval from 10,000 paired patient bootstrap samples, conditional on the fitted models.',
          'paired','lrrrr',r'Comparator & Ensemble $\Delta$ & 95\% CI & Single mean $\Delta$ & 95\% CI')
    for name in s.index:
        if name=='Spatial': continue
        a=[TITLES[name]]
        for mode in ['logit','seed_mean']:
            r=paired[(paired.control==name)&(paired['mode']==mode)].iloc[0]
            a.extend([f'$ {r.diff_pp:+.3f} $',f'$[{r.low_pp:+.3f}, {r.high_pp:+.3f}]$'])
        row(a)
    end()
    begin('Test AP for each label after logit averaging. Bold values denote the highest observed AP per label.',
          'ap','lcccccccc','Method & '+' & '.join(LABELS))
    for name,r in ap.iterrows():
        row([TITLES[name]]+[bold(f'{r[k]:.4f}',r[k]==ap[k].max()) for k in LABELS])
    end()
    begin('Patient outcomes under constrained decoding. The four outcome columns for the 88 patients with multiple diseases partition this subgroup. All plus extra indicates recovery of every true disease with at least one false positive. The final three columns count disease labels across all 430 patients, excluding the normal label.',
          'multi','lrrrrrrr',r'Method & Exact & All plus extra & Partial & No hit & TP & FP & FN')
    for name,r in s.iterrows():
        row([TITLES[name]]+[str(int(r[k])) for k in ['multi_exact_n','multi_all_plus_extra','multi_partial','multi_no_hit_n','disease_tp','disease_fp','disease_fn']])
    end()
    (out/'paper_tables.tex').write_text('% Requires booktabs\n'+'\n'.join(w)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--previous',type=Path,help='Optional original internal_v6_tables.zip')
    parser.add_argument('--out',type=Path,default=Path('tables'))
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable consistency checks")
    audit(args.source,args.previous,args.out)
