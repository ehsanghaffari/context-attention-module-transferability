"""Fixed-setting descriptive analysis; no test-based tuning or model selection."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from protocol import *
from benchmark_core import save_json
from campaign import validate_test_done

def bootstrap_scores(cfg,rec,h,s,t,modules,n=1000):
    """Resample target parent clusters jointly across variants and fixed observed seeds.
    Conditional test-sample uncertainty only; not training-seed/population uncertainty.
    """
    parents=pd.DataFrame(manifest_rows(manifest_path(t)))
    parents=parents[parents.split=='test'][['sample_id','parent_id']].set_index('sample_id')
    arrays=[]
    for seed in SEEDS:
        pair=[]
        for mod in modules:
            rd=run_dir(cfg,rec,(h,s,mod,seed));df=pd.read_csv(rd/'test'/t/'per_image.csv',dtype={'sample_id':str}).set_index('sample_id')
            if not df.index.is_unique or set(df.index)!=set(parents.index):raise RuntimeError('Per-image target IDs mismatch')
            df=df.join(parents).groupby('parent_id',sort=True)[['tp','fp','fn']].sum()
            pair.append(df.to_numpy(dtype=np.float64))
        arrays.append(pair)
    x=np.asarray(arrays) # seed, variant, parent, count
    k=x.shape[2];rng=np.random.default_rng(20261205)
    vals=[]
    for _ in range(n):
        w=np.bincount(rng.integers(0,k,size=k),minlength=k)
        c=np.einsum('svpc,p->svc',x,w);den=2*c[:,:,0]+c[:,:,1]+c[:,:,2]
        dice=np.divide(2*c[:,:,0],den,out=np.ones_like(den),where=den!=0)
        vals.append(dice.mean(axis=0))
    return np.asarray(vals)

def paired_bootstrap(cfg,rec,h,s,t,m,n=1000):
    b=bootstrap_scores(cfg,rec,h,s,t,(m,"identity"),n)
    return np.quantile(b[:,0]-b[:,1],[.025,.975])*100

def analyze(cfg,rec):
    cdir=campaign_dir(cfg,rec);lock=read_json(cdir/'selection_lock.json')
    if lock['protocol_id']!=rec['protocol_id']:raise RuntimeError('Selection protocol mismatch')
    rows=[];profile_rows=[]
    for p in plans(cfg):
        rd=run_dir(cfg,rec,p);h,s,m,r=p
        validate_test_done(cfg,rec,p)
        for t in DATASETS:
            dest=rd/'test'/t
            rows.append(read_json(dest/'metrics.json'))
        profile_rows.append(dict(host=h,source=s,module=m,seed=r,**read_json(rd/'model_profile.json')))
    df=pd.DataFrame(rows)
    if len(df)!=432 or df.duplicated(['host','source','target','module','seed']).any():
        raise RuntimeError('Incomplete or duplicate model-target evaluations')
    out=cdir/'analysis';out.mkdir(exist_ok=True);df.to_csv(out/'all_432_test_evaluations.csv',index=False)
    pd.DataFrame(profile_rows).to_csv(out/'model_profiles.csv',index=False)
    key=['host','source','target','seed'];metrics=['dice_f1','iou','cldice','boundary_f1','precision','recall']
    identity=df[df.module=='identity'][key+metrics].rename(columns={k:k+'_identity' for k in metrics})
    local=df[df.module=='residual_conv'][key+metrics].rename(columns={k:k+'_local' for k in metrics})
    g=df.merge(identity,on=key,validate='many_to_one').merge(local,on=key,validate='many_to_one')
    for k in metrics:
        g[k+'_gain_pp']=100*(g[k]-g[k+'_identity']);g[k+'_vs_local_pp']=100*(g[k]-g[k+'_local'])
    idg=g[g.source==g.target][['host','source','module','seed','dice_f1_gain_pp']].rename(columns={'dice_f1_gain_pp':'id_gain_pp'})
    g=g.merge(idg,on=['host','source','module','seed'],validate='many_to_one');g['gain_transfer_pp']=g.dice_f1_gain_pp-g.id_gain_pp;g.to_csv(out/'paired_module_effects.csv',index=False)
    summaries=[]
    for (h,s,t,m),group in g.groupby(['host','source','target','module'],sort=True):
        lo,hi=paired_bootstrap(cfg,rec,h,s,t,m) if m!='identity' else (0.,0.)
        summaries.append(dict(host=h,source=s,target=t,module=m,domain='ID' if s==t else 'OOD',mean_gain_pp=group.dice_f1_gain_pp.mean(),seed_sd_pp=group.dice_f1_gain_pp.std(ddof=1),seed_min_pp=group.dice_f1_gain_pp.min(),seed_max_pp=group.dice_f1_gain_pp.max(),conditional_parent_bootstrap_lo_pp=lo,conditional_parent_bootstrap_hi_pp=hi,mean_vs_local_pp=group.dice_f1_vs_local_pp.mean(),mean_id_gain_pp=group.id_gain_pp.mean(),mean_gain_transfer_pp=group.gain_transfer_pp.mean()))
    summary=pd.DataFrame(summaries);summary.to_csv(out/'scenario_effects.csv',index=False)
    pooled=summary.groupby(['host','domain','module'],as_index=False).agg(mean_gain_pp=('mean_gain_pp','mean'),scenario_min_pp=('mean_gain_pp','min'),scenario_max_pp=('mean_gain_pp','max'),n_scenarios=('mean_gain_pp','size'),mean_vs_local_pp=('mean_vs_local_pp','mean'));pooled.to_csv(out/'equal_weight_host_domain_summary.csv',index=False)
    # Descriptive deadband, not a significance test: <=0.5 pp is near zero.
    def outcome(r):
        a,b=r.mean_id_gain_pp,r.mean_gain_pp
        if abs(a)<=.5 or abs(b)<=.5:return 'near_zero'
        return { (True,True):'transferable_benefit',(True,False):'nontransferable_gain',(False,True):'hidden_benefit',(False,False):'consistent_failure'}[a>0,b>0]
    transfer=summary[(summary.domain=='OOD') & (~summary.module.isin(['identity','residual_conv']))].copy()
    transfer['outcome']=transfer.apply(outcome,axis=1);transfer.to_csv(out/'transfer_outcomes.csv',index=False)
    transfer.groupby(['host','module','outcome']).size().rename('n_scenarios').reset_index().to_csv(out/'transfer_outcome_counts.csv',index=False)
    selected=[];rank=[]
    for ch in lock['choices']:
        h,s,m=ch['host'],ch['source'],ch['selected'];v=np.array([ch['candidate_scores'][a] for a in MODULES])
        for t in DATASETS:
            sub=df[(df.host==h)&(df.source==s)&(df.target==t)]
            means=sub.groupby('module').dice_f1.mean();oracle=min(MODULES,key=lambda a:(-round(means[a],12),IDS[a]))
            vals=np.array([means[a] for a in MODULES]);rho=float(spearmanr(v,vals).statistic) if np.ptp(v)>0 and np.ptp(vals)>0 else np.nan
            rank.append(dict(host=h,source=s,target=t,validation_target_spearman=rho))
            if s==t:continue
            boot=bootstrap_scores(cfg,rec,h,s,t,MODULES)
            i,j,k=map(MODULES.index,(m,'identity','residual_conv'))
            seed_scores=sub.pivot(index='seed',columns='module',values='dice_f1')
            extra={}
            for name,draw,seed_delta in [('selected_gain',boot[:,i]-boot[:,j],seed_scores[m]-seed_scores['identity']),('selected_vs_local',boot[:,i]-boot[:,k],seed_scores[m]-seed_scores['residual_conv']),('regret',boot.max(axis=1)-boot[:,i],seed_scores[oracle]-seed_scores[m])]:
                lo,hi=np.quantile(draw,[.025,.975])*100
                extra.update({name+'_bootstrap_lo_pp':lo,name+'_bootstrap_hi_pp':hi,name+'_seed_sd_pp':100*seed_delta.std(ddof=1)})
            selected.append(dict(**extra,host=h,source=s,target=t,selected=m,oracle=oracle,selected_dice=means[m],identity_dice=means['identity'],local_dice=means['residual_conv'],oracle_dice=means[oracle],selected_gain_pp=100*(means[m]-means['identity']),selected_vs_local_pp=100*(means[m]-means['residual_conv']),regret_pp=100*(means[oracle]-means[m]),selected_improves=means[m]>means['identity']))
    pd.DataFrame(selected).to_csv(out/'selection_regret_12_scenarios.csv',index=False);pd.DataFrame(rank).to_csv(out/'validation_target_ranking.csv',index=False)
    # Host and source ranking stability: compare matched target scores across hosts or sources.
    rankings=[]
    means=df.groupby(['host','source','target','module']).dice_f1.mean()
    from itertools import combinations
    for s in DATASETS:
        for t in DATASETS:
            a,b=[[means[h,s,t,m] for m in MODULES] for h in HOSTS]
            rankings.append(dict(comparison='host',source=s,target=t,setting_a=HOSTS[0],setting_b=HOSTS[1],rho=spearmanr(a,b).statistic if np.ptp(a) and np.ptp(b) else np.nan))
    for h in HOSTS:
        for t in DATASETS:
            for s1,s2 in combinations(DATASETS,2):
                a,b=[[means[h,s,t,m] for m in MODULES] for s in (s1,s2)]
                rankings.append(dict(comparison='source',source=h,target=t,setting_a=s1,setting_b=s2,rho=spearmanr(a,b).statistic if np.ptp(a) and np.ptp(b) else np.nan))
    pd.DataFrame(rankings).to_csv(out/'ranking_stability.csv',index=False)
    make_figures(out,summary,pd.DataFrame(selected),pd.DataFrame(profile_rows))
    save_json(dict(n_training_runs=144,n_test_evaluations=432,n_external_selection_scenarios=12,selected_improves_count=sum(bool(r['selected_improves']) for r in selected),mean_selected_gain_pp=float(np.mean([r['selected_gain_pp'] for r in selected])),mean_selection_regret_pp=float(np.mean([r['regret_pp'] for r in selected])),uncertainty='Conditional parent-cluster bootstrap, fixed observed trained seeds; seed SD separately; no population-wide inference'),out/'analysis_summary.json')
    print(f'Analysis saved to {out}')

def make_figures(out,s,sel,p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
    mods=list(MODULES[1:]); labels=['ASPP','PPM','Strip','CBAM','CoordAtt','GC','Residual conv']
    for domain,num in [('ID',1),('OOD',2)]:
        d=s[(s.domain==domain)&(s.module!='identity')];fig,ax=plt.subplots(figsize=(8,4.5));
        for i,h in enumerate(HOSTS):
            stats=d[d.host==h].groupby('module').mean_gain_pp.agg(['mean','min','max']).reindex(mods);y=np.arange(len(mods))+(i-.5)*.22
            ax.errorbar(stats['mean'],y,xerr=[stats['mean']-stats['min'],stats['max']-stats['mean']],fmt='o',capsize=3,label=h)
        ax.set_yticks(np.arange(len(mods)),labels);ax.invert_yaxis();ax.axvline(0,ls='--',color='gray');ax.set_xlabel('Dice gain over identity (percentage points)');ax.legend();ax.set_title('Scenario means and observed scenario ranges');fig.tight_layout();fig.savefig(out/f'Figure_{num}_{domain}_gains.png',dpi=300);plt.close(fig)
    d=s[(s.domain=='OOD')&(s.module!='identity')];fig,ax=plt.subplots(figsize=(6,5));
    for h in HOSTS:
        x=d[d.host==h];ax.scatter(x.mean_id_gain_pp,x.mean_gain_pp,label=h,alpha=.65)
    ax.axhline(0,color='gray',ls='--');ax.axvline(0,color='gray',ls='--');ax.set(xlabel='In-domain gain (pp)',ylabel='External gain (pp)');ax.legend();fig.tight_layout();fig.savefig(out/'Figure_3_gain_transfer.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(sel));ax.bar(x-.25,sel.selected_gain_pp,width=.25,label='Selected vs identity');ax.bar(x,sel.selected_vs_local_pp,width=.25,label='Selected vs local');ax.bar(x+.25,sel.regret_pp,width=.25,label='Oracle regret');ax.axhline(0,color='gray',ls='--');ax.set_xticks(x,[f'{r.host}\n{r.source}→{r.target}' for r in sel.itertuples()],rotation=55,ha='right',fontsize=8);ax.set_ylabel('Dice difference (pp)');ax.legend();fig.tight_layout();fig.savefig(out/'Figure_4_selection.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5));d=d.groupby(['host','module'],as_index=False).mean_gain_pp.mean().merge(p.groupby(['host','module'],as_index=False).additional_parameters.mean(),on=['host','module']);
    for h in HOSTS:
        a=d[d.host==h];ax.scatter(a.additional_parameters/1e6,a.mean_gain_pp,label=h)
        for row in a.itertuples():ax.annotate(row.module,(row.additional_parameters/1e6,row.mean_gain_pp),fontsize=7,xytext=(3,3),textcoords='offset points')
    ax.axhline(0,color='gray',ls='--');ax.set(xlabel='Additional parameters (millions)',ylabel='Mean external Dice gain (pp)');ax.legend();fig.tight_layout();fig.savefig(out/'Figure_5_complexity.png',dpi=300);plt.close(fig)
