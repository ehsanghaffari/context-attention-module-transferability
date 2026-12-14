"""Reproduce manuscript-level descriptive summaries and figures from campaign analysis CSVs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt

HOSTS = ['unet', 'segformer_b1']
HOST_LABEL = dict(zip(HOSTS, ['U-Net', 'SegFormer-B1']))
DATASETS = ['crack500', 'deepcrack', 'gaps384']
DATA_LABEL = dict(zip(DATASETS, ['Crack500', 'DeepCrack', 'GAPs384']))
MODS = ['aspp', 'ppm', 'strip', 'cbam', 'coordatt', 'gc', 'residual_conv']
SPEC = MODS[:-1]
LABEL = dict(zip(MODS, ['ASPP', 'PPM', 'Strip pooling', 'CBAM', 'Coordinate attention', 'Global context', 'Residual convolution']))
SEEDS = [17, 29, 43]
KEY = ['host', 'source', 'target', 'domain', 'seed']
SCENARIO = KEY[:-1]


def read_tables(directory):
    """Read the CSVs written by analyze_results.py."""
    s1 = pd.read_csv(directory / 'all_432_test_evaluations.csv')
    s2 = pd.read_csv(directory / 'scenario_effects.csv').query('module in @MODS').copy()
    s3 = pd.read_csv(directory / 'selection_regret_12_scenarios.csv')
    s4 = aggregate_profiles(pd.read_csv(directory / 'model_profiles.csv'))
    return s1, s2, s3, s4


def paired(s1, metric='dice_f1'):
    p = s1.pivot(index=KEY, columns='module', values=metric) * 100
    if p.shape != (54, 8) or p.isna().any().any():
        raise ValueError('Expected 54 paired host-source-target-seed rows and eight configurations.')
    return p, p.subtract(p['identity'], axis=0)


def seed_correlations(g):
    result = []
    for domain in ['ID', 'OOD']:
        x = g.reset_index().query('domain == @domain').melt(id_vars=KEY, value_vars=SPEC, var_name='module')
        x = x.pivot(index=['host', 'source', 'target', 'module'], columns='seed', values='value')
        for a, b in combinations(SEEDS, 2):
            result.append(dict(domain=domain, seed_a=a, seed_b=b, n=len(x), spearman=x[a].corr(x[b], method='spearman')))
    return pd.DataFrame(result)


def transfer_summary(mean):
    o = mean.xs('OOD', level='domain'); i = mean.xs('ID', level='domain')
    ext = o[SPEC].stack().rename('ood').reset_index()
    ident = i[SPEC].stack().rename('id').reset_index().drop(columns='target')
    x = ext.merge(ident, on=['host', 'source', 'module'], validate='many_to_one')
    a, b = x.id, x.ood
    dead = (a.abs() <= .5) | (b.abs() <= .5)
    x['outcome'] = np.select([dead, (a > 0) & (b > 0), (a > 0) & (b < 0), (a < 0) & (b > 0)], ['near_zero', 'transferable_benefit', 'nontransferable_gain', 'hidden_benefit'], default='consistent_failure')
    return dict(spearman=float(a.corr(b, method='spearman')), positive_identity=int((o[SPEC]>0).sum().sum()), positive_residual=int((o[SPEC].subtract(o.residual_conv,axis=0)>0).sum().sum()), positive_both=int(((o[SPEC]>0)&(o[SPEC].subtract(o.residual_conv,axis=0)>0)).sum().sum()), meaningful_id=int((a>.5).sum()), retained=int(((a>.5)&(b>.5)).sum()), reversed=int(((a>.5)&(b<-.5)).sum()), counts={str(k):int(v) for k,v in x.outcome.value_counts().items()})


def selection_baselines(p, s3):
    q = p.groupby(level=SCENARIO).mean().xs('OOD', level='domain')
    gain = q.subtract(q.identity, axis=0); oracle = q.max(axis=1)
    keys=['host','source','target']
    b = pd.DataFrame(dict(random_expected_gain_pp=gain.mean(axis=1), random_expected_regret_pp=oracle-q.mean(axis=1), random_probability_beating_identity=(gain>0).mean(axis=1), identity_regret_pp=oracle-q.identity, residual_gain_pp=gain.residual_conv, residual_regret_pp=oracle-q.residual_conv)).reset_index()
    s3 = s3.drop(columns=[c for c in b.columns if c not in keys and c in s3.columns]).merge(b,on=keys,validate='one_to_one')
    rows=[]
    for name,g,r,w in [('Source validation',s3.selected_gain_pp,s3.regret_pp,(s3.selected_gain_pp>0).astype(float)),('Uniform random',s3.random_expected_gain_pp,s3.random_expected_regret_pp,s3.random_probability_beating_identity),('Always identity',pd.Series(0.,index=s3.index),s3.identity_regret_pp,pd.Series(0.,index=s3.index)),('Always residual convolution',s3.residual_gain_pp,s3.residual_regret_pp,(s3.residual_gain_pp>0).astype(float))]:
        rows.append(dict(rule=name,mean_gain_pp=g.mean(),mean_regret_pp=r.mean(),expected_fraction_beating_identity=w.mean()))
    return s3,pd.DataFrame(rows)


def table6(s1):
    rows=[]
    for metric in ['dice_f1','cldice','boundary_f1','precision','recall']:
        _,g=paired(s1,metric)
        d=g.xs('ID',level='domain').groupby(level='host').mean()
        for h in HOSTS:
            for m in MODS:
                rows.append(dict(host=h,module=m,metric=metric,gain_pp=d.loc[h,m],vs_residual_pp=d.loc[h,m]-d.loc[h,'residual_conv']))
    return pd.DataFrame(rows)


def aggregate_profiles(raw):
    rows=[]
    for (h,m),g in raw.groupby(['host','module']):
        r=dict(host=h,module=m,n_profiles=len(g))
        for c in ['parameters','trainable_parameters','additional_parameters','gpu','precision','batch_size','macs_note']:
            if g[c].nunique()!=1: raise ValueError(f'Inconsistent profile metadata: {h}/{m}/{c}')
            r[c]=g[c].iloc[0]
        for c in ['gmacs','latency_ms_mean','peak_vram_mb']:
            r[c+'_across_profiles_mean']=g[c].mean();r[c+'_across_profiles_sd']=g[c].std(ddof=1)
        rows.append(r)
    return pd.DataFrame(rows)


def figures(s2,s3,s4,out):
    plt.rcParams.update({'font.size':11,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    colors=['#2166ac','#d97706']
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/name,dpi=300); fig.savefig(out/Path(name).with_suffix('.pdf')); plt.close(fig)
    for domain,num in [('ID',1),('OOD',2)]:
        fig,ax=plt.subplots(figsize=(8.2,4.6));d=s2.query('domain == @domain')
        for k,h in enumerate(HOSTS):
            a=d[d.host==h].groupby('module').mean_gain_pp.agg(['mean','min','max']).reindex(MODS)
            ax.errorbar(a['mean'],np.arange(7)+(k-.5)*.25,xerr=[a['mean']-a['min'],a['max']-a['mean']],fmt='o',capsize=3,color=colors[k],label=HOST_LABEL[h],markersize=5)
        ax.set_yticks(range(7),[LABEL[m] for m in MODS]);ax.invert_yaxis();ax.axvline(0,ls='--',color='0.5',lw=1);ax.set_xlabel('Dice gain over identity (percentage points)');ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.01),ncol=2);save(fig,f'Figure_{num}.png')
    fig,ax=plt.subplots(figsize=(6.5,5.3));d=s2.query("domain == 'OOD'")
    for k,h in enumerate(HOSTS):
        a=d[d.host==h]
        for ref in [False,True]:
            z=a[(a.module=='residual_conv')==ref]
            ax.scatter(z.mean_id_gain_pp,z.mean_gain_pp,marker='D' if ref else 'o',s=47 if ref else 30,facecolors='none' if ref else colors[k],edgecolors=colors[k],alpha=.85,label=f'{HOST_LABEL[h]}'+(' (residual)' if ref else ' (specialized)'))
    ax.axhline(0,color='0.5',ls='--',lw=1);ax.axvline(0,color='0.5',ls='--',lw=1);ax.set(xlabel='In-domain gain (pp)',ylabel='External gain (pp)');ax.legend(frameon=False,fontsize=9,loc='upper left');save(fig,'Figure_3.png')
    fig,axes=plt.subplots(1,2,figsize=(9.3,4.8),sharex=True,sharey=True)
    pairs=[(s,t) for s in DATASETS for t in DATASETS if s!=t];y=np.arange(6)
    for ax,h in zip(axes,HOSTS):
        a=s3[s3.host==h].set_index(['source','target']).loc[pairs]
        for j,(c,label) in enumerate([('selected_gain_pp','Selected vs identity'),('selected_vs_local_pp','Selected vs residual'),('regret_pp','Oracle regret')]):
            ax.barh(y+(j-1)*.23,a[c],height=.22,label=label,color=['#2166ac','#d97706','#40834c'][j])
        ax.axvline(0,color='0.5',ls='--',lw=1);ax.set_title(HOST_LABEL[h],fontsize=11);ax.set_xlabel('Dice difference (pp)');ax.set_yticks(y,[f'{DATA_LABEL[s]} → {DATA_LABEL[t]}' for s,t in pairs]);ax.set_ylim(5.6,-.6)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=10);fig.tight_layout(rect=(0,0,1,.91));fig.savefig(out/'Figure_4.png',dpi=300);fig.savefig(out/'Figure_4.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8.8,4.6),sharex=True,sharey=True)
    a=d.groupby(['host','module'],as_index=False).mean_gain_pp.mean().merge(s4[['host','module','additional_parameters']],on=['host','module'],validate='one_to_one')
    short=dict(LABEL);short.update(coordatt='Coord. attention',residual_conv='Residual conv.',gc='Global context')
    offsets={'aspp':(-6,5),'ppm':(5,6),'strip':(5,8),'cbam':(5,6),'coordatt':(5,-10),'gc':(5,-10),'residual_conv':(5,-11)}
    for k,(ax,h) in enumerate(zip(axes,HOSTS)):
        z=a[a.host==h];ax.scatter(z.additional_parameters/1e6,z.mean_gain_pp,color=colors[k],s=35)
        for r in z.itertuples():
            off=(5,-2) if h=='segformer_b1' and r.module=='strip' else offsets[r.module]; ax.annotate(short[r.module],(r.additional_parameters/1e6,r.mean_gain_pp),xytext=off,textcoords='offset points',ha='right' if r.module=='aspp' else 'left',fontsize=8)
        ax.axhline(0,ls='--',lw=1,color='0.5');ax.set_title(HOST_LABEL[h]);ax.set_xlabel('Additional parameters (millions)');ax.set_xlim(-.08,2.52);ax.set_ylim(-2.8,3.7)
    axes[0].set_ylabel('Mean external Dice gain (pp)');save(fig,'Figure_5.png')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',type=Path,required=True,help='Directory of CSVs generated by analyze_results.py.')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    s1,s2,s3,s4=read_tables(args.analysis)
    p,g=paired(s1); mean=g.groupby(level=SCENARIO).mean()
    # Validate supplied scenario effects against paired scores before plotting.
    z=mean[MODS].stack().rename('computed').reset_index();check=s2.merge(z,on=SCENARIO+['module'],validate='one_to_one')
    if len(check)!=126 or not np.allclose(check.mean_gain_pp,check.computed,atol=1e-10,rtol=0):raise ValueError('Scenario summary does not match test scores.')
    s3,b=selection_baselines(p,s3)
    seed=seed_correlations(g);seed.to_csv(out/'Seed_rank_correlations.csv',index=False)
    b.to_csv(out/'Selection_baselines.csv',index=False)
    s3.to_csv(out/'Selection_Reliability.csv',index=False)
    s4.to_csv(out/'Computational_Profiles.csv',index=False)
    table6(s1).to_csv(out/'Table_6_and_secondary_metric_gains.csv',index=False)
    # Post hoc paired sensitivity: omit the influential run from all candidates in one scenario only.
    a=g.reset_index();omit=(a.host=='unet')&(a.source=='crack500')&(a.target=='deepcrack')&(a.seed==43)
    sensitivity=a.loc[~omit].groupby(SCENARIO)[MODS].mean()
    primary=transfer_summary(mean); alternate=transfer_summary(sensitivity)
    counts=mean.xs('ID',level='domain')[SPEC]
    summary=dict(primary=primary,posthoc_omit_paired_seed43_unet_crack500_to_deepcrack=alternate,in_domain_positive=int((counts>0).sum().sum()),in_domain_above_tolerance=int((counts>.5).sum().sum()),in_domain_below_tolerance=int((counts<-.5).sum().sum()),in_domain_near_zero=int((counts.abs()<=.5).sum().sum()),threshold_min=float(s1.threshold.min()),threshold_max=float(s1.threshold.max()))
    (out/'Descriptive_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    figures(s2,s3,s4,out)
    print(json.dumps(summary,indent=2));print(b.to_string(index=False));print(seed.to_string(index=False))


if __name__=='__main__':
    main()
