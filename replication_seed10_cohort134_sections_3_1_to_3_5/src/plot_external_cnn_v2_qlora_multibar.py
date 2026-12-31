#!/usr/bin/env python3
"""Combine completed external comparisons and plot numbered methods, CNN-V2 last."""
import argparse
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

RUNS = Path('/mnt/d/data/cohort_2_OAC/seed10_replication_cohort134/runs')
CNN = RUNS/'seed10_cnn_hvox_habitat_v2_all134'
QLORA = RUNS/'seed10_nnfoundation_bbox8_qlora_habitat_v2_all134'
BASELINES = ['clinical_radiomics','pet_mip_resnet50','pet_mip_densenet121',
             'nnfoundation_vit','nnfoundation_bbox8']
METHODS = BASELINES+['qlora_hvox','cnn_v2']
LABELS = ['PET radiomics','PET MIP ResNet-50','PET MIP DenseNet-121',
          'nnFoundation tumour slices','nnFoundation bbox+8',
          'QLoRA-NN (CNN-selected HVox settings)','CNN']
HUES = ['#863F56','#735079','#947B32','#8E6750','#A25C7A','#624186']
GRAY = ['#262626','#626262','#9E9E9E','#D4D4D4']
ENDPOINTS = [('Clinical_Stage','Clinical stage'),('Treatment_Group','Treatment'),('Survival','Survival')]
METRICS = ['mAP','Precision','nDCG']
KS = [1,3,5,7]

def colors(method):
    if method == 'cnn_v2': return GRAY
    base = np.asarray(mcolors.to_rgb(HUES[METHODS.index(method)]))
    return [mcolors.to_hex(base*(1-t)+t) for t in (0,.25,.50,.72)]

def load_results(cnn_dir, qlora_dir):
    a = pd.read_csv(cnn_dir/'endpoint_fold_metrics.csv')
    b = pd.read_csv(qlora_dir/'endpoint_fold_metrics.csv')
    qa = pd.read_csv(cnn_dir/'endpoint_query_metrics_long.csv')
    qb = pd.read_csv(qlora_dir/'endpoint_query_metrics_long.csv')
    qa = qa[qa.method.eq('proposed_hvox')]
    qb = qb[qb.method.eq('proposed_hvox')]
    keys = ['endpoint','fold','patient_id','metric']
    if qa.duplicated(keys).any() or qb.duplicated(keys).any():
        raise ValueError('Duplicate query identifiers')
    paired = qa.merge(qb,on=keys,how='outer',suffixes=('_cnn','_qlora'),indicator=True,validate='one_to_one')
    if not paired['_merge'].eq('both').all(): raise ValueError('CNN/QLoRA query sets differ')
    if not paired.query_class_cnn.eq(paired.query_class_qlora).all():
        raise ValueError('Clinical labels differ across evaluations')
    # Verify that the two saved evaluations reproduce each unchanged baseline.
    check = a[a.method.isin(BASELINES)].merge(b[b.method.isin(BASELINES)],
        on=['endpoint','fold','method','metric'],how='outer',indicator=True,suffixes=('_a','_b'),validate='one_to_one')
    if not check['_merge'].eq('both').all() or not np.allclose(check.mean_a,check.mean_b,atol=1e-12,rtol=0):
        raise ValueError('Baseline fold results differ between the two saved evaluations')
    combined = pd.concat([a[a.method.isin(BASELINES)],
        b[b.method.eq('proposed_hvox')].assign(method='qlora_hvox'),
        a[a.method.eq('proposed_hvox')].assign(method='cnn_v2')],ignore_index=True)
    wanted = [f'{m}@{k}' for m in METRICS for k in KS]
    combined = combined[combined.metric.isin(wanted)]
    for endpoint,_ in ENDPOINTS:
        for method in METHODS:
            for metric in wanted:
                group = combined[(combined.endpoint==endpoint)&(combined.method==method)&(combined.metric==metric)]
                if len(group)!=5 or set(group.fold)!={1,2,3,4,5}:
                    raise ValueError(f'Incomplete five-fold result: {endpoint}/{method}/{metric}')
                if group.n_queries.sum()!=134 or not np.isfinite(group['mean']).all():
                    raise ValueError('Invalid patient coverage or nonfinite fold means')
    return combined, {'query_identity_and_labels_match':True,'baseline_results_match':True,
        'outer_folds':[1,2,3,4,5],'patients':134,'cnn_analysis':str(cnn_dir),'qlora_analysis':str(qlora_dir)}

def statistics(fold):
    rows = []
    for (endpoint,metric),block in fold.groupby(['endpoint','metric']):
        pivot = block.pivot(index='fold',columns='method',values='mean').reindex([1,2,3,4,5])
        for number,method in enumerate(METHODS,1):
            x = pivot[method].to_numpy(float)
            delta = x-pivot.cnn_v2.to_numpy(float)
            p = np.nan
            if method!='cnn_v2':
                p = (1.0 if np.all(delta==0) else 0.0) if np.std(delta,ddof=1)<1e-15 else float(ttest_rel(x,pivot.cnn_v2).pvalue)
            rows.append(dict(endpoint=endpoint,metric=metric,method=method,method_number=number,
                method_name=LABELS[number-1],mean=x.mean(),sd=x.std(ddof=1),
                mean_minus_sd=x.mean()-x.std(ddof=1),paired_delta_vs_cnn=delta.mean(),paired_t_p=p))
    summary = pd.DataFrame(rows)
    # Holm correction across all non-reference comparisons within each endpoint.
    summary['paired_t_p_holm'] = np.nan
    for _,block in summary[summary.method.ne('cnn_v2')].groupby('endpoint'):
        order = block.paired_t_p.sort_values().index
        adjusted = np.maximum.accumulate(summary.loc[order,'paired_t_p'].to_numpy()*np.arange(len(order),0,-1))
        summary.loc[order,'paired_t_p_holm'] = np.minimum(adjusted,1)
    return summary

def plot(summary,out):
    plt.rcParams.update({'font.size':13,'axes.titlesize':18,'axes.labelsize':15,
        'xtick.labelsize':13,'ytick.labelsize':12,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes = plt.subplots(3,3,figsize=(24,16))
    x = np.arange(len(METHODS)); width=.19
    for row,(endpoint,label) in enumerate(ENDPOINTS):
        for col,metric in enumerate(METRICS):
            ax=axes[row,col]; top=0
            for ki,k in enumerate(KS):
                block=summary[(summary.endpoint==endpoint)&(summary.metric==f'{metric}@{k}')].set_index('method').loc[METHODS]
                pos=x+(ki-1.5)*width
                bars=ax.bar(pos,block['mean'],width,yerr=block.sd,capsize=2.5,
                    color=[colors(m)[ki] for m in METHODS],edgecolor='black',linewidth=.6)
                bars[-1].set_linestyle('--');bars[-1].set_linewidth(2)
                best=block.mean_minus_sd.max()
                for j,method in enumerate(METHODS):
                    values=block.loc[method]; y=values['mean']+values.sd+.016
                    if method!='cnn_v2' and values.paired_t_p<.05:
                        ax.text(pos[j],y,'*',ha='center',va='bottom',fontsize=15,fontweight='bold');y+=.028
                    if np.isclose(values.mean_minus_sd,best,atol=1e-12,rtol=0):
                        ax.text(pos[j],y,'◆',ha='center',va='bottom',fontsize=10,color='#6A3D9A');y+=.025
                    top=max(top,y)
            ax.set(xticks=x,xticklabels=range(1,len(METHODS)+1),xlabel='Method number',
                ylabel='Five-fold mean retrieval score',title=f'{label}: {metric}',ylim=(0,max(.1,top*1.06)))
            ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True)
    fig.legend([Patch(facecolor=c,edgecolor='black') for c in GRAY],
        [f'k={k}' for k in KS],loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.997),fontsize=14)
    fig.text(.5,.958,'Each method has its own hue; dark → light shades indicate k=1, 3, 5, 7.',
        ha='center',fontsize=11)
    for y,numbers in ((.092,range(0,4)),(.065,range(4,7))):
        fig.text(.5,y,'    '.join(f'{j+1}: {LABELS[j]}' for j in numbers),ha='center',fontsize=12)
    caption=('Bars: unweighted five-fold mean ± fold SD. * raw paired fold-level t-test p<0.05 versus method 7 (CNN-V2). '
        '◆ highest mean−SD for each k. CNN-V2 uses its internal-comparison grayscale and dashed outlines. Recall is omitted.')
    fig.text(.5,.022,textwrap.fill(caption,185),ha='center',va='center',fontsize=10.5)
    fig.subplots_adjust(left=.055,right=.99,top=.93,bottom=.14,wspace=.25,hspace=.28)
    stem=out/'figure_external_cnn_v2_qlora_all_endpoints_all_k_multibar'
    for suffix in ('png','pdf'):fig.savefig(stem.with_suffix('.'+suffix),dpi=300,bbox_inches='tight')
    fig.savefig(out/'preview.png',dpi=110,bbox_inches='tight')
    plt.close(fig)
    return stem

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cnn-analysis',type=Path,default=CNN/'analysis/endpoint_external_internal_all134')
    p.add_argument('--qlora-analysis',type=Path,default=QLORA/'analysis/external_all_methods')
    p.add_argument('--output-dir',type=Path,default=QLORA/'analysis/external_cnn_v2_qlora_numbered_comparison')
    a=p.parse_args(); fold,audit=load_results(a.cnn_analysis,a.qlora_analysis)
    summary=statistics(fold); a.output_dir.mkdir(parents=True,exist_ok=True)
    fold.to_csv(a.output_dir/'combined_endpoint_fold_metrics.csv',index=False)
    summary.to_csv(a.output_dir/'fold_summary_paired_tests_cnn_reference.csv',index=False)
    pd.DataFrame({'number':range(1,8),'method':METHODS,'name':LABELS}).to_csv(a.output_dir/'method_number_key.csv',index=False)
    (a.output_dir/'comparison_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    stem=plot(summary,a.output_dir)
    print(f'[OK] {stem}.png and .pdf; paired tests use CNN-V2 as reference')

if __name__=='__main__':main()
