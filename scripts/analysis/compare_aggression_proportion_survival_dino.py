#!/usr/bin/env python3
from __future__ import annotations
import argparse, glob, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ID_COLS=['patient_id','pid','Patient_ID','PatientID','case_id']
LABEL_COLS=['prototype_hne_label','phenotype_label','phenotype','phenotype_name','hne_label','inferred_label','inferred_phenotype','transferred_label','transferred_phenotype','label','label_name','hotspot_label','hotspot_phenotype','pseudo_label','pseudo_phenotype','top_pet_tile_subtype','top_hne_label','top_hne_phenotype','predicted_label','predicted_phenotype','assigned_phenotype']
METHOD_COLS=['method','Method','method_name']; WEIGHT_COLS=['prototype_mass_fraction','prototype_mass','mass_fraction','mass','weight','attention','score','probability']
SURV_COLS=['Overall_Survival','Overall survival','Overall_Survival_months','Overall survival months','OS','OS_months','Survival_months','survival_months','Survival','survival']
def read_csv(p):
    for e in ('utf-8','cp1252','latin1'):
        try: return pd.read_csv(p,encoding=e)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)
def first(df,names):
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low: return low[n.lower()]
    return None
def nkey(x):
    m=re.findall(r'\d+',str(x)); return str(int(m[-1])) if m else ''
def canon(x):
    k=nkey(x); return 'N'+k if k else 'S'+str(x).strip().lower()
def norm_method(x):
    s=str(x).strip(); sl=s.lower()
    if 'dinov2' in sl or 'dino' in sl: return 'B3iTS_HVox_DINO'
    if 'hvox' in sl: return 'B3iTS_HVox'
    for m in ['B1','B2','B3']:
        if sl==m.lower() or sl.startswith(m.lower()+'_') or (m.lower()+'_') in sl: return m
    return s
def numeric(s):
    x=pd.to_numeric(s,errors='coerce')
    if x.notna().sum(): return x
    return pd.to_numeric(s.astype(str).str.extract(r'([-+]?\d*\.?\d+)')[0],errors='coerce')
def add_fold(df,path):
    if 'fold' not in df.columns:
        m=re.search(r'fold[_\-]?(\d+)',str(path),flags=re.I)
        if m: df=df.copy(); df['fold']=int(m.group(1))
    return df
def auto_explicit(study):
    roots=[Path('results')/study,Path('data/fair_pre_b4')/study]; pats=[]
    for root in roots:
        pats += [str(root/'**'/'*b1*b2*b3*hotspot*label*.csv'),str(root/'**'/'*hotspot*label*.csv'),str(root/'**'/'*hotspot*phenotype*.csv'),str(root/'**'/'*tile*label*.csv'),str(root/'**'/'*phenotype*transfer*.csv')]
    out=[]
    for pat in pats: out += [Path(p) for p in glob.glob(pat,recursive=True)]
    keep=[]
    for p in sorted(set(out)):
        name=p.name.lower(); full=str(p).lower()
        if any(x in name for x in ['audit','summary','figure','voxel']): continue
        if any(x in full for x in ['benchmark','summary_tables','visualisations']): continue
        keep.append(p)
    return keep[:30]
def auto_hvox(study):
    root=Path('results')/study
    pats=[str(root/'internal_cv_b3i_ts_hvox'/'fold_*'/'hotspots'/'b3its_hvox_hotspot_assignments.csv'),str(root/'internal_cv_b3i_ts_hvox_dinov2'/'fold_*'/'hotspots'/'b3its_hvox_dinov2_hotspot_assignments.csv'),str(root/'**'/'b3its_hvox_hotspot_assignments.csv'),str(root/'**'/'b3its_hvox_dinov2_hotspot_assignments.csv')]
    out=[]
    for pat in pats: out += [Path(p) for p in glob.glob(pat,recursive=True)]
    return sorted(set(out))
def load_explicit(study,csv_arg,patt):
    files=auto_explicit(study) if csv_arg=='auto' else [Path(x) for x in csv_arg.split(',') if x.strip()]
    frames=[]; audit=[]
    for p in files:
        if not p.exists(): audit.append({'source':str(p),'status':'missing'}); continue
        df=add_fold(read_csv(p),p); pid=first(df,ID_COLS); lab=first(df,LABEL_COLS); meth=first(df,METHOD_COLS)
        if pid is None or lab is None: audit.append({'source':str(p),'status':'skip_missing_patient_or_label','columns':'|'.join(df.columns)}); continue
        if meth is None:
            inferred=None
            for m in ['B1','B2','B3']:
                if m.lower() in p.name.lower(): inferred=m
            if inferred is None: audit.append({'source':str(p),'status':'skip_missing_method','columns':'|'.join(df.columns)}); continue
            df=df.copy(); df['method']=inferred; meth='method'
        w=first(df,WEIGHT_COLS); x=df.copy(); x['patient_id']=x[pid].astype(str).str.strip(); x['method']=x[meth].map(norm_method); x=x[x['method'].isin(['B1','B2','B3'])].copy()
        if x.empty: audit.append({'source':str(p),'status':'skip_no_B1_B2_B3_rows'}); continue
        x['is_aggressive']=x[lab].astype(str).str.contains(patt,case=False,regex=True,na=False); x['weight']=pd.to_numeric(x[w],errors='coerce').fillna(1.0) if w else 1.0
        if 'fold' not in x.columns: x['fold']=np.nan
        if 'split' not in x.columns: x['split']=''
        rows=[]
        for key,g in x.groupby(['patient_id','method','fold','split'],dropna=False):
            total=float(g['weight'].sum()); ag=float(g.loc[g['is_aggressive'],'weight'].sum())
            rows.append({'patient_id':key[0],'method':key[1],'fold':key[2],'split':key[3],'aggression_prop':ag/max(total,1e-8),'aggressive_weight':ag,'total_weight':total,'n_rows':len(g),'source_type':'explicit_B1_B2_B3','source_file':str(p)})
        frames.append(pd.DataFrame(rows)); audit.append({'source':str(p),'status':'included','rows':len(df),'label_col':lab,'method_col':meth,'weight_col':w or 'count'})
    return (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()), pd.DataFrame(audit)
def load_hvox(study,csv_arg,patt):
    files=auto_hvox(study) if csv_arg=='auto' else [Path(x) for x in csv_arg.split(',') if x.strip()]
    frames=[]; audit=[]
    for p in files:
        if not p.exists(): audit.append({'source':str(p),'status':'missing'}); continue
        df=add_fold(read_csv(p),p); pid=first(df,ID_COLS); lab=first(df,['prototype_hne_label']+LABEL_COLS)
        if pid is None or lab is None: audit.append({'source':str(p),'status':'skip_missing_patient_or_label','columns':'|'.join(df.columns)}); continue
        frac=first(df,['prototype_mass_fraction','mass_fraction']); mass=first(df,['prototype_mass','mass','weight'])
        x=df.copy(); x['patient_id']=x[pid].astype(str).str.strip(); x['method']='B3iTS_HVox_DINO' if ('dino' in str(p).lower() or 'dinov2' in str(p).lower()) else 'B3iTS_HVox'
        x['is_aggressive']=x[lab].astype(str).str.contains(patt,case=False,regex=True,na=False); x['mass']=pd.to_numeric(x[frac or mass],errors='coerce').fillna(0.0) if (frac or mass) else 1.0
        if 'fold' not in x.columns: x['fold']=np.nan
        if 'split' not in x.columns: x['split']=''
        rows=[]
        for key,g in x.groupby(['patient_id','method','fold','split'],dropna=False):
            total=float(g['mass'].sum()); ag=float(g.loc[g['is_aggressive'],'mass'].sum()); prop=ag if frac and 0.8<=total<=1.2 else ag/max(total,1e-8)
            rows.append({'patient_id':key[0],'method':key[1],'fold':key[2],'split':key[3],'aggression_prop':prop,'aggressive_weight':ag,'total_weight':total,'n_rows':len(g),'source_type':key[1]+'_mass','source_file':str(p)})
        frames.append(pd.DataFrame(rows)); audit.append({'source':str(p),'status':'included','rows':len(df),'method':x['method'].iloc[0],'label_col':lab,'mass_col':frac or mass or 'count'})
    return (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()), pd.DataFrame(audit)
def attach_split(prop,cv):
    pid=first(cv,ID_COLS)
    if prop.empty or pid is None or 'fold' not in cv.columns or 'split' not in cv.columns: return prop
    c=cv.copy(); c['__canon']=c[pid].map(canon); c['fold']=pd.to_numeric(c['fold'],errors='coerce')
    x=prop.copy(); x['__canon']=x['patient_id'].map(canon); x['fold']=pd.to_numeric(x['fold'],errors='coerce'); x['split']=x['split'].fillna('').astype(str)
    y=x.merge(c[['__canon','fold','split']].drop_duplicates(),on=['__canon','fold'],how='left',suffixes=('','_cv'))
    y['split']=np.where(y['split'].str.strip().isin(['','nan']),y['split_cv'],y['split']); y['split']=y['split'].fillna('unknown').astype(str).str.lower().replace({'training':'train','valid':'val','validation':'val','heldout':'test','held_out':'test','held-out':'test'})
    return y.drop(columns=['__canon','split_cv'],errors='ignore')
def corr_stats(d):
    x=pd.to_numeric(d['aggression_prop'],errors='coerce'); y=pd.to_numeric(d['overall_survival_numeric'],errors='coerce'); ok=x.notna()&y.notna(); x=x[ok]; y=y[ok]; row={'n':int(ok.sum())}
    if ok.sum()<3 or x.nunique()<2 or y.nunique()<2: row.update({'spearman_r':np.nan,'spearman_p':np.nan,'pearson_r':np.nan,'pearson_p':np.nan,'slope':np.nan,'slope_p':np.nan}); return row
    try:
        from scipy import stats
        sp=stats.spearmanr(x,y); pe=stats.pearsonr(x,y); lr=stats.linregress(x,y); row.update({'spearman_r':float(sp.statistic),'spearman_p':float(sp.pvalue),'pearson_r':float(pe.statistic),'pearson_p':float(pe.pvalue),'slope':float(lr.slope),'slope_p':float(lr.pvalue)})
    except Exception:
        row.update({'spearman_r':float(pd.Series(x).corr(pd.Series(y),method='spearman')),'spearman_p':np.nan,'pearson_r':float(pd.Series(x).corr(pd.Series(y),method='pearson')),'pearson_p':np.nan,'slope':float(np.polyfit(x,y,1)[0]),'slope_p':np.nan})
    return row
def save_plots(merged,corr,out):
    pdir=out/'plots'; pdir.mkdir(parents=True,exist_ok=True)
    for split,ds in merged.groupby('split'):
        methods=sorted(ds['method'].dropna().unique())
        if not methods: continue
        fig,axs=plt.subplots(1,len(methods),figsize=(5*len(methods),4.2),dpi=160,squeeze=False)
        for ax,m in zip(axs[0],methods):
            d=ds[ds['method'].eq(m)]; ax.scatter(d['aggression_prop'],d['overall_survival_numeric'],alpha=.75); ok=d['aggression_prop'].notna()&d['overall_survival_numeric'].notna()
            if ok.sum()>=3 and d.loc[ok,'aggression_prop'].nunique()>1:
                coef=np.polyfit(d.loc[ok,'aggression_prop'],d.loc[ok,'overall_survival_numeric'],1); xs=np.linspace(d.loc[ok,'aggression_prop'].min(),d.loc[ok,'aggression_prop'].max(),100); ax.plot(xs,coef[0]*xs+coef[1],lw=1.5)
            ax.set_title(m); ax.set_xlabel('Aggressiveness phenotype proportion'); ax.set_ylabel('Overall survival'); ax.grid(alpha=.25)
        fig.suptitle(f'Aggressiveness proportion vs survival | {split}',fontweight='bold'); fig.tight_layout(); fig.savefig(pdir/f'aggression_vs_survival_{split}.png',dpi=300,bbox_inches='tight'); plt.close(fig)
    c=corr[corr['fold'].astype(str).eq('all')]
    for split,d in c.groupby('split'):
        d=d.sort_values('spearman_r'); fig,ax=plt.subplots(figsize=(7,max(3,.45*len(d))),dpi=160); ax.axvline(0,color='black',lw=.8); ax.scatter(d['spearman_r'],np.arange(len(d))); ax.set_yticks(np.arange(len(d))); ax.set_yticklabels(d['method']); ax.set_xlabel('Spearman r: aggressiveness proportion vs overall survival'); ax.set_title(f'Expected direction is negative | {split}',fontweight='bold'); ax.grid(axis='x',alpha=.25); fig.tight_layout(); fig.savefig(pdir/f'spearman_forest_{split}.png',dpi=300,bbox_inches='tight'); plt.close(fig)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--study-tag',required=True); ap.add_argument('--clinical-csv',required=True); ap.add_argument('--cv-manifest-csv',required=True); ap.add_argument('--explicit-hotspot-csv',default='auto'); ap.add_argument('--hvox-hotspot-csv',default='auto'); ap.add_argument('--survival-col',default='auto'); ap.add_argument('--aggressive-pattern',default='aggress'); ap.add_argument('--out-dir',default=''); a=ap.parse_args()
    out=Path(a.out_dir or f'results/{a.study_tag}/phenotype_survival_aggression_comparison_dino'); out.mkdir(parents=True,exist_ok=True)
    clinical=read_csv(a.clinical_csv); cv=read_csv(a.cv_manifest_csv); clinpid=first(clinical,ID_COLS)
    if clinpid is None: raise SystemExit('[FAIL] no patient ID column in clinical CSV')
    surv=first(clinical,SURV_COLS) if a.survival_col.lower()=='auto' else a.survival_col
    if surv is None or surv not in clinical.columns: raise SystemExit(f'[FAIL] Survival column not found. Columns={list(clinical.columns)}')
    clinical=clinical.copy(); clinical['__canon']=clinical[clinpid].map(canon); clinical['overall_survival_numeric']=numeric(clinical[surv])
    ex,exa=load_explicit(a.study_tag,a.explicit_hotspot_csv,a.aggressive_pattern); hv,hva=load_hvox(a.study_tag,a.hvox_hotspot_csv,a.aggressive_pattern)
    exa.to_csv(out/'explicit_hotspot_source_audit.csv',index=False); hva.to_csv(out/'hvox_hotspot_source_audit.csv',index=False)
    frames=[x for x in [ex,hv] if not x.empty]
    if not frames: raise SystemExit('[FAIL] no aggression proportions computed; inspect audit CSVs')
    prop=pd.concat(frames,ignore_index=True); prop=attach_split(prop,cv); prop['__canon']=prop['patient_id'].map(canon)
    merged=prop.merge(clinical.drop_duplicates('__canon'),on='__canon',how='left',suffixes=('','_clinical'))
    if 'patient_id' not in merged.columns:
        for c in ['patient_id_x','pid_x','Patient_ID_x','PatientID_x','case_id_x','patient_id_clinical','patient_id_y','pid_y']:
            if c in merged.columns: merged['patient_id']=merged[c]; break
    merged=merged[merged['overall_survival_numeric'].notna()].copy(); merged.to_csv(out/'patient_aggression_proportion_with_survival.csv',index=False)
    rows=[]
    for (m,s),d in merged.groupby(['method','split'],dropna=False):
        r={'method':m,'split':s,'fold':'all'}; r.update(corr_stats(d)); r['expected_negative_direction']=pd.notna(r['spearman_r']) and r['spearman_r']<0; rows.append(r)
    for (m,s,f),d in merged.groupby(['method','split','fold'],dropna=False):
        r={'method':m,'split':s,'fold':f}; r.update(corr_stats(d)); r['expected_negative_direction']=pd.notna(r['spearman_r']) and r['spearman_r']<0; rows.append(r)
    corr=pd.DataFrame(rows); corr.to_csv(out/'aggression_survival_correlations_by_method_split.csv',index=False)
    rank=corr[corr['fold'].astype(str).eq('all')].copy(); rank['biological_direction_score']=-rank['spearman_r']; rank=rank.sort_values(['split','biological_direction_score'],ascending=[True,False]); rank.to_csv(out/'method_rank_by_negative_survival_correlation.csv',index=False)
    save_plots(merged,corr,out); print('[OK] wrote',out); print('[OK] methods:',sorted(merged['method'].dropna().unique()))
if __name__=='__main__': main()
