#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
from scipy.stats import ttest_ind
from matplotlib.patches import Patch
METRICS=["mAP@3","MRR@3","Precision@3","Recall@3","nDCG@3","CMC@1","CMC@3"]
METHODS=["clinical_radiomics","pet_mip_resnet50","pet_mip_densenet121","nnfoundation_vit","nnfoundation_bbox8","proposed_hvox"]
CLASSES=["Aggressiveness","Instability","Suppression"]
LMAP={"Tumour Aggressiveness":"Aggressiveness","Tumour Instability":"Instability","Tumour Suppression":"Suppression"}
def sem(v):
 v=np.asarray(v,float); n=np.isfinite(v).sum()
 return float(np.nanstd(v,ddof=1)/np.sqrt(n)) if n>1 else 0.0
def bh(p):
 p=np.asarray(p,float); o=np.argsort(p); s=p[o]; q=s*len(s)/np.arange(1,len(s)+1); q=np.minimum.accumulate(q[::-1])[::-1].clip(0,1); z=np.empty_like(q); z[o]=q; return z
def lab(q): return "***" if q<.001 else "**" if q<.01 else "*" if q<.05 else "ns"
def metric_figures(run,out):
 d=pd.read_csv(run/"analysis/section_3_5/section_3_5_summary.csv"); d=d[d.metric.isin(METRICS)&d.method.isin(METHODS)].copy()
 w=d.pivot(index="display_name",columns="metric",values="mean").reindex(columns=METRICS); r=w.rank(axis=0,ascending=False,method="min")
 ar=r.mean(axis=1).sort_values(); order=ar.index.tolist(); w=w.loc[order]; r=r.loc[order]
 z=w.copy(); z["average_rank"]=ar; z.to_csv(out/"section_3_5_all_metrics_wide.csv")
 z=r.copy(); z["average_rank"]=ar; z.to_csv(out/"section_3_5_metric_rankings.csv")
 p=run/"analysis/section_3_5/section_3_5_pairwise_vs_hvox.csv"
 if p.exists():
  q=pd.read_csv(p); q=q[q.comparator.isin([m for m in METHODS if m!="proposed_hvox"])]
  q.to_csv(out/"section_3_5_selected_methods_pairwise_vs_hvox.csv",index=False)
 fig,ax=plt.subplots(figsize=(14,8)); im=ax.imshow(w.values,cmap="YlGnBu",aspect="auto")
 ax.set_xticks(range(7),METRICS,rotation=28,ha="right"); ax.set_yticks(range(len(order)),order)
 for i in range(len(order)):
  for j in range(7): ax.text(j,i,f"{w.iloc[i,j]:.3f}\nrank {int(r.iloc[i,j])}",ha="center",va="center",fontsize=8)
 ax.set_title("Seed-10 retrieval comparison across seven OOF metrics",weight="bold"); fig.colorbar(im,ax=ax,label="Mean OOF score"); fig.tight_layout()
 for ext in ("png","pdf"): fig.savefig(out/f"figure_3_5_all_metrics_heatmap.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig); fig,aa=plt.subplots(2,4,figsize=(19,10)); colors=plt.cm.tab10(np.linspace(0,1,len(order)))
 for ax,m in zip(aa.flat,METRICS):
  s=d[d.metric.eq(m)].set_index("display_name").loc[order]; y=np.arange(len(s)); mu=s["mean"].values; lo=s["bootstrap_ci95_low"].values; hi=s["bootstrap_ci95_high"].values
  ax.barh(y,mu,color=colors,alpha=.85); ax.errorbar(mu,y,xerr=np.vstack((mu-lo,hi-mu)),fmt="none",ecolor="black",capsize=2)
  ax.set_yticks(y,order if m in ("mAP@3","nDCG@3") else [""]*len(y)); ax.invert_yaxis(); ax.set_title(m,weight="bold"); ax.set_xlabel("Mean (95% bootstrap CI)"); ax.grid(axis="x",alpha=.25)
 aa.flat[-1].axis("off"); fig.suptitle("Seed-10 method comparison across all retrieval metrics",weight="bold",fontsize=18); fig.tight_layout(rect=[0,0,1,.96])
 for ext in ("png","pdf"): fig.savefig(out/f"figure_3_5_all_metrics_ci_panels.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig); return ar
def barpoints(ax,x,a,b,q,rng):
 vals=[np.asarray(a,float),np.asarray(b,float)]; pos=[x-.19,x+.19]; cs=["#555555","#bbbbbb"]; means=[np.mean(v) for v in vals]; errs=[sem(v) for v in vals]
 ax.bar(pos,means,yerr=errs,width=.36,color=cs,edgecolor="black",capsize=3)
 for p,v,c in zip(pos,vals,cs): ax.scatter(p+rng.uniform(-.09,.09,len(v)),v,s=21,c=c,edgecolors="black",linewidths=.35,alpha=.7,zorder=3)
 top=max(np.max(vals[0]),np.max(vals[1])); span=max(top-min(np.min(vals[0]),np.min(vals[1])),1); y=top+.07*span
 ax.plot([pos[0],pos[0],pos[1],pos[1]],[y,y+.025*span,y+.025*span,y],c="black",lw=1); ax.text(x,y+.03*span,lab(q),ha="center",va="bottom")
def class_figures(run,out):
 ff=[]
 for f in range(1,6):
  p=run/f"model_outputs/internal_cv_b3i_ts_hvox/fold_{f}/hotspots/b3its_hvox_hotspot_assignments.csv"; d=pd.read_csv(p); d["fold"]=f; ff.append(d)
 x=pd.concat(ff,ignore_index=True); x["prototype_name"]=x.prototype_hne_label.map(LMAP); x=x[x.prototype_name.notna()].copy(); x["class_pct"]=100*x.prototype_mass_fraction.astype(float)
 y=pd.read_csv(run/"inputs/clinical_labels_134.csv")[["patient_id","Clinical_Stage"]]; y["Clinical_Stage"]=y.Clinical_Stage.astype(str).str.strip()
 x=x.merge(y,on="patient_id"); x=x[x.Clinical_Stage.isin(["III","IV"])].copy()
 v=pd.read_csv(run/"model_inputs/b3i_volume_manifest.csv")[["patient_id","seg_path","tumour_voxels"]]
 def volume_cm3(r):
  try: return float(r.tumour_voxels)*float(np.prod(nib.load(str(r.seg_path)).header.get_zooms()[:3]))/1000.0
  except Exception: return np.nan
 v["tumour_volume_cm3"]=v.apply(volume_cm3,axis=1); v=v.merge(y,on="patient_id"); v=v[v.Clinical_Stage.isin(["III","IV"])].copy(); v.to_csv(out/"seed10_patient_tumour_volume_cm3.csv",index=False)
 x.to_csv(out/"seed10_hotspot_class_distribution_values.csv",index=False); rows=[]
 for f in range(1,6):
  a=v.loc[v.Clinical_Stage.eq("III"),"tumour_volume_cm3"]; b=v.loc[v.Clinical_Stage.eq("IV"),"tumour_volume_cm3"]
  rows.append(["PET mask",f,"",len(a),len(b),a.mean(),b.mean(),sem(a),sem(b),ttest_ind(a,b,equal_var=False).pvalue])
  for c in CLASSES:
   a=x.loc[(x.fold==f)&(x.prototype_name==c)&(x.Clinical_Stage=="III"),"class_pct"]; b=x.loc[(x.fold==f)&(x.prototype_name==c)&(x.Clinical_Stage=="IV"),"class_pct"]
   rows.append(["Hotspot",f,c,len(a),len(b),a.mean(),b.mean(),sem(a),sem(b),ttest_ind(a,b,equal_var=False).pvalue])
 st=pd.DataFrame(rows,columns=["panel","fold","phenotype","n_III","n_IV","mean_III","mean_IV","sem_III","sem_IV","p_value"]); st["bh_fdr_q"]=bh(st.p_value.values); st["significance"]=st.bh_fdr_q.map(lab); st.to_csv(out/"seed10_fold_class_distribution_statistics.csv",index=False)
 rng=np.random.default_rng(10); fig,aa=plt.subplots(2,3,figsize=(18,11)); ax=aa.flat[0]
 for f in range(1,6):
  a=v.loc[v.Clinical_Stage.eq("III"),"tumour_volume_cm3"]; b=v.loc[v.Clinical_Stage.eq("IV"),"tumour_volume_cm3"]; q=st[(st.panel=="PET mask")&(st.fold==f)].bh_fdr_q.iloc[0]; barpoints(ax,f-1,a,b,q,rng)
 ax.set_xticks(range(5),[f"Fold {f}" for f in range(1,6)],rotation=18); ax.set_ylabel("Tumour volume (cm3)"); ax.set_title("A. Original PET tumour volume by fold",weight="bold"); ax.grid(axis="y",alpha=.25)
 lg=[Patch(facecolor="#555555",edgecolor="black",label="Stage III"),Patch(facecolor="#bbbbbb",edgecolor="black",label="Stage IV")]; ax.legend(handles=lg,frameon=False)
 for f,ax in zip(range(1,6),aa.flat[1:]):
  for j,c in enumerate(CLASSES):
   a=x.loc[(x.fold==f)&(x.prototype_name==c)&(x.Clinical_Stage=="III"),"class_pct"]; b=x.loc[(x.fold==f)&(x.prototype_name==c)&(x.Clinical_Stage=="IV"),"class_pct"]; q=st[(st.panel=="Hotspot")&(st.fold==f)&(st.phenotype==c)].bh_fdr_q.iloc[0]; barpoints(ax,j,a,b,q,rng)
  n3=x[(x.fold==f)&(x.Clinical_Stage=="III")].patient_id.nunique(); n4=x[(x.fold==f)&(x.Clinical_Stage=="IV")].patient_id.nunique()
  ax.set_xticks(range(3),CLASSES,rotation=18,ha="right"); ax.set_ylabel("Soft tumour mass assigned to class (%)"); ax.set_title(f"{chr(65+f)}. Fold {f} hotspot classes\nStage III n={n3}; Stage IV n={n4}",weight="bold"); ax.set_ylim(bottom=0); ax.grid(axis="y",alpha=.25)
 fig.suptitle("Seed-10 original PET tumour volume and ITS-HVox hotspot class distribution by fold",fontsize=18,weight="bold"); fig.text(.5,.01,"Bars: mean +/- SEM; points: patients; labels: Welch tests with BH-FDR correction.",ha="center"); fig.tight_layout(rect=[0,.03,1,.955])
 for ext in ("png","pdf"): fig.savefig(out/f"figure_seed10_pet_volume_and_hotspot_class_distribution_by_fold.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig); pf=out/"per_fold"; pf.mkdir(exist_ok=True)
 for f in range(1,6):
  fig,ax=plt.subplots(figsize=(8.5,6.5)); rr=np.random.default_rng(10+f)
  for j,c in enumerate(CLASSES):
   a=x.loc[(x.fold==f)&(x.prototype_name==c)&(x.Clinical_Stage=="III"),"class_pct"]; b=x.loc[(x.fold==f)&(x.prototype_name==c)&(x.Clinical_Stage=="IV"),"class_pct"]; q=st[(st.panel=="Hotspot")&(st.fold==f)&(st.phenotype==c)].bh_fdr_q.iloc[0]; barpoints(ax,j,a,b,q,rr)
  n3=x[(x.fold==f)&(x.Clinical_Stage=="III")].patient_id.nunique(); n4=x[(x.fold==f)&(x.Clinical_Stage=="IV")].patient_id.nunique()
  ax.set_xticks(range(3),CLASSES,rotation=18,ha="right"); ax.set_ylabel("Soft tumour mass assigned to class (%)"); ax.set_title(f"Seed-10 fold {f} hotspot class distribution\nStage III n={n3}; Stage IV n={n4}",weight="bold"); ax.set_ylim(bottom=0); ax.grid(axis="y",alpha=.25); ax.legend(handles=lg,frameon=False); fig.tight_layout()
  for ext in ("png","pdf"): fig.savefig(pf/f"fold_{f}_hotspot_class_distribution.{ext}",dpi=300,bbox_inches="tight")
  plt.close(fig)
 return st
def main():
 p=argparse.ArgumentParser(); p.add_argument("--run-dir",type=Path,required=True); p.add_argument("--out-dir",type=Path); a=p.parse_args(); run=a.run_dir.resolve(); out=a.out_dir.resolve() if a.out_dir else run/"analysis/section_3_5_selected_baselines_and_fold_classes"; out.mkdir(parents=True,exist_ok=True)
 ar=metric_figures(run,out); st=class_figures(run,out); print("[OK]",out); print(ar.to_string()); print(st[st.bh_fdr_q<.05].to_string(index=False))
if __name__=="__main__": main()
