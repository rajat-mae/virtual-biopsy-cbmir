#!/usr/bin/env python3
"""Seed-10 phenotype-anchored habitat-v2 deletion faithfulness analysis."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch

METRICS=("map_at_3","precision_at_3","recall_at_3","ndcg_at_3")
STABILITY_K=(1,3,5,7)
DISPLAY={"delta_confidence":"Prototype-confidence drop",
"delta_embedding":"Hotspot embedding perturbation",
"delta_global_embedding":"Global embedding perturbation",
"map_at_3_drop":"mAP@3 loss","precision_at_3_drop":"Precision@3 loss",
"recall_at_3_drop":"Recall@3 loss","ndcg_at_3_drop":"nDCG@3 loss"}
SD={"top_attention":"Top attention","random":"Random","low_attention":"Low attention"}
BASE=Path(__file__).resolve().parents[2]/"scripts/validation/run_attention_pseudovoxel_deletion_habitat_v2.py"
spec=importlib.util.spec_from_file_location("faith_base",BASE)
fb=importlib.util.module_from_spec(spec); spec.loader.exec_module(fb)

def stable_seed(seed,fold,pid,frac,rep):
 token=f"{seed}|{fold}|{pid}|{frac:.6f}|{rep}".encode()
 return int.from_bytes(hashlib.sha256(token).digest()[:8],"little")%(2**32-1)

def load_gallery(path,allowed):
 with np.load(path,allow_pickle=True) as z:
  ids=[str(x) for x in z["pids" if "pids" in z.files else "patient_ids"]]
  x=np.asarray(z["embeddings" if "embeddings" in z.files else "z"],np.float32)
 ix={p:i for i,p in enumerate(ids)}; missing=[p for p in allowed if p not in ix]
 if missing: raise RuntimeError(f"Missing gallery embeddings: {missing[:5]}")
 x=x[[ix[p] for p in allowed]]; x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
 return x,allowed

def metrics3(q,g,gl,ql):
 q=np.asarray(q,np.float32); q/=max(float(np.linalg.norm(q)),1e-12)
 rel=(gl[np.argsort(-(g@q),kind="stable")[:3]]==str(ql)).astype(float)
 total=int(np.sum(gl==str(ql)))
 if total<=0:return {m:float("nan") for m in METRICS}
 hit=np.cumsum(rel); den=min(total,3); disc=1/np.log2(np.arange(2,5))
 return {"map_at_3":float(np.sum((hit/np.arange(1,4))*rel)/den),
 "precision_at_3":float(hit[-1]/3),"recall_at_3":float(hit[-1]/total),
 "ndcg_at_3":float(np.sum(rel*disc)/max(float(disc[:den].sum()),1e-12))}

def ci(v,rng,n):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 if not len(v):return np.nan,np.nan
 z=v[rng.integers(0,len(v),(n,len(v)))].mean(1)
 return tuple(np.quantile(z,[.025,.975]))

def signflip(v,rng,n):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 if not len(v):return np.nan
 obs=abs(v.mean());count=done=0
 while done<n:
  b=min(1000,n-done); null=(rng.choice((-1.,1.),(b,len(v)))*v).mean(1)
  count+=int(np.sum(np.abs(null)>=obs));done+=b
 return (count+1)/(n+1)

def bh(s):
 a=s.to_numpy(float);out=np.full(len(a),np.nan);ok=np.isfinite(a)
 if not ok.any():return out
 v=a[ok];o=np.argsort(v);q=v[o]*len(v)/np.arange(1,len(v)+1)
 q=np.minimum.accumulate(q[::-1])[::-1];inv=np.empty_like(o);inv[o]=np.arange(len(o))
 out[np.where(ok)[0]]=np.minimum(q[inv],1);return out

def patient_level(d):
 measures=["delta_confidence","delta_embedding","delta_global_embedding"]
 for m in METRICS:measures += [f"original_{m}",f"deleted_{m}",f"{m}_drop"]
 measures += [f"stability_at_{k}" for k in STABILITY_K]
 return d.groupby(["fold","patient_id","deletion_strategy","deletion_fraction"],as_index=False)[measures].mean()

def summarise(p,nboot,seed):
 rng=np.random.default_rng(seed+501);rows=[]
 for (s,f),g in p.groupby(["deletion_strategy","deletion_fraction"],sort=True):
  for m in DISPLAY:
   v=g[m].to_numpy(float);lo,hi=ci(v,rng,nboot)
   rows.append({"deletion_strategy":s,"deletion_fraction":f,"measure":m,
   "display_measure":DISPLAY[m],"n_patients":g.patient_id.nunique(),
   "mean":np.nanmean(v),"bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi})
 return pd.DataFrame(rows)

def paired(p,nboot,nperm,seed):
 rng=np.random.default_rng(seed+777);rows=[]
 for comp in ("random","low_attention"):
  for frac in sorted(p.deletion_fraction.unique()):
   t=p[(p.deletion_strategy=="top_attention")&(p.deletion_fraction==frac)]
   c=p[(p.deletion_strategy==comp)&(p.deletion_fraction==frac)]
   z=t.merge(c,on=["fold","patient_id","deletion_fraction"],suffixes=("_top","_cmp"))
   for m in DISPLAY:
    d=z[f"{m}_top"].to_numpy(float)-z[f"{m}_cmp"].to_numpy(float);lo,hi=ci(d,rng,nboot)
    rows.append({"comparison":f"top_attention_vs_{comp}","deletion_fraction":frac,
    "measure":m,"display_measure":DISPLAY[m],"n_patients":len(d),
    "top_minus_comparator_mean":np.nanmean(d),"bootstrap_ci95_low":lo,
    "bootstrap_ci95_high":hi,"paired_signflip_p_two_sided":signflip(d,rng,nperm)})
 out=pd.DataFrame(rows)
 out["bh_fdr_q_within_comparison"]=out.groupby("comparison",group_keys=False)["paired_signflip_p_two_sided"].transform(bh)
 return out

def stability_tables(p,nboot,nperm,seed):
 rng=np.random.default_rng(seed+909);rows=[];effects=[]
 for (s,f),g in p.groupby(["deletion_strategy","deletion_fraction"],sort=True):
  for k in STABILITY_K:
   m=f"stability_at_{k}";v=g[m].to_numpy(float);lo,hi=ci(v,rng,nboot)
   rows.append({"deletion_strategy":s,"deletion_fraction":f,"k":k,"measure":m,
   "n_patients":g.patient_id.nunique(),"mean":np.nanmean(v),
   "bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi})
 for comp in ("random","low_attention"):
  for frac in sorted(p.deletion_fraction.unique()):
   t=p[(p.deletion_strategy=="top_attention")&(p.deletion_fraction==frac)]
   c=p[(p.deletion_strategy==comp)&(p.deletion_fraction==frac)]
   z=t.merge(c,on=["fold","patient_id","deletion_fraction"],suffixes=("_top","_cmp"))
   for k in STABILITY_K:
    m=f"stability_at_{k}";d=z[f"{m}_top"].to_numpy(float)-z[f"{m}_cmp"].to_numpy(float)
    lo,hi=ci(d,rng,nboot)
    effects.append({"comparison":f"top_attention_vs_{comp}","deletion_fraction":frac,
    "k":k,"measure":m,"n_patients":len(d),"top_minus_comparator_mean":np.nanmean(d),
    "bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi,
    "paired_signflip_p_two_sided":signflip(d,rng,nperm)})
 effects=pd.DataFrame(effects)
 effects["bh_fdr_q_within_comparison"]=effects.groupby("comparison",group_keys=False)["paired_signflip_p_two_sided"].transform(bh)
 return pd.DataFrame(rows),effects

def plots(summary,effects,out,n_queries):
 import matplotlib;matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 colors={"top_attention":"#1f77b4","random":"#ff7f0e","low_attention":"#2ca02c"}
 markers={"top_attention":"o","random":"s","low_attention":"^"}; measures=list(DISPLAY)
 fig,axs=plt.subplots(2,4,figsize=(19,9.5));axs=axs.ravel()
 for i,m in enumerate(measures):
  ax=axs[i]
  for s in ("top_attention","random","low_attention"):
   z=summary[(summary.measure==m)&(summary.deletion_strategy==s)].sort_values("deletion_fraction")
   x=100*z.deletion_fraction.to_numpy();y=z["mean"].to_numpy()
   lo=z.bootstrap_ci95_low.to_numpy();hi=z.bootstrap_ci95_high.to_numpy()
   ax.plot(x,y,marker=markers[s],lw=2.3,ms=7,color=colors[s],label=SD[s])
   ax.fill_between(x,lo,hi,color=colors[s],alpha=.13,linewidth=0)
  ax.axhline(0,color="#555",lw=.8);ax.grid(alpha=.22)
  ax.set_title(chr(65+i)+". "+DISPLAY[m],loc="left",fontweight="bold")
  ax.set_xlabel("Deleted active pseudo-voxels (%)");ax.set_ylabel("Change from unperturbed query")
  if i==0:ax.legend(frameon=False)
 for i in range(len(measures),8):axs[i].axis("off")
 fig.suptitle("Seed-10 B3iTS-HVox pseudo-voxel deletion: hotspot faithfulness",fontsize=22,fontweight="bold",y=.995)
 fig.text(.5,.012,f"Means across {n_queries} locked outer-test queries; shading is the 95% patient-bootstrap CI. Positive retrieval loss means worse performance after deletion.",ha="center",fontsize=11)
 fig.tight_layout(rect=(0,.035,1,.97))
 for ext in ("png","pdf"):fig.savefig(out/f"figure_seed10_hotspot_faithfulness_four_metrics.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig)
 ec={"top_attention_vs_random":"#d62728","top_attention_vs_low_attention":"#6a3d9a"}
 en={"top_attention_vs_random":"Top - random","top_attention_vs_low_attention":"Top - low attention"}
 fig,axs=plt.subplots(2,4,figsize=(19,9.5));axs=axs.ravel()
 for i,m in enumerate(measures):
  ax=axs[i]
  for c in en:
   z=effects[(effects.measure==m)&(effects.comparison==c)].sort_values("deletion_fraction")
   x=100*z.deletion_fraction.to_numpy();y=z.top_minus_comparator_mean.to_numpy()
   ax.plot(x,y,marker="o",lw=2.2,color=ec[c],label=en[c])
   ax.fill_between(x,z.bootstrap_ci95_low.to_numpy(),z.bootstrap_ci95_high.to_numpy(),color=ec[c],alpha=.13)
  ax.axhline(0,color="black",lw=1);ax.grid(alpha=.22)
  ax.set_title(chr(65+i)+". "+DISPLAY[m],loc="left",fontweight="bold")
  ax.set_xlabel("Deleted active pseudo-voxels (%)");ax.set_ylabel("Difference in disruption")
  if i==0:ax.legend(frameon=False)
 axs[-1].axis("off")
 fig.suptitle("Seed-10 attention-deletion effect relative to matched controls",fontsize=22,fontweight="bold",y=.995)
 fig.text(.5,.012,"Positive values mean top-attention deletion caused greater confidence/embedding perturbation or retrieval-performance loss.",ha="center",fontsize=11)
 fig.tight_layout(rect=(0,.04,1,.96))
 for ext in ("png","pdf"):fig.savefig(out/f"figure_seed10_attention_deletion_effect_four_metrics.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig)

def plot_stability(summary,out):
 import matplotlib;matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 colors={"top_attention":"#1f77b4","random":"#ff7f0e","low_attention":"#2ca02c"}
 markers={"top_attention":"o","random":"s","low_attention":"^"}
 fig,axs=plt.subplots(1,4,figsize=(21,5.5),sharey=True)
 for j,k in enumerate(STABILITY_K):
  ax=axs[j]
  for s in ("top_attention","random","low_attention"):
   z=summary[(summary.k==k)&(summary.deletion_strategy==s)].sort_values("deletion_fraction")
   x=100*z.deletion_fraction.to_numpy();y=z["mean"].to_numpy()
   ax.plot(x,y,marker=markers[s],lw=2.4,ms=7,color=colors[s],label=SD[s])
   ax.fill_between(x,z.bootstrap_ci95_low.to_numpy(),z.bootstrap_ci95_high.to_numpy(),color=colors[s],alpha=.13)
  ax.set_title(chr(65+j)+f". Retrieval stability@{k}",loc="left",fontweight="bold")
  ax.set_xlabel("Deleted active pseudo-voxels (%)");ax.grid(alpha=.22);ax.set_ylim(-.02,1.02)
  if j==0:ax.set_ylabel(f"Top-k neighbour overlap");ax.legend(frameon=False)
 fig.suptitle("Seed-10 retrieval stability after pseudo-voxel deletion",fontsize=20,fontweight="bold",y=1.02)
 fig.text(.5,-.01,"Lower overlap after top-attention deletion indicates stronger attention faithfulness; shading is the 95% patient-bootstrap CI.",ha="center",fontsize=11)
 fig.tight_layout()
 for ext in ("png","pdf"):fig.savefig(out/f"figure_seed10_retrieval_stability_at_1_3_5_7.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig)

def plot_faithfulness_abcdef(summary,stability,out,n_queries):
 import matplotlib;matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 colors={"top_attention":"#1f77b4","random":"#ff7f0e","low_attention":"#2ca02c"}
 markers={"top_attention":"o","random":"s","low_attention":"^"}
 fig,axs=plt.subplots(2,3,figsize=(18,10));axs=axs.ravel()
 panels=[
  ("embedding","delta_global_embedding",None,"A. Global embedding perturbation (control)"),
  ("embedding","delta_embedding",None,"B. Hotspot embedding perturbation"),
  ("stability",None,1,"C. Retrieval stability@1"),
  ("stability",None,3,"D. Retrieval stability@3"),
  ("stability",None,5,"E. Retrieval stability@5"),
  ("stability",None,7,"F. Retrieval stability@7"),
 ]
 for j,(kind,measure,k,title) in enumerate(panels):
  ax=axs[j]
  for strategy in ("top_attention","random","low_attention"):
   if kind=="embedding":
    z=summary[(summary.measure==measure)&(summary.deletion_strategy==strategy)].sort_values("deletion_fraction")
   else:
    z=stability[(stability.k==k)&(stability.deletion_strategy==strategy)].sort_values("deletion_fraction")
   x=100*z.deletion_fraction.to_numpy();y=z["mean"].to_numpy()
   ax.plot(x,y,marker=markers[strategy],lw=2.4,ms=7,color=colors[strategy],label=SD[strategy])
   ax.fill_between(x,z.bootstrap_ci95_low.to_numpy(),z.bootstrap_ci95_high.to_numpy(),color=colors[strategy],alpha=.13)
  ax.set_title(title,loc="left",fontweight="bold")
  ax.set_xlabel("Deleted active pseudo-voxels (%)")
  if kind=="embedding":
   ax.axhline(0,color="#555",lw=.8)
   ax.set_ylabel("Cosine distance from unperturbed query")
  else:
   ax.set_ylabel("Top-k neighbour overlap");ax.set_ylim(-.02,1.02)
  ax.grid(alpha=.22)
  if j==0:ax.legend(frameon=False)
 fig.suptitle("Seed-10 B3iTS-HVox pseudo-voxel deletion: hotspot faithfulness",fontsize=22,fontweight="bold",y=.995)
 fig.text(.5,.012,f"A is the global-embedding control; B quantifies hotspot-representation disruption; C-F quantify retention of the original retrieved-neighbour set. Curves are means across {n_queries} locked outer-test queries; shading is the 95% patient-bootstrap CI.",ha="center",fontsize=11)
 fig.tight_layout(rect=(0,.04,1,.96))
 for ext in ("png","pdf"):
  fig.savefig(out/f"figure_seed10_hotspot_faithfulness_ABC_stability_DEF.{ext}",dpi=300,bbox_inches="tight")
  fig.savefig(out/f"figure_seed10_hotspot_faithfulness_revised_no_confidence.{ext}",dpi=300,bbox_inches="tight")
 plt.close(fig)

def args():
 p=argparse.ArgumentParser()
 p.add_argument("--run-dir",type=Path,required=True)
 p.add_argument("--model-run",type=Path,required=True)
 p.add_argument("--model-subdir",default="model_outputs/cnn_hvox_habitat_v2",
                help="Model directory relative to --model-run; keeps v2 as the default.")
 p.add_argument("--output-dir",type=Path)
 p.add_argument("--folds",default="1,2,3,4,5");p.add_argument("--fractions",default=".05,.10,.20,.30")
 p.add_argument("--random-repeats",type=int,default=10);p.add_argument("--seed",type=int,default=10)
 p.add_argument("--device",choices=("cuda","cpu"),default="cuda");p.add_argument("--n-boot",type=int,default=5000)
 p.add_argument("--n-perm",type=int,default=10000);p.add_argument("--force",action="store_true")
 p.add_argument("--clinical-csv",type=Path,help="Optional relabelled clinical table")
 p.add_argument("--included-levels",default="III,IV",help="Comma-separated retrieval classes")
 return p.parse_args()

def main():
 a=args();fb.seed_all(a.seed);run=a.run_dir.expanduser().resolve();model_run=a.model_run.expanduser().resolve();out=(a.output_dir.expanduser().resolve() if a.output_dir else model_run/"analysis/section_3_7_hotspot_faithfulness_seed10");out.mkdir(parents=True,exist_ok=True)
 lp=out/"seed10_hotspot_attention_deletion_long.csv"
 clinical_path=a.clinical_csv.expanduser().resolve() if a.clinical_csv else run/"inputs/clinical_labels_134.csv"
 included_levels=[value.strip() for value in a.included_levels.split(",") if value.strip()]
 if lp.exists() and not a.force:
  long=pd.read_csv(lp);print(f"[INFO] Reusing {lp}",flush=True)
 else:
  cv=pd.read_csv(run/"folds/cv_manifest_long.csv",dtype={"patient_id":str})
  clin=pd.read_csv(clinical_path,dtype={"patient_id":str}).set_index("patient_id")
  included_set=set(included_levels)
  vol=pd.read_csv(run/"model_inputs/b3i_volume_manifest.csv",dtype={"patient_id":str})
  vol=vol[vol.status.astype(str).str.lower().eq("ok")].drop_duplicates("patient_id").set_index("patient_id",drop=False)
  petcol,segcol=fb.resolve_volume_columns(vol);hroot=model_run/a.model_subdir
  dev=torch.device("cuda" if a.device=="cuda" and torch.cuda.is_available() else "cpu")
  rows=[];audit=[];ma=[]
  for fold in [int(x) for x in a.folds.split(",")]:
   fcv=cv[cv.fold.astype(int).eq(fold)]
   eligible=lambda p:p in clin.index and str(clin.at[p,"Clinical_Stage"]) in included_set
   qs=[p for p in fcv.loc[fcv.split.eq("test"),"patient_id"] if eligible(p) and p in vol.index]
   gs=[p for p in fcv.loc[fcv.split.eq("train"),"patient_id"] if eligible(p)]
   gp=hroot/f"fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz";g,gs=load_gallery(gp,gs)
   gl=np.asarray([str(clin.at[p,"Clinical_Stage"]) for p in gs])
   ck=hroot/f"fold_{fold}/checkpoints/best_student_model.pt"
   model,ar,K,names,meta=fb.load_student_from_checkpoint(ck,dev,False)
   shape=tuple(int(x) for x in str(ar.fixed_shape).split(","));margin=int(ar.bbox_margin)
   gallery_counts={label:int(np.sum(gl==label)) for label in included_levels}
   ma.append({"fold":fold,"checkpoint":str(ck),"gallery":str(gp),"n_queries":len(qs),"n_gallery":len(gs),
   "gallery_class_counts":json.dumps(gallery_counts,sort_keys=True),
   "fixed_shape":",".join(map(str,shape)),"bbox_margin":margin,
   "missing_keys":"|".join(meta["missing_keys"]),"unexpected_keys":"|".join(meta["unexpected_keys"])})
   print(f"[FOLD {fold}] queries={len(qs)} gallery={len(gs)}",flush=True)
   for ni,pid in enumerate(qs,1):
    try:
     x,mask=fb.crop_and_resize_patient(vol.loc[pid],petcol,segcol,shape,margin,str(ar.mask_axis_order),int(ar.tumour_label),meta["quantitative_pet_stats"])
     orig=fb.run_patient(model,x,mask,dev);active=fb.active_flat_indices(orig["mask_down"])
     score=fb.score_flat_locations(orig,"hot_w");ql=str(clin.at[pid,"Clinical_Stage"]);om=metrics3(orig["z_hot"],g,gl,ql)
     original_topk={k:fb.topk_ids(orig["z_hot"],g,gs,k) for k in STABILITY_K}
     if len(active)<=2:raise RuntimeError("Too few active pseudo-voxels")
     for frac in [float(x) for x in a.fractions.split(",")]:
      nd=min(max(1,int(round(frac*len(active)))),len(active)-2)
      for strategy in ("top_attention","random","low_attention"):
       reps=a.random_repeats if strategy=="random" else 1
       for rep in range(reps):
        rng=random.Random(stable_seed(a.seed,fold,pid,frac,rep))
        idx=fb.deletion_indices(strategy,score,active,nd,rng)
        dele=fb.run_patient(model,x,mask,dev,torch.as_tensor(idx,dtype=torch.long));dm=metrics3(dele["z_hot"],g,gl,ql)
        r={"fold":fold,"patient_id":pid,"clinical_stage":ql,"deletion_strategy":strategy,
        "deletion_fraction":frac,"random_repeat":rep if strategy=="random" else -1,
        "n_active_locations_original":len(active),"n_locations_deleted":nd,
        "original_pred_prototype":orig["pred_proto"],"deleted_pred_prototype":dele["pred_proto"],
        "prototype_flip":int(orig["pred_proto"]!=dele["pred_proto"]),
        "original_confidence":orig["prototype_confidence"],
        "deleted_same_prototype_confidence":float(dele["mass_norm"][orig["pred_proto"]]),
        "delta_confidence":float(orig["prototype_confidence"]-dele["mass_norm"][orig["pred_proto"]]),
        "delta_embedding":float(1-fb.cosine(orig["z_hot"],dele["z_hot"])),
        "delta_global_embedding":float(1-fb.cosine(orig["z_global"],dele["z_global"]))}
        for m in METRICS:r[f"original_{m}"]=om[m];r[f"deleted_{m}"]=dm[m];r[f"{m}_drop"]=om[m]-dm[m]
        for k in STABILITY_K:
         deleted_topk=fb.topk_ids(dele["z_hot"],g,gs,k)
         r[f"stability_at_{k}"]=len(set(original_topk[k])&set(deleted_topk))/float(k)
        rows.append(r)
     audit.append({"fold":fold,"patient_id":pid,"status":"ok","n_active_locations":len(active)})
     if ni%5==0 or ni==len(qs):print(f"  {ni}/{len(qs)}",flush=True)
    except Exception as e:audit.append({"fold":fold,"patient_id":pid,"status":"failed","message":f"{type(e).__name__}: {e}"})
  long=pd.DataFrame(rows);long.to_csv(lp,index=False)
  pd.DataFrame(audit).to_csv(out/"seed10_hotspot_attention_deletion_audit.csv",index=False)
  pd.DataFrame(ma).to_csv(out/"seed10_hotspot_attention_deletion_model_audit.csv",index=False)
 if long.empty:raise SystemExit("[FAIL] No deletion rows")
 pat=patient_level(long);summary=summarise(pat,a.n_boot,a.seed);effects=paired(pat,a.n_boot,a.n_perm,a.seed)
 stability,stability_effects=stability_tables(pat,a.n_boot,a.n_perm,a.seed)
 fold_measures=list(DISPLAY)+[f"stability_at_{k}" for k in STABILITY_K]
 folds=pat.groupby(["fold","deletion_strategy","deletion_fraction"],as_index=False)[fold_measures].mean()
 pat.to_csv(out/"seed10_hotspot_attention_deletion_patient_level.csv",index=False)
 summary.to_csv(out/"seed10_hotspot_attention_deletion_summary.csv",index=False)
 effects.to_csv(out/"seed10_hotspot_attention_deletion_paired_effects.csv",index=False)
 stability.to_csv(out/"seed10_retrieval_stability_summary.csv",index=False)
 stability_effects.to_csv(out/"seed10_retrieval_stability_paired_effects.csv",index=False)
 folds.to_csv(out/"seed10_hotspot_attention_deletion_fold_summary.csv",index=False)
 protocol={"seed":a.seed,"outer_folds":[1,2,3,4,5],"query_split":"locked outer test",
 "gallery_split":"outer train only; unmodified gallery","endpoint":"Clinical_Stage",
 "included_levels":included_levels,"clinical_csv":str(clinical_path),"n_unique_queries":int(pat.patient_id.nunique()),
 "fractions":[.05,.10,.20,.30],"strategies":["top_attention","random","low_attention"],
 "random_repeats":a.random_repeats,"attention_source":"learned hot_w",
 "deletion_location":"active tumour pseudo-voxels on post-encoder feature grid",
 "metrics":["mAP@3","Precision@3","Recall@3","nDCG@3"],"retrieval_stability_k":[1,3,5,7],
 "inference_inputs":"PET and tumour mask only; no H&E","uncertainty":"95% patient bootstrap CI",
 "tests":"paired patient-level sign-flip; BH-FDR within comparator"}
 (out/"seed10_hotspot_attention_deletion_protocol.json").write_text(json.dumps(protocol,indent=2))
 n_queries=int(pat.patient_id.nunique())
 plots(summary,effects,out,n_queries);plot_stability(stability,out);plot_faithfulness_abcdef(summary,stability,out,n_queries)
 print(f"[PASS] {pat.patient_id.nunique()} OOF queries; {out}",flush=True)
if __name__=="__main__":main()
