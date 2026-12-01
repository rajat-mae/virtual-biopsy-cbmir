#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS=["mAP@3","Precision@3","Recall@3","nDCG@3"]
METHODS=["clinical_radiomics","pet_mip_resnet50","pet_mip_densenet121","nnfoundation_vit","nnfoundation_bbox8","proposed_hvox"]
METHOD_LABELS={
 "clinical_radiomics":"PET radiomics",
 "pet_mip_resnet50":"PET MIP ResNet-50",
 "pet_mip_densenet121":"PET MIP DenseNet-121",
 "nnfoundation_vit":"nnFoundation 3-D tumour-slice",
 "nnfoundation_bbox8":"nnFoundation bbox+8",
 "proposed_hvox":"Proposed HVox",
}
STAGES=["supervised_3d_cnn","pet_ssl_3d","pet_only","hne_alignment","soft_assignment","ot","distillation","reference_full_seed10","multimodal_teacher"]
STAGE_LABELS={
 "supervised_3d_cnn":"Supervised 3-D PET CNN",
 "pet_ssl_3d":"PET-only 3-D SSL",
 "pet_only":"PET-only HVox",
 "hne_alignment":"+ H&E alignment",
 "soft_assignment":"+ soft assignment",
 "ot":"+ Sinkhorn OT",
 "distillation":"+ distillation",
 "reference_full_seed10":"Final tuned HVox",
 "multimodal_teacher":"Multimodal teacher",
}

def annotate(ax,bars,values):
 for bar,val in zip(bars,values):
  ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{val:.3f}",
          ha="center",va="bottom",fontsize=8,rotation=0)

def panel_figure(data,key_col,order,labels,colors,title,out_stem):
 fig,axes=plt.subplots(2,2,figsize=(15,10))
 for ax,metric in zip(axes.flat,METRICS):
  sub=data[data.metric.eq(metric)].set_index(key_col).loc[order].reset_index()
  x=np.arange(len(order)); mean=sub["mean"].to_numpy(float)
  lo=sub["bootstrap_ci95_low"].to_numpy(float); hi=sub["bootstrap_ci95_high"].to_numpy(float)
  bars=ax.bar(x,mean,color=colors,edgecolor="black",linewidth=.8,alpha=.9)
  ax.errorbar(x,mean,yerr=np.vstack((mean-lo,hi-mean)),fmt="none",ecolor="black",capsize=3,lw=1.1)
  annotate(ax,bars,mean)
  ax.set_xticks(x,[labels[v] for v in order],rotation=23,ha="right")
  ax.set_ylabel("OOF retrieval score"); ax.set_title(metric,weight="bold")
  ax.set_ylim(bottom=0); ax.grid(axis="y",alpha=.25)
 fig.suptitle(title,fontsize=18,weight="bold")
 fig.tight_layout(rect=[0,0,1,.96])
 fig.savefig(out_stem.with_suffix(".png"),dpi=300,bbox_inches="tight")
 fig.savefig(out_stem.with_suffix(".pdf"),bbox_inches="tight")
 plt.close(fig)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--run-dir",type=Path,required=True)
 ap.add_argument("--out-dir",type=Path)
 a=ap.parse_args(); run=a.run_dir.resolve()
 out=a.out_dir.resolve() if a.out_dir else run/"analysis/section_3_5_external_and_3_3_internal_four_metrics"
 out.mkdir(parents=True,exist_ok=True)

 all_summary=pd.read_csv(run/"analysis/section_3_5/section_3_5_summary.csv")
 ext=all_summary[all_summary.method.isin(METHODS)&all_summary.metric.isin(METRICS)].copy()
 ext["method_label"]=ext.method.map(METHOD_LABELS)
 ext.to_csv(out/"external_selected_methods_four_metrics.csv",index=False)
 pair=pd.read_csv(run/"analysis/section_3_5/section_3_5_pairwise_vs_hvox.csv")
 pair=pair[pair.comparator.isin([m for m in METHODS if m!="proposed_hvox"])&pair.metric.isin(METRICS)].copy()
 pair.to_csv(out/"external_pairwise_vs_hvox_four_metrics.csv",index=False)
 panel_figure(ext,"method",METHODS,METHOD_LABELS,
              ["#9e9e9e","#7aa6c2","#4f86a6","#8c6bb1","#6a51a3","#d95f02"],
              "External comparison using four prespecified retrieval metrics",
              out/"figure_external_comparison_four_metrics")

 abl_dir=run/"analysis/section_3_3_3_4_tuned_seed10"
 abl=pd.read_csv(abl_dir/"section_3_3_ablation_summary.csv")
 abl=abl[abl.stage.isin(STAGES)&abl.metric.isin(METRICS)].copy()
 extra=all_summary[all_summary.method.isin(["supervised_3d_cnn","pet_ssl_3d","multimodal_teacher"])&all_summary.metric.isin(METRICS)].copy()
 extra=extra.rename(columns={"method":"stage"})[["stage","metric","n_queries","mean","bootstrap_ci95_low","bootstrap_ci95_high"]]
 abl=pd.concat([extra,abl],ignore_index=True)
 abl["stage_label"]=abl.stage.map(STAGE_LABELS)
 abl.to_csv(out/"internal_expanded_ablation_four_metrics.csv",index=False)
 delta=pd.read_csv(abl_dir/"section_3_3_adjacent_stage_deltas.csv")
 delta=delta[delta.metric.isin(METRICS)].copy()
 delta.to_csv(out/"internal_adjacent_stage_deltas_four_metrics.csv",index=False)
 panel_figure(abl,"stage",STAGES,STAGE_LABELS,
              ["#bdbdbd","#969696","#deebf7","#9ecae1","#6baed6","#3182bd","#08519c","#d95f02","#54278f"],
              "Expanded internal controls and representation ablations",
              out/"figure_internal_expanded_ablation_four_metrics")
 print("[OK]",out)
 print("[EXTERNAL]")
 print(ext.pivot(index="method_label",columns="metric",values="mean").reindex(columns=METRICS).to_string())
 print("[INTERNAL]")
 print(abl.pivot(index="stage_label",columns="metric",values="mean").reindex(columns=METRICS).to_string())

if __name__=="__main__": main()
