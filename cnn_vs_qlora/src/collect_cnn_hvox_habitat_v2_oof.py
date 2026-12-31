#!/usr/bin/env python3
"""Collect locked OOF habitat-v2 metrics and two negative controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


METRICS=["hne_composition_jsd","macro_composition_mae","normalised_adjacency_excess",
         "mean_largest_component_fraction","edge_weighted_probability_tv",
         "effective_phenotypes","mean_assignment_confidence","collapse_indicator","strict_collapse_indicator"]


def bootstrap_mean(values,rng,n=5000):
    values=np.asarray(values,dtype=float); values=values[np.isfinite(values)]
    if not len(values): return np.nan,np.nan
    samples=values[rng.integers(0,len(values),size=(n,len(values)))].mean(1)
    return tuple(np.quantile(samples,[.025,.975]))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--source-run",required=True,type=Path); parser.add_argument("--model-run",required=True,type=Path); parser.add_argument("--output-dir",required=True,type=Path); parser.add_argument("--bootstrap",type=int,default=5000); parser.add_argument("--seed",type=int,default=10)
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True); frames=[]
    roots={"Habitat-v2 CNN-HVox":"model_outputs/cnn_hvox_habitat_v2","No-spatial control":"model_outputs/cnn_hvox_no_spatial_control","Shuffled-H&E control":"model_outputs/cnn_hvox_shuffled_hne_control"}
    for method,relative in roots.items():
        for fold in range(1,6):
            path=args.model_run/relative/f"fold_{fold}/spatial_characterisation_metrics.csv"
            if not path.exists(): raise FileNotFoundError(path)
            frame=pd.read_csv(path); frame=frame[frame.split.astype(str).str.lower().eq("test")].copy(); frame.insert(0,"fold",fold); frame.insert(0,"method",method); frames.append(frame)
    data=pd.concat(frames,ignore_index=True); data.to_csv(args.output_dir/"cnn_hvox_oof_spatial_metrics.csv",index=False)
    rng=np.random.default_rng(args.seed); summary=[]
    for (method,metric),group in data.melt(id_vars=["method","fold","patient_id"],value_vars=METRICS,var_name="metric").groupby(["method","metric"]):
        values=group.value.to_numpy(float); lo,hi=bootstrap_mean(values,rng,args.bootstrap); summary.append({"method":method,"metric":metric,"n":int(np.isfinite(values).sum()),"mean":float(np.nanmean(values)),"sd":float(np.nanstd(values,ddof=1)),"ci95_low":lo,"ci95_high":hi})
    pd.DataFrame(summary).to_csv(args.output_dir/"cnn_hvox_oof_spatial_summary.csv",index=False)
    wide=data.pivot(index="patient_id",columns="method",values=METRICS); comparisons=[]
    for metric in METRICS:
      for comparator in ("No-spatial control","Shuffled-H&E control"):
        left=wide[(metric,"Habitat-v2 CNN-HVox")]; right=wide[(metric,comparator)]; valid=left.notna()&right.notna(); difference=(left[valid]-right[valid]).to_numpy(float); lo,hi=bootstrap_mean(difference,rng,args.bootstrap); statistic,pvalue=stats.ttest_rel(left[valid],right[valid])
        comparisons.append({"metric":metric,"comparison":f"Habitat-v2 minus {comparator}","n_pairs":int(valid.sum()),"mean_paired_difference":float(difference.mean()),"ci95_low":lo,"ci95_high":hi,"paired_t":float(statistic),"p_value_unadjusted":float(pvalue),"cohens_dz":float(difference.mean()/difference.std(ddof=1)) if len(difference)>1 and difference.std(ddof=1)>0 else np.nan})
    pd.DataFrame(comparisons).to_csv(args.output_dir/"cnn_hvox_spatial_vs_control_paired.csv",index=False)
    selection_roots = [args.model_run / "analysis/habitat_v2_hyperparameter_selection/selected"]
    complete_roots = [
        root for root in selection_roots
        if all((root / f"fold_{fold}.json").is_file() for fold in range(1, 6))
    ]
    if not complete_roots:
        expected = " or ".join(str(root) for root in selection_roots)
        raise FileNotFoundError(f"No complete five-fold selection directory found under {expected}")
    selection_root = complete_roots[0]
    selected=[]
    for fold in range(1,6):
        path=selection_root/f"fold_{fold}.json"; selected.append(json.loads(path.read_text()))
    (args.output_dir/"selected_spatial_configurations.json").write_text(json.dumps(selected,indent=2)+"\n")
    (args.output_dir/"selection_source.json").write_text(json.dumps({
        "selection_directory": str(selection_root),
        "class_balanced_selection": False,
        "phenotype_anchored_selection": True,
        "fold_files": [str(selection_root / f"fold_{fold}.json") for fold in range(1,6)],
    },indent=2)+"\n")

    import matplotlib.pyplot as plt
    plot=pd.DataFrame(summary); shown=METRICS[:6]; fig,axes=plt.subplots(2,3,figsize=(17,9)); colors={"Habitat-v2 CNN-HVox":"#D55E00","No-spatial control":"#777777","Shuffled-H&E control":"#56B4E9"}
    for axis,metric in zip(axes.flat,shown):
        block=plot[plot.metric.eq(metric)].set_index("method").reindex(list(roots)); x=np.arange(len(block)); y=block["mean"].to_numpy(); lower=y-block["ci95_low"].to_numpy(); upper=block["ci95_high"].to_numpy()-y
        axis.bar(x,y,color=[colors[value] for value in block.index],edgecolor="black",yerr=np.vstack([lower,upper]),capsize=5); axis.set_xticks(x,block.index,rotation=15,ha="right"); axis.set_title(metric.replace("_"," ")); axis.grid(axis="y",alpha=.25)
    fig.suptitle("Locked OOF PET habitat characterisation: phenotype-anchored CNN-HVox",fontsize=18,fontweight="bold"); fig.tight_layout(); fig.savefig(args.output_dir/"figure_cnn_hvox_habitat_v2_vs_controls.png",dpi=300,bbox_inches="tight"); fig.savefig(args.output_dir/"figure_cnn_hvox_habitat_v2_vs_controls.pdf",bbox_inches="tight"); plt.close(fig)
    print(f"[PASS] {data.patient_id.nunique()} OOF patients; {args.output_dir}")


if __name__=="__main__": main()
