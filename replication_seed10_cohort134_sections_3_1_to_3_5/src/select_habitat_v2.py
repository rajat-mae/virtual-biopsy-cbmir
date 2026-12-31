#!/usr/bin/env python3
"""Select habitat-v2 settings using inner spatial/H&E validation only."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

SPECS={
 "hne_fidelity":{"hne_composition_jsd":"lower","macro_composition_mae":"lower","composition_correlation":"higher","composition_variance_retention":"higher"},
 "local_semantics":{"hne_patch_anchor":"lower","pet_anchor":"lower","cross_modal_local":"lower"},
 "spatial_coherence":{"normalised_adjacency_excess":"higher","mean_largest_component_fraction":"higher","edge_weighted_probability_tv":"lower"},
 "map_stability":{"repeat_map_cosine":"higher","repeat_winner_agreement":"higher","repeat_map_jsd":"lower"},
 "noncollapse":{"effective_phenotypes":"higher","strict_collapse_indicator":"lower"},
}

def harmonic(values):
 values=np.maximum(np.asarray(values,float),1e-6);return float(len(values)/np.sum(1/values))

def safe_corr(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float);valid=np.isfinite(x)&np.isfinite(y)
 if valid.sum()<3 or np.std(x[valid])<1e-8 or np.std(y[valid])<1e-8:return np.nan
 return float(np.corrcoef(x[valid],y[valid])[0,1])

def main():
 p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True,type=Path);p.add_argument("--config",required=True,type=Path);p.add_argument("--output-dir",required=True,type=Path)
 a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);cfg=yaml.safe_load(a.config.read_text());candidates={x["id"]:x for x in cfg["candidates"]};rows=[];patient_rows=[]
 for outer in range(1,6):
  for cid in candidates:
   for inner in range(1,4):
    root=a.run_dir/f"nested_search/outer_{outer}/{cid}/fold_{inner}";frame=pd.read_csv(root/"spatial_characterisation_metrics.csv");frame=frame[frame.split.astype(str).str.lower().eq("val")].copy()
    if frame.empty:raise ValueError(f"empty validation data: {root}")
    frame.insert(0,"inner_fold",inner);frame.insert(0,"candidate_id",cid);frame.insert(0,"outer_fold",outer);patient_rows.append(frame);correlations=[];retentions=[]
    for k in range(3):
     pred=frame[f"predicted_fraction_{k}"].to_numpy(float);target=frame[f"target_fraction_{k}"].to_numpy(float);correlations.append(safe_corr(pred,target));pv=np.nanvar(pred,ddof=1);tv=np.nanvar(target,ddof=1);retentions.append(float(np.exp(-abs(np.log(max(pv/max(tv,1e-12),1e-8))))))
    stability=pd.read_csv(root/"repeat_map_stability.csv");model=pd.read_csv(root/"model_selection.csv")
    rows.append({"outer_fold":outer,"candidate_id":cid,"inner_fold":inner,"hne_composition_jsd":frame.hne_composition_jsd.mean(),"macro_composition_mae":frame.macro_composition_mae.mean(),"composition_correlation":float(np.nanmean(correlations)) if np.isfinite(correlations).any() else -1.,"composition_variance_retention":float(np.nanmean(retentions)),"normalised_adjacency_excess":frame.normalised_adjacency_excess.mean(),"mean_largest_component_fraction":frame.mean_largest_component_fraction.mean(),"edge_weighted_probability_tv":frame.edge_weighted_probability_tv.mean(),"effective_phenotypes":frame.effective_phenotypes.mean(),"strict_collapse_indicator":frame.strict_collapse_indicator.mean(),"repeat_map_cosine":stability.map_cosine.mean(),"repeat_winner_agreement":stability.winner_agreement.mean(),"repeat_map_jsd":stability.map_jsd.mean(),"hne_patch_anchor":model.best_val_student_hne_patch_anchor.mean(),"pet_anchor":model.best_val_student_pet_anchor.mean(),"cross_modal_local":model.best_val_student_cross_modal_local.mean()})
 patients=pd.concat(patient_rows,ignore_index=True);patients.to_csv(a.output_dir/"inner_validation_patient_metrics.csv",index=False);table=pd.DataFrame(rows);table.to_csv(a.output_dir/"inner_validation_habitat_metrics.csv",index=False);percentile=[]
 for domain,spec in SPECS.items():
  for metric,direction in spec.items():
   block=table[["outer_fold","candidate_id","inner_fold",metric]].copy();block[metric]=block.groupby(["outer_fold","inner_fold"])[metric].transform(lambda x:x.fillna(x.median()));block["score"]=block.groupby(["outer_fold","inner_fold"])[metric].rank(pct=True,ascending=direction=="higher",method="average");block["domain"]=domain;block["metric"]=metric;block.rename(columns={metric:"value"},inplace=True);percentile.append(block)
 long=pd.concat(percentile,ignore_index=True);long.to_csv(a.output_dir/"selection_metric_percentiles.csv",index=False);domains=long.groupby(["outer_fold","candidate_id","domain"],as_index=False).score.mean();domains.to_csv(a.output_dir/"selection_domain_scores.csv",index=False);ranking=[]
 for (outer,cid),group in domains.groupby(["outer_fold","candidate_id"]):
  scores=group.set_index("domain").score.reindex(SPECS);raw=table[(table.outer_fold==outer)&(table.candidate_id==cid)];ranking.append({"outer_fold":outer,"candidate_id":cid,"habitat_harmonic_score":harmonic(scores),"worst_domain_score":float(scores.min()),"eligible_for_primary":bool(candidates[cid].get("eligible_for_primary",True)),"mean_composition_correlation":raw.composition_correlation.mean(),"mean_variance_retention":raw.composition_variance_retention.mean(),"mean_strict_collapse_rate":raw.strict_collapse_indicator.mean(),**{f"domain_{d}":float(scores[d]) for d in SPECS}})
 ranking=pd.DataFrame(ranking).sort_values(["outer_fold","eligible_for_primary","habitat_harmonic_score","worst_domain_score"],ascending=[True,False,False,False]);ranking["rank"]=ranking.groupby("outer_fold").cumcount()+1;ranking.to_csv(a.output_dir/"habitat_v2_candidate_ranking.csv",index=False);selected=a.output_dir/"selected";selected.mkdir(exist_ok=True)
 for outer in range(1,6):
  best=ranking[(ranking.outer_fold==outer)&ranking.eligible_for_primary].iloc[0];payload={"outer_fold":outer,"candidate":candidates[str(best.candidate_id)],"selection_uses_clinical_labels":False,"selection_uses_retrieval":False,"outer_test_used_for_hyperparameter_ranking":False,"selection_data":"inner-validation phenotype composition, local anchor alignment, PET spatial coherence and three-seed map stability","habitat_harmonic_score":float(best.habitat_harmonic_score),"domain_scores":{d:float(best[f"domain_{d}"]) for d in SPECS}};(selected/f"fold_{outer}.json").write_text(json.dumps(payload,indent=2)+"\n")
 (a.output_dir/"selection_protocol_audit.json").write_text(json.dumps({"selection_uses_retrieval":False,"selection_uses_clinical_labels":False,"outer_test_used_for_tuning":False,"repeat_seeds":cfg["training"]["repeat_seeds"],"domains":SPECS},indent=2)+"\n");print(ranking[ranking["rank"].eq(1)].to_string(index=False))

if __name__=="__main__":main()
