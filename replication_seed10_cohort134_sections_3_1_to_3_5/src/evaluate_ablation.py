#!/usr/bin/env python3
"""Evaluate controlled ablations and the multimodal-teacher/PET-student pair."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def load_npz(path: Path):
    with np.load(path,allow_pickle=True) as z:
        pkey="pids" if "pids" in z.files else "patient_ids"
        ids=z[pkey].astype(str).tolist(); x=np.asarray(z["embeddings"],dtype=np.float64)
    x=x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-12)
    return ids,x


def parse_metric(metric):
    m=re.fullmatch(r"(mAP|MRR|Precision|Recall|nDCG|CMC)@(\d+)",metric)
    if not m: raise ValueError(metric)
    return m.group(1),int(m.group(2))


def metric_values(rel,total,metrics):
    out={}; total=np.asarray(total); rel=np.asarray(rel,dtype=int)
    for metric in metrics:
        family,k=parse_metric(metric); top=rel[:,:k]; hits=np.cumsum(top,axis=1)
        if family=="mAP":
            prec=hits/np.arange(1,k+1)[None,:]; out[metric]=(prec*top).sum(1)/np.minimum(total,k)
        elif family=="MRR":
            anyhit=top.any(1); first=np.argmax(top,axis=1); out[metric]=np.where(anyhit,1/(first+1),0.)
        elif family=="Precision": out[metric]=hits[:,-1]/k
        elif family=="Recall": out[metric]=hits[:,-1]/total
        elif family=="CMC": out[metric]=top.any(1).astype(float)
        else:
            d=1/np.log2(np.arange(2,k+2)); dcg=(top*d).sum(1); ideal=np.array([d[:min(int(n),k)].sum() for n in total]); out[metric]=dcg/ideal
    return out


def ci(values,n,rng):
    values=np.asarray(values); idx=rng.integers(0,len(values),size=(n,len(values))); means=values[idx].mean(1)
    return np.quantile(means,[.025,.975])


def bh(p):
    p=np.asarray(p); order=np.argsort(p); ranked=p[order]; q=ranked*len(p)/np.arange(1,len(p)+1); q=np.minimum.accumulate(q[::-1])[::-1]; result=np.empty_like(q); result[order]=np.minimum(q,1); return result


def markdown(frame):
    clean=frame.fillna("").astype(str); lines=["| "+" | ".join(clean.columns)+" |","| "+" | ".join(["---"]*len(clean.columns))+" |"]
    lines += ["| "+" | ".join(map(str,row))+" |" for row in clean.itertuples(index=False,name=None)]
    return "\n".join(lines)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True,type=Path); ap.add_argument("--output-dir",required=True,type=Path); args=ap.parse_args()
    cfg=yaml.safe_load(args.config.read_text()); study,abl=cfg["study"],cfg["ablation"]; root=Path(study["project_root"]); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    stages=list(abl["stages"]); folds=list(abl["folds"]); metrics=list(abl["metrics"]); maxk=max(parse_metric(x)[1] for x in metrics); output_root=root/study["output_root"]
    fold_dir=root/study["fold_dir"]
    for fold,expected in study["expected_fold_sha256"].items():
        path=fold_dir/f"fold_{fold}.csv"; observed=sha256(path)
        if observed!=str(expected): raise SystemExit(f"fold {fold} hash mismatch")
    clinical=pd.read_csv(root/study["clinical_csv"],dtype=str).set_index("patient_id"); labels=clinical["Clinical_Stage"].astype(str).to_dict(); included=set(map(str,abl["included_labels"]))

    # The old export used multiple names for identical arrays. Refuse that design.
    legacy=root/"results/pre_b4_fair_full_cv5_seed7/internal_cv_b3i_ts_hvox"
    legacy_alias=[]
    for fold in folds:
        files=sorted((legacy/f"fold_{fold}/embeddings").glob("*_hotspot.npz")); groups={}
        for path in files: groups.setdefault(sha256(path),[]).append(path.name)
        for names in groups.values():
            if len(names)>1: legacy_alias.append({"fold":fold,"identical_files":"|".join(names)})
    pd.DataFrame(legacy_alias).to_csv(out/"legacy_alias_audit.csv",index=False)

    reference_name="reference_full_seed7"
    evaluated_names=stages+[reference_name]
    query_meta=[]; values={stage:{metric:[] for metric in metrics} for stage in evaluated_names}; sources=[]
    teacher_student={name:{metric:[] for metric in metrics} for name in ["teacher_multimodal","student_pet"]}
    for fold in folds:
        manifest=pd.read_csv(fold_dir/f"fold_{fold}.csv",dtype=str); query=[p for p in manifest.loc[manifest.split.eq("test"),"patient_id"] if labels.get(p) in included]; gallery=[p for p in manifest.loc[manifest.split.eq("train"),"patient_id"] if labels.get(p) in included]
        qlab=np.array([labels[p] for p in query]); glab=np.array([labels[p] for p in gallery]); counts={x:int((glab==x).sum()) for x in included}; total=np.array([counts[x] for x in qlab])
        query_meta += [{"fold":fold,"query_id":p,"query_label":labels[p]} for p in query]
        for stage in stages:
            path=output_root/stage/f"fold_{fold}/embeddings/{stage}_hotspot.npz"; ids,x=load_npz(path); index={p:i for i,p in enumerate(ids)}; missing=[p for p in query+gallery if p not in index]
            if missing: raise SystemExit(f"{stage} fold {fold} missing {missing}")
            order=np.argsort(-(x[[index[p] for p in query]]@x[[index[p] for p in gallery]].T),axis=1,kind="stable")
            mv=metric_values(glab[order[:,:maxk]]==qlab[:,None],total,metrics)
            for metric in metrics: values[stage][metric].append(mv[metric])
            sources.append({"stage":stage,"fold":fold,"path":str(path),"sha256":sha256(path)})
        reference_path=root/str(study["reference_full_model"]).format(fold=fold); ids,x=load_npz(reference_path); index={p:i for i,p in enumerate(ids)}; missing=[p for p in query+gallery if p not in index]
        if missing: raise SystemExit(f"{reference_name} fold {fold} missing {missing}")
        order=np.argsort(-(x[[index[p] for p in query]]@x[[index[p] for p in gallery]].T),axis=1,kind="stable"); mv=metric_values(glab[order[:,:maxk]]==qlab[:,None],total,metrics)
        for metric in metrics: values[reference_name][metric].append(mv[metric])
        sources.append({"stage":reference_name,"fold":fold,"path":str(reference_path),"sha256":sha256(reference_path)})
        droot=output_root/"distillation"/f"fold_{fold}/embeddings"
        for name,filename in [("teacher_multimodal","teacher_multimodal_hotspot.npz"),("student_pet","student_pet_hotspot.npz")]:
            path=droot/filename; ids,x=load_npz(path); index={p:i for i,p in enumerate(ids)}; order=np.argsort(-(x[[index[p] for p in query]]@x[[index[p] for p in gallery]].T),axis=1,kind="stable"); mv=metric_values(glab[order[:,:maxk]]==qlab[:,None],total,metrics)
            for metric in metrics: teacher_student[name][metric].append(mv[metric])

    rng=np.random.default_rng(int(abl["seed"])+3300); nboot=int(abl["bootstrap_replicates"]); nperm=int(abl["paired_permutations"])
    pooled={s:{m:np.concatenate(values[s][m]) for m in metrics} for s in evaluated_names}; rows=[]
    for stage in evaluated_names:
        for metric in metrics:
            v=pooled[stage][metric]; lo,hi=ci(v,nboot,rng); rows.append({"stage":stage,"metric":metric,"n_queries":len(v),"mean":v.mean(),"bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi})
    summary=pd.DataFrame(rows); summary.to_csv(out/"section_3_3_ablation_summary.csv",index=False)

    pair_rows=[]
    for before,after in zip(stages[:-1],stages[1:]):
        for metric in metrics:
            delta=pooled[after][metric]-pooled[before][metric]; lo,hi=ci(delta,nboot,rng); observed=delta.mean(); signs=rng.choice([-1.,1.],size=(nperm,len(delta))); null=(signs*delta).mean(1); p=(1+np.sum(np.abs(null)>=abs(observed)))/(nperm+1)
            pair_rows.append({"before":before,"after":after,"metric":metric,"mean_delta":observed,"bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi,"paired_signflip_p_two_sided":p})
    pairs=pd.DataFrame(pair_rows); pairs["bh_fdr_q"]=bh(pairs["paired_signflip_p_two_sided"]); pairs.to_csv(out/"section_3_3_adjacent_stage_deltas.csv",index=False)

    ts_pooled={s:{m:np.concatenate(teacher_student[s][m]) for m in metrics} for s in teacher_student}; ts_rows=[]
    for metric in metrics:
        t,s=ts_pooled["teacher_multimodal"][metric],ts_pooled["student_pet"][metric]; delta=s-t; lo,hi=ci(delta,nboot,rng); ts_rows += [{"representation":"teacher_multimodal","metric":metric,"mean":t.mean()},{"representation":"student_pet","metric":metric,"mean":s.mean()},{"representation":"student_minus_teacher","metric":metric,"mean":delta.mean(),"bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi}]
    ts=pd.DataFrame(ts_rows); ts.to_csv(out/"section_3_4_teacher_student_performance.csv",index=False)

    eff=[]
    for stage in stages:
        for fold in folds:
            path=output_root/stage/f"fold_{fold}/deployment_efficiency.json"; eff.append(json.loads(path.read_text()))
    efficiency=pd.DataFrame(eff); efficiency.to_csv(out/"section_3_4_deployment_efficiency.csv",index=False)
    pd.DataFrame(sources).to_csv(out/"embedding_provenance.csv",index=False)

    primary=summary[summary.metric.eq("mAP@3")].copy(); primary[["mean","bootstrap_ci95_low","bootstrap_ci95_high"]]=primary[["mean","bootstrap_ci95_low","bootstrap_ci95_high"]].round(4)
    primary_pairs=pairs[pairs.metric.eq("mAP@3")].copy(); primary_pairs[["mean_delta","bootstrap_ci95_low","bootstrap_ci95_high","paired_signflip_p_two_sided","bh_fdr_q"]]=primary_pairs[["mean_delta","bootstrap_ci95_low","bootstrap_ci95_high","paired_signflip_p_two_sided","bh_fdr_q"]].round(4)
    (out/"manuscript_section_3_3.md").write_text("\n".join(["### 3.3 Controlled PET representation ablations","",f"All stages used the locked seed-7 five-fold cohort and {len(query_meta)} pooled Stage III/IV OOF queries. Components were added cumulatively while retaining the same PET architecture, preprocessing, optimiser and evaluation protocol.","","#### mAP@3 by stage","",markdown(primary),"","#### Paired adjacent-stage changes","",markdown(primary_pairs),""]),encoding="utf-8")
    tmap=ts[(ts.metric.eq("mAP@3"))].copy().round(4); eff_summary=efficiency.groupby("stage",as_index=False).agg(deployed_parameters=("deployed_parameters","median"),deployed_checkpoint_bytes=("deployed_checkpoint_bytes","median"),deployed_pet_latency_ms_batch1=("deployed_pet_latency_ms_batch1","median"),teacher_multimodal_latency_ms_batch1=("teacher_multimodal_latency_ms_batch1","median"))
    (out/"manuscript_section_3_4.md").write_text("\n".join(["### 3.4 Teacher versus student and deployment efficiency","","The multimodal teacher was evaluated as an H&E-assisted performance ceiling, whereas the deployed student consumed PET only. Teacher timing excludes upstream H&E feature extraction and is therefore a lower-bound estimate.","","#### Teacher/student mAP@3","",markdown(tmap),"","#### Median fold-level efficiency","",markdown(eff_summary.round(3)),""]),encoding="utf-8")
    protocol={"study_id":study["id"],"seed":abl["seed"],"stages":stages,"fold_manifest_sha256":study["expected_fold_sha256"],"n_oof_queries":len(query_meta),"legacy_alias_groups":legacy_alias,"sources":sources}
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    print(f"Wrote Sections 3.3/3.4 evaluation to {out}")


if __name__=="__main__": main()
