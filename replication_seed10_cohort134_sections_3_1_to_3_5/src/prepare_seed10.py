#!/usr/bin/env python3
"""Prepare balanced seed-10 outer folds for the strict 134-patient cohort."""
from __future__ import annotations
import argparse, hashlib, json, re, shutil
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

MISSING="__MISSING__"

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def resolve(root,value):
    p=Path(value).expanduser()
    return p if p.is_absolute() else root/p

def copy_if_different(source,target):
    source,target=Path(source),Path(target)
    if source.resolve()!=target.resolve(): shutil.copy2(source,target)

def clean(series):
    x=series.astype("string").str.strip()
    return x.mask(x.isna()|x.eq("")|x.str.lower().eq("nan"),MISSING)

def score(reference,selected,clinical,weights):
    value=0.0
    for variable,weight in weights.items():
        a=clean(clinical.loc[reference,variable]); b=clean(clinical.loc[selected,variable])
        pa=a.value_counts(normalize=True); pb=b.value_counts(normalize=True)
        value += float(weight)*sum(abs(float(pb.get(level,0))-float(pa.get(level,0))) for level in sorted(a.unique()))
    return value

def choose_outer(ids,labels,clinical,weights,seed,candidates,nfold):
    best=None
    for offset in range(candidates):
        rs=seed*100000+offset
        splitter=StratifiedKFold(n_splits=nfold,shuffle=True,random_state=rs)
        folds=[(a.copy(),b.copy()) for a,b in splitter.split(ids,labels)]
        value=sum(score(ids,ids[test],clinical,weights) for _,test in folds)
        tie=tuple(tuple(sorted(ids[test])) for _,test in folds)
        item=(value,tie,rs,folds)
        if best is None or item[:2]<best[:2]: best=item
    return best[3],float(best[0]),int(best[2])

def choose_val(ids,labels,clinical,weights,seed,candidates,size):
    splitter=StratifiedShuffleSplit(n_splits=candidates,test_size=size,random_state=seed)
    best=None
    for train,val in splitter.split(ids,labels):
        item=(score(ids,ids[val],clinical,weights),tuple(sorted(ids[val])),train.copy(),val.copy())
        if best is None or item[:2]<best[:2]: best=item
    return best[2],best[3],float(best[0])

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True,type=Path);ap.add_argument("--force",action="store_true");args=ap.parse_args()
    args.config=args.config.expanduser().resolve();cfg=yaml.safe_load(args.config.read_text());study,src=cfg["study"],cfg["sources"]
    repo=Path(__file__).resolve().parents[2];root=Path(study["project_root"]).expanduser();root=root if root.is_absolute() else (repo/root).resolve();run=Path(study["run_dir"]).expanduser();run=run if run.is_absolute() else (root/run).resolve()
    for name in ["folds","nested_cv","inputs","model_inputs","configs","logs","analysis/section_3_1","model_outputs","figures","code_snapshot","environment"]:
        (run/name).mkdir(parents=True,exist_ok=True)
    clinical_path=resolve(root,src["clinical_csv"]); clinical=pd.read_csv(clinical_path,dtype=str)
    clinical["patient_id"]=clinical.patient_id.astype(str).str.strip()
    if clinical.patient_id.duplicated().any(): raise SystemExit("Duplicate clinical IDs")
    clinical=clinical.set_index("patient_id")
    if len(clinical)!=int(study["expected_patients"]): raise SystemExit(f"Expected 134 patients, found {len(clinical)}")
    ids=np.asarray(sorted(clinical.index)); labels=clean(clinical.loc[ids,"Clinical_Stage"]).to_numpy()
    required=set(cfg["split_balance"])|set(cfg["analysis"]["categorical_endpoints"])|set(cfg["analysis"]["continuous_endpoints"])
    missing=sorted(required-set(clinical.columns))
    if missing: raise SystemExit(f"Missing clinical fields: {missing}")
    volume_path=resolve(root,src["volume_manifest"]); volume=pd.read_csv(volume_path,dtype=str)
    valid=set(volume.loc[volume.status.eq("ok"),"patient_id"].astype(str))
    if valid!=set(ids): raise SystemExit(f"Volume mismatch missing={sorted(set(ids)-valid)} extra={sorted(valid-set(ids))}")
    hne=resolve(root,src["hne_dir"]); hne_files={}; alias_rows=[]
    all_hne=sorted(hne.glob("*_tile_embeddings*.json"))
    def numeric_id(value):
        match=re.search(r"(\d+)",str(value))
        return int(match.group(1)) if match else None
    for pid in ids:
        matches=sorted(hne.glob(f"{pid}_tile_embeddings*.json"))
        resolution="exact"
        if not matches:
            key=numeric_id(pid)
            matches=[path for path in all_hne if numeric_id(path.name)==key]
            resolution="numeric_unique"
        subjects={path.name.split("_tile_embeddings",1)[0] for path in matches}
        if len(subjects)!=1: raise SystemExit(f"Missing or ambiguous H&E alias for {pid}: {matches}")
        hne_files[pid]=matches[0]
        alias_rows.append({"patient_id":pid,"hne_file":str(matches[0]),"hne_subject":next(iter(subjects)),"resolution":resolution,"candidate_files":len(matches)})
    pd.DataFrame(alias_rows).to_csv(run/"analysis/section_3_1/hne_alias_audit.csv",index=False)
    copy_if_different(clinical_path,run/"inputs/clinical_labels_134.csv")
    copy_if_different(resolve(root,src["source_manifest"]),run/"inputs/source_manifest_134.csv")
    copy_if_different(volume_path,run/"model_inputs/b3i_volume_manifest.csv")
    weights={str(k):float(v) for k,v in cfg["split_balance"].items()}; nc=int(study["split_balance_candidates"])
    folds,outer_score,split_seed=choose_outer(ids,labels,clinical,weights,int(study["seed"]),nc,int(study["n_folds"]))
    hashes={};long=[];balance=[];test_counts=Counter();val_scores={}
    for fold,(remain_index,test_index) in enumerate(folds,1):
        remain=ids[remain_index]; remain_labels=labels[remain_index]
        train_local,val_local,val_score=choose_val(remain,remain_labels,clinical,weights,int(study["seed"])*1000+fold,nc,int(study["validation_patients_per_fold"]))
        groups={"train":sorted(remain[train_local]),"val":sorted(remain[val_local]),"test":sorted(ids[test_index])};val_scores[str(fold)]=val_score
        frame=pd.DataFrame([{"patient_id":pid,"split":part} for part in ["test","val","train"] for pid in groups[part]])
        path=run/f"folds/fold_{fold}.csv"
        if path.exists() and not args.force and not pd.read_csv(path,dtype=str).equals(frame): raise SystemExit(f"Locked split differs: {path}; pass --force")
        frame.to_csv(path,index=False);hashes[str(fold)]=sha256(path)
        for row in frame.itertuples(index=False):
            long.append({"patient_id":row.patient_id,"fold":fold,"split":row.split})
            if row.split=="test": test_counts[row.patient_id]+=1
        for variable in weights:
            cohort=clean(clinical.loc[ids,variable]);cc=cohort.value_counts()
            for part,pids in groups.items():
                values=clean(clinical.loc[pids,variable]);counts=values.value_counts()
                for level in sorted(cc.index):
                    balance.append({"fold":fold,"split":part,"variable":variable,"level":level,"n":int(counts.get(level,0)),"split_n":len(pids),"proportion":float(counts.get(level,0)/len(pids)),"cohort_proportion":float(cc[level]/len(ids))})
    if set(test_counts)!=set(ids) or set(test_counts.values())!={1}: raise SystemExit("Outer-test-once audit failed")
    pd.DataFrame(long).to_csv(run/"folds/cv_manifest_long.csv",index=False)
    pd.DataFrame(balance).to_csv(run/"folds/clinical_balance_audit.csv",index=False)
    lock={"study":study["id"],"seed":int(study["seed"]),"n_patients":len(ids),"n_folds":int(study["n_folds"]),"algorithm":"multivariable-balance selection over stage-stratified candidates","candidate_partitions":nc,"selected_outer_random_state":split_seed,"outer_balance_score":outer_score,"validation_balance_scores":val_scores,"balance_variables_and_weights":weights,"fold_sha256":hashes,"each_patient_outer_test_once":True}
    (run/"folds/fold_lock.json").write_text(json.dumps(lock,indent=2)+"\n")
    aliases={"tumour aggressiveness":"Tumour Aggressiveness","tumor aggressiveness":"Tumour Aggressiveness","tumour instability":"Tumour Instability","tumor instability":"Tumour Instability","tumour suppression":"Tumour Suppression","tumor suppression":"Tumour Suppression"}
    excluded={x.lower() for x in cfg["phenotypes"]["excluded"]};prows=[];unknown=Counter()
    for pid,path in hne_files.items():
        counts=Counter()
        for record in json.loads(path.read_text()):
            raw=str(record.get("label","")).strip();key=raw.lower()
            if key in aliases: counts[aliases[key]]+=1
            elif key in excluded: counts["EXCLUDED::"+raw]+=1
            else: unknown[raw or "<MISSING>"]+=1
        for label,count in counts.items(): prows.append({"patient_id":pid,"label":label,"tile_count":count,"modelled":not label.startswith("EXCLUDED::")})
    if unknown: raise SystemExit(f"Unknown H&E labels: {dict(unknown)}")
    pd.DataFrame(prows).to_csv(run/"analysis/section_3_1/phenotype_distribution.csv",index=False)
    pd.DataFrame([{"check":"patient_count","status":"PASS","observed":len(ids),"expected":134},{"check":"volume_coverage","status":"PASS","observed":len(valid),"expected":134},{"check":"hne_coverage","status":"PASS","observed":len(hne_files),"expected":134},{"check":"outer_test_once","status":"PASS","observed":len(test_counts),"expected":134},{"check":"excluded_phenotypes","status":"PASS","observed":"|".join(cfg["phenotypes"]["excluded"]),"expected":"excluded"}]).to_csv(run/"analysis/section_3_1/leakage_modality_audit.csv",index=False)
    report=["# Seed-10 cohort, provenance and leakage audit","",f"- Patients: **{len(ids)}**",f"- Outer folds: **{study['n_folds']}**","- Every patient is an outer-test query exactly once.","- Nested tuning is restricted to outer training patients.","- Stage is primary; treatment, sex, event, survival and survival months are exploratory.","- Tumour Microenvironment and Tumour Adaptation are excluded."]
    (run/"analysis/section_3_1/section_3_1_report.md").write_text("\n".join(report)+"\n")
    for source in sorted(Path(__file__).parent.glob("*.py")): shutil.copy2(source,run/"code_snapshot"/source.name)
    shared=root/"scripts/implicit_b3/build_b3i_volume_manifest.py"
    if shared.exists(): shutil.copy2(shared,run/"code_snapshot"/shared.name)
    shutil.copy2(args.config,run/"code_snapshot/seed10.yaml");shutil.copy2(args.config.with_name("nested_search.yaml"),run/"code_snapshot/nested_search.yaml")
    print(pd.DataFrame(balance).groupby(["fold","split"]).split_n.first().to_string());print(f"[PASS] prepared {run}")
if __name__=="__main__": main()
