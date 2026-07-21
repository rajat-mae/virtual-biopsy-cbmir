#!/usr/bin/env python3
"""Post-hoc phenotype and survival correlation for B2_DINO_UNSUP prototypes.

This script does not assume unsupervised prototypes correspond to H&E phenotype
classes. It tests:
  1) correlation between each unsupervised PET prototype fraction and H&E phenotype fractions
  2) correlation between each unsupervised PET prototype fraction and survival
"""

from __future__ import annotations
import argparse, json, re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ID_COLS = ["patient_id", "pid", "Patient_ID", "PatientID", "case_id"]
LABEL_KEYS = ["phenotype_label","phenotype","label","label_name","class_name","predicted_label","pred_label","cluster_label","cluster","subtype","tile_label","hne_label","hotspot_label","pseudo_label"]
SURV_COLS = ["Overall_Survival","Overall survival","Overall_Survival_months","Overall survival months","OS","OS_months","Survival_months","survival_months","Survival","survival"]

def read_csv(path):
    for enc in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError: pass
    return pd.read_csv(path)
def first(df,names):
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low: return low[n.lower()]
    return None
def nkey(x):
    m=re.findall(r"\d+",str(x)); return str(int(m[-1])) if m else ""
def canon(x):
    k=nkey(x); return "N"+k if k else "S"+str(x).strip().lower()
def numeric(s):
    x=pd.to_numeric(s, errors="coerce")
    if x.notna().sum(): return x
    return pd.to_numeric(s.astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce")
def normlab(x):
    return re.sub(r"\s+"," ",str(x).replace("_"," ").replace("-"," ").strip().lower())
def map_label(raw, label_names):
    if raw is None: return None
    rn=normlab(raw); maps={normlab(x):x for x in label_names}
    if rn in maps: return maps[rn]
    for k,v in maps.items():
        if rn in k or k in rn: return v
    aliases={"aggressive":"Tumour Aggressiveness","aggressiveness":"Tumour Aggressiveness","instability":"Tumour Instability","unstable":"Tumour Instability","suppression":"Tumour Suppression","suppressive":"Tumour Suppression"}
    return aliases.get(rn, None)
def find_json(hne_dir, pid):
    nk=nkey(pid); c=[hne_dir/f"{pid}_tile_embeddings.json", hne_dir/f"{pid}.json"]
    if nk: c += [hne_dir/f"{nk}_tile_embeddings.json", hne_dir/f"{int(nk):03d}_tile_embeddings.json", hne_dir/f"SOG{int(nk):03d}_tile_embeddings.json", hne_dir/f"SOG{nk}_tile_embeddings.json"]
    for p in c:
        if p.exists(): return p
    if nk:
        for p in sorted(hne_dir.glob("*.json")):
            if nkey(p.name)==nk: return p
    return None
def records(obj):
    if isinstance(obj,list): return obj
    if not isinstance(obj,dict): return []
    for key in ["tiles","records","embeddings","data","items","patches"]:
        if key in obj:
            v=obj[key]
            if isinstance(v,dict): return list(v.values())
            if isinstance(v,list): return v
    vals=list(obj.values())
    return vals if vals and all(isinstance(v,dict) for v in vals) else []
def get_label(rec):
    if not isinstance(rec,dict): return None
    for k in LABEL_KEYS:
        if k in rec and str(rec[k]).strip()!="": return rec[k]
    return None
def hne_fractions(hne_dir, pids, labels):
    rows=[]; audit=[]
    for pid in pids:
        p=find_json(hne_dir, pid); counts={lab:0 for lab in labels}; total=0
        if not p: audit.append({"patient_id":pid,"status":"missing_json"}); continue
        try:
            obj=json.loads(p.read_text(encoding="utf-8"))
            for rec in records(obj):
                lab=map_label(get_label(rec), labels)
                if lab is not None:
                    counts[lab]+=1; total+=1
            if total==0: audit.append({"patient_id":pid,"status":"no_labels"}); continue
            row={"patient_id":pid,"__canon":canon(pid),"n_hne_labelled":total}
            for lab in labels: row[f"hne_fraction__{lab}"]=counts[lab]/total
            rows.append(row); audit.append({"patient_id":pid,"status":"ok","n_hne_labelled":total})
        except Exception as e:
            audit.append({"patient_id":pid,"status":f"failed:{type(e).__name__}:{e}"})
    return pd.DataFrame(rows), pd.DataFrame(audit)
def corr(x,y):
    ok=x.notna()&y.notna()
    if ok.sum()<3 or x[ok].nunique()<2 or y[ok].nunique()<2:
        return np.nan, np.nan, int(ok.sum())
    try:
        from scipy import stats
        r=stats.spearmanr(x[ok], y[ok])
        return float(r.statistic), float(r.pvalue), int(ok.sum())
    except Exception:
        return float(x[ok].corr(y[ok], method="spearman")), np.nan, int(ok.sum())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--study-tag", required=True)
    ap.add_argument("--clinical-csv", required=True)
    ap.add_argument("--cv-manifest-csv", required=True)
    ap.add_argument("--hne-dir", required=True)
    ap.add_argument("--hotspot-root", default="")
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--hne-label-names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    ap.add_argument("--survival-col", default="auto")
    ap.add_argument("--out-dir", required=True)
    a=ap.parse_args()
    out=Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    labels=[x.strip() for x in a.hne_label_names.split(",") if x.strip()]
    root=Path(a.hotspot_root or f"results/{a.study_tag}/internal_cv_b2_dino_unsup")
    frames=[]
    for fold in [int(x) for x in a.folds.split(",") if x.strip()]:
        p=root/f"fold_{fold}/hotspots/b2_dino_unsup_hotspot_assignments.csv"
        if p.exists(): frames.append(read_csv(p))
    if not frames: raise SystemExit(f"[FAIL] No b2_dino_unsup_hotspot_assignments.csv found under {root}")
    hs=pd.concat(frames, ignore_index=True)
    wide=hs.pivot_table(index=["patient_id","fold","split"], columns="prototype_id", values="prototype_mass_fraction", aggfunc="first").reset_index()
    wide.columns=[f"proto_fraction__{c}" if isinstance(c,int) or str(c).isdigit() else c for c in wide.columns]
    wide["__canon"]=wide["patient_id"].map(canon)
    hne,ha=hne_fractions(Path(a.hne_dir), sorted(wide["patient_id"].astype(str).unique()), labels)
    ha.to_csv(out/"hne_label_fraction_audit.csv", index=False)
    clinical=read_csv(a.clinical_csv); cpid=first(clinical, ID_COLS)
    clinical["__canon"]=clinical[cpid].map(canon)
    surv=first(clinical, SURV_COLS) if a.survival_col=="auto" else a.survival_col
    if surv in clinical.columns:
        clinical["survival_numeric"]=numeric(clinical[surv])
    else:
        clinical["survival_numeric"]=np.nan
    merged=wide.merge(hne,on="__canon",how="left",suffixes=("","_hne")).merge(clinical.drop_duplicates("__canon"),on="__canon",how="left",suffixes=("","_clinical"))
    merged.to_csv(out/"b2_dino_unsup_prototype_hne_survival_patient_table.csv", index=False)
    rows=[]
    proto_cols=[c for c in merged.columns if c.startswith("proto_fraction__")]
    hne_cols=[c for c in merged.columns if c.startswith("hne_fraction__")]
    for split,d in merged.groupby("split"):
        for pc in proto_cols:
            for hc in hne_cols:
                r,pv,n=corr(pd.to_numeric(d[pc],errors="coerce"), pd.to_numeric(d[hc],errors="coerce"))
                rows.append({"split":split,"prototype":pc.replace("proto_fraction__",""),"target":hc.replace("hne_fraction__",""),"spearman_r":r,"p_value":pv,"n":n,"analysis":"prototype_vs_hne_fraction"})
            r,pv,n=corr(pd.to_numeric(d[pc],errors="coerce"), pd.to_numeric(d["survival_numeric"],errors="coerce"))
            rows.append({"split":split,"prototype":pc.replace("proto_fraction__",""),"target":"survival_numeric","spearman_r":r,"p_value":pv,"n":n,"analysis":"prototype_vs_survival"})
    res=pd.DataFrame(rows)
    res.to_csv(out/"b2_dino_unsup_phenotype_survival_correlations.csv", index=False)
    # simple heatmap-like CSV mapping by maximum absolute H&E correlation in train
    train=res[(res["split"].astype(str).eq("train")) & (res["analysis"].eq("prototype_vs_hne_fraction"))].copy()
    mapping=train.sort_values("spearman_r", ascending=False).groupby("prototype").head(1)
    mapping.to_csv(out/"posthoc_prototype_hne_mapping_train.csv", index=False)
    print("[OK] wrote", out)
if __name__=="__main__":
    main()
