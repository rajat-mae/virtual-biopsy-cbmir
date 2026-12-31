"""Shared H&E, image and locked-partition input utilities."""
from __future__ import annotations

import argparse, json, random, re

from pathlib import Path

from typing import Any

import numpy as np

import pandas as pd

LABEL_KEYS = ["phenotype_label","phenotype","label","label_name","class_name","predicted_label","pred_label","cluster_label","cluster","subtype","tile_label","hne_label","hotspot_label","pseudo_label"]

EMBED_KEYS = ["embedding","features","feature","feat","vector","z"]

def read_csv(path):
    for enc in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError: pass
    return pd.read_csv(path)

def numeric_key(x: Any) -> str:
    m = re.findall(r"\d+", str(x)); return str(int(m[-1])) if m else ""

def norm_label(x: Any) -> str:
    s = str(x).strip().replace("_"," ").replace("-"," ")
    return re.sub(r"\s+", " ", s).lower()

def map_label(raw: Any, names: list[str]):
    if raw is None: return None
    try:
        if isinstance(raw, (int, np.integer)) or str(raw).strip().isdigit():
            i = int(raw)
            if 0 <= i < len(names): return names[i]
            if 1 <= i <= len(names): return names[i-1]
    except Exception: pass
    rn = norm_label(raw); lookup = {norm_label(n): n for n in names}
    if rn in lookup: return lookup[rn]
    for k,v in lookup.items():
        if rn in k or k in rn: return v
    aliases = {"aggressive":"Tumour Aggressiveness", "aggressiveness":"Tumour Aggressiveness", "instability":"Tumour Instability", "unstable":"Tumour Instability", "suppression":"Tumour Suppression", "suppressive":"Tumour Suppression"}
    return aliases.get(rn) if aliases.get(rn) in names else None

def find_json(folder: Path, pid: str):
    nk = numeric_key(pid)
    candidates = [folder/f"{pid}_tile_embeddings.json", folder/f"{pid}.json"]
    if nk:
        prefix = re.sub(r"\d+$", "", str(pid))
        candidates += [folder/f"{nk}_tile_embeddings.json", folder/f"{int(nk):03d}_tile_embeddings.json", folder/f"{prefix}{int(nk):03d}_tile_embeddings.json", folder/f"{prefix}{nk}_tile_embeddings.json"]
    for p in candidates:
        if p.exists(): return p
    if nk:
        for p in sorted(folder.glob("*.json")):
            if numeric_key(p.name) == nk: return p
    return None

def json_records(obj):
    if isinstance(obj, list): return obj
    if not isinstance(obj, dict): return []
    for key in ["tiles","records","embeddings","data","items","patches"]:
        if key in obj:
            it = obj[key]
            return list(it.values()) if isinstance(it, dict) else it if isinstance(it, list) else []
    vals = list(obj.values())
    return vals if vals and all(isinstance(v, dict) for v in vals) else []

def get_emb(rec):
    if isinstance(rec, dict):
        for k in EMBED_KEYS:
            if k in rec:
                try:
                    a = np.asarray(rec[k], dtype=np.float32)
                    if a.ndim == 1 and a.size > 3: return a
                except Exception: pass
    elif isinstance(rec, (list, tuple)):
        try:
            a = np.asarray(rec, dtype=np.float32)
            if a.ndim == 1 and a.size > 3: return a
        except Exception: pass
    return None

def get_label(rec):
    if not isinstance(rec, dict): return None
    for k in LABEL_KEYS:
        if k in rec and rec[k] is not None and str(rec[k]).strip() != "": return rec[k]
    for k in ["labels","label_probs","phenotype_probs","class_probs","probabilities"]:
        if k in rec and isinstance(rec[k], dict) and rec[k]:
            return max(rec[k].items(), key=lambda kv: float(kv[1]))[0]
    return None

def load_hne(folder: Path, pids: list[str], names: list[str], max_patches: int, smoothing: float):
    rng = np.random.default_rng(42); out = {}; audit=[]; K=len(names)
    for pid in pids:
        p = find_json(folder, pid); row={"patient_id":pid, "json_path":str(p) if p else ""}
        if p is None:
            row["status"]="missing_json"; audit.append(row); continue
        try:
            recs = json_records(json.loads(p.read_text(encoding="utf-8")))
            xs=[]; ys=[]; unk=0
            for r in recs:
                e = get_emb(r); lab = map_label(get_label(r), names)
                if e is None: continue
                if lab is None: unk += 1; continue
                xs.append(e); ys.append(names.index(lab))
            if not xs:
                row.update(status="missing_labelled_patch_embeddings", n_records=len(recs), n_unknown_labels=unk); audit.append(row); continue
            dim = int(pd.Series([x.size for x in xs]).value_counts().index[0])
            keep = [i for i,x in enumerate(xs) if x.size == dim]
            X = np.stack([xs[i] for i in keep]).astype(np.float32); y = np.asarray([ys[i] for i in keep], dtype=np.int64)
            empirical_counts=np.bincount(y,minlength=K).astype(np.float32)
            empirical_dist=(empirical_counts+smoothing)/(empirical_counts.sum()+K*smoothing)
            if len(y) > max_patches:
                chosen=[]; per=max(1, max_patches//K)
                for k in range(K):
                    idx=np.where(y==k)[0]
                    if idx.size: chosen += rng.choice(idx, size=min(per, idx.size), replace=False).tolist()
                rest=[i for i in range(len(y)) if i not in set(chosen)]
                if len(chosen)<max_patches and rest:
                    chosen += rng.choice(rest, size=min(max_patches-len(chosen), len(rest)), replace=False).tolist()
                chosen=np.asarray(chosen[:max_patches]); X=X[chosen]; y=y[chosen]
            counts=np.bincount(y, minlength=K).astype(np.float32); dist=counts+smoothing; dist=dist/dist.sum()
            out[pid] = {"mean":X.mean(0).astype(np.float32), "patches":X, "labels":y,
                        "dist":dist.astype(np.float32),"empirical_dist":empirical_dist.astype(np.float32)}
            row.update(status="ok", n_labelled_patches=int(len(y)), n_unknown_labels=int(unk), embedding_dim=int(dim))
            for i,n in enumerate(names): row[f"label_count__{n}"]=int(counts[i]); row[f"label_fraction__{n}"]=float(dist[i])
            audit.append(row)
        except Exception as exc:
            row["status"] = f"failed:{type(exc).__name__}:{exc}"; audit.append(row)
    return out, pd.DataFrame(audit)

def load_nii(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

def standardize_pet(x, mask):
    vals=x[mask>0]
    if vals.size==0: vals=x[np.isfinite(x)]
    if vals.size==0: return np.zeros_like(x,dtype=np.float32)
    med=float(np.nanmedian(vals)); q1,q3=np.nanpercentile(vals,[25,75]); scale=max(float(q3-q1),1e-6)
    return np.clip((x-med)/scale, -5, 8).astype(np.float32)

def split_ids(cv, fold):
    col="patient_id" if "patient_id" in cv.columns else "pid"; cv=cv.copy(); cv[col]=cv[col].astype(str).str.strip()
    if "split" in cv.columns:
        f=cv["fold"].astype(int)==int(fold); s=cv["split"].astype(str).str.lower()
        tr=set(cv[f&s.isin(["train","training"])][col]); va=set(cv[f&s.isin(["val","valid","validation"])][col]); te=set(cv[f&s.isin(["test","heldout","held_out","held-out"])][col])
        if not va: va=set(te)
        return tr,va,te
    te=set(cv[cv["fold"].astype(int)==int(fold)][col]); allp=set(cv[col]); return allp-te,te,te

def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
