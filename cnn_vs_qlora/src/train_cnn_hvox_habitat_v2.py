#!/usr/bin/env python3
"""Habitat-v2 CNN-HVox: phenotype-anchored PET habitat characterisation.

Adds weak spatial supervision using labelled H&E patches and PET feature-grid
locations. H&E patch labels are transported to PET feature-grid locations using
entropic optimal transport, creating pseudo voxel-level phenotype targets.

The CNN feature grid has deterministic correspondence to the resized PET
tumour crop.  Unlike the first spatial CNN-HVox implementation, local PET and
H&E patch features are trained against the same labelled phenotype anchors;
the detached OT plan therefore supervises a semantically trained local space.
Quantitative log-PET is retained as a second channel using outer-training-only
normalisation.  Spatial/H&E validation selects the model; retrieval and
clinical labels remain locked post-selection tests.

This remains patient-level weak supervision, not PET-H&E registration.
"""
from __future__ import annotations

import argparse, copy, json, random, re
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

def standardize_pet_ssl(x):
    """Match the whole-volume Z-score used to pretrain the PET-SSL encoder."""
    finite=np.isfinite(x)
    if not finite.any(): return np.zeros_like(x,dtype=np.float32)
    mean=float(x[finite].mean(dtype=np.float64))
    std=float(x[finite].std(dtype=np.float64))
    if not np.isfinite(std) or std<=1e-8: return np.zeros_like(x,dtype=np.float32)
    out=np.zeros_like(x,dtype=np.float32)
    out[finite]=(x[finite]-mean)/std
    return out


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


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--volume_manifest_csv", required=True); ap.add_argument("--cv_manifest_csv", required=True); ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--hne_label_names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    ap.add_argument("--label_smoothing", type=float, default=0.05); ap.add_argument("--max_hne_patches", type=int, default=256); ap.add_argument("--max_pet_locations_ot", type=int, default=1024)
    ap.add_argument("--ot_epsilon", type=float, default=0.07); ap.add_argument("--ot_iters", type=int, default=40); ap.add_argument("--teacher_ot_weight", type=float, default=0.75); ap.add_argument("--student_ot_weight", type=float, default=1.0)
    ap.add_argument("--assignment_method",choices=["nearest","softmax","sinkhorn"],default="sinkhorn")
    ap.add_argument("--marginal_scheme",choices=["uniform","empirical_frequency","phenotype_balanced"],default="uniform")
    ap.add_argument("--assignment_temperature",type=float,default=0.07)
    ap.add_argument("--ot_tolerance",type=float,default=1e-4)
    ap.add_argument("--ot_check_every",type=int,default=5)
    ap.add_argument("--condition_name",default="locked")
    ap.add_argument("--exclude_test_patients",action="store_true",
                    help="Do not load or export test patients during inner hyperparameter search.")
    ap.add_argument("--fixed_shape", default="64,64,64"); ap.add_argument("--bbox_margin", type=int, default=8); ap.add_argument("--mask_axis_order", choices=["zyx","xyz"], default="zyx"); ap.add_argument("--tumour_label", type=int, default=1)
    ap.add_argument("--teacher_epochs", type=int, default=60); ap.add_argument("--student_epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12); ap.add_argument("--batch_size", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=8); ap.add_argument("--projection_dim", type=int, default=128); ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--hotspot_pooling_temperature", type=float, default=0.50, help="Temperature for selective hotspot-token pooling; lower values make hotspot pooling sharper.")
    ap.add_argument("--hotspot_confidence_weight", type=float, default=1.0, help="Weight applied to prototype-assignment confidence when computing hotspot-token scores.")
    ap.add_argument("--teacher_label_weight", type=float, default=1.0); ap.add_argument("--student_label_weight", type=float, default=1.0); ap.add_argument("--distill_embedding_weight", type=float, default=1.0); ap.add_argument("--distill_proto_weight", type=float, default=0.5); ap.add_argument("--student_hne_contrastive_weight", type=float, default=0.20)
    ap.add_argument("--diversity_weight", type=float, default=0.03); ap.add_argument("--sparsity_weight", type=float, default=0.01); ap.add_argument("--teacher_fusion_weight", type=float, default=0.5)
    ap.add_argument("--class_balance_weight", type=float, default=0.0,
                    help="Weight for macro-averaged PET/H&E phenotype-composition agreement.")
    ap.add_argument("--class_presence_weight", type=float, default=0.0,
                    help="Weight for supported-phenotype soft-winner coverage on the PET grid.")
    ap.add_argument("--class_presence_threshold", type=float, default=0.10,
                    help="H&E fraction above which a phenotype must receive PET spatial support.")
    ap.add_argument("--minimum_winner_fraction", type=float, default=0.05,
                    help="Minimum differentiable PET winner fraction for every supported phenotype.")
    ap.add_argument("--winner_target_ratio", type=float, default=0.25,
                    help="Also require this fraction of the H&E phenotype fraction as PET winner mass.")
    ap.add_argument("--soft_winner_temperature", type=float, default=0.10,
                    help="Temperature for differentiable approximation to voxelwise argmax assignment.")
    ap.add_argument("--anchor_temperature",type=float,default=0.10)
    ap.add_argument("--hne_patch_anchor_weight",type=float,default=1.0,
                    help="Class-weighted labelled H&E patch-to-anchor loss.")
    ap.add_argument("--pet_anchor_weight",type=float,default=1.0,
                    help="PET phenotype mean-to-anchor alignment loss.")
    ap.add_argument("--cross_modal_local_weight",type=float,default=1.0,
                    help="PET phenotype mean-to-H&E phenotype mean alignment loss.")
    # Habitat-v3 options. Defaults are zero/disabled so archived habitat-v2
    # commands remain numerically unchanged.
    ap.add_argument("--composition_jsd_weight",type=float,default=0.0,
                    help="Patient-level Jensen-Shannon phenotype-composition agreement.")
    ap.add_argument("--moment_mean_weight",type=float,default=0.0,
                    help="Minibatch PET/H&E phenotype-mean matching weight.")
    ap.add_argument("--moment_variance_weight",type=float,default=0.0,
                    help="Inter-patient log-variance matching weight.")
    ap.add_argument("--patient_hne_contrastive_weight",type=float,default=1.0)
    ap.add_argument("--hard_negative_weight",type=float,default=0.0,
                    help="Additional pressure from PET-burden-matched negative patients.")
    ap.add_argument("--hard_negative_temperature",type=float,default=0.50)
    ap.add_argument("--multiscale_fusion",action=argparse.BooleanOptionalAction,default=False,
                    help="Fuse stride-2 boundary features into the stride-4 phenotype grid.")
    ap.add_argument("--quantitative_pet_channel",action=argparse.BooleanOptionalAction,default=True,
                    help="Use robust PET plus train-fold-standardised log1p raw PET channels.")
    ap.add_argument("--shuffle_hne_within_split",action="store_true",
                    help="Negative control: deterministically permute patient H&E within train/val/test separately.")
    ap.add_argument("--spatial_tv_weight", type=float, default=0.10,
                    help="Weight for PET-boundary-aware phenotype total variation.")
    ap.add_argument("--spatial_edge_sigma", type=float, default=0.50,
                    help="Scale for exp(-absolute PET intensity difference/sigma).")
    ap.add_argument("--spatial_neighbourhood", choices=["6","18","26"], default="6")
    ap.add_argument("--repeat_seeds", type=int, default=1); ap.add_argument("--ensemble_repeats",action="store_true",help="Average locked repeat predictions; repeats remain one patient-level result."); ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--print_every", type=int, default=1)
    ap.add_argument("--checkpoint_auxiliary_losses",action=argparse.BooleanOptionalAction,default=False,
                    help="Include configured composition-coverage and patient-H&E losses in validation checkpoint selection. Off preserves V2/V3 behaviour.")
    ap.add_argument("--backbone_mode",choices=["scratch_cnn","pet_ssl"],default="scratch_cnn")
    ap.add_argument("--ssl_checkpoint",default="",
                    help="Fold-locked PET-SSL best.pt; required when backbone_mode=pet_ssl.")
    ap.add_argument("--ssl_base_channels",type=int,default=16)
    ap.add_argument("--ssl_embedding_dim",type=int,default=256)
    ap.add_argument("--ssl_frozen_epochs",type=int,default=15,
                    help="Initial head-only epochs before unfreezing the final SSL block.")
    ap.add_argument("--ssl_backbone_lr",type=float,default=1e-5,
                    help="Learning rate applied only to the final SSL convolutional block.")
    ap.add_argument("--ssl_feature_distill_weight",type=float,default=1.0,
                    help="Cosine distillation weight preserving the original SSL global embedding.")
    ap.add_argument("--ssl_last_block_start",type=int,default=18,
                    help="First Sequential body module belonging to the final SSL block.")
    ap.add_argument("--strict_ablation_stage",choices=["none","pet_only","hne_alignment","soft_assignment","ot"],default="none",
                    help=("Cumulative locked Habitat-v2 component ablation. The default 'none' preserves the "
                          "published locked-v2 trainer exactly. Strict stages add PET/H&E supervision in the "
                          "order PET consistency, patient H&E alignment, soft local phenotype assignment, "
                          "and Sinkhorn OT; teacher-to-student distillation is disabled."))
    ap.add_argument("--pet_ssl_weight",type=float,default=1.0,
                    help="PET two-view contrastive weight used only by strict_ablation_stage runs.")
    args=ap.parse_args()
    strict_stage_order={"none":-1,"pet_only":0,"hne_alignment":1,"soft_assignment":2,"ot":3}
    strict_rank=strict_stage_order[args.strict_ablation_stage]
    strict_ablation=strict_rank>=0
    strict_use_alignment=strict_rank>=1
    strict_use_soft=strict_rank>=2
    strict_use_ot=strict_rank>=3
    if args.strict_ablation_stage=="soft_assignment" and args.assignment_method!="softmax":
        raise SystemExit("strict soft_assignment requires --assignment_method softmax")
    if args.strict_ablation_stage=="ot" and args.assignment_method!="sinkhorn":
        raise SystemExit("strict ot requires --assignment_method sinkhorn")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    seed_all(args.seed); device=torch.device(args.device if args.device=="cpu" or torch.cuda.is_available() else "cpu")
    fixed=tuple(int(x) for x in args.fixed_shape.split(",")); names=[x.strip() for x in args.hne_label_names.split(",") if x.strip()]; K=len(names)
    if K!=3: raise SystemExit(f"[FAIL] expected 3 labels, got {K}: {names}")
    if args.backbone_mode=="pet_ssl":
        if not args.ssl_checkpoint or not Path(args.ssl_checkpoint).is_file():
            raise SystemExit(f"[FAIL] missing PET-SSL checkpoint: {args.ssl_checkpoint}")
        if not 0<=args.ssl_last_block_start<24: raise SystemExit("[FAIL] invalid ssl_last_block_start")
        if not 0<=args.ssl_frozen_epochs<min(args.teacher_epochs,args.student_epochs): raise SystemExit("[FAIL] ssl_frozen_epochs must leave at least one fine-tuning epoch")
    if args.assignment_method!="sinkhorn" and args.marginal_scheme!="uniform":
        raise SystemExit("Nearest and softmax assignments require uniform marginal_scheme")
    fold_dir=Path(args.out_dir)/f"fold_{args.fold}"; ckpt_dir=fold_dir/"checkpoints"; emb_dir=fold_dir/"embeddings"; hot_dir=fold_dir/"hotspots"
    for d in [ckpt_dir,emb_dir,hot_dir]: d.mkdir(parents=True, exist_ok=True)

    man=read_csv(args.volume_manifest_csv); man=man.loc[:,~man.columns.duplicated()].copy(); man["patient_id"]=man["patient_id"].astype(str).str.strip(); man=man[man["status"].astype(str).eq("ok")].drop_duplicates("patient_id")
    cv=read_csv(args.cv_manifest_csv); tr_ids,va_ids,te_ids=split_ids(cv,args.fold)
    if args.exclude_test_patients: te_ids=set()
    all_ids=sorted((tr_ids|va_ids|te_ids)&set(man["patient_id"]))
    hne,audit=load_hne(Path(args.hne_dir), all_ids, names, args.max_hne_patches, args.label_smoothing); audit.to_csv(fold_dir/"hne_json_patch_label_audit.csv", index=False)
    if args.shuffle_hne_within_split:
        shuffled={}; shuffle_rows=[]
        for split_name,split_ids_set in (("train",tr_ids),("val",va_ids),("test",te_ids)):
            ids=sorted(set(split_ids_set)&set(hne))
            if len(ids)<2: raise RuntimeError(f"cannot shuffle H&E in {split_name}: n={len(ids)}")
            offset=1+(args.seed+args.fold)%max(1,len(ids)-1)
            donors=ids[offset:]+ids[:offset]
            for recipient,donor in zip(ids,donors):
                shuffled[recipient]=hne[donor]
                shuffle_rows.append({"split":split_name,"patient_id":recipient,"hne_donor_patient_id":donor})
        hne=shuffled
        pd.DataFrame(shuffle_rows).to_csv(fold_dir/"shuffled_hne_mapping.csv",index=False)
    usable=sorted([p for p in all_ids if p in hne]); tr=sorted(tr_ids&set(usable)); va=sorted(va_ids&set(usable)); te=sorted(te_ids&set(usable))
    if len(tr)<2 or len(va)<1: raise SystemExit(f"[FAIL] split after H&E merge train={len(tr)} val={len(va)} test={len(te)}")
    hne_dim=int(next(iter(hne.values()))["mean"].shape[0]); rows=man.set_index("patient_id", drop=False)

    cache={}; cache_rows=[]
    print(f"[CACHE] fold={args.fold} K=3 OT-HVox enabled", flush=True)
    for i,pid in enumerate(usable,1):
        try:
            r=rows.loc[pid];
            if isinstance(r,pd.DataFrame): r=r.iloc[0]
            pet=load_nii(Path(str(r["pet_path"]))); seg=load_nii(Path(str(r["seg_path"])))
            # Manifest maxima are inclusive; add one before using Python's
            # exclusive slice endpoint so no boundary tumour voxel is lost.
            z0=max(0,int(r["z_min"])-args.bbox_margin); z1=min(pet.shape[0],int(r["z_max"])+args.bbox_margin+1)
            y0=max(0,int(r["y_min"])-args.bbox_margin); y1=min(pet.shape[1],int(r["y_max"])+args.bbox_margin+1)
            x0=max(0,int(r["x_min"])-args.bbox_margin); x1=min(pet.shape[2],int(r["x_max"])+args.bbox_margin+1)
            sl=np.s_[z0:z1,y0:y1,x0:x1] if args.mask_axis_order=="zyx" else np.s_[x0:x1,y0:y1,z0:z1]
            pc_raw=pet[sl]; mc=(seg[sl]==args.tumour_label).astype(np.float32)
            pc_robust=standardize_pet_ssl(pc_raw) if args.backbone_mode=="pet_ssl" else standardize_pet(pc_raw,mc)
            pc_quant=np.log1p(np.clip(np.nan_to_num(pc_raw,nan=0.0,posinf=0.0,neginf=0.0),0.0,None)).astype(np.float32)
            if args.mask_axis_order=="xyz":
                pc_robust=np.transpose(pc_robust,(2,1,0)); pc_quant=np.transpose(pc_quant,(2,1,0)); mc=np.transpose(mc,(2,1,0))
            xr=torch.from_numpy(pc_robust[None,None]).float(); xq=torch.from_numpy(pc_quant[None,None]).float(); m=torch.from_numpy(mc[None,None]).float()
            xr=F.interpolate(xr,size=fixed,mode="trilinear",align_corners=False)[0].contiguous()
            xq=F.interpolate(xq,size=fixed,mode="trilinear",align_corners=False)[0].contiguous()
            m=F.interpolate(m,size=fixed,mode="nearest")[0].contiguous()
            hd=hne[pid]
            active_quant=xq[m>0]
            burden=torch.tensor([np.log1p(float(m.sum())),float(active_quant.mean()) if active_quant.numel() else 0.0],dtype=torch.float32)
            cache[pid]={"pid":pid,"x_robust":xr,"x_quant_raw":xq,"mask":m,"hne":torch.from_numpy(hd["mean"]).float(),"ydist":torch.from_numpy(hd["dist"]).float(),"empirical_dist":torch.from_numpy(hd["empirical_dist"]).float(),"burden":burden,
                        "patches":torch.from_numpy(hd["patches"]).float(),"plabels":torch.from_numpy(hd["labels"]).long(),"bbox":torch.tensor([z0,z1,y0,y1,x0,x1],dtype=torch.int32),
                        "original_shape":torch.tensor(pet.shape,dtype=torch.int32)}
            cache_rows.append({"patient_id":pid,"status":"cached","split":"train" if pid in tr else "val" if pid in va else "test" if pid in te else "unused","n_hne_patches":int(hd["patches"].shape[0]),"mask_voxels":int(m.sum())})
        except Exception as exc:
            cache_rows.append({"patient_id":pid,"status":f"failed:{type(exc).__name__}:{exc}"})
        if i%25==0: print(f"[CACHE] {i}/{len(usable)}", flush=True)
    # Normalise the quantitative channel using outer-training patients only.
    # Validation/test intensity statistics are never used.
    qsum=qsum2=qcount=0.0
    for pid in sorted(set(tr)&set(cache)):
        values=cache[pid]["x_quant_raw"][cache[pid]["mask"]>0].double()
        qsum+=float(values.sum()); qsum2+=float((values*values).sum()); qcount+=float(values.numel())
    qmean=qsum/max(qcount,1.0); qvar=max(qsum2/max(qcount,1.0)-qmean*qmean,1e-8); qstd=float(np.sqrt(qvar))
    for pid,item in cache.items():
        if args.quantitative_pet_channel:
            quant=((item.pop("x_quant_raw")-qmean)/qstd).clamp(-5,8)
            item["x"]=torch.cat([item.pop("x_robust"),quant],dim=0)
        else:
            item.pop("x_quant_raw"); item["x"]=item.pop("x_robust")
    quantitative_pet_stats={
        "source":"outer/inner training tumour voxels only","transform":"log1p(max(PET,0))",
        "mean":qmean,"std":qstd,"voxel_count":int(qcount),"enabled":args.quantitative_pet_channel}
    (fold_dir/"quantitative_pet_train_statistics.json").write_text(json.dumps(quantitative_pet_stats,indent=2)+"\n")
    pd.DataFrame(cache_rows).to_csv(fold_dir/"ram_cache_audit.csv", index=False)
    cached=set([r["patient_id"] for r in cache_rows if r.get("status")=="cached"]); tr=sorted(set(tr)&cached); va=sorted(set(va)&cached); te=sorted(set(te)&cached)
    pd.DataFrame([{"fold":args.fold,"condition":args.condition_name,"n_train":len(tr),"n_val":len(va),"n_test":len(te),"fixed_K":K,"label_names":"|".join(names),"assignment_method":args.assignment_method,"marginal_scheme":args.marginal_scheme,"ot_epsilon":args.ot_epsilon,"assignment_temperature":args.assignment_temperature,"ot_iters":args.ot_iters,"ot_tolerance":args.ot_tolerance,"stop_gradient_plan":True,"teacher_ot_weight":args.teacher_ot_weight,"student_ot_weight":args.student_ot_weight,"max_pet_locations_ot":args.max_pet_locations_ot,"max_hne_patches":args.max_hne_patches}]).to_csv(fold_dir/"data_audit_ot_pseudovoxel.csv", index=False)

    class DS(Dataset):
        def __init__(self, ids): self.ids=list(ids)
        def __len__(self): return len(self.ids)
        def __getitem__(self, idx): return cache[self.ids[idx]]
    def collate(bs): return {"pid":[b["pid"] for b in bs],"x":torch.stack([b["x"] for b in bs]),"mask":torch.stack([b["mask"] for b in bs]),"hne":torch.stack([b["hne"] for b in bs]),"ydist":torch.stack([b["ydist"] for b in bs]),"empirical_dist":torch.stack([b["empirical_dist"] for b in bs]),"burden":torch.stack([b["burden"] for b in bs]),"patches":[b["patches"] for b in bs],"plabels":[b["plabels"] for b in bs],"bbox":torch.stack([b["bbox"] for b in bs]),"original_shape":torch.stack([b["original_shape"] for b in bs])}
    tr_loader=DataLoader(DS(tr),batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=collate); va_loader=DataLoader(DS(va),batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    train_patch_counts=np.zeros(K,dtype=np.float64)
    for pid in tr: train_patch_counts+=np.bincount(cache[pid]["plabels"].numpy(),minlength=K)
    inverse=np.where(train_patch_counts>0,train_patch_counts.sum()/(K*train_patch_counts),0.0)
    patch_class_weights=torch.tensor(inverse/inverse[inverse>0].mean(),dtype=torch.float32,device=device)
    pd.DataFrame({"phenotype":names,"train_patch_count":train_patch_counts.astype(int),"ce_class_weight":patch_class_weights.cpu().numpy()}).to_csv(fold_dir/"training_patch_class_weights.csv",index=False)

    class PET(nn.Module):
        def __init__(self):
            super().__init__()
            self.ssl_pretrained_loaded=args.backbone_mode=="pet_ssl"
            input_channels=2 if args.quantitative_pet_channel else 1
            if self.ssl_pretrained_loaded:
                c=args.ssl_base_channels; dim=c*8; layers=[]
                for cin,cout,stride in [(input_channels,c,1),(c,c*2,2),(c*2,c*4,2),(c*4,c*8,2)]:
                    layers += [nn.Conv3d(cin,cout,3,stride=stride,padding=1,bias=False),nn.InstanceNorm3d(cout,affine=True),nn.GELU(),nn.Conv3d(cout,cout,3,padding=1,bias=False),nn.InstanceNorm3d(cout,affine=True),nn.GELU()]
                self.body=nn.Sequential(*layers)
                self.ssl_pool=nn.AdaptiveAvgPool3d(1)
                self.ssl_fc=nn.Sequential(nn.Flatten(),nn.Linear(dim,args.ssl_embedding_dim),nn.LayerNorm(args.ssl_embedding_dim))
                checkpoint=torch.load(args.ssl_checkpoint,map_location="cpu",weights_only=True)
                state=checkpoint["encoder"] if "encoder" in checkpoint else checkpoint
                body_state={key[5:]:value for key,value in state.items() if key.startswith("body.")}
                if input_channels==2:
                    first=body_state["0.weight"]
                    body_state["0.weight"]=torch.cat([first*.5,first*.5],dim=1)
                self.body.load_state_dict(body_state,strict=True)
                self.ssl_fc.load_state_dict({key[3:]:value for key,value in state.items() if key.startswith("fc.")},strict=True)
                self.ssl_reference_body=copy.deepcopy(self.body).eval()
                self.ssl_reference_fc=copy.deepcopy(self.ssl_fc).eval()
                for parameter in self.ssl_reference_body.parameters(): parameter.requires_grad=False
                for parameter in self.ssl_reference_fc.parameters(): parameter.requires_grad=False
                for parameter in self.ssl_fc.parameters(): parameter.requires_grad=False
            else:
                c=args.base_channels; dim=c*4
                self.body=nn.Sequential(nn.Conv3d(input_channels,c,3,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c,3,stride=2,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c*2,3,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*2,3,stride=2,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*4,3,padding=1),nn.InstanceNorm3d(c*4),nn.GELU())
                if args.multiscale_fusion:
                    self.skip_proj=nn.Conv3d(c,dim,1,bias=False)
                    self.fuse_norm=nn.InstanceNorm3d(dim,affine=True)
            self.pet_proj=nn.Sequential(nn.Linear(dim,args.projection_dim),nn.LayerNorm(args.projection_dim)); self.local_proj=nn.Conv3d(dim,args.projection_dim,1)
            self.phenotype_anchors=nn.Parameter(torch.randn(K,args.projection_dim)/np.sqrt(args.projection_dim))
            hdim=max(dim//2,4)
            self.hotspot_score=nn.Sequential(nn.Conv3d(dim,hdim,1),nn.GELU(),nn.InstanceNorm3d(hdim),nn.Conv3d(hdim,1,1))
        def forward(self,x,mask):
            if args.multiscale_fusion and not self.ssl_pretrained_loaded:
                middle=self.body[:6](x)
                f=self.body[6:](middle)
                skip=self.skip_proj(F.adaptive_avg_pool3d(middle,output_size=f.shape[-3:]))
                f=self.fuse_norm(f+skip)
            else:
                f=self.body(x)
            md=F.adaptive_max_pool3d(mask,output_size=f.shape[-3:])
            local_z=F.normalize(self.local_proj(f),dim=1)
            anchors=F.normalize(self.phenotype_anchors,dim=-1)
            logits=torch.einsum("bcdhw,kc->bkdhw",local_z,anchors)/max(float(args.anchor_temperature),1e-6)
            q=torch.softmax(logits,dim=1)*md
            mass=q.flatten(2).sum(-1).clamp_min(1e-6); mn=mass/mass.sum(1,keepdim=True).clamp_min(1e-6); ff=f.flatten(2); qf=q.flatten(2)
            pe=torch.einsum("bkn,bcn->bkc",qf,ff)/mass[...,None]; ge=(f*md).flatten(2).sum(-1)/md.flatten(2).sum(-1).clamp_min(1e-6)

            # IMPORTANT HOTSPOT/GLOBAL FIX:
            # The previous implementation used:
            #     hot = (pe * mn[..., None]).sum(1)
            # where pe is the prototype-wise weighted mean and mn is the prototype mass fraction.
            # Algebraically, this exactly reconstructs ge, the global mean over all active feature-grid
            # locations. Therefore z_hot and z_global were forced to be identical.
            #
            # Corrected hotspot pooling uses selective feature-grid weights. The weight combines a learned
            # hotspot score with prototype-assignment confidence, then applies a masked softmax over active
            # feature-grid locations. Thus global = all active locations; hotspot = selected high-evidence locations.
            eps=1e-8
            qsum=q.sum(1,keepdim=True).clamp_min(eps)
            proto_conf=(q/qsum).amax(1,keepdim=True)
            raw_hot=self.hotspot_score(f)+args.hotspot_confidence_weight*torch.log(proto_conf.clamp_min(eps))
            raw_hot=raw_hot.masked_fill(md<=0,-1e4)
            temp=max(float(args.hotspot_pooling_temperature),1e-6)
            hot_w=torch.softmax(raw_hot.flatten(2)/temp,dim=-1).view_as(raw_hot)*md
            hot_w=hot_w/hot_w.flatten(2).sum(-1).view(hot_w.shape[0],1,1,1,1).clamp_min(eps)
            hot=(f*hot_w).flatten(2).sum(-1)

            result={"z_hot":F.normalize(self.pet_proj(hot),dim=-1),"z_global":F.normalize(self.pet_proj(ge),dim=-1),"q":q,"mass":mass,"mass_norm":mn,"mask_down":md,"local_z":local_z,"phenotype_anchors":anchors,"hot_w":hot_w,"hot_raw":raw_hot}
            if self.ssl_pretrained_loaded:
                result["ssl_global"]=F.normalize(self.ssl_fc(self.ssl_pool(f)),dim=-1)
                with torch.no_grad(): result["ssl_global_reference"]=F.normalize(self.ssl_reference_fc(self.ssl_pool(self.ssl_reference_body(x))),dim=-1)
            return result
    class Teacher(nn.Module):
        def __init__(self): super().__init__(); self.pet=PET(); self.hne_proj=nn.Sequential(nn.Linear(hne_dim,args.projection_dim),nn.LayerNorm(args.projection_dim)); self.fusion=nn.Sequential(nn.Linear(args.projection_dim*2,args.projection_dim),nn.GELU(),nn.LayerNorm(args.projection_dim))
        def forward(self,x,m,h):
            po=self.pet(x,m); zh=F.normalize(self.hne_proj(h),dim=-1); zt=F.normalize(self.fusion(torch.cat([po["z_hot"],zh],-1)),dim=-1); return {**po,"z_hne":zh,"z_teacher":zt}
    class Student(nn.Module):
        def __init__(self): super().__init__(); self.pet=PET()
        def forward(self,x,m):
            po=self.pet(x,m); return {"z_student":po["z_hot"],**po}

    def info_nce(a,b):
        if a.shape[0]<2: return None
        logits=a@b.T/args.temperature; target=torch.arange(a.shape[0],device=a.device); return .5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
    def pet_view(x,train):
        """Second PET view used by the strict PET-only base; validation is deterministic."""
        if train:
            scale=0.90+0.20*torch.rand((x.shape[0],1,1,1,1),device=x.device)
            noise=0.03*torch.randn_like(x)
            keep=(torch.rand_like(x)>0.03).to(x.dtype)
            return x*scale*keep+noise
        return x+0.02*torch.sin(3.1*x)
    def pet_ssl_loss(first,pet_module,x,m,train):
        if not strict_ablation: return torch.zeros((),device=x.device)
        second=pet_module(pet_view(x,train),m)
        hot=info_nce(first["z_hot"],second["z_hot"])
        glob=info_nce(first["z_global"],second["z_global"])
        zero=torch.zeros((),device=x.device)
        return (hot if hot is not None else zero)+0.5*(glob if glob is not None else zero)
    def burden_matched_info_nce(a,b,burden):
        """Patient contrast with stronger PET-burden-matched negatives."""
        if a.shape[0]<2: return None
        z=(burden-burden.mean(0,keepdim=True))/burden.std(0,unbiased=False,keepdim=True).clamp_min(1e-6)
        d2=torch.cdist(z.detach(),z.detach()).square()
        hard=torch.exp(-d2/max(float(args.hard_negative_temperature),1e-6)); hard.fill_diagonal_(0.)
        adjustment=torch.log1p(max(float(args.hard_negative_weight),0.0)*hard)
        target=torch.arange(a.shape[0],device=a.device)
        logits_ab=a@b.T/max(float(args.temperature),1e-6)+adjustment
        logits_ba=b@a.T/max(float(args.temperature),1e-6)+adjustment.T
        return .5*(F.cross_entropy(logits_ab,target)+F.cross_entropy(logits_ba,target))
    def dist_kl(t,p):
        eps=1e-8; t=t/t.sum(1,keepdim=True).clamp_min(eps); p=p/p.sum(1,keepdim=True).clamp_min(eps); return (t*(torch.log(t+eps)-torch.log(p+eps))).sum(1).mean()
    def composition_jsd(target,predicted):
        eps=1e-8; target=target/target.sum(1,keepdim=True).clamp_min(eps); predicted=predicted/predicted.sum(1,keepdim=True).clamp_min(eps); midpoint=.5*(target+predicted)
        return .5*((target*(torch.log(target+eps)-torch.log(midpoint+eps))).sum(1)+(predicted*(torch.log(predicted+eps)-torch.log(midpoint+eps))).sum(1)).mean()
    def composition_moments(target,predicted):
        eps=1e-4; target=target/target.sum(1,keepdim=True).clamp_min(eps); predicted=predicted/predicted.sum(1,keepdim=True).clamp_min(eps)
        mean_loss=F.smooth_l1_loss(predicted.mean(0),target.mean(0))
        if target.shape[0]<2: return mean_loss,torch.zeros((),device=target.device)
        target_var=target.var(0,unbiased=False); predicted_var=predicted.var(0,unbiased=False)
        variance_loss=F.smooth_l1_loss(torch.log(predicted_var+eps),torch.log(target_var+eps))
        return mean_loss,variance_loss
    def proto_kl(qt,qs,md):
        eps=1e-8; qt=qt/qt.sum(1,keepdim=True).clamp_min(eps); qs=qs/qs.sum(1,keepdim=True).clamp_min(eps); active=(md>0).float(); kl=(qt*(torch.log(qt+eps)-torch.log(qs+eps))).sum(1,keepdim=True); return (kl*active).sum()/active.sum().clamp_min(1.)
    def reg(mass):
        p=mass/mass.sum(1,keepdim=True).clamp_min(1e-6); u=torch.full_like(p,1/p.shape[1]); return F.mse_loss(p.mean(0),u.mean(0)), -(p*p.clamp_min(1e-8).log()).sum(1).mean()

    def class_balance_losses(out, target):
        """Class-macro composition and differentiable supported-class coverage."""
        eps=1e-8
        target=target/target.sum(1,keepdim=True).clamp_min(eps)
        predicted=out["mass_norm"]/out["mass_norm"].sum(1,keepdim=True).clamp_min(eps)
        # Every phenotype contributes equally, rather than being weighted by its
        # abundance as in KL(target || predicted).
        macro_composition=torch.abs(predicted-target).mean()
        md=(out["mask_down"]>0).float()
        local=out["q"]/out["q"].sum(1,keepdim=True).clamp_min(eps)
        soft_winners=torch.softmax(
            local/max(float(args.soft_winner_temperature),1e-6),dim=1)*md
        winner_fraction=soft_winners.flatten(2).sum(-1)/md.flatten(2).sum(-1).clamp_min(1.)
        supported=(target>=float(args.class_presence_threshold)).float()
        required=torch.maximum(
            torch.full_like(target,float(args.minimum_winner_fraction)),
            target*float(args.winner_target_ratio))*supported
        presence_deficit=(F.relu(required-winner_fraction).square()*supported).sum()
        presence_deficit=presence_deficit/supported.sum().clamp_min(1.)
        return macro_composition,presence_deficit,winner_fraction

    def ssl_preservation_loss(out):
        if "ssl_global" not in out: return torch.tensor(0.,device=device)
        return (1-(out["ssl_global"]*out["ssl_global_reference"].detach()).sum(1)).mean()

    def phase_optimizer(model,phase):
        if args.backbone_mode!="pet_ssl":
            return torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        for parameter in model.parameters(): parameter.requires_grad=True
        for parameter in model.pet.body.parameters(): parameter.requires_grad=False
        for parameter in model.pet.ssl_fc.parameters(): parameter.requires_grad=False
        for parameter in model.pet.ssl_reference_body.parameters(): parameter.requires_grad=False
        for parameter in model.pet.ssl_reference_fc.parameters(): parameter.requires_grad=False
        backbone=[]
        if phase=="finetune":
            for module in list(model.pet.body.children())[args.ssl_last_block_start:]:
                for parameter in module.parameters(): parameter.requires_grad=True; backbone.append(parameter)
        backbone_ids={id(parameter) for parameter in backbone}
        heads=[parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in backbone_ids]
        groups=[{"params":heads,"lr":args.lr}]
        if backbone: groups.append({"params":backbone,"lr":args.ssl_backbone_lr})
        return torch.optim.AdamW(groups,weight_decay=args.weight_decay)

    def spatial_offsets():
        maximum_l1={"6":1,"18":2,"26":3}[args.spatial_neighbourhood]; offsets=[]
        for dz in (-1,0,1):
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    if dz==dy==dx==0 or abs(dz)+abs(dy)+abs(dx)>maximum_l1: continue
                    if (dz,dy,dx)<=(0,0,0): continue
                    offsets.append((dz,dy,dx))
        return offsets

    def offset_slices(offset):
        left=[]; right=[]
        for delta in offset:
            if delta>0: left.append(slice(0,-delta)); right.append(slice(delta,None))
            elif delta<0: left.append(slice(-delta,None)); right.append(slice(0,delta))
            else: left.append(slice(None)); right.append(slice(None))
        return tuple(left),tuple(right)

    def spatial_loss(out,x):
        """PET-boundary-aware TV on the dense CNN grid with known crop geometry."""
        q=out["q"]; md=out["mask_down"]
        pet_source=x[:,1:2] if x.shape[1]>1 else x[:,0:1]
        pet=F.interpolate(pet_source,size=q.shape[-3:],mode="trilinear",align_corners=False)
        losses=[]; same_values=[]; tv_values=[]; edge_counts=[]
        sigma=max(float(args.spatial_edge_sigma),1e-6)
        for offset in spatial_offsets():
            ls,rs=offset_slices(offset)
            active=(md[(slice(None),slice(None),*ls)]>0)&(md[(slice(None),slice(None),*rs)]>0)
            if not bool(active.any()): continue
            ql=q[(slice(None),slice(None),*ls)]; qr=q[(slice(None),slice(None),*rs)]
            pl=pet[(slice(None),slice(None),*ls)]; pr=pet[(slice(None),slice(None),*rs)]
            with torch.no_grad(): weight=torch.exp(-torch.abs(pl-pr)/sigma).clamp_min(1e-4)*active
            tv=0.5*torch.abs(ql-qr).sum(1,keepdim=True)
            losses.append((weight*tv).sum()/weight.sum().clamp_min(1e-8))
            with torch.no_grad():
                same=(ql.argmax(1,keepdim=True)==qr.argmax(1,keepdim=True)).float()
                same_values.append(float((same*active).sum()/active.sum().clamp_min(1)))
                tv_values.append(float((tv*active).sum()/active.sum().clamp_min(1)))
                edge_counts.append(int(active.sum()))
        loss=torch.stack(losses).mean() if losses else torch.tensor(0.,device=device)
        diag={"spatial_weighted_tv":float(loss.detach()),
              "same_class_adjacency":float(np.average(same_values,weights=edge_counts)) if edge_counts else np.nan,
              "unweighted_probability_tv":float(np.average(tv_values,weights=edge_counts)) if edge_counts else np.nan,
              "spatial_edges":int(np.sum(edge_counts))}
        return loss,diag
    def target_marginal(labels, empirical):
        m=len(labels)
        if args.marginal_scheme=="uniform": return torch.full((m,),1/m,device=device)
        counts=torch.bincount(labels,minlength=K).float(); present=counts>0
        if args.marginal_scheme=="phenotype_balanced":
            mass=present.float()/present.sum().clamp_min(1)
        else:
            mass=empirical.to(device).float()*present.float()
            mass=mass/mass.sum().clamp_min(1e-12)
        # Vectorized GPU indexing avoids one CUDA synchronization per H&E patch.
        per_class=mass/counts.clamp_min(1)
        return per_class.index_select(0,labels.long())

    def sinkhorn(cost,r,c):
        eps=max(float(args.ot_epsilon),1e-6)
        logr=torch.log(r.clamp_min(1e-12)); logc=torch.log(c.clamp_min(1e-12))
        logk=-cost/eps; logu=torch.zeros_like(r); logv=torch.zeros_like(c)
        residual=float("inf"); used=args.ot_iters
        for it in range(args.ot_iters):
            logu=logr-torch.logsumexp(logk+logv[None,:],dim=1)
            logv=logc-torch.logsumexp(logk+logu[:,None],dim=0)
            if (it+1)%max(1,args.ot_check_every)==0 or it+1==args.ot_iters:
                plan=torch.exp(logu[:,None]+logk+logv[None,:])
                residual=max(float((plan.sum(1)-r).abs().max()),float((plan.sum(0)-c).abs().max()))
                if residual<=args.ot_tolerance: used=it+1; break
        return torch.exp(logu[:,None]+logk+logv[None,:]),residual,used

    def ot_loss(out, patches, plabels, empirical_dist, hproj, train_hne_projection=True):
        """Detached transport plus differentiable phenotype-anchor supervision.

        The transport plan is intentionally stop-gradient.  In contrast to the
        first CNN-HVox implementation, the local PET and H&E spaces are trained
        explicitly: labelled H&E patches classify against shared anchors, and
        q-weighted PET phenotype means align to both the anchors and the H&E
        phenotype means.  This prevents an arbitrary, untrained OT cost space.
        """
        losses=[]; patch_losses=[]; pet_anchor_losses=[]; cross_losses=[]; diagnostics=[]
        eps=1e-8; q=out["q"]; loc=out["local_z"]; md=out["mask_down"]
        anchors=F.normalize(out["phenotype_anchors"],dim=-1)
        for b in range(q.shape[0]):
            active_all=torch.where(md[b,0].flatten()>0)[0]
            if active_all.numel()<2 or patches[b].shape[0]<2: continue
            active=active_all
            if active.numel()>args.max_pet_locations_ot:
                active=active[torch.linspace(0,active.numel()-1,args.max_pet_locations_ot,device=device).long()]
            qsel=q[b].flatten(1).t()[active].clamp_min(eps)
            psel=F.normalize(loc[b].flatten(1).t()[active],dim=-1)
            hp=patches[b].to(device); labels=plabels[b].to(device)
            hz=F.normalize(hproj(hp),dim=-1)
            if not train_hne_projection: hz=hz.detach()
            patch_logits=hz@anchors.t()/max(float(args.anchor_temperature),1e-6)
            patch_losses.append(F.cross_entropy(patch_logits,labels,weight=patch_class_weights))
            onehot=F.one_hot(labels,num_classes=K).float()
            hne_counts=onehot.sum(0); supported=hne_counts>0
            hne_means=F.normalize(onehot.t()@hz/hne_counts[:,None].clamp_min(1.),dim=-1)
            pet_mass=qsel.sum(0); pet_means=F.normalize(qsel.t()@psel/pet_mass[:,None].clamp_min(eps),dim=-1)
            pet_anchor_losses.append((1-(pet_means[supported]*anchors[supported]).sum(1)).mean())
            cross_losses.append((1-(pet_means[supported]*hne_means[supported]).sum(1)).mean())
            with torch.no_grad():
                cost=(1-psel.detach()@hz.detach().t()).clamp(0,2)
                if args.assignment_method=="nearest":
                    plan=F.one_hot(cost.argmin(1),num_classes=cost.shape[1]).float(); residual=0.; used=0
                elif args.assignment_method=="softmax":
                    plan=torch.softmax(-cost/max(args.assignment_temperature,1e-6),dim=1); residual=0.; used=0
                else:
                    r=torch.full((cost.shape[0],),1/cost.shape[0],device=device)
                    c=target_marginal(labels,empirical_dist[b]); plan,residual,used=sinkhorn(cost,r,c)
                target=plan@onehot
                target=target/target.sum(1,keepdim=True).clamp_min(eps)
                meanp=target.mean(0); support=int(torch.unique(labels).numel())
                entropy=float((-(target*target.clamp_min(eps).log()).sum(1).mean()).cpu())
                utilization=float((meanp>.05).float().sum().cpu())
                effective=float(torch.exp(-(meanp*meanp.clamp_min(eps).log()).sum()).cpu())
                collapse=float(support>1 and (effective<1.5 or float(meanp.max())>.90))
                diagnostics.append([entropy,utilization,effective,collapse,residual,used,support,float(cost.mean().cpu())])
            losses.append((target*(target.clamp_min(eps).log()-qsel.clamp_min(eps).log())).sum(1).mean())
        keys=["assignment_entropy","phenotype_utilization","effective_phenotypes",
              "collapse_indicator","marginal_residual","sinkhorn_iterations","phenotype_support","mean_cosine_cost"]
        if diagnostics:
            mean=np.asarray(diagnostics,float).mean(0); diag=dict(zip(keys,mean))
        else: diag={k:0. for k in keys}
        zero=torch.tensor(0.,device=device)
        mean_loss=lambda values: torch.stack(values).mean() if values else zero
        semantic={"hne_patch_anchor":mean_loss(patch_losses),
                  "pet_anchor":mean_loss(pet_anchor_losses),
                  "cross_modal_local":mean_loss(cross_losses)}
        return mean_loss(losses),diag,semantic

    diag_keys=["assignment_entropy","phenotype_utilization","effective_phenotypes",
               "collapse_indicator","marginal_residual","sinkhorn_iterations",
               "phenotype_support","mean_cosine_cost"]
    spatial_diag_keys=["spatial_weighted_tv","same_class_adjacency","unweighted_probability_tv","spatial_edges"]
    def teacher_epoch(model, loader, opt=None):
        train=opt is not None; model.train(train); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                x,m,h,yd=b["x"].to(device),b["mask"].to(device),b["hne"].to(device),b["ydist"].to(device); burden=b["burden"].to(device); out=model(x,m,h); pet_ssl=pet_ssl_loss(out,model.pet,x,m,train); a=burden_matched_info_nce(out["z_hot"],out["z_hne"],burden); f=info_nce(out["z_teacher"],out["z_hne"])
                if a is None: continue
                llabel=dist_kl(yd,out["mass_norm"]); lot,od,sem=ot_loss(out,b["patches"],b["plabels"],b["empirical_dist"],model.hne_proj,True); spatial,sd=spatial_loss(out,x); div,ent=reg(out["mass"])
                balance,presence,_=class_balance_losses(out,yd); preserve=ssl_preservation_loss(out)
                jsd=composition_jsd(yd,out["mass_norm"]); moment_mean,moment_variance=composition_moments(yd,out["mass_norm"])
                semantic=(args.hne_patch_anchor_weight*sem["hne_patch_anchor"]+args.pet_anchor_weight*sem["pet_anchor"]+args.cross_modal_local_weight*sem["cross_modal_local"])
                if strict_ablation:
                    loss=(args.pet_ssl_weight*pet_ssl+
                          float(strict_use_alignment)*args.patient_hne_contrastive_weight*a+
                          float(strict_use_soft)*(args.teacher_label_weight*llabel+args.teacher_ot_weight*lot+semantic+
                              args.composition_jsd_weight*jsd+args.moment_mean_weight*moment_mean+args.moment_variance_weight*moment_variance)+
                          args.spatial_tv_weight*spatial+args.diversity_weight*div+args.sparsity_weight*ent+
                          args.class_balance_weight*balance+args.class_presence_weight*presence+args.ssl_feature_distill_weight*preserve)
                else:
                    loss=(args.patient_hne_contrastive_weight*a+args.teacher_fusion_weight*f+args.teacher_label_weight*llabel+args.teacher_ot_weight*lot+semantic+args.composition_jsd_weight*jsd+args.moment_mean_weight*moment_mean+args.moment_variance_weight*moment_variance+args.spatial_tv_weight*spatial+args.diversity_weight*div+args.sparsity_weight*ent+args.class_balance_weight*balance+args.class_presence_weight*presence+args.ssl_feature_distill_weight*preserve)
                if train: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach()),float(llabel.detach()),float(lot.detach()),float(f.detach()),float(balance.detach()),float(presence.detach()),float(preserve.detach()),float(sem["hne_patch_anchor"].detach()),float(sem["pet_anchor"].detach()),float(sem["cross_modal_local"].detach()),float(jsd.detach()),float(moment_mean.detach()),float(moment_variance.detach()),float(a.detach())]+[od[k] for k in diag_keys]+[sd[k] for k in spatial_diag_keys])
        base=14; arr=np.asarray(vals) if vals else np.full((1,base+len(diag_keys)+len(spatial_diag_keys)),np.nan)
        out={"loss":float(np.nanmean(arr[:,0])),"label":float(np.nanmean(arr[:,1])),"ot":float(np.nanmean(arr[:,2])),"hne":float(np.nanmean(arr[:,3])),"class_balance":float(np.nanmean(arr[:,4])),"class_presence":float(np.nanmean(arr[:,5])),"ssl_preservation":float(np.nanmean(arr[:,6])),"hne_patch_anchor":float(np.nanmean(arr[:,7])),"pet_anchor":float(np.nanmean(arr[:,8])),"cross_modal_local":float(np.nanmean(arr[:,9])),"composition_jsd":float(np.nanmean(arr[:,10])),"moment_mean":float(np.nanmean(arr[:,11])),"moment_variance":float(np.nanmean(arr[:,12])),"patient_hne_contrastive":float(np.nanmean(arr[:,13]))}
        out.update({k:float(np.nanmean(arr[:,base+i])) for i,k in enumerate(diag_keys)}); out.update({k:float(np.nanmean(arr[:,base+len(diag_keys)+i])) for i,k in enumerate(spatial_diag_keys)}); out["ot_entropy"]=out["assignment_entropy"]; return out
    def student_epoch(stu, teach, loader, opt=None):
        train=opt is not None; stu.train(train); teach.eval(); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                x,m,h,yd=b["x"].to(device),b["mask"].to(device),b["hne"].to(device),b["ydist"].to(device); burden=b["burden"].to(device)
                with torch.no_grad(): to=teach(x,m,h)
                so=stu(x,m); pet_ssl=pet_ssl_loss(so,stu.pet,x,m,train); emb=(1-(so["z_student"]*to["z_teacher"]).sum(1)).mean(); pk=proto_kl(to["q"].detach(),so["q"],so["mask_down"]); lab=dist_kl(yd,so["mass_norm"]); lot,od,sem=ot_loss(so,b["patches"],b["plabels"],b["empirical_dist"],teach.hne_proj,False); hne=burden_matched_info_nce(so["z_student"],to["z_hne"].detach(),burden); hne=hne if hne is not None else torch.tensor(0.,device=device); spatial,sd=spatial_loss(so,x); div,ent=reg(so["mass"])
                balance,presence,_=class_balance_losses(so,yd); preserve=ssl_preservation_loss(so)
                jsd=composition_jsd(yd,so["mass_norm"]); moment_mean,moment_variance=composition_moments(yd,so["mass_norm"])
                semantic=(args.hne_patch_anchor_weight*sem["hne_patch_anchor"]+args.pet_anchor_weight*sem["pet_anchor"]+args.cross_modal_local_weight*sem["cross_modal_local"])
                if strict_ablation:
                    loss=(args.pet_ssl_weight*pet_ssl+
                          float(strict_use_alignment)*args.student_hne_contrastive_weight*hne+
                          float(strict_use_soft)*(args.student_label_weight*lab+args.student_ot_weight*lot+semantic+
                              args.composition_jsd_weight*jsd+args.moment_mean_weight*moment_mean+args.moment_variance_weight*moment_variance)+
                          args.spatial_tv_weight*spatial+args.diversity_weight*div+args.sparsity_weight*ent+
                          args.class_balance_weight*balance+args.class_presence_weight*presence+args.ssl_feature_distill_weight*preserve)
                else:
                    loss=(args.distill_embedding_weight*emb+args.distill_proto_weight*pk+args.student_label_weight*lab+args.student_ot_weight*lot+semantic+args.student_hne_contrastive_weight*hne+args.composition_jsd_weight*jsd+args.moment_mean_weight*moment_mean+args.moment_variance_weight*moment_variance+args.spatial_tv_weight*spatial+args.diversity_weight*div+args.sparsity_weight*ent+args.class_balance_weight*balance+args.class_presence_weight*presence+args.ssl_feature_distill_weight*preserve)
                if train: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach()),float(emb.detach()),float(pk.detach()),float(lab.detach()),float(lot.detach()),float(balance.detach()),float(presence.detach()),float(preserve.detach()),float(sem["hne_patch_anchor"].detach()),float(sem["pet_anchor"].detach()),float(sem["cross_modal_local"].detach()),float(jsd.detach()),float(moment_mean.detach()),float(moment_variance.detach()),float(hne.detach())]+[od[k] for k in diag_keys]+[sd[k] for k in spatial_diag_keys])
        base=15; arr=np.asarray(vals) if vals else np.full((1,base+len(diag_keys)+len(spatial_diag_keys)),np.nan)
        out={"loss":float(np.nanmean(arr[:,0])),"emb":float(np.nanmean(arr[:,1])),"proto":float(np.nanmean(arr[:,2])),"label":float(np.nanmean(arr[:,3])),"ot":float(np.nanmean(arr[:,4])),"class_balance":float(np.nanmean(arr[:,5])),"class_presence":float(np.nanmean(arr[:,6])),"ssl_preservation":float(np.nanmean(arr[:,7])),"hne_patch_anchor":float(np.nanmean(arr[:,8])),"pet_anchor":float(np.nanmean(arr[:,9])),"cross_modal_local":float(np.nanmean(arr[:,10])),"composition_jsd":float(np.nanmean(arr[:,11])),"moment_mean":float(np.nanmean(arr[:,12])),"moment_variance":float(np.nanmean(arr[:,13])),"patient_hne_contrastive":float(np.nanmean(arr[:,14]))}
        out.update({k:float(np.nanmean(arr[:,base+i])) for i,k in enumerate(diag_keys)}); out.update({k:float(np.nanmean(arr[:,base+len(diag_keys)+i])) for i,k in enumerate(spatial_diag_keys)}); out["ot_entropy"]=out["assignment_entropy"]; return out

    def component_sizes(labels,edges,phenotype):
        remaining=set(np.where(labels==phenotype)[0].tolist()); graph={node:[] for node in remaining}
        for left,right in edges:
            if left in graph and right in graph: graph[left].append(right); graph[right].append(left)
        sizes=[]
        while remaining:
            seed=remaining.pop(); stack=[seed]; size=0
            while stack:
                node=stack.pop(); size+=1
                for neighbour in graph[node]:
                    if neighbour in remaining: remaining.remove(neighbour); stack.append(neighbour)
            sizes.append(size)
        return sizes

    def spatial_characterisation(pid,patient_split,q,mask,pet_grid,target):
        eps=1e-12; coordinates=np.argwhere(mask>0); probs=q[:,mask>0].T.astype(np.float64)
        predicted=probs.sum(0); predicted/=max(predicted.sum(),eps); target=np.asarray(target,dtype=np.float64); target/=max(target.sum(),eps)
        midpoint=.5*(predicted+target); jsd=.5*np.sum(predicted*np.log((predicted+eps)/(midpoint+eps)))+.5*np.sum(target*np.log((target+eps)/(midpoint+eps)))
        labels=probs.argmax(1); counts=np.bincount(labels,minlength=K); n=len(labels); lookup={tuple(value):i for i,value in enumerate(coordinates)}
        edges=[(i,lookup[tuple(coordinate+np.asarray(offset))]) for i,coordinate in enumerate(coordinates) for offset in spatial_offsets() if tuple(coordinate+np.asarray(offset)) in lookup]
        same=expected=excess=tv=weighted_tv=np.nan
        if edges:
            left=np.asarray([edge[0] for edge in edges]); right=np.asarray([edge[1] for edge in edges]); same=float(np.mean(labels[left]==labels[right])); expected=float((counts*(counts-1)).sum()/max(n*(n-1),1)); excess=(same-expected)/max(1-expected,eps)
            edge_tv=.5*np.abs(probs[left]-probs[right]).sum(1); tv=float(edge_tv.mean()); intensities=pet_grid[tuple(coordinates.T)]; weights=np.maximum(np.exp(-np.abs(intensities[left]-intensities[right])/max(args.spatial_edge_sigma,1e-6)),1e-4); weighted_tv=float(np.sum(weights*edge_tv)/np.sum(weights))
        component_count=[]; largest=[]
        for phenotype in range(K):
            sizes=component_sizes(labels,edges,phenotype); component_count.append(len(sizes)); largest.append(max(sizes)/counts[phenotype] if sizes and counts[phenotype] else np.nan)
        hard_present=counts>0
        largest_mean=float(np.nanmean(np.asarray(largest)[hard_present])) if hard_present.any() else np.nan
        effective=float(np.exp(-np.sum(predicted*np.log(predicted+eps))))
        predicted_support=int(np.sum(predicted>.05)); target_support=int(np.sum(target>.05))
        hard_fraction=counts/max(n,1); target_present=target>=float(args.class_presence_threshold)
        zero_winner=target_present&(~hard_present); composition_error=np.abs(predicted-target)
        supported_zero_rate=float(zero_winner.sum()/max(target_present.sum(),1))
        hard_utilisation=int(hard_present.sum())
        minimum_supported_fraction=float(hard_fraction[target_present].min()) if target_present.any() else np.nan
        ordinary_collapse=int(target_support>1 and (effective<1.5 or predicted.max()>.90))
        strict_collapse=int(bool(ordinary_collapse) or bool(zero_winner.any()))
        return {"patient_id":pid,"split":patient_split,"n_tokens":n,"n_spatial_edges":len(edges),"hne_composition_jsd":float(jsd),"hne_composition_l1":float(composition_error.sum()),"macro_composition_mae":float(composition_error.mean()),"worst_class_composition_abs_error":float(composition_error.max()),"same_class_adjacency":same,"random_expected_adjacency":expected,"normalised_adjacency_excess":excess,"probability_total_variation":tv,"edge_weighted_probability_tv":weighted_tv,"mean_largest_component_fraction":largest_mean,"effective_phenotypes":effective,"predicted_support":predicted_support,"target_support":target_support,"support_absolute_error":abs(predicted_support-target_support),"collapse_indicator":ordinary_collapse,"strict_collapse_indicator":strict_collapse,"hard_phenotype_utilisation":hard_utilisation,"supported_zero_winner_rate":supported_zero_rate,"minimum_supported_hard_fraction":minimum_supported_fraction,"mean_assignment_confidence":float(probs.max(1).mean()),"mean_assignment_entropy":float(np.mean(-np.sum(probs*np.log(probs+eps),axis=1))),**{f"predicted_fraction_{index}":float(predicted[index]) for index in range(K)},**{f"target_fraction_{index}":float(target[index]) for index in range(K)},**{f"composition_abs_error_class_{index}":float(composition_error[index]) for index in range(K)},**{f"hard_winner_fraction_class_{index}":float(hard_fraction[index]) for index in range(K)},**{f"target_supported_class_{index}":int(target_present[index]) for index in range(K)},**{f"zero_winner_supported_class_{index}":int(zero_winner[index]) for index in range(K)},**{f"tokens_class_{index}":int(counts[index]) for index in range(K)},**{f"components_class_{index}":int(component_count[index]) for index in range(K)},**{f"largest_component_fraction_class_{index}":largest[index] for index in range(K)}}

    best=None; rows=[]; repeat_maps={}; ensemble_student_states=[]
    for rep in range(args.repeat_seeds):
        seed_all(args.seed+rep)
        teach=Teacher().to(device)
        teacher_phase="frozen" if args.backbone_mode=="pet_ssl" else "scratch"
        opt=phase_optimizer(teach,teacher_phase); bt=None; bm=1e9; stale=0
        for ep in range(1,args.teacher_epochs+1):
            if args.backbone_mode=="pet_ssl" and ep==args.ssl_frozen_epochs+1:
                teacher_phase="finetune"; opt=phase_optimizer(teach,teacher_phase)
                bt=None; bm=1e9; stale=0
                print(f"[PHASE] teacher final SSL block fine-tuning starts at epoch {ep}; backbone_lr={args.ssl_backbone_lr}",flush=True)
            trm=teacher_epoch(teach,tr_loader,opt); vam=teacher_epoch(teach,va_loader,None)
            # Feature preservation is a constraint, not a hyperparameter-selection endpoint.
            auxiliary=(args.patient_hne_contrastive_weight*vam["patient_hne_contrastive"]+
                       args.class_balance_weight*vam["class_balance"]+
                       args.class_presence_weight*vam["class_presence"]) if args.checkpoint_auxiliary_losses else 0.0
            met=(vam["label"]+vam["ot"]+vam["hne_patch_anchor"]+
                 vam["pet_anchor"]+vam["cross_modal_local"]+
                 args.composition_jsd_weight*vam["composition_jsd"]+
                 args.moment_mean_weight*vam["moment_mean"]+
                 args.moment_variance_weight*vam["moment_variance"]+
                 args.spatial_tv_weight*vam["spatial_weighted_tv"]+auxiliary)
            if strict_ablation: met=vam["loss"]
            if np.isfinite(met) and met<bm: bm=met; bt={k:v.detach().cpu() for k,v in teach.state_dict().items()}; stale=0
            else: stale+=1
            if ep==1 or ep==args.teacher_epochs or ep%args.print_every==0:
                print(f"[fold {args.fold} rep {rep}] TEACH {ep}/{args.teacher_epochs} phase={teacher_phase} loss={trm['loss']:.4f} val_ot={vam['ot']:.4f} val_label={vam['label']:.4f} val_ssl={vam['ssl_preservation']:.4f}",flush=True)
            if stale>=args.patience and teacher_phase!="frozen": break
        if bt is None: raise RuntimeError("teacher training produced no finite spatial/H&E validation checkpoint")
        teach.load_state_dict({k:v.to(device) for k,v in bt.items()}); teach.eval()
        stu=Student().to(device)
        inc=stu.pet.load_state_dict(teach.pet.state_dict(),strict=False)
        print(f"[INIT] student.pet <- teacher.pet missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}",flush=True)
        student_phase="frozen" if args.backbone_mode=="pet_ssl" else "scratch"
        opt=phase_optimizer(stu,student_phase); bs=None; sm=1e9; bv=None; stale=0
        for ep in range(1,args.student_epochs+1):
            if args.backbone_mode=="pet_ssl" and ep==args.ssl_frozen_epochs+1:
                student_phase="finetune"; opt=phase_optimizer(stu,student_phase)
                bs=None; sm=1e9; bv=None; stale=0
                print(f"[PHASE] student final SSL block fine-tuning starts at epoch {ep}; backbone_lr={args.ssl_backbone_lr}",flush=True)
            trm=student_epoch(stu,teach,tr_loader,opt); vam=student_epoch(stu,teach,va_loader,None)
            auxiliary=(args.student_hne_contrastive_weight*vam["patient_hne_contrastive"]+
                       args.class_balance_weight*vam["class_balance"]+
                       args.class_presence_weight*vam["class_presence"]) if args.checkpoint_auxiliary_losses else 0.0
            met=(vam["label"]+vam["ot"]+vam["hne_patch_anchor"]+
                 vam["pet_anchor"]+vam["cross_modal_local"]+
                 args.composition_jsd_weight*vam["composition_jsd"]+
                 args.moment_mean_weight*vam["moment_mean"]+
                 args.moment_variance_weight*vam["moment_variance"]+
                 args.spatial_tv_weight*vam["spatial_weighted_tv"]+auxiliary)
            if strict_ablation: met=vam["loss"]
            if np.isfinite(met) and met<sm: sm=met; bs={k:v.detach().cpu() for k,v in stu.state_dict().items()}; bv=vam; stale=0
            else: stale+=1
            if ep==1 or ep==args.student_epochs or ep%args.print_every==0:
                print(f"[fold {args.fold} rep {rep}] STUD {ep}/{args.student_epochs} phase={student_phase} loss={trm['loss']:.4f} val_total={vam['loss']:.4f} val_ot={vam['ot']:.4f} val_label={vam['label']:.4f} val_ssl={vam['ssl_preservation']:.4f}",flush=True)
            if stale>=args.patience and student_phase!="frozen": break
        if bs is None: raise RuntimeError("student training produced no finite spatial/H&E validation checkpoint")
        torch.save({"state_dict":bt,"k":K,"label_names":names,"args":vars(args),"hne_dim":hne_dim},ckpt_dir/f"teacher_hvox_rep{rep}.pt"); torch.save({"state_dict":bs,"k":K,"label_names":names,"args":vars(args),"hne_dim":hne_dim},ckpt_dir/f"student_hvox_rep{rep}.pt")
        ensemble_student_states.append(bs)
        stu.load_state_dict({k:v.to(device) for k,v in bs.items()}); stu.eval(); repeat_maps[rep]={}
        repeat_loader=DataLoader(DS(va),batch_size=1,shuffle=False,num_workers=0,collate_fn=collate)
        with torch.no_grad():
            for batch in repeat_loader:
                prediction=stu(batch["x"].to(device),batch["mask"].to(device))
                repeat_maps[rep][batch["pid"][0]]=prediction["q"][0].cpu().numpy().astype(np.float32)
        row={"repeat":rep,"best_teacher_spatial_hne_objective":bm,"best_student_spatial_hne_objective":sm,
             "backbone_mode":args.backbone_mode,"teacher_final_phase":teacher_phase,"student_final_phase":student_phase,
             **{f"best_val_student_{k}":v for k,v in (bv or {}).items()}}; rows.append(row)
        if best is None or sm<best["score"]: best={"score":sm,"teacher":bt,"student":bs,"repeat":rep,"val":bv}
    stability_rows=[]
    repeat_ids=sorted(repeat_maps)
    for left_index,left in enumerate(repeat_ids):
        for right in repeat_ids[left_index+1:]:
            for pid in sorted(set(repeat_maps[left])&set(repeat_maps[right])):
                a_map=repeat_maps[left][pid].reshape(K,-1); b_map=repeat_maps[right][pid].reshape(K,-1)
                cosine=float(np.sum(a_map*b_map)/(np.linalg.norm(a_map)*np.linalg.norm(b_map)+1e-12))
                pa=a_map/a_map.sum(0,keepdims=True).clip(1e-8); pb=b_map/b_map.sum(0,keepdims=True).clip(1e-8); midpoint=.5*(pa+pb)
                js=float(.5*np.mean(np.sum(pa*np.log((pa+1e-8)/(midpoint+1e-8)),axis=0))+.5*np.mean(np.sum(pb*np.log((pb+1e-8)/(midpoint+1e-8)),axis=0)))
                agreement=float(np.mean(a_map.argmax(0)==b_map.argmax(0)))
                stability_rows.append({"patient_id":pid,"repeat_a":left,"repeat_b":right,"map_cosine":cosine,"map_jsd":js,"winner_agreement":agreement})
    pd.DataFrame(stability_rows).to_csv(fold_dir/"repeat_map_stability.csv",index=False)
    pd.DataFrame(rows).to_csv(fold_dir/"model_selection_ot_pseudovoxel.csv",index=False); pd.DataFrame(rows).to_csv(fold_dir/"model_selection.csv",index=False)
    hybrid=args.backbone_mode=="pet_ssl"
    grid_stride=8 if hybrid else 4
    map_source=(f"strict Habitat-v2 {args.strict_ablation_stage} PET-only deployment" if strict_ablation else
                ("PET-SSL-HVox distilled spatial student" if hybrid else "PET-only distilled CNN student"))
    model_type=(f"B3iTS_HVox_strict_{args.strict_ablation_stage}" if strict_ablation else
                ("PET_SSL_HVox_class_balanced_student" if hybrid else "B3iTS_OT_pseudovoxel_PET_only_student"))
    diag={"condition":args.condition_name,"strict_ablation_stage":args.strict_ablation_stage,
          "strict_cumulative_rank":strict_rank,"pet_ssl_weight":args.pet_ssl_weight if strict_ablation else 0.0,
          "teacher_student_distillation_active":not strict_ablation,
          "patient_hne_alignment_active":(not strict_ablation) or strict_use_alignment,
          "local_soft_assignment_active":strict_ablation and strict_use_soft and not strict_use_ot,
          "sinkhorn_ot_active":(not strict_ablation) or strict_use_ot,
          "assignment_method":args.assignment_method,
          "cosine_cost":"1 - dot(L2-normalized PET location, L2-normalized projected H&E patch)",
          "source_marginal":"uniform over active PET grid locations",
          "target_marginal":args.marginal_scheme,"epsilon":args.ot_epsilon,
          "assignment_temperature":args.assignment_temperature,"sinkhorn_max_iterations":args.ot_iters,
          "sinkhorn_tolerance":args.ot_tolerance,"sinkhorn_check_every":args.ot_check_every,
          "stop_gradient_cost_features_for_transport":True,"stop_gradient_transport_plan":True,
          "local_semantic_space_trainable":True,
          "phenotype_anchor_definition":"shared learned L2-normalized anchors; labelled H&E patch CE plus PET-class and cross-modal class-mean alignment",
          "hne_patch_anchor_weight":args.hne_patch_anchor_weight,
          "pet_anchor_weight":args.pet_anchor_weight,
          "cross_modal_local_weight":args.cross_modal_local_weight,
          "composition_jsd_weight":args.composition_jsd_weight,
          "moment_mean_weight":args.moment_mean_weight,
          "moment_variance_weight":args.moment_variance_weight,
          "patient_hne_contrastive_weight":args.patient_hne_contrastive_weight,
          "hard_negative_weight":args.hard_negative_weight,
          "hard_negative_temperature":args.hard_negative_temperature,
          "multiscale_fusion":args.multiscale_fusion,
          "checkpoint_auxiliary_losses":args.checkpoint_auxiliary_losses,
          "teacher_ot_weight":args.teacher_ot_weight,"student_ot_weight":args.student_ot_weight,
          "spatial_regularisation":"PET-intensity-boundary-aware probability total variation on dense PET-grid features",
          "spatial_tv_weight":args.spatial_tv_weight,"spatial_edge_sigma":args.spatial_edge_sigma,
          "spatial_neighbourhood":args.spatial_neighbourhood,
          "spatial_boundary_weight":"exp(-abs(delta quantitative PET)/spatial_edge_sigma)",
          "class_balance_weight":args.class_balance_weight,
          "class_presence_weight":args.class_presence_weight,
          "class_presence_threshold":args.class_presence_threshold,
          "minimum_winner_fraction":args.minimum_winner_fraction,
          "winner_target_ratio":args.winner_target_ratio,
          "soft_winner_temperature":args.soft_winner_temperature,
          "backbone_mode":args.backbone_mode,
          "pretrained_ssl_checkpoint":str(Path(args.ssl_checkpoint).resolve()) if hybrid else "",
          "ssl_backbone_initially_frozen":hybrid,
          "ssl_frozen_epochs":args.ssl_frozen_epochs if hybrid else 0,
          "ssl_finetuned_modules":f"body[{args.ssl_last_block_start}:24]" if hybrid else "all scratch CNN modules",
          "ssl_backbone_lr":args.ssl_backbone_lr if hybrid else np.nan,
          "ssl_feature_distill_weight":args.ssl_feature_distill_weight if hybrid else 0.0,
          "ssl_global_head_frozen":hybrid,
          "input_normalization":"dual channel: robust PET plus outer-training-only standardized log1p nonnegative raw PET" if args.quantitative_pet_channel else ("whole bbox+8 crop Z-score matching SSL pretraining" if hybrid else "tumour-mask robust IQR"),
          "active_mask_downsampling":"adaptive 3-D max pooling",
          "shuffled_hne_negative_control":args.shuffle_hne_within_split,
          "grid_correspondence":f"feature grid is a deterministic stride-{grid_stride} representation of the resized bbox+8 PET crop",
          "primary_map_source":map_source,"selection_uses_retrieval":False,
          "selection_uses_clinical_labels":False,"retrieval_evaluated_after_selection_only":True}
    diag.update({k:(best.get("val") or {}).get(k,np.nan) for k in diag_keys})
    pd.DataFrame([diag]).to_csv(fold_dir/"assignment_diagnostics.csv",index=False)
    (fold_dir/"ot_mechanism.json").write_text(json.dumps(diag,indent=2)+"\n")
    payload={"state_dict":best["student"],"teacher_state_dict":best["teacher"],"k":K,
             "label_names":names,"prototype_label_names":names,"args":vars(args),"hne_dim":hne_dim,
             "quantitative_pet_stats":quantitative_pet_stats,
             "model_type":model_type,"student_init_from_teacher_pet":True,
             "strict_ablation_stage":args.strict_ablation_stage,
             "teacher_student_distillation_active":not strict_ablation,
             "ot_pseudovoxel_supervision":bool((not strict_ablation) or strict_use_ot),"pretrained_ssl_checkpoint":args.ssl_checkpoint,
             "selection_uses_retrieval":False,"retrieval_evaluated_after_selection_only":True}
    if args.ensemble_repeats:
        payload["ensemble_state_dicts"]=ensemble_student_states
        payload["ensemble_definition"]="arithmetic mean of repeat predictions followed by embedding renormalisation"
    torch.save(payload, ckpt_dir/"best_model.pt")
    payload2=dict(payload); payload2.pop("teacher_state_dict",None)
    torch.save(payload2,ckpt_dir/"best_student_model.pt")
    export_states=ensemble_student_states if args.ensemble_repeats else [best["student"]]
    export_models=[]
    for state in export_states:
        member=Student().to(device);member.load_state_dict({k:v.to(device) for k,v in state.items()});member.eval();export_models.append(member)
    def ensemble_forward(x,mask):
        outputs=[member(x,mask) for member in export_models]
        if len(outputs)==1:return outputs[0]
        averaged={}
        for key in outputs[0]:
            if not torch.is_tensor(outputs[0][key]):continue
            value=torch.stack([output[key] for output in outputs]).mean(0)
            if key in ("z_hot","z_student","z_global","local_z","ssl_global","ssl_global_reference"):
                value=F.normalize(value,dim=1)
            averaged[key]=value
        averaged["q"]=torch.stack([output["q"] for output in outputs]).mean(0)
        averaged["mass"]=averaged["q"].flatten(2).sum(-1).clamp_min(1e-6)
        averaged["mass_norm"]=averaged["mass"]/averaged["mass"].sum(1,keepdim=True).clamp_min(1e-6)
        return averaged
    (ckpt_dir/"ensemble_manifest.json").write_text(json.dumps({"enabled":bool(args.ensemble_repeats),"members":len(export_models),"repeat_checkpoints":[f"student_hvox_rep{rep}.pt" for rep in range(len(export_models))]},indent=2)+"\n")
    exp_ids=sorted(set(tr)|set(va)|set(te)); loader=DataLoader(DS(exp_ids),batch_size=1,shuffle=False,num_workers=0,collate_fn=collate)
    split={p:"train" for p in tr}; split.update({p:"val" for p in va}); split.update({p:"test" for p in te})
    pids=[]; splits=[]; zh=[]; zg=[]; zphen=[[] for _ in range(K)]; zssl=[]; zssl_reference=[]; hrows=[]; spatial_rows=[]; descriptor_rows=[]
    with torch.no_grad():
        for b in loader:
            pid=b["pid"][0]; so=ensemble_forward(b["x"].to(device),b["mask"].to(device))
            pids.append(pid); splits.append(split.get(pid,"unknown"))
            zh.append(so["z_student"][0].cpu().numpy()); zg.append(so["z_global"][0].cpu().numpy())
            if hybrid:
                zssl.append(so["ssl_global"][0].cpu().numpy())
                zssl_reference.append(so["ssl_global_reference"][0].cpu().numpy())
            mass=so["mass"][0].cpu().numpy(); mn=mass/max(mass.sum(),1e-8); yd=cache[pid]["ydist"].numpy()
            q=so["q"][0].cpu().numpy(); mask_grid=so["mask_down"][0,0].cpu().numpy()>0
            local=so["local_z"][0].cpu().numpy(); input_channel=1 if b["x"].shape[1]>1 else 0
            pet_grid=F.interpolate(b["x"][:,input_channel:input_channel+1].to(device),size=q.shape[-3:],mode="trilinear",align_corners=False)[0,0].cpu().numpy()
            for kk in range(K):
                weights=q[kk]*mask_grid; vector=(local*weights[None]).reshape(local.shape[0],-1).sum(1)/max(weights.sum(),1e-8)
                vector=vector/max(np.linalg.norm(vector),1e-8); zphen[kk].append(vector.astype(np.float32))
                values=pet_grid[mask_grid]; wvalues=weights[mask_grid]; mean_pet=float(np.sum(wvalues*values)/max(wvalues.sum(),1e-8)); variance_pet=float(np.sum(wvalues*(values-mean_pet)**2)/max(wvalues.sum(),1e-8))
                descriptor_rows.append({"patient_id":pid,"fold":args.fold,"split":split.get(pid,"unknown"),"phenotype_id":kk,"phenotype":names[kk],"soft_volume_fraction":float(mn[kk]),"quantitative_log_pet_mean_z":mean_pet,"quantitative_log_pet_sd_z":float(np.sqrt(max(variance_pet,0.0)))})
            bbox=b["bbox"][0].cpu().numpy(); original_shape=b["original_shape"][0].cpu().numpy()
            np.savez_compressed(hot_dir/f"{pid}_dense_map.npz",prototype_probabilities=q.astype(np.float32),active_mask=mask_grid.astype(np.uint8),pet_grid=pet_grid.astype(np.float32),bbox_zyx=bbox.astype(np.int32),original_shape_zyx=original_shape.astype(np.int32),resized_shape_zyx=np.asarray(fixed,dtype=np.int32),feature_grid_shape_zyx=np.asarray(q.shape[-3:],dtype=np.int32),phenotype_names=np.asarray(names),patient_id=pid,fold=args.fold,split=split.get(pid,"unknown"),primary_map_source=map_source,grid_stride_zyx=np.asarray([grid_stride]*3,dtype=np.int32))
            spatial_rows.append(spatial_characterisation(pid,split.get(pid,"unknown"),q,mask_grid,pet_grid,cache[pid]["empirical_dist"].numpy()))
            for kk in range(K):
                w=q[kk]; zz,yy,xx=np.indices(w.shape); hrows.append({"patient_id":pid,"fold":args.fold,"split":split.get(pid,"unknown"),"method":"PET_SSL_HVox_hotspot" if hybrid else "B3iTS_HVox_hotspot","prototype_id":kk,"prototype_hne_label":names[kk],"prototype_mass":float(mass[kk]),"prototype_mass_fraction":float(mn[kk]),"target_hne_label_fraction":float(yd[kk]),"centroid_z_resized":round(float((zz*w).sum()/max(w.sum(),1e-8)),3),"centroid_y_resized":round(float((yy*w).sum()/max(w.sum(),1e-8)),3),"centroid_x_resized":round(float((xx*w).sum()/max(w.sum(),1e-8)),3),"strict_ablation_stage":args.strict_ablation_stage,"ot_pseudovoxel_supervision":bool((not strict_ablation) or strict_use_ot)})
    pids=np.asarray(pids); splits=np.asarray(splits); zh=np.stack(zh).astype(np.float32); zg=np.stack(zg).astype(np.float32)
    for prefix in ["B3iTS_HVox","B3iTS_OT","B3iTS_HNElabel","B3iTS","B3i"]:
        np.savez_compressed(emb_dir/f"{prefix}_hotspot.npz",patient_ids=pids,pids=pids,embeddings=zh,z=zh,split=splits)
        np.savez_compressed(emb_dir/f"{prefix}_global.npz",patient_ids=pids,pids=pids,embeddings=zg,z=zg,split=splits)
    phenotype_slugs=["aggressiveness","instability","suppression"]
    for kk,slug in enumerate(phenotype_slugs):
        vectors=np.stack(zphen[kk]).astype(np.float32)
        np.savez_compressed(emb_dir/f"B3iTS_HVox_{slug}.npz",patient_ids=pids,pids=pids,embeddings=vectors,z=vectors,split=splits,phenotype_name=names[kk])
    if hybrid:
        current=np.stack(zssl).astype(np.float32); reference=np.stack(zssl_reference).astype(np.float32)
        np.savez_compressed(emb_dir/"PET_SSL_HVox_preserved_global.npz",patient_ids=pids,pids=pids,embeddings=current,z=current,split=splits)
        np.savez_compressed(emb_dir/"PET_SSL_original_global_reference.npz",patient_ids=pids,pids=pids,embeddings=reference,z=reference,split=splits)
        preservation_cosine=np.sum(current*reference,axis=1)
        pd.DataFrame({"patient_id":pids,"split":splits,"cosine_to_original_ssl":preservation_cosine}).to_csv(emb_dir/"ssl_feature_preservation_audit.csv",index=False)

    # Technical audit: hotspot and global must not be numerically identical.
    diff=zh-zg; l2=np.linalg.norm(diff,axis=1)
    cos=np.sum(zh*zg,axis=1)/(np.linalg.norm(zh,axis=1)*np.linalg.norm(zg,axis=1)+1e-12)
    audit={"exact_equal":bool(np.array_equal(zh,zg)),"allclose_atol_1e_7":bool(np.allclose(zh,zg,atol=1e-7,rtol=0.0)),"mean_l2_difference":float(np.mean(l2)),"min_l2_difference":float(np.min(l2)),"max_l2_difference":float(np.max(l2)),"mean_cosine_hotspot_vs_global":float(np.mean(cos)),"min_cosine_hotspot_vs_global":float(np.min(cos)),"max_cosine_hotspot_vs_global":float(np.max(cos)),"n_patients":int(len(pids))}
    (emb_dir/"hotspot_global_embedding_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")

    pd.DataFrame(descriptor_rows).to_csv(emb_dir/"phenotype_quantitative_spatial_descriptors.csv",index=False)
    pd.DataFrame(hrows).to_csv(hot_dir/"b3its_hvox_hotspot_assignments.csv",index=False); pd.DataFrame(hrows).to_csv(hot_dir/"b3its_hotspot_assignments.csv",index=False)
    pd.DataFrame(spatial_rows).to_csv(fold_dir/"spatial_characterisation_metrics.csv",index=False)
    print(f"[OK] B3iTS-HVox complete: {fold_dir}",flush=True)

if __name__ == "__main__": main()
