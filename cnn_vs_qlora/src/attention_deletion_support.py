"""Model loading, PET geometry and feature-location deletion utilities."""
from __future__ import annotations

import argparse

import json

import math

import subprocess

import random

from pathlib import Path

from typing import Any

import numpy as np

import pandas as pd

import torch

import torch.nn as nn

import torch.nn.functional as F

def read_csv(path: str | Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")

def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]

def parse_ints(text: str) -> list[int]:
    vals = [int(x) for x in parse_list(text)]
    if not vals:
        raise SystemExit("[FAIL] integer list is empty.")
    return vals

def parse_floats(text: str) -> list[float]:
    vals = [float(x) for x in parse_list(text)]
    if not vals:
        raise SystemExit("[FAIL] fraction list is empty.")
    for v in vals:
        if v <= 0 or v >= 1:
            raise SystemExit(f"[FAIL] deletion fractions must be in (0,1), got {v}")
    return vals

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def safe_torch_load(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))

def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0 or n_boot <= 0:
        return float("nan"), float("nan")
    means = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=values.size, replace=True)
        means.append(float(np.mean(sample)))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def split_ids(cv: pd.DataFrame, fold: int) -> tuple[set[str], set[str], set[str]]:
    col = "patient_id" if "patient_id" in cv.columns else "pid"
    if col not in cv.columns:
        raise SystemExit("[FAIL] CV manifest must contain patient_id or pid")
    cv = cv.copy()
    cv[col] = cv[col].astype(str).str.strip()

    if "split" in cv.columns:
        f = cv["fold"].astype(int) == int(fold)
        s = cv["split"].astype(str).str.lower()
        tr = set(cv[f & s.isin(["train", "training"])][col])
        va = set(cv[f & s.isin(["val", "valid", "validation"])][col])
        te = set(cv[f & s.isin(["test", "heldout", "held_out", "held-out"])][col])
        if not va:
            va = set(te)
        return tr, va, te

    te = set(cv[cv["fold"].astype(int) == int(fold)][col])
    allp = set(cv[col])
    return allp - te, te, te

def load_nii(path: str | Path) -> np.ndarray:
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

def standardize_pet(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = x[mask > 0]
    if vals.size == 0:
        vals = x[np.isfinite(x)]
    if vals.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    med = float(np.nanmedian(vals))
    q1, q3 = np.nanpercentile(vals, [25, 75])
    scale = max(float(q3 - q1), 1e-6)
    return np.clip((x - med) / scale, -5, 8).astype(np.float32)

def resolve_volume_columns(man: pd.DataFrame) -> tuple[str, str]:
    pet_candidates = ["pet_path", "PET_path", "image_path", "volume_path", "nii_path"]
    seg_candidates = ["seg_path", "mask_path", "segmentation_path", "tumour_mask_path", "tumor_mask_path"]
    pet_col = next((c for c in pet_candidates if c in man.columns), None)
    seg_col = next((c for c in seg_candidates if c in man.columns), None)
    if pet_col is None or seg_col is None:
        raise SystemExit(
            "[FAIL] volume manifest must contain PET and segmentation columns. "
            f"Found columns: {list(man.columns)}"
        )
    return pet_col, seg_col

def crop_and_resize_patient(
    row: pd.Series,
    pet_col: str,
    seg_col: str,
    fixed_shape: tuple[int, int, int],
    bbox_margin: int,
    mask_axis_order: str,
    tumour_label: int,
    quantitative_pet_stats: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    pet = load_nii(Path(str(row[pet_col])))
    seg = load_nii(Path(str(row[seg_col])))

    required_bbox = ["z_min", "z_max", "y_min", "y_max", "x_min", "x_max"]
    if not all(c in row.index for c in required_bbox):
        mask = seg == tumour_label
        idx = np.argwhere(mask)
        if idx.size == 0:
            raise RuntimeError("No tumour-label voxels found and bbox columns are missing.")
        z0, y0, x0 = idx.min(axis=0)
        z1, y1, x1 = idx.max(axis=0) + 1
    else:
        z0 = int(row["z_min"])
        z1 = int(row["z_max"]) + 1
        y0 = int(row["y_min"])
        y1 = int(row["y_max"]) + 1
        x0 = int(row["x_min"])
        x1 = int(row["x_max"]) + 1

    z0 = max(0, z0 - bbox_margin)
    y0 = max(0, y0 - bbox_margin)
    x0 = max(0, x0 - bbox_margin)
    z1 = min(pet.shape[0], z1 + bbox_margin)
    y1 = min(pet.shape[1], y1 + bbox_margin)
    x1 = min(pet.shape[2], x1 + bbox_margin)

    sl = np.s_[z0:z1, y0:y1, x0:x1] if mask_axis_order == "zyx" else np.s_[x0:x1, y0:y1, z0:z1]
    pc_raw = pet[sl]
    mc = (seg[sl] == tumour_label).astype(np.float32)
    pc = standardize_pet(pc_raw, mc)
    quant = np.log1p(np.clip(np.nan_to_num(pc_raw,nan=0.0,posinf=0.0,neginf=0.0),0.0,None)).astype(np.float32)
    quant = np.clip((quant-float(quantitative_pet_stats["mean"]))/max(float(quantitative_pet_stats["std"]),1e-8),-5,8)

    if mask_axis_order == "xyz":
        pc = np.transpose(pc, (2, 1, 0))
        quant = np.transpose(quant, (2, 1, 0))
        mc = np.transpose(mc, (2, 1, 0))

    x = torch.from_numpy(np.stack([pc,quant],axis=0)[None]).float()
    m = torch.from_numpy(mc[None, None]).float()
    x = F.interpolate(x, size=fixed_shape, mode="trilinear", align_corners=False)[0].contiguous()
    m = F.interpolate(m, size=fixed_shape, mode="nearest")[0].contiguous()
    return x, m

class AttrDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__

class PET(nn.Module):
    def __init__(self, args: AttrDict, K: int):
        super().__init__()
        self.args = args
        c = int(args.base_channels)
        dim = c * 4
        proj = int(args.projection_dim)

        self.body = nn.Sequential(
            nn.Conv3d(2, c, 3, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
            nn.Conv3d(c, c, 3, stride=2, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
            nn.Conv3d(c, c * 2, 3, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
            nn.Conv3d(c * 2, c * 2, 3, stride=2, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
            nn.Conv3d(c * 2, c * 4, 3, padding=1), nn.InstanceNorm3d(c * 4), nn.GELU(),
        )
        if bool(args.multiscale_fusion):
            self.skip_proj=nn.Conv3d(c,dim,1,bias=False)
            self.fuse_norm=nn.InstanceNorm3d(dim,affine=True)
        self.pet_proj = nn.Sequential(nn.Linear(dim, proj), nn.LayerNorm(proj))
        self.local_proj = nn.Conv3d(dim, proj, 1)
        self.phenotype_anchors = nn.Parameter(torch.randn(K,proj)/math.sqrt(proj))
        hdim = max(dim // 2, 4)
        self.hotspot_score = nn.Sequential(
            nn.Conv3d(dim, hdim, 1), nn.GELU(), nn.InstanceNorm3d(hdim), nn.Conv3d(hdim, 1, 1)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor, delete_flat_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        args = self.args
        eps = 1e-8
        if bool(args.multiscale_fusion):
            middle=self.body[:6](x)
            f=self.body[6:](middle)
            skip=self.skip_proj(F.adaptive_avg_pool3d(middle,output_size=f.shape[-3:]))
            f=self.fuse_norm(f+skip)
        else:
            f = self.body(x)
        md = F.adaptive_max_pool3d(mask, output_size=f.shape[-3:])

        if delete_flat_idx is not None and delete_flat_idx.numel() > 0:
            md = md.clone()
            flat = md.flatten(2)
            flat[:, :, delete_flat_idx.long()] = 0.0
            md = flat.view_as(md)

        local_z=F.normalize(self.local_proj(f),dim=1);anchors=F.normalize(self.phenotype_anchors,dim=-1)
        logits=torch.einsum("bcdhw,kc->bkdhw",local_z,anchors)/max(float(args.anchor_temperature),1e-6)
        q = torch.softmax(logits, dim=1) * md
        mass = q.flatten(2).sum(-1).clamp_min(1e-6)
        mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
        ge = (f * md).flatten(2).sum(-1) / md.flatten(2).sum(-1).clamp_min(1e-6)

        qsum = q.sum(1, keepdim=True).clamp_min(eps)
        proto_conf = (q / qsum).amax(1, keepdim=True)
        raw_hot = self.hotspot_score(f) + float(args.hotspot_confidence_weight) * torch.log(proto_conf.clamp_min(eps))
        raw_hot = raw_hot.masked_fill(md <= 0, -1e4)
        temp = max(float(args.hotspot_pooling_temperature), 1e-6)
        hot_w = torch.softmax(raw_hot.flatten(2) / temp, dim=-1).view_as(raw_hot) * md
        hot_w = hot_w / hot_w.flatten(2).sum(-1).view(hot_w.shape[0], 1, 1, 1, 1).clamp_min(eps)
        hot = (f * hot_w).flatten(2).sum(-1)

        return {
            "z_hot": F.normalize(self.pet_proj(hot), dim=-1),
            "z_student": F.normalize(self.pet_proj(hot), dim=-1),
            "z_global": F.normalize(self.pet_proj(ge), dim=-1),
            "q": q,
            "mass": mass,
            "mass_norm": mass_norm,
            "mask_down": md,
            "local_z": local_z,
            "hot_w": hot_w,
            "hot_raw": raw_hot,
        }

class Student(nn.Module):
    def __init__(self, args: AttrDict, K: int):
        super().__init__()
        self.pet = PET(args, K)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, delete_flat_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return self.pet(x, mask, delete_flat_idx=delete_flat_idx)

class EnsembleStudent(nn.Module):
    """Prediction ensemble; repeat members are not statistical replicates."""
    def __init__(self,members:list[Student]):
        super().__init__();self.members=nn.ModuleList(members)
    def forward(self,x,mask,delete_flat_idx=None):
        outputs=[member(x,mask,delete_flat_idx=delete_flat_idx) for member in self.members]
        averaged={}
        for key in outputs[0]:
            if not torch.is_tensor(outputs[0][key]):continue
            value=torch.stack([output[key] for output in outputs]).mean(0)
            if key in ("z_hot","z_student","z_global","local_z"):
                value=F.normalize(value,dim=1)
            averaged[key]=value
        averaged["q"]=torch.stack([output["q"] for output in outputs]).mean(0)
        averaged["mass"]=averaged["q"].flatten(2).sum(-1).clamp_min(1e-6)
        averaged["mass_norm"]=averaged["mass"]/averaged["mass"].sum(1,keepdim=True).clamp_min(1e-6)
        return averaged

def args_from_checkpoint(payload: dict[str, Any]) -> AttrDict:
    raw = dict(payload.get("args", {}))
    defaults = {
        "base_channels": 8,
        "projection_dim": 128,
        "temperature": 0.15,
        "fixed_shape": "48,48,48",
        "bbox_margin": 4,
        "mask_axis_order": "zyx",
        "tumour_label": 1,
        "hotspot_pooling_temperature": 0.50,
        "hotspot_confidence_weight": 1.0,
        "anchor_temperature": 0.10,
        "multiscale_fusion": False,
    }
    for k, v in defaults.items():
        raw.setdefault(k, v)
    return AttrDict(raw)

def load_student_from_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    allow_untrained_hotspot_score: bool = False,
) -> tuple[Student, AttrDict, int, list[str], dict[str, Any]]:
    payload = safe_torch_load(ckpt_path, device)
    args = args_from_checkpoint(payload)
    K = int(payload.get("k", len(payload.get("label_names", [])) or 3))
    label_names = list(payload.get("label_names", [f"prototype_{i}" for i in range(K)]))
    states=payload.get("ensemble_state_dicts") or [payload.get("state_dict",payload)]
    members=[];missing=[];unexpected=[]
    for state in states:
        member=Student(args,K).to(device);incompatible=member.load_state_dict(state,strict=False);missing.extend(incompatible.missing_keys);unexpected.extend(incompatible.unexpected_keys);members.append(member)
    model=EnsembleStudent(members).to(device) if len(members)>1 else members[0]
    missing_hotspot = [k for k in missing if "hotspot_score" in k]
    if missing_hotspot and not allow_untrained_hotspot_score:
        raise SystemExit(
            "[FAIL] The checkpoint does not contain trained hotspot_score weights. "
            "Retrain with the fixed B3iTS-HVox trainer, or use --attention-source prototype_confidence. "
            f"Missing keys: {missing_hotspot}"
        )
    model.eval()
    return model, args, K, label_names, {"missing_keys": missing, "unexpected_keys": unexpected,"quantitative_pet_stats":payload.get("quantitative_pet_stats",{})}

@torch.no_grad()
def run_patient(
    model: Student,
    x: torch.Tensor,
    mask: torch.Tensor,
    device: torch.device,
    delete_flat_idx: torch.Tensor | None = None,
) -> dict[str, Any]:
    x = x.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)
    if delete_flat_idx is not None:
        delete_flat_idx = delete_flat_idx.to(device)
    out = model(x, mask, delete_flat_idx=delete_flat_idx)
    z_hot = out["z_hot"][0].detach().cpu().numpy().astype(np.float32)
    z_hot = z_hot / (np.linalg.norm(z_hot) + 1e-12)
    z_global = out["z_global"][0].detach().cpu().numpy().astype(np.float32)
    z_global = z_global / (np.linalg.norm(z_global) + 1e-12)
    mass_norm = out["mass_norm"][0].detach().cpu().numpy().astype(np.float32)
    pred_proto = int(np.argmax(mass_norm))
    return {
        "z_hot": z_hot,
        "z_global": z_global,
        "mass_norm": mass_norm,
        "pred_proto": pred_proto,
        "prototype_confidence": float(mass_norm[pred_proto]),
        "mask_down": out["mask_down"][0, 0].detach().cpu().numpy().astype(np.float32),
        "hot_w": out["hot_w"][0, 0].detach().cpu().numpy().astype(np.float32),
        "q": out["q"][0].detach().cpu().numpy().astype(np.float32),
    }

def active_flat_indices(mask_down: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(mask_down).reshape(-1) > 0)[0].astype(np.int64)

def score_flat_locations(out: dict[str, Any], attention_source: str) -> np.ndarray:
    mask_flat = out["mask_down"].reshape(-1)
    if attention_source == "hot_w":
        score = out["hot_w"].reshape(-1)
    elif attention_source == "prototype_confidence":
        q = out["q"]
        qsum = q.sum(axis=0, keepdims=False)
        qnorm = q / np.maximum(qsum[None, ...], 1e-8)
        score = qnorm.max(axis=0).reshape(-1)
    elif attention_source == "prototype_entropy_inverse":
        q = out["q"]
        qsum = q.sum(axis=0, keepdims=False)
        qnorm = q / np.maximum(qsum[None, ...], 1e-8)
        entropy = -(qnorm * np.log(np.maximum(qnorm, 1e-8))).sum(axis=0)
        score = (-entropy).reshape(-1)
    else:
        raise ValueError(f"Unknown attention_source: {attention_source}")
    score = np.asarray(score, dtype=np.float32)
    score[mask_flat <= 0] = np.nan
    return score

def deletion_indices(strategy: str, score: np.ndarray, active: np.ndarray, n_delete: int, rng: random.Random) -> np.ndarray:
    active = np.asarray(active, dtype=np.int64)
    n_delete = min(max(0, n_delete), len(active))
    if strategy == "top_attention":
        return active[np.argsort(-score[active])][:n_delete].astype(np.int64)
    if strategy == "low_attention":
        return active[np.argsort(score[active])][:n_delete].astype(np.int64)
    if strategy == "random":
        return np.asarray(rng.sample(active.tolist(), n_delete), dtype=np.int64)
    raise ValueError(strategy)

def load_gallery(npz_path: Path, db_splits: set[str]) -> tuple[np.ndarray, list[str]]:
    npz = np.load(npz_path, allow_pickle=True)
    arr = None
    for key in ("embeddings", "z", "z_hot", "X"):
        if key in npz.files:
            arr = np.asarray(npz[key], dtype=np.float32)
            break
    if arr is None:
        raise SystemExit(f"[FAIL] No embedding array in {npz_path}; keys={npz.files}")
    pids = None
    for key in ("patient_ids", "pids"):
        if key in npz.files:
            pids = [str(x) for x in npz[key].tolist()]
            break
    if pids is None:
        raise SystemExit(f"[FAIL] No pids/patient_ids in {npz_path}; keys={npz.files}")
    if "split" in npz.files and db_splits:
        splits = [str(x).lower() for x in npz["split"].tolist()]
        keep = [i for i, s in enumerate(splits) if s in db_splits]
        arr = arr[keep]
        pids = [pids[i] for i in keep]
    arr = arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)
    return arr.astype(np.float32), pids

def topk_ids(query: np.ndarray, gallery: np.ndarray, pids: list[str], k: int, exclude_pid: str = "") -> list[str]:
    q = np.asarray(query, dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-12)
    sims = gallery @ q
    order = np.argsort(-sims)
    out: list[str] = []
    for idx in order:
        pid = str(pids[int(idx)])
        if exclude_pid and pid == exclude_pid:
            continue
        out.append(pid)
        if len(out) >= k:
            break
    return out

def summarise(long_df: pd.DataFrame, ks: list[int], n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    group_cols = ["method", "attention_source", "deletion_strategy", "deletion_fraction"]
    rows = []
    for keys, g in long_df.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        row["n_rows"] = int(len(g))
        row["n_patients"] = int(g["patient_id"].astype(str).nunique())
        for metric in ["delta_confidence", "delta_embedding", "delta_global_embedding"]:
            vals = g[metric].to_numpy(float)
            lo, hi = bootstrap_ci(vals, rng, n_boot)
            row[f"{metric}_mean"] = float(np.nanmean(vals))
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        for k in ks:
            col = f"stability_at_{k}"
            if col in g.columns:
                vals = g[col].to_numpy(float)
                lo, hi = bootstrap_ci(vals, rng, n_boot)
                row[f"{col}_mean"] = float(np.nanmean(vals))
                row[f"{col}_ci_low"] = lo
                row[f"{col}_ci_high"] = hi
        rows.append(row)
    summary = pd.DataFrame(rows)

    effect_rows = []
    for (method, attention_source, frac), g in long_df.groupby(["method", "attention_source", "deletion_fraction"]):
        top = g[g["deletion_strategy"] == "top_attention"]
        rand = g[g["deletion_strategy"] == "random"]
        if top.empty or rand.empty:
            continue
        top_patient = top.groupby("patient_id", as_index=False).agg(
            top_delta_confidence=("delta_confidence", "mean"),
            top_delta_embedding=("delta_embedding", "mean"),
            top_delta_global_embedding=("delta_global_embedding", "mean"),
            **{f"top_stability_at_{k}": (f"stability_at_{k}", "mean") for k in ks if f"stability_at_{k}" in top.columns},
        )
        rand_patient = rand.groupby("patient_id", as_index=False).agg(
            random_delta_confidence=("delta_confidence", "mean"),
            random_delta_embedding=("delta_embedding", "mean"),
            random_delta_global_embedding=("delta_global_embedding", "mean"),
            **{f"random_stability_at_{k}": (f"stability_at_{k}", "mean") for k in ks if f"stability_at_{k}" in rand.columns},
        )
        m = top_patient.merge(rand_patient, on="patient_id", how="inner")
        if m.empty:
            continue
        row = {
            "method": method,
            "attention_source": attention_source,
            "deletion_fraction": frac,
            "n_patients": int(len(m)),
            "top_minus_random_delta_confidence_mean": float((m["top_delta_confidence"] - m["random_delta_confidence"]).mean()),
            "top_minus_random_delta_embedding_mean": float((m["top_delta_embedding"] - m["random_delta_embedding"]).mean()),
            "top_minus_random_delta_global_embedding_mean": float((m["top_delta_global_embedding"] - m["random_delta_global_embedding"]).mean()),
        }
        for k in ks:
            tc, rc = f"top_stability_at_{k}", f"random_stability_at_{k}"
            if tc in m.columns and rc in m.columns:
                row[f"top_minus_random_stability_at_{k}_mean"] = float((m[tc] - m[rc]).mean())
        effect_rows.append(row)
    return summary, pd.DataFrame(effect_rows)
