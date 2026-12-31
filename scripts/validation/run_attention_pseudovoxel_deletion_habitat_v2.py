#!/usr/bin/env python3
"""Attention/pseudo-voxel deletion validation for B3iTS-HVox.

This script is the B3iTS-HVox counterpart of run_attention_tile_deletion_cv.py.
The original script deletes explicit PET JSON tiles for B1/B2/B3. B3iTS-HVox
uses a 3D PET crop and treats downstream feature-grid locations as implicit
PET pseudo-voxels, so this script deletes selected feature-grid locations by
masking them after the PET encoder, without retraining the model.
"""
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



# ---------------------------------------------------------------------
# Training-launcher compatible defaults and volume-manifest construction
# ---------------------------------------------------------------------

def repo_root_from_script() -> Path:
    """Return repository root assuming this script is under scripts/validation."""
    try:
        return Path(__file__).resolve().parents[2]
    except Exception:
        return Path.cwd()


def default_hvox_results_root(study_tag: str, out_root: str | Path) -> Path:
    """Match run_b3i_ts_hvox_pipeline.py: results/<study>/internal_cv_b3i_ts_hvox."""
    return Path(out_root) / study_tag / "internal_cv_b3i_ts_hvox"


def default_volume_manifest_path(study_tag: str, data_root: str | Path) -> Path:
    """Match run_b3i_ts_hvox_pipeline.py: data/<study>/b3i/b3i_volume_manifest.csv."""
    return Path(data_root) / study_tag / "b3i" / "b3i_volume_manifest.csv"


def default_deletion_out_dir(study_tag: str, out_root: str | Path) -> Path:
    return Path(out_root) / study_tag / "attention_pseudovoxel_deletion_b3its_hvox"


def build_volume_manifest_if_needed(
    source_manifest_csv: Path | None,
    volume_manifest_csv: Path,
    tumour_label: int,
    mask_axis_order: str,
    windows_drive_map: list[str],
    force_rebuild: bool,
    dry_run: bool,
) -> None:
    """Build the same B3i volume manifest used by the B3iTS-HVox training launcher."""
    if volume_manifest_csv.exists() and not force_rebuild:
        print(f"[INFO] Using existing B3i volume manifest: {volume_manifest_csv}", flush=True)
        return

    if source_manifest_csv is None:
        raise SystemExit(
            "[FAIL] Missing volume manifest CSV and no --source-manifest-csv was provided.\n"
            f"Expected volume manifest: {volume_manifest_csv}\n"
            "Pass either --volume-manifest-csv or --source-manifest-csv."
        )

    if not source_manifest_csv.is_file():
        raise SystemExit(f"[FAIL] Missing source manifest CSV: {source_manifest_csv}")

    builder = repo_root_from_script() / "scripts" / "implicit_b3" / "build_b3i_volume_manifest.py"
    if not builder.is_file():
        raise SystemExit(f"[FAIL] Cannot find B3i volume-manifest builder: {builder}")

    volume_manifest_csv.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python",
        str(builder),
        "--source_manifest_csv",
        str(source_manifest_csv),
        "--out_csv",
        str(volume_manifest_csv),
        "--tumour_label",
        str(tumour_label),
        "--mask_axis_order",
        str(mask_axis_order),
    ]
    for wm in windows_drive_map:
        cmd += ["--windows_drive_map", str(wm)]

    print("\n[RUN]", " ".join(map(str, cmd)), flush=True)
    if not dry_run:
        subprocess.check_call(cmd)

    if not dry_run and not volume_manifest_csv.is_file():
        raise SystemExit(f"[FAIL] Builder completed but volume manifest was not created: {volume_manifest_csv}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)

    # Compatible with scripts/implicit_b3/run_b3i_ts_hvox_pipeline.py.
    # The training launcher uses --source-manifest-csv and creates:
    #   data/<study-tag>/b3i/b3i_volume_manifest.csv
    # This validation script now follows the same convention.
    p.add_argument("--study-tag", required=True)
    p.add_argument("--source-manifest-csv", default="", help="Original source manifest used by run_b3i_ts_hvox_pipeline.py. Used to build the B3i volume manifest if needed.")
    p.add_argument("--volume-manifest-csv", default="", help="Existing B3i volume manifest. If omitted, defaults to data/<study-tag>/b3i/b3i_volume_manifest.csv.")
    p.add_argument("--cv-manifest-csv", required=True)

    p.add_argument("--hvox-results-root", default="", help="Folder containing fold_{fold}/checkpoints and fold_{fold}/embeddings. Defaults to results/<study-tag>/internal_cv_b3i_ts_hvox.")
    p.add_argument("--out-dir", default="", help="Output directory. Defaults to results/<study-tag>/attention_pseudovoxel_deletion_b3its_hvox.")
    p.add_argument("--out-root", default="results", help="Root used to infer default results paths.")
    p.add_argument("--data-root", default="data", help="Root used to infer default data paths.")
    p.add_argument("--windows-drive-map", action="append", default=[], help="Same as training launcher, e.g. D=/mnt/d, used only when building the B3i volume manifest.")
    p.add_argument("--force-rebuild-volume-manifest", action="store_true")
    p.add_argument("--dry-run", action="store_true")

    p.add_argument("--method-name", default="B3iTS_HVox")
    p.add_argument("--embedding-prefix", default="B3iTS_HVox")
    p.add_argument("--checkpoint-name", default="best_student_model.pt")
    p.add_argument("--folds", default="1,2,3,4,5")
    p.add_argument("--query-split", default="test")
    p.add_argument("--db-splits", default="train,val")
    p.add_argument("--fractions", default="0.05,0.10,0.20,0.30")
    p.add_argument("--deletion-strategies", default="top_attention,random,low_attention")
    p.add_argument("--random-repeats", type=int, default=25)
    p.add_argument("--ks", default="5,10")
    p.add_argument("--attention-source", choices=["hot_w", "prototype_confidence", "prototype_entropy_inverse"], default="hot_w")
    p.add_argument("--min-remaining-locations", type=int, default=2)
    p.add_argument("--max-patients-per-fold", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=1000)

    # Defaults match the B3iTS-HVox training launcher and are also needed when
    # auto-building the B3i volume manifest from --source-manifest-csv.
    p.add_argument("--fixed-shape", default="", help="Optional override, e.g. 48,48,48. Empty means use checkpoint args.")
    p.add_argument("--bbox-margin", type=int, default=None)
    p.add_argument("--mask-axis-order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--allow-untrained-hotspot-score", action="store_true")
    return p.parse_args()

def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    folds = parse_ints(args.folds)
    fractions = parse_floats(args.fractions)
    strategies = parse_list(args.deletion_strategies)
    ks = parse_ints(args.ks)
    db_splits = {x.lower() for x in parse_list(args.db_splits)}
    query_split = args.query_split.lower().strip()
    unknown = sorted(set(strategies) - {"top_attention", "random", "low_attention"})
    if unknown:
        raise SystemExit(f"[FAIL] Unknown deletion strategies: {unknown}")

    source_manifest_csv = Path(args.source_manifest_csv) if str(args.source_manifest_csv).strip() else None

    if str(args.volume_manifest_csv).strip():
        volume_manifest_csv = Path(args.volume_manifest_csv)
    else:
        volume_manifest_csv = default_volume_manifest_path(args.study_tag, args.data_root)

    cv_manifest_csv = Path(args.cv_manifest_csv)

    if str(args.hvox_results_root).strip():
        hvox_results_root = Path(args.hvox_results_root)
    else:
        hvox_results_root = default_hvox_results_root(args.study_tag, args.out_root)

    if str(args.out_dir).strip():
        out_dir = Path(args.out_dir)
    else:
        out_dir = default_deletion_out_dir(args.study_tag, args.out_root)

    out_dir.mkdir(parents=True, exist_ok=True)

    build_volume_manifest_if_needed(
        source_manifest_csv=source_manifest_csv,
        volume_manifest_csv=volume_manifest_csv,
        tumour_label=int(args.tumour_label),
        mask_axis_order=str(args.mask_axis_order),
        windows_drive_map=list(args.windows_drive_map),
        force_rebuild=bool(args.force_rebuild_volume_manifest),
        dry_run=bool(args.dry_run),
    )

    if args.dry_run:
        print("[DRY-RUN] Stopping after path resolution / optional manifest-build command.", flush=True)
        return

    for path, label, is_dir in [
        (volume_manifest_csv, "volume manifest CSV", False),
        (cv_manifest_csv, "CV manifest CSV", False),
        (hvox_results_root, "B3iTS-HVox results root", True),
    ]:
        ok = path.is_dir() if is_dir else path.is_file()
        if not ok:
            raise SystemExit(f"[FAIL] Missing {label}: {path}")

    print(f"[INFO] Using volume manifest: {volume_manifest_csv}", flush=True)
    print(f"[INFO] Using HVox results root: {hvox_results_root}", flush=True)
    print(f"[INFO] Writing deletion outputs to: {out_dir}", flush=True)

    man = read_csv(volume_manifest_csv)
    man = man.loc[:, ~man.columns.duplicated()].copy()
    if "patient_id" not in man.columns:
        raise SystemExit("[FAIL] volume manifest must contain patient_id")
    man["patient_id"] = man["patient_id"].astype(str).str.strip()
    if "status" in man.columns:
        man = man[man["status"].astype(str).str.lower().eq("ok")].copy()
    man = man.drop_duplicates("patient_id")
    pet_col, seg_col = resolve_volume_columns(man)
    man_by_pid = man.set_index("patient_id", drop=False)
    cv = read_csv(cv_manifest_csv)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        print("[WARNING] CUDA requested but unavailable; using CPU.")

    long_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    model_audit_rows: list[dict[str, Any]] = []

    for fold in folds:
        tr_ids, va_ids, te_ids = split_ids(cv, fold)
        if query_split in {"test", "heldout", "held_out", "held-out"}:
            query_ids = sorted(te_ids)
        elif query_split in {"val", "valid", "validation"}:
            query_ids = sorted(va_ids)
        elif query_split in {"train", "training"}:
            query_ids = sorted(tr_ids)
        else:
            raise SystemExit(f"[FAIL] Unknown query split: {args.query_split}")
        query_ids = [p for p in query_ids if p in set(man_by_pid.index)]
        if args.max_patients_per_fold and len(query_ids) > args.max_patients_per_fold:
            query_ids = query_ids[: args.max_patients_per_fold]

        fold_dir = hvox_results_root / f"fold_{fold}"
        ckpt_path = fold_dir / "checkpoints" / args.checkpoint_name
        gallery_path = fold_dir / "embeddings" / f"{args.embedding_prefix}_hotspot.npz"
        if not ckpt_path.exists():
            raise SystemExit(f"[FAIL] Missing B3iTS-HVox checkpoint: {ckpt_path}")
        if not gallery_path.exists():
            raise SystemExit(f"[FAIL] Missing B3iTS-HVox hotspot embedding gallery: {gallery_path}")
        model, model_args, K, label_names, model_meta = load_student_from_checkpoint(
            ckpt_path, device=device, allow_untrained_hotspot_score=args.allow_untrained_hotspot_score
        )
        fixed_shape = tuple(int(x) for x in (args.fixed_shape or str(model_args.fixed_shape)).split(","))
        bbox_margin = int(args.bbox_margin) if args.bbox_margin is not None else int(model_args.bbox_margin)
        mask_axis_order = args.mask_axis_order if args.mask_axis_order is not None else str(model_args.mask_axis_order)
        tumour_label = int(args.tumour_label) if args.tumour_label is not None else int(model_args.tumour_label)
        gallery, gallery_pids = load_gallery(gallery_path, db_splits=db_splits)
        model_audit_rows.append({
            "fold": fold,
            "checkpoint_path": str(ckpt_path),
            "gallery_path": str(gallery_path),
            "K": K,
            "label_names": "|".join(map(str, label_names)),
            "fixed_shape": ",".join(map(str, fixed_shape)),
            "bbox_margin": bbox_margin,
            "mask_axis_order": mask_axis_order,
            "tumour_label": tumour_label,
            "attention_source": args.attention_source,
            "missing_keys": "|".join(model_meta["missing_keys"]),
            "unexpected_keys": "|".join(model_meta["unexpected_keys"]),
            "n_query_patients": len(query_ids),
            "n_gallery": len(gallery_pids),
        })
        print(f"[FOLD {fold}] query patients={len(query_ids)} gallery={len(gallery_pids)}", flush=True)

        for pid in query_ids:
            try:
                row = man_by_pid.loc[pid]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                x, mask = crop_and_resize_patient(row, pet_col, seg_col, fixed_shape, bbox_margin, mask_axis_order, tumour_label)
                original = run_patient(model, x, mask, device=device)
                active = active_flat_indices(original["mask_down"])
                n_locations = int(len(active))
                if n_locations <= args.min_remaining_locations:
                    audit_rows.append({"fold": fold, "patient_id": pid, "status": "too_few_active_locations", "n_active_locations": n_locations})
                    continue
                score = score_flat_locations(original, args.attention_source)
                orig_topk = {k: topk_ids(original["z_hot"], gallery, gallery_pids, k, exclude_pid=pid) for k in ks}
                original_proto = int(original["pred_proto"])
                original_conf = float(original["prototype_confidence"])

                for frac in fractions:
                    n_delete = max(1, int(round(frac * n_locations)))
                    n_delete = min(n_delete, n_locations - args.min_remaining_locations)
                    if n_delete <= 0:
                        continue
                    for strategy in strategies:
                        repeats = args.random_repeats if strategy == "random" else 1
                        for rep in range(repeats):
                            rng = random.Random(args.seed + fold * 100000 + rep * 1000 + len(pid) + int(1000 * frac))
                            delete_idx = deletion_indices(strategy, score, active, n_delete, rng)
                            deleted = run_patient(model, x, mask, device=device, delete_flat_idx=torch.as_tensor(delete_idx, dtype=torch.long))
                            deleted_same_proto_conf = float(deleted["mass_norm"][original_proto])
                            result = {
                                "study_tag": args.study_tag,
                                "method": args.method_name,
                                "fold": fold,
                                "patient_id": pid,
                                "attention_source": args.attention_source,
                                "deletion_strategy": strategy,
                                "deletion_fraction": frac,
                                "random_repeat": rep if strategy == "random" else -1,
                                "n_active_locations_original": n_locations,
                                "n_locations_deleted": int(n_delete),
                                "n_locations_remaining": int(n_locations - n_delete),
                                "original_pred_prototype": original_proto,
                                "deleted_pred_prototype": int(deleted["pred_proto"]),
                                "prototype_flip": int(int(deleted["pred_proto"]) != original_proto),
                                "confidence_type": "original_top_prototype_mass_fraction",
                                "original_confidence": original_conf,
                                "deleted_same_prototype_confidence": deleted_same_proto_conf,
                                "delta_confidence": float(original_conf - deleted_same_proto_conf),
                                "embedding_cosine_similarity": float(cosine(original["z_hot"], deleted["z_hot"])),
                                "delta_embedding": float(1.0 - cosine(original["z_hot"], deleted["z_hot"])),
                                "global_embedding_cosine_similarity": float(cosine(original["z_global"], deleted["z_global"])),
                                "delta_global_embedding": float(1.0 - cosine(original["z_global"], deleted["z_global"])),
                            }
                            for k in ks:
                                deleted_topk = topk_ids(deleted["z_hot"], gallery, gallery_pids, k, exclude_pid=pid)
                                denom = max(1, min(k, len(orig_topk.get(k, []))))
                                result[f"stability_at_{k}"] = float(len(set(orig_topk[k]) & set(deleted_topk)) / denom)
                            long_rows.append(result)
                audit_rows.append({"fold": fold, "patient_id": pid, "status": "ok", "n_active_locations": n_locations, "original_pred_prototype": original_proto, "original_confidence": original_conf})
            except Exception as exc:
                audit_rows.append({"fold": fold, "patient_id": pid, "status": "failed", "message": f"{type(exc).__name__}: {exc}"})

    long_df = pd.DataFrame(long_rows)
    audit_df = pd.DataFrame(audit_rows)
    model_audit_df = pd.DataFrame(model_audit_rows)
    long_csv = out_dir / "attention_pseudovoxel_deletion_long.csv"
    audit_csv = out_dir / "attention_pseudovoxel_deletion_audit.csv"
    model_audit_csv = out_dir / "attention_pseudovoxel_deletion_model_audit.csv"
    long_df.to_csv(long_csv, index=False)
    audit_df.to_csv(audit_csv, index=False)
    model_audit_df.to_csv(model_audit_csv, index=False)
    if long_df.empty:
        raise SystemExit(f"[FAIL] No deletion rows were produced. Review {audit_csv}")
    summary, effects = summarise(long_df, ks=ks, n_boot=args.n_boot, seed=args.seed)
    summary_csv = out_dir / "attention_pseudovoxel_deletion_summary.csv"
    effects_csv = out_dir / "attention_pseudovoxel_deletion_top_vs_random_effects.csv"
    summary.to_csv(summary_csv, index=False)
    effects.to_csv(effects_csv, index=False)
    protocol = {
        "study_tag": args.study_tag,
        "source_manifest_csv": str(source_manifest_csv) if source_manifest_csv else "",
        "volume_manifest_csv": str(volume_manifest_csv),
        "hvox_results_root": str(hvox_results_root),
        "method": args.method_name,
        "model_family": "B3iTS-HVox",
        "validation_type": "implicit_feature_grid_pseudovoxel_deletion",
        "folds": folds,
        "query_split": query_split,
        "db_splits": sorted(db_splits),
        "fractions": fractions,
        "deletion_strategies": strategies,
        "random_repeats": args.random_repeats,
        "ks": ks,
        "attention_source": args.attention_source,
        "confidence_definition": "mass fraction of the originally dominant H&E phenotype prototype",
        "metric_interpretation": {
            "delta_confidence": "higher means deletion reduced original prototype mass more",
            "delta_embedding": "higher means deletion perturbed z_hot more",
            "delta_global_embedding": "higher means deletion perturbed z_global more",
            "stability_at_k": "lower means deletion changed retrieved neighbours more",
        },
        "faithfulness_expectation": [
            "top_attention delta_confidence > random delta_confidence",
            "top_attention delta_embedding > random delta_embedding",
            "top_attention stability_at_k < random stability_at_k",
        ],
    }
    (out_dir / "attention_pseudovoxel_deletion_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"[OK] B3iTS-HVox pseudo-voxel deletion long results: {long_csv}")
    print(f"[OK] Summary: {summary_csv}")
    print(f"[OK] Top-vs-random effects: {effects_csv}")
    print(f"[OK] Audit: {audit_csv}")
    print(f"[OK] Model audit: {model_audit_csv}")


if __name__ == "__main__":
    main()
