#!/usr/bin/env python3
"""B3iTS-HVox hotspot validation on implicit PET pseudo-voxels.

This script adapts the explicit-tile hotspot validation protocol to B3iTS-HVox.
B3iTS-HVox does not use PET JSON tiles at validation time; it processes a 3D PET
crop and defines local evidence at the downstream CNN feature-grid locations
(implicit pseudo-voxels). Therefore, hotspot validation is performed by ranking,
subsetting, and deleting active feature-grid locations.

Validation outputs
------------------
1. Faithfulness by pseudo-voxel deletion:
   - delete top-attention / random / low-attention feature-grid locations
   - recompute z_hot and z_global
   - report confidence drop, embedding perturbation, and retrieval stability@k

2. Localisation / plausibility:
   - if --normal-label is provided and --active-mask-mode tumour_normal is used,
     compare attention in tumour versus clean normal oesophagus feature-grid cells
   - otherwise report intratumoural top-vs-low PET intensity plausibility

3. Optional non-spatial H&E concordance:
   - compare PET patient-similarity from top-hotspot pseudo-voxels with
     independent patient-level H&E phenotype similarity
   - evaluate whether hotspot-derived PET embeddings retrieve patients with the
     same dominant H&E heterogeneity phenotype, e.g. frac_neoplastic,
     frac_Inflammatory, frac_Connective
   - this is a patient-similarity test, not PET-H&E spatial registration

4. Optional PET-intensity plausibility:
   - compare model hotspot weights and selected hotspot pseudo-voxels against
     the original PET uptake values inside the tumour crop
   - reports hotspot-vs-PET intensity correlations and top-vs-background
     uptake enrichment across deletion/subset fractions

Defaults match scripts/implicit_b3/run_b3i_ts_hvox_pipeline.py:
  volume manifest: data/<study-tag>/b3i/b3i_volume_manifest.csv
  model outputs:    results/<study-tag>/internal_cv_b3i_ts_hvox
  validation out:   results/<study-tag>/hotspot_validation_b3its_hvox
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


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
        raise SystemExit("[FAIL] empty integer list")
    return vals


def parse_floats(text: str) -> list[float]:
    vals = [float(x) for x in parse_list(text)]
    if not vals:
        raise SystemExit("[FAIL] empty fraction list")
    for v in vals:
        if v <= 0 or v >= 1:
            raise SystemExit(f"[FAIL] fractions must be in (0,1), got {v}")
    return vals


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def safe_torch_load(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x / (np.linalg.norm(x) + EPS)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + EPS)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2norm(a), l2norm(b)))


def bootstrap_ci(values: np.ndarray, seed: int, n_boot: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0 or n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(values, size=values.size, replace=True))) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_sign_flip_pvalue(delta: np.ndarray, seed: int, n_perm: int) -> float:
    delta = np.asarray(delta, dtype=float)
    delta = delta[np.isfinite(delta)]
    if delta.size == 0 or n_perm <= 0:
        return float("nan")
    obs = abs(float(np.mean(delta)))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        if abs(float(np.mean(delta * rng.choice([-1.0, 1.0], size=delta.size)))) >= obs:
            count += 1
    return float((count + 1) / (n_perm + 1))


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any(): return q
    vals = p[ok]
    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m, dtype=float); out[order] = np.clip(adj, 0, 1)
    q[ok] = out
    return q


def repo_root() -> Path:
    try:
        return Path(__file__).resolve().parents[2]
    except Exception:
        return Path.cwd()


def default_volume_manifest(study_tag: str, data_root: str | Path) -> Path:
    return Path(data_root) / study_tag / "b3i" / "b3i_volume_manifest.csv"


def default_hvox_root(study_tag: str, out_root: str | Path) -> Path:
    return Path(out_root) / study_tag / "internal_cv_b3i_ts_hvox"


def default_out_dir(study_tag: str, out_root: str | Path) -> Path:
    return Path(out_root) / study_tag / "hotspot_validation_b3its_hvox"


def build_volume_manifest_if_needed(source_manifest: Path | None, volume_manifest: Path, tumour_label: int,
                                    mask_axis_order: str, windows_drive_map: list[str], force: bool, dry_run: bool) -> None:
    if volume_manifest.exists() and not force:
        print(f"[INFO] Using existing B3i volume manifest: {volume_manifest}", flush=True)
        return
    if source_manifest is None:
        raise SystemExit(f"[FAIL] Missing B3i volume manifest and no --source-manifest-csv supplied: {volume_manifest}")
    if not source_manifest.is_file():
        raise SystemExit(f"[FAIL] Missing source manifest: {source_manifest}")
    builder = repo_root() / "scripts" / "implicit_b3" / "build_b3i_volume_manifest.py"
    if not builder.is_file():
        raise SystemExit(f"[FAIL] Missing builder script: {builder}")
    volume_manifest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["python", str(builder), "--source_manifest_csv", str(source_manifest), "--out_csv", str(volume_manifest),
           "--tumour_label", str(tumour_label), "--mask_axis_order", str(mask_axis_order)]
    for wm in windows_drive_map: cmd += ["--windows_drive_map", str(wm)]
    print("\n[RUN]", " ".join(map(str, cmd)), flush=True)
    if not dry_run: subprocess.check_call(cmd)


def split_ids(cv: pd.DataFrame, fold: int) -> tuple[set[str], set[str], set[str]]:
    col = "patient_id" if "patient_id" in cv.columns else "pid"
    if col not in cv.columns: raise SystemExit("[FAIL] CV manifest must contain patient_id or pid")
    cv = cv.copy(); cv[col] = cv[col].astype(str).str.strip()
    if "split" in cv.columns:
        f = cv["fold"].astype(int) == int(fold)
        s = cv["split"].astype(str).str.lower()
        tr = set(cv[f & s.isin(["train", "training"])][col])
        va = set(cv[f & s.isin(["val", "valid", "validation"])][col])
        te = set(cv[f & s.isin(["test", "heldout", "held_out", "held-out"])][col])
        if not va: va = set(te)
        return tr, va, te
    te = set(cv[cv["fold"].astype(int) == int(fold)][col]); allp = set(cv[col])
    return allp - te, te, te


def resolve_volume_columns(man: pd.DataFrame) -> tuple[str, str]:
    pet_col = next((c for c in ["pet_path", "PET_path", "image_path", "volume_path", "nii_path"] if c in man.columns), None)
    seg_col = next((c for c in ["seg_path", "mask_path", "segmentation_path", "tumour_mask_path", "tumor_mask_path"] if c in man.columns), None)
    if pet_col is None or seg_col is None:
        raise SystemExit(f"[FAIL] volume manifest needs PET and mask paths. Columns={list(man.columns)}")
    return pet_col, seg_col


def load_nii(path: str | Path) -> np.ndarray:
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def standardize_pet(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = x[mask > 0]
    if vals.size == 0: vals = x[np.isfinite(x)]
    if vals.size == 0: return np.zeros_like(x, dtype=np.float32)
    med = float(np.nanmedian(vals)); q1, q3 = np.nanpercentile(vals, [25, 75])
    scale = max(float(q3 - q1), 1e-6)
    return np.clip((x - med) / scale, -5, 8).astype(np.float32)


def derive_bbox(seg: np.ndarray, labels: list[int]) -> tuple[int, int, int, int, int, int]:
    idx = np.argwhere(np.isin(seg, labels))
    if idx.size == 0: raise RuntimeError(f"No voxels found for labels {labels}")
    z0, y0, x0 = idx.min(axis=0); z1, y1, x1 = idx.max(axis=0) + 1
    return int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)


def crop_resize(row: pd.Series, pet_col: str, seg_col: str, fixed_shape: tuple[int, int, int], bbox_margin: int,
                axis_order: str, tumour_label: int, normal_label: int | None, active_mode: str) -> dict[str, torch.Tensor]:
    pet = load_nii(row[pet_col]); seg = load_nii(row[seg_col])
    if all(c in row.index for c in ["z_min", "z_max", "y_min", "y_max", "x_min", "x_max"]):
        z0, z1, y0, y1, x0, x1 = [int(row[c]) for c in ["z_min", "z_max", "y_min", "y_max", "x_min", "x_max"]]
    else:
        z0, z1, y0, y1, x0, x1 = derive_bbox(seg, [tumour_label] + ([normal_label] if normal_label is not None else []))
    z0=max(0,z0-bbox_margin); y0=max(0,y0-bbox_margin); x0=max(0,x0-bbox_margin)
    z1=min(pet.shape[0],z1+bbox_margin); y1=min(pet.shape[1],y1+bbox_margin); x1=min(pet.shape[2],x1+bbox_margin)
    sl = np.s_[z0:z1, y0:y1, x0:x1] if axis_order == "zyx" else np.s_[x0:x1, y0:y1, z0:z1]
    pc = pet[sl]; sc = seg[sl]
    pc_raw = np.asarray(pc, dtype=np.float32).copy()
    tumour = (sc == tumour_label).astype(np.float32)
    normal = np.zeros_like(tumour, dtype=np.float32) if normal_label is None else (sc == normal_label).astype(np.float32)
    active = tumour if active_mode == "tumour" else ((tumour > 0) | (normal > 0)).astype(np.float32)
    pc = standardize_pet(pc, active if active.sum() > 0 else tumour)
    if axis_order == "xyz":
        pc = np.transpose(pc, (2,1,0)); pc_raw = np.transpose(pc_raw, (2,1,0)); tumour = np.transpose(tumour, (2,1,0)); normal = np.transpose(normal, (2,1,0)); active = np.transpose(active, (2,1,0))
    def resize(arr: np.ndarray, mode: str) -> torch.Tensor:
        t = torch.from_numpy(arr[None, None]).float()
        if mode == "nearest": return F.interpolate(t, size=fixed_shape, mode="nearest")[0].contiguous()
        return F.interpolate(t, size=fixed_shape, mode="trilinear", align_corners=False)[0].contiguous()
    return {"x": resize(pc, "trilinear"), "mask": resize(active, "nearest"),
            "tumour_mask": resize(tumour, "nearest"), "normal_mask": resize(normal, "nearest"),
            "pet_resized": resize(pc, "trilinear"), "pet_raw_resized": resize(pc_raw, "trilinear")}


class AttrDict(dict):
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__


class PET(nn.Module):
    def __init__(self, args: AttrDict, K: int):
        super().__init__(); self.args = args
        c = int(args.base_channels); dim = c * 4; proj = int(args.projection_dim)
        self.body = nn.Sequential(
            nn.Conv3d(1,c,3,padding=1), nn.InstanceNorm3d(c), nn.GELU(),
            nn.Conv3d(c,c,3,stride=2,padding=1), nn.InstanceNorm3d(c), nn.GELU(),
            nn.Conv3d(c,c*2,3,padding=1), nn.InstanceNorm3d(c*2), nn.GELU(),
            nn.Conv3d(c*2,c*2,3,stride=2,padding=1), nn.InstanceNorm3d(c*2), nn.GELU(),
            nn.Conv3d(c*2,c*4,3,padding=1), nn.InstanceNorm3d(c*4), nn.GELU())
        self.proto = nn.Conv3d(dim, K, 1)
        self.pet_proj = nn.Sequential(nn.Linear(dim, proj), nn.LayerNorm(proj))
        self.local_proj = nn.Conv3d(dim, proj, 1)
        hdim = max(dim // 2, 4)
        self.hotspot_score = nn.Sequential(nn.Conv3d(dim, hdim, 1), nn.GELU(), nn.InstanceNorm3d(hdim), nn.Conv3d(hdim, 1, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, keep_idx: torch.Tensor | None = None, delete_idx: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        a = self.args; f = self.body(x); md = F.interpolate(mask, size=f.shape[-3:], mode="nearest")
        if keep_idx is not None:
            keep_md = torch.zeros_like(md); keep_md.flatten(2)[:, :, keep_idx.long()] = 1.0; md = md * keep_md
        if delete_idx is not None and delete_idx.numel() > 0:
            md = md.clone(); flat = md.flatten(2); flat[:, :, delete_idx.long()] = 0.0; md = flat.view_as(md)
        q = torch.softmax(self.proto(f) / float(a.temperature), dim=1) * md
        mass = q.flatten(2).sum(-1).clamp_min(1e-6); mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
        ge = (f * md).flatten(2).sum(-1) / md.flatten(2).sum(-1).clamp_min(1e-6)
        qsum = q.sum(1, keepdim=True).clamp_min(EPS); proto_conf = (q / qsum).amax(1, keepdim=True)
        raw_hot = self.hotspot_score(f) + float(a.hotspot_confidence_weight) * torch.log(proto_conf.clamp_min(EPS))
        raw_hot = raw_hot.masked_fill(md <= 0, -1e4)
        temp = max(float(a.hotspot_pooling_temperature), 1e-6)
        hot_w = torch.softmax(raw_hot.flatten(2) / temp, dim=-1).view_as(raw_hot) * md
        hot_w = hot_w / hot_w.flatten(2).sum(-1).view(hot_w.shape[0],1,1,1,1).clamp_min(EPS)
        hot = (f * hot_w).flatten(2).sum(-1)
        return {"z_hot": F.normalize(self.pet_proj(hot), dim=-1), "z_global": F.normalize(self.pet_proj(ge), dim=-1),
                "q": q, "mass": mass, "mass_norm": mass_norm, "mask_down": md, "local_z": F.normalize(self.local_proj(f), dim=1), "hot_w": hot_w}


class Student(nn.Module):
    def __init__(self, args: AttrDict, K: int): super().__init__(); self.pet = PET(args, K)
    def forward(self, x, mask, keep_idx=None, delete_idx=None): return self.pet(x, mask, keep_idx=keep_idx, delete_idx=delete_idx)


def ckpt_args(payload: dict[str, Any]) -> AttrDict:
    raw = dict(payload.get("args", {}))
    for k, v in {"base_channels":8, "projection_dim":128, "temperature":0.15, "fixed_shape":"48,48,48", "bbox_margin":4,
                 "mask_axis_order":"zyx", "tumour_label":1, "hotspot_pooling_temperature":0.50, "hotspot_confidence_weight":1.0}.items(): raw.setdefault(k, v)
    return AttrDict(raw)


def load_student(ckpt: Path, device: torch.device, allow_untrained_hotspot_score: bool) -> tuple[Student, AttrDict, int, dict[str, Any]]:
    payload = safe_torch_load(ckpt, device); args = ckpt_args(payload); K = int(payload.get("k", 3)); state = payload.get("state_dict", payload)
    model = Student(args, K).to(device); inc = model.load_state_dict(state, strict=False)
    missing = list(inc.missing_keys); missing_hot = [m for m in missing if "hotspot_score" in m]
    if missing_hot and not allow_untrained_hotspot_score:
        raise SystemExit("[FAIL] checkpoint lacks trained hotspot_score weights; retrain fixed HVox or use --attention-source prototype_confidence")
    model.eval(); return model, args, K, {"missing_keys": missing, "unexpected_keys": list(inc.unexpected_keys)}


@torch.no_grad()
def run_patient(model: Student, sample: dict[str, torch.Tensor], device: torch.device, keep: np.ndarray | None = None, delete: np.ndarray | None = None) -> dict[str, Any]:
    keep_t = None if keep is None else torch.as_tensor(keep, dtype=torch.long, device=device)
    del_t = None if delete is None else torch.as_tensor(delete, dtype=torch.long, device=device)
    out = model(sample["x"].unsqueeze(0).to(device), sample["mask"].unsqueeze(0).to(device), keep_idx=keep_t, delete_idx=del_t)
    zhot = l2norm(out["z_hot"][0].cpu().numpy().astype(np.float32)); zglob = l2norm(out["z_global"][0].cpu().numpy().astype(np.float32))
    mass = out["mass_norm"][0].cpu().numpy().astype(np.float32); pred = int(np.argmax(mass))
    return {"z_hot": zhot, "z_global": zglob, "mass_norm": mass, "pred_proto": pred, "prototype_confidence": float(mass[pred]),
            "q": out["q"][0].cpu().numpy().astype(np.float32), "hot_w": out["hot_w"][0,0].cpu().numpy().astype(np.float32),
            "mask_down": out["mask_down"][0,0].cpu().numpy().astype(np.float32)}


def active_indices(mask_down: np.ndarray) -> np.ndarray:
    return np.where(mask_down.reshape(-1) > 0)[0].astype(np.int64)


def score_locations(out: dict[str, Any], source: str) -> np.ndarray:
    mask = out["mask_down"].reshape(-1)
    if source == "hot_w": score = out["hot_w"].reshape(-1)
    else:
        q = out["q"]; qsum = q.sum(axis=0); qnorm = q / np.maximum(qsum[None, ...], EPS)
        if source == "prototype_confidence": score = qnorm.max(axis=0).reshape(-1)
        elif source == "prototype_entropy_inverse": score = (-(qnorm * np.log(np.maximum(qnorm, EPS))).sum(axis=0)).reshape(-1) * -1
        else: raise ValueError(source)
    score = score.astype(np.float32); score[mask <= 0] = np.nan; return score


def select(strategy: str, score: np.ndarray, active: np.ndarray, n: int, rng: random.Random) -> np.ndarray:
    n = min(max(1, n), len(active))
    if strategy == "top_attention": return active[np.argsort(-score[active])[:n]].astype(np.int64)
    if strategy == "low_attention": return active[np.argsort(score[active])[:n]].astype(np.int64)
    if strategy == "random": return np.asarray(rng.sample(active.tolist(), n), dtype=np.int64)
    raise ValueError(strategy)


def downsample(mask: torch.Tensor, fshape: tuple[int, int, int], mode="nearest") -> np.ndarray:
    if mode == "nearest": t = F.interpolate(mask.unsqueeze(0), size=fshape, mode="nearest")[0,0]
    else: t = F.interpolate(mask.unsqueeze(0), size=fshape, mode="trilinear", align_corners=False)[0,0]
    return t.cpu().numpy().astype(np.float32)


def clean_normal(tumour: np.ndarray, normal: np.ndarray, dilation: int) -> np.ndarray:
    tb = tumour > 0; nb = normal > 0
    if dilation <= 0: return nb & ~tb
    try:
        from scipy import ndimage
        return nb & ~ndimage.binary_dilation(tb, iterations=dilation)
    except Exception:
        return nb & ~tb


def load_gallery(npz_path: Path, db_splits: set[str]) -> tuple[np.ndarray, list[str]]:
    z = np.load(npz_path, allow_pickle=True); arr = None
    for k in ("embeddings", "z", "z_hot", "X"):
        if k in z.files: arr = np.asarray(z[k], dtype=np.float32); break
    if arr is None: raise SystemExit(f"[FAIL] no embeddings in {npz_path}: {z.files}")
    pids = None
    for k in ("patient_ids", "pids"):
        if k in z.files: pids = [str(x) for x in z[k].tolist()]; break
    if pids is None: raise SystemExit(f"[FAIL] no pids in {npz_path}: {z.files}")
    if "split" in z.files and db_splits:
        splits = [str(x).lower() for x in z["split"].tolist()]; keep = [i for i, s in enumerate(splits) if s in db_splits]
        arr = arr[keep]; pids = [pids[i] for i in keep]
    return l2norm(arr), pids


def topk_ids(query: np.ndarray, gallery: np.ndarray, pids: list[str], k: int, exclude_pid="") -> list[str]:
    sims = gallery @ l2norm(query); order = np.argsort(-sims); out = []
    for idx in order:
        pid = str(pids[int(idx)])
        if exclude_pid and pid == exclude_pid: continue
        out.append(pid)
        if len(out) >= k: break
    return out


def summarise(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str], seed: int, n_boot: int) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple): keys = (keys,)
        row = dict(zip(group_cols, keys)); row["n_rows"] = int(len(g)); row["n_patients"] = int(g["patient_id"].astype(str).nunique()) if "patient_id" in g else int(len(g))
        for m in metric_cols:
            vals = g[m].to_numpy(float); vals = vals[np.isfinite(vals)]
            row[f"{m}_mean"] = float(np.mean(vals)) if vals.size else np.nan
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
            lo, hi = bootstrap_ci(vals, seed, n_boot); row[f"{m}_ci_low"] = lo; row[f"{m}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def spearman_safe(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    try:
        from scipy import stats
        rho, p = stats.spearmanr(x, y); return float(rho), float(p)
    except Exception:
        rho = np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0,1] if len(x) > 2 else np.nan
        return float(rho), np.nan


def pearson_safe(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    try:
        from scipy import stats
        r, p = stats.pearsonr(x, y); return float(r), float(p)
    except Exception:
        x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3: return np.nan, np.nan
        return float(np.corrcoef(x[ok], y[ok])[0, 1]), np.nan


def phenotype_name(col: str) -> str:
    c = str(col).strip()
    for prefix in ("frac_", "fraction_", "prop_", "proportion_"):
        if c.lower().startswith(prefix): return c[len(prefix):]
    return c


def dominant_hne_label(row: pd.Series, cols: list[str]) -> str:
    vals = pd.to_numeric(row[cols], errors="coerce")
    if vals.notna().sum() == 0: return "NA"
    return phenotype_name(str(vals.astype(float).idxmax()))


def retrieval_binary_metrics(rels: list[int], k: int) -> dict[str, float]:
    rel = np.asarray(rels[:k], dtype=float)
    if rel.size == 0:
        return {"precision_at_k": np.nan, "hit_at_k": np.nan, "mrr_at_k": np.nan, "ndcg_at_k": np.nan}
    precision = float(rel.mean())
    hit = float(rel.max() > 0)
    nz = np.where(rel > 0)[0]
    mrr = float(1.0 / (int(nz[0]) + 1)) if nz.size else 0.0
    dcg = float(np.sum(rel / np.log2(np.arange(2, rel.size + 2))))
    ideal = np.sort(rel)[::-1]
    idcg = float(np.sum(ideal / np.log2(np.arange(2, ideal.size + 2))))
    ndcg = float(dcg / idcg) if idcg > 0 else 0.0
    return {"precision_at_k": precision, "hit_at_k": hit, "mrr_at_k": mrr, "ndcg_at_k": ndcg}


def make_hne_hotspot_retrieval_rows(method: str, fold: int, query_ids: list[str], train_ids: list[str],
                                    rep_cache: dict[str, dict[str, np.ndarray]], hv: pd.DataFrame,
                                    hne_cols: list[str], ks: list[int]) -> list[dict[str, Any]]:
    """Evaluate whether hotspot-derived PET similarity retrieves patients with similar H&E heterogeneity."""
    rows: list[dict[str, Any]] = []
    hv_num = hv[hne_cols].apply(pd.to_numeric, errors="coerce")
    dom = {pid: dominant_hne_label(hv_num.loc[pid], hne_cols) for pid in hv_num.index if pid in hv_num.index}
    reps = ["z_hot_full", "z_global_full", "z_top_subset", "z_low_subset", "z_random_subset"]
    for qid in query_ids:
        if qid not in rep_cache or qid not in hv_num.index or qid not in dom or dom.get(qid) == "NA":
            continue
        gids = [p for p in train_ids if p in rep_cache and p in hv_num.index and p in dom and dom.get(p) != "NA"]
        if len(gids) < 3: continue
        qvec = hv_num.loc[qid, hne_cols].to_numpy(float)
        qdom = dom[qid]
        for rep in reps:
            if rep not in rep_cache[qid]: continue
            sims = np.asarray([float(np.dot(rep_cache[qid][rep], rep_cache[g][rep])) for g in gids], dtype=float)
            order = np.argsort(-sims)
            ranked = [gids[int(i)] for i in order]
            rels = [1 if dom[g] == qdom else 0 for g in ranked]
            # Continuous H&E similarity against PET similarity across the whole gallery.
            hdist = np.asarray([np.linalg.norm(qvec - hv_num.loc[g, hne_cols].to_numpy(float)) for g in gids], dtype=float)
            hsim = -hdist
            rho, rho_p = spearman_safe(sims, hsim)
            pr, pr_p = pearson_safe(sims, hsim)
            for k in ks:
                top = ranked[:k]
                met = retrieval_binary_metrics(rels, k)
                row: dict[str, Any] = {"method": method, "fold": fold, "query_id": qid, "representation": rep,
                                       "k": int(k), "n_gallery": len(gids), "query_dominant_hne": qdom,
                                       "top1_dominant_hne": dom[top[0]] if top else "", "spearman_pet_vs_hne_similarity": rho,
                                       "spearman_p_value": rho_p, "pearson_pet_vs_hne_similarity": pr, "pearson_p_value": pr_p}
                row.update(met)
                for col in hne_cols:
                    vals = hv_num.loc[top, col].to_numpy(float) if top else np.asarray([], dtype=float)
                    row[f"query_{col}"] = float(hv_num.loc[qid, col]) if np.isfinite(hv_num.loc[qid, col]) else np.nan
                    row[f"top{k}_mean_{col}"] = float(np.nanmean(vals)) if vals.size else np.nan
                    row[f"top{k}_absdiff_mean_{col}"] = abs(row[f"top{k}_mean_{col}"] - row[f"query_{col}"]) if np.isfinite(row[f"top{k}_mean_{col}"]) and np.isfinite(row[f"query_{col}"]) else np.nan
                rows.append(row)
    return rows


def hotspot_pet_intensity_rows(method: str, fold: int, pid: str, full: dict[str, Any], sample: dict[str, torch.Tensor],
                               fractions: list[float], seed: int, min_region_locations: int) -> list[dict[str, Any]]:
    """Compare model hotspot weights against original and standardised PET uptake at feature-grid resolution."""
    rows: list[dict[str, Any]] = []
    fshape = full["mask_down"].shape
    tumour_f = downsample(sample["tumour_mask"], fshape, "nearest").reshape(-1) > 0
    active = full["mask_down"].reshape(-1) > 0
    use = active & tumour_f
    if use.sum() < min_region_locations:
        return [{"method": method, "fold": fold, "patient_id": pid, "status": "insufficient_intratumour_locations", "n_locations": int(use.sum())}]
    hot = full["hot_w"].reshape(-1).astype(float)
    pet_raw = downsample(sample.get("pet_raw_resized", sample["pet_resized"]), fshape, "trilinear").reshape(-1).astype(float)
    pet_std = downsample(sample["pet_resized"], fshape, "trilinear").reshape(-1).astype(float)
    idx = np.where(use & np.isfinite(hot) & np.isfinite(pet_raw))[0]
    if len(idx) < min_region_locations:
        return [{"method": method, "fold": fold, "patient_id": pid, "status": "insufficient_finite_pet_locations", "n_locations": int(len(idx))}]
    # Weight normalisation over intratumour locations only.
    w = np.maximum(hot[idx], 0.0)
    w = w / (w.sum() + EPS)
    rho_raw, rho_raw_p = spearman_safe(hot[idx], pet_raw[idx])
    pear_raw, pear_raw_p = pearson_safe(hot[idx], pet_raw[idx])
    rho_std, rho_std_p = spearman_safe(hot[idx], pet_std[idx])
    active_raw_mean = float(np.nanmean(pet_raw[idx])); active_std_mean = float(np.nanmean(pet_std[idx]))
    weighted_raw_mean = float(np.nansum(w * pet_raw[idx])); weighted_std_mean = float(np.nansum(w * pet_std[idx]))
    for frac in fractions:
        n = max(1, int(round(float(frac) * len(idx))))
        n = min(n, len(idx))
        ranked = idx[np.argsort(-hot[idx])]
        top = ranked[:n]
        low = ranked[-n:]
        rng = np.random.default_rng(seed + fold * 100000 + len(str(pid)) + int(float(frac) * 10000))
        rnd = rng.choice(idx, size=n, replace=False) if len(idx) >= n else idx
        for name, sel in [("top_hotspot", top), ("low_hotspot", low), ("random", rnd)]:
            raw_mean = float(np.nanmean(pet_raw[sel])); std_mean = float(np.nanmean(pet_std[sel]))
            rows.append({"method": method, "fold": fold, "patient_id": pid, "status": "ok", "selection": name,
                         "fraction": float(frac), "n_locations": int(n), "n_intratumour_locations": int(len(idx)),
                         "active_raw_pet_mean": active_raw_mean, "selected_raw_pet_mean": raw_mean,
                         "selected_minus_active_raw_pet_mean": raw_mean - active_raw_mean,
                         "selected_over_active_raw_pet_mean": raw_mean / (active_raw_mean + EPS),
                         "active_standardised_pet_mean": active_std_mean, "selected_standardised_pet_mean": std_mean,
                         "selected_minus_active_standardised_pet_mean": std_mean - active_std_mean,
                         "hotspot_weighted_raw_pet_mean": weighted_raw_mean,
                         "hotspot_weighted_standardised_pet_mean": weighted_std_mean,
                         "spearman_hotspot_vs_raw_pet": rho_raw, "spearman_hotspot_vs_raw_pet_p": rho_raw_p,
                         "pearson_hotspot_vs_raw_pet": pear_raw, "pearson_hotspot_vs_raw_pet_p": pear_raw_p,
                         "spearman_hotspot_vs_standardised_pet": rho_std, "spearman_hotspot_vs_standardised_pet_p": rho_std_p})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", required=True); p.add_argument("--source-manifest-csv", default=""); p.add_argument("--volume-manifest-csv", default="")
    p.add_argument("--cv-manifest-csv", required=True); p.add_argument("--hvox-results-root", default=""); p.add_argument("--out-dir", default="")
    p.add_argument("--out-root", default="results"); p.add_argument("--data-root", default="data"); p.add_argument("--windows-drive-map", action="append", default=[])
    p.add_argument("--force-rebuild-volume-manifest", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--labels-csv", default=""); p.add_argument("--label-cols", default="")
    p.add_argument("--hne-phenotypes-csv", default=""); p.add_argument("--hne-continuous-cols", default="")
    p.add_argument("--hne-dominant-cols", default="frac_neoplastic,frac_Inflammatory,frac_Connective",
                   help="Continuous H&E heterogeneity columns used to assign dominant patient-level phenotype and evaluate hotspot retrieval clustering.")
    p.add_argument("--skip-hotspot-pet-intensity", action="store_true",
                   help="Disable comparison between model hotspot weights/subsets and original PET uptake values.")
    p.add_argument("--folds", default="1,2,3,4,5"); p.add_argument("--query-split", default="test"); p.add_argument("--db-splits", default="train,val")
    p.add_argument("--embedding-prefix", default="B3iTS_HVox"); p.add_argument("--checkpoint-name", default="best_student_model.pt"); p.add_argument("--method-name", default="B3iTS_HVox")
    p.add_argument("--fractions", default="0.05,0.10,0.20,0.30"); p.add_argument("--random-repeats", type=int, default=25); p.add_argument("--ks", default="3,5,7,10")
    p.add_argument("--attention-source", choices=["hot_w", "prototype_confidence", "prototype_entropy_inverse"], default="hot_w")
    p.add_argument("--active-mask-mode", choices=["tumour", "tumour_normal"], default="tumour")
    p.add_argument("--tumour-label", type=int, default=1); p.add_argument("--normal-label", type=int, default=None); p.add_argument("--mask-axis-order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--fixed-shape", default=""); p.add_argument("--bbox-margin", type=int, default=None); p.add_argument("--normal-boundary-dilation", type=int, default=1)
    p.add_argument("--min-remaining-locations", type=int, default=2); p.add_argument("--min-region-locations", type=int, default=2); p.add_argument("--max-patients-per-fold", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda"); p.add_argument("--seed", type=int, default=2); p.add_argument("--n-boot", type=int, default=1000); p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--allow-untrained-hotspot-score", action="store_true")
    a = p.parse_args(); seed_all(a.seed)

    folds = parse_ints(a.folds); fractions = parse_floats(a.fractions); ks = parse_ints(a.ks); db_splits = {x.lower() for x in parse_list(a.db_splits)}
    source = Path(a.source_manifest_csv) if a.source_manifest_csv.strip() else None
    vol = Path(a.volume_manifest_csv) if a.volume_manifest_csv.strip() else default_volume_manifest(a.study_tag, a.data_root)
    hvox_root = Path(a.hvox_results_root) if a.hvox_results_root.strip() else default_hvox_root(a.study_tag, a.out_root)
    out_dir = Path(a.out_dir) if a.out_dir.strip() else default_out_dir(a.study_tag, a.out_root); out_dir.mkdir(parents=True, exist_ok=True)
    build_volume_manifest_if_needed(source, vol, a.tumour_label, a.mask_axis_order, a.windows_drive_map, a.force_rebuild_volume_manifest, a.dry_run)
    if a.dry_run: return

    man = read_csv(vol); man = man.loc[:, ~man.columns.duplicated()].copy(); man["patient_id"] = man["patient_id"].astype(str).str.strip()
    if "status" in man.columns: man = man[man["status"].astype(str).str.lower().eq("ok")].copy()
    pet_col, seg_col = resolve_volume_columns(man); man_by_pid = man.drop_duplicates("patient_id").set_index("patient_id", drop=False)
    cv = read_csv(a.cv_manifest_csv); cv_col = "patient_id" if "patient_id" in cv.columns else "pid"; cv[cv_col] = cv[cv_col].astype(str).str.strip()
    labels = None; label_maps = {}
    if a.labels_csv and a.label_cols:
        labels = read_csv(a.labels_csv); idc = "patient_id" if "patient_id" in labels.columns else ("pid" if "pid" in labels.columns else labels.columns[0]); labels = labels.rename(columns={idc:"patient_id"}); labels["patient_id"] = labels["patient_id"].astype(str)
        for col in parse_list(a.label_cols):
            if col in labels.columns: label_maps[col] = labels.set_index("patient_id")[col].astype(str).to_dict()
    hne = None
    hne_cols = parse_list(a.hne_continuous_cols) or parse_list(a.hne_dominant_cols)
    hne_dominant_cols = parse_list(a.hne_dominant_cols)
    if a.hne_phenotypes_csv:
        hne = read_csv(a.hne_phenotypes_csv); idc = "patient_id" if "patient_id" in hne.columns else ("pid" if "pid" in hne.columns else hne.columns[0]); hne = hne.rename(columns={idc:"patient_id"}); hne["patient_id"] = hne["patient_id"].astype(str)
        hne_cols = [c for c in hne_cols if c in hne.columns]
        hne_dominant_cols = [c for c in hne_dominant_cols if c in hne.columns]
        if not hne_cols:
            print(f"[WARN] No requested H&E continuous columns found in {a.hne_phenotypes_csv}; H&E concordance disabled.", flush=True)
            hne = None
    device = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")

    long_rows, loc_rows, hne_rows, hne_retrieval_rows, pet_intensity_rows, audit_rows = [], [], [], [], [], []
    for fold in folds:
        tr, va, te = split_ids(cv.rename(columns={cv_col:"patient_id"}), fold)
        query_ids = sorted(te if a.query_split.lower() == "test" else va if a.query_split.lower().startswith("val") else tr)
        query_ids = [p for p in query_ids if p in man_by_pid.index]
        if a.max_patients_per_fold: query_ids = query_ids[:a.max_patients_per_fold]
        ckpt = hvox_root / f"fold_{fold}" / "checkpoints" / a.checkpoint_name
        gal_path = hvox_root / f"fold_{fold}" / "embeddings" / f"{a.embedding_prefix}_hotspot.npz"
        model, margs, K, meta = load_student(ckpt, device, a.allow_untrained_hotspot_score)
        fixed = tuple(int(x) for x in (a.fixed_shape or str(margs.fixed_shape)).split(",")); bbox_margin = int(a.bbox_margin if a.bbox_margin is not None else margs.bbox_margin)
        gallery, gallery_pids = load_gallery(gal_path, db_splits)
        audit_rows.append({"fold": fold, "checkpoint": str(ckpt), "gallery": str(gal_path), "n_query": len(query_ids), "n_gallery": len(gallery_pids), "missing_keys": "|".join(meta["missing_keys"])})

        # Representations for optional H&E concordance at first fraction.
        rep_cache = {}
        subset_frac = fractions[0]
        all_ids = sorted((tr | va | te) & set(man_by_pid.index))
        for pid in all_ids:
            try:
                sample = crop_resize(man_by_pid.loc[pid], pet_col, seg_col, fixed, bbox_margin, a.mask_axis_order, a.tumour_label, a.normal_label, a.active_mask_mode)
                full = run_patient(model, sample, device); active = active_indices(full["mask_down"])
                if len(active) < 2: continue
                score = score_locations(full, a.attention_source); nsel = max(1, min(len(active)-1, int(round(subset_frac*len(active))))); rng = random.Random(a.seed + fold*100000 + len(pid))
                top = run_patient(model, sample, device, keep=select("top_attention", score, active, nsel, rng))
                low = run_patient(model, sample, device, keep=select("low_attention", score, active, nsel, rng))
                rnd = run_patient(model, sample, device, keep=select("random", score, active, nsel, rng))
                rep_cache[pid] = {"z_hot_full": full["z_hot"], "z_global_full": full["z_global"], "z_top_subset": top["z_hot"], "z_low_subset": low["z_hot"], "z_random_subset": rnd["z_hot"]}
            except Exception:
                pass
        if hne is not None and hne_cols:
            hv = hne.set_index("patient_id")[hne_cols].apply(pd.to_numeric, errors="coerce"); train_ids = [p for p in tr if p in hv.index]
            if train_ids:
                hz = ((hv - hv.loc[train_ids].mean()) / hv.loc[train_ids].std().replace(0, 1).fillna(1)).dropna()
                for qid in query_ids:
                    gids = [p for p in train_ids if p in rep_cache and p in hz.index]
                    if qid not in rep_cache or qid not in hz.index or len(gids) < 3: continue
                    hsim = np.asarray([-np.linalg.norm(hz.loc[qid].to_numpy(float)-hz.loc[g].to_numpy(float)) for g in gids], dtype=float)
                    for rep in ["z_hot_full", "z_global_full", "z_top_subset", "z_low_subset", "z_random_subset"]:
                        psim = np.asarray([float(np.dot(rep_cache[qid][rep], rep_cache[g][rep])) for g in gids], dtype=float); rho, pv = spearman_safe(psim, hsim)
                        hne_rows.append({"method":a.method_name,"fold":fold,"query_id":qid,"representation":rep,"n_gallery":len(gids),"spearman_rho":rho,"spearman_p_value":pv,"subset_fraction":subset_frac})
                dom_cols = [c for c in hne_dominant_cols if c in hv.columns]
                if dom_cols:
                    hne_retrieval_rows.extend(make_hne_hotspot_retrieval_rows(a.method_name, fold, query_ids, train_ids, rep_cache, hv, dom_cols, ks))

        for pid in query_ids:
            try:
                sample = crop_resize(man_by_pid.loc[pid], pet_col, seg_col, fixed, bbox_margin, a.mask_axis_order, a.tumour_label, a.normal_label, a.active_mask_mode)
                full = run_patient(model, sample, device); active = active_indices(full["mask_down"]); score = score_locations(full, a.attention_source)
                if len(active) <= a.min_remaining_locations: continue
                orig_topk = {k: topk_ids(full["z_hot"], gallery, gallery_pids, k, exclude_pid=pid) for k in ks}
                # Localisation / plausibility.
                fshape = full["mask_down"].shape; tumour_f = downsample(sample["tumour_mask"], fshape, "nearest"); normal_f = clean_normal(tumour_f, downsample(sample["normal_mask"], fshape, "nearest"), a.normal_boundary_dilation); pet_f = downsample(sample["pet_resized"], fshape, "trilinear")
                af = full["mask_down"].reshape(-1) > 0; tf = tumour_f.reshape(-1) > 0; nf = normal_f.reshape(-1) > 0; hf = full["hot_w"].reshape(-1); pf = pet_f.reshape(-1)
                loc = {"method":a.method_name,"fold":fold,"patient_id":pid,"attention_source":a.attention_source,"active_mask_mode":a.active_mask_mode,"n_active_locations":int(af.sum()),"n_tumour_locations":int((af&tf).sum()),"n_normal_clean_locations":int((af&nf).sum())}
                if (af&tf).sum() >= a.min_region_locations and (af&nf).sum() >= a.min_region_locations:
                    mt, mn = float(np.nanmean(hf[af&tf])), float(np.nanmean(hf[af&nf])); loc.update(status="tumour_vs_normal_evaluable", mean_tumour_attention=mt, mean_normal_attention=mn, log_tumour_normal_attention_enrichment=float(np.log((mt+EPS)/(mn+EPS))))
                elif (af&tf).sum() >= a.min_region_locations: loc["status"] = "intratumour_only"
                else: loc["status"] = "insufficient_locations"
                intr = np.where(af & tf)[0]
                if len(intr) >= 2:
                    n = max(1, int(math.ceil(0.10*len(intr)))); ranked = intr[np.argsort(-hf[intr])]; loc["intratumour_top10_pet_mean"] = float(np.nanmean(pf[ranked[:n]])); loc["intratumour_low10_pet_mean"] = float(np.nanmean(pf[ranked[-n:]])); loc["intratumour_top_minus_low_pet_mean"] = loc["intratumour_top10_pet_mean"] - loc["intratumour_low10_pet_mean"]
                loc_rows.append(loc)
                if not a.skip_hotspot_pet_intensity:
                    pet_intensity_rows.extend(hotspot_pet_intensity_rows(a.method_name, fold, pid, full, sample, fractions, a.seed, a.min_region_locations))
                orig_proto = int(full["pred_proto"]); orig_conf = float(full["prototype_confidence"])
                for frac in fractions:
                    ndel = max(1, min(len(active)-a.min_remaining_locations, int(round(frac*len(active)))))
                    for strategy in ["top_attention", "random", "low_attention"]:
                        reps = a.random_repeats if strategy == "random" else 1
                        for rep in range(reps):
                            rng = random.Random(a.seed + fold*100000 + rep*1000 + len(pid) + int(frac*1000)); didx = select(strategy, score, active, ndel, rng); dele = run_patient(model, sample, device, delete=didx)
                            row = {"method":a.method_name,"fold":fold,"patient_id":pid,"attention_source":a.attention_source,"deletion_strategy":strategy,"deletion_fraction":frac,"random_repeat":rep if strategy=="random" else -1,"n_active_locations_original":len(active),"n_locations_deleted":int(ndel),"original_pred_prototype":orig_proto,"deleted_pred_prototype":int(dele["pred_proto"]),"prototype_flip":int(int(dele["pred_proto"])!=orig_proto),"original_confidence":orig_conf,"deleted_same_prototype_confidence":float(dele["mass_norm"][orig_proto]),"delta_confidence":float(orig_conf-float(dele["mass_norm"][orig_proto])),"delta_embedding":float(1-cosine(full["z_hot"],dele["z_hot"])),"delta_global_embedding":float(1-cosine(full["z_global"],dele["z_global"]))}
                            for k in ks:
                                dt = topk_ids(dele["z_hot"], gallery, gallery_pids, k, exclude_pid=pid); row[f"stability_at_{k}"] = float(len(set(orig_topk[k]) & set(dt))/max(1,min(k,len(orig_topk[k]))))
                            long_rows.append(row)
            except Exception as exc:
                loc_rows.append({"method":a.method_name,"fold":fold,"patient_id":pid,"status":"failed","message":f"{type(exc).__name__}: {exc}"})

    pd.DataFrame(audit_rows).to_csv(out_dir/"model_audit.csv", index=False)
    long = pd.DataFrame(long_rows); loc = pd.DataFrame(loc_rows); hnedf = pd.DataFrame(hne_rows)
    hne_ret = pd.DataFrame(hne_retrieval_rows); pet_int = pd.DataFrame(pet_intensity_rows)
    long.to_csv(out_dir/"faithfulness_pseudovoxel_deletion_long.csv", index=False); loc.to_csv(out_dir/"localisation_pseudovoxel_per_patient.csv", index=False); hnedf.to_csv(out_dir/"hne_similarity_concordance_per_query.csv", index=False)
    hne_ret.to_csv(out_dir/"hotspot_hne_dominant_phenotype_retrieval_per_query.csv", index=False)
    pet_int.to_csv(out_dir/"hotspot_pet_intensity_per_patient.csv", index=False)
    if not long.empty:
        mets = ["delta_confidence", "delta_embedding", "delta_global_embedding"] + [f"stability_at_{k}" for k in ks]
        summarise(long, ["method","attention_source","deletion_strategy","deletion_fraction"], mets, a.seed, a.n_boot).to_csv(out_dir/"faithfulness_pseudovoxel_deletion_summary.csv", index=False)
    if not loc.empty:
        lmets = [c for c in ["log_tumour_normal_attention_enrichment", "intratumour_top_minus_low_pet_mean"] if c in loc.columns]
        if lmets: summarise(loc[loc["status"].astype(str)!="failed"], ["method","status"], lmets, a.seed, a.n_boot).to_csv(out_dir/"localisation_pseudovoxel_summary.csv", index=False)
    if not hnedf.empty:
        summarise(hnedf, ["method","representation"], ["spearman_rho"], a.seed, a.n_boot).to_csv(out_dir/"hne_similarity_concordance_summary.csv", index=False)
    if not hne_ret.empty:
        hne_metrics = [c for c in ["precision_at_k", "hit_at_k", "mrr_at_k", "ndcg_at_k", "spearman_pet_vs_hne_similarity", "pearson_pet_vs_hne_similarity"] if c in hne_ret.columns]
        summarise(hne_ret, ["method", "representation", "k"], hne_metrics, a.seed, a.n_boot).to_csv(out_dir/"hotspot_hne_dominant_phenotype_retrieval_summary.csv", index=False)
    if not pet_int.empty:
        pet_ok = pet_int[pet_int["status"].astype(str).eq("ok")] if "status" in pet_int.columns else pet_int
        pet_metrics = [c for c in ["selected_minus_active_raw_pet_mean", "selected_over_active_raw_pet_mean", "selected_minus_active_standardised_pet_mean", "spearman_hotspot_vs_raw_pet", "pearson_hotspot_vs_raw_pet", "spearman_hotspot_vs_standardised_pet"] if c in pet_ok.columns]
        if pet_metrics:
            summarise(pet_ok, ["method", "selection", "fraction"], pet_metrics, a.seed, a.n_boot).to_csv(out_dir/"hotspot_pet_intensity_summary.csv", index=False)
    protocol = {"study_tag":a.study_tag,"model_family":"B3iTS-HVox","source_manifest_csv":str(source) if source else "","volume_manifest_csv":str(vol),"hvox_results_root":str(hvox_root),"out_dir":str(out_dir),"folds":folds,"fractions":fractions,"ks":ks,"attention_source":a.attention_source,"active_mask_mode":a.active_mask_mode,"tumour_label":a.tumour_label,"normal_label":a.normal_label,"hne_continuous_cols":hne_cols,"hne_dominant_cols":hne_dominant_cols,"pet_intensity_validation":not a.skip_hotspot_pet_intensity,"interpretation_boundary":"B3iTS-HVox uses implicit feature-grid pseudo-voxels. H&E concordance is patient-level and does not imply PET-H&E spatial registration."}
    (out_dir/"hotspot_validation_b3its_hvox_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"[OK] B3iTS-HVox hotspot validation outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
