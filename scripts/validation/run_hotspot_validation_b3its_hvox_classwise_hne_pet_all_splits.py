#!/usr/bin/env python3
"""Class-aware B3iTS-HVox hotspot validation against H&E fractions and PET uptake.

Purpose
-------
This script extends B3iTS-HVox hotspot validation beyond global patient-level
H&E similarity. It asks class-aware questions:

1. H&E phenotype concordance:
   Are PET-derived hotspot prototype classes associated with known patient-level
   H&E fractions?

   Prototype classes, by default:
     - aggressiveness
     - instability
     - suppression

   H&E fraction columns, by default:
     - frac_neoplastic
     - frac_Inflammatory
     - frac_Connective

2. PET uptake plausibility:
   Do PET-derived hotspot prototype classes differ in original PET uptake?

3. Confusion-matrix-style summaries:
   A matrix is created with rows = PET hotspot prototype classes and columns =
   H&E fraction types. Matrix values are Spearman correlations between
   class-specific hotspot mass and patient-level H&E fractions.

Important interpretation boundary
---------------------------------
This is patient-level, non-spatial validation. It does not imply spatial
PET-H&E registration. The analysis evaluates whether the distribution of
PET-derived hotspot prototype classes across a patient resembles known H&E
phenotype fractions and whether those classes show different PET uptake.

Expected base script
--------------------
This file is intended as a patch-style companion to run_hotspot_validation_b3its_hvox.py.
It reuses the same model-loading and crop logic by importing from that script when
available. Place this script in scripts/validation/ beside run_hotspot_validation_b3its_hvox.py.

If import fails, run from the repository root or set PYTHONPATH to include
scripts/validation.

Outputs
-------
  hotspot_class_hne_pet_per_patient.csv
  hotspot_class_hne_correlation_matrix.csv
  hotspot_class_pet_intensity_summary.csv
  hotspot_class_validation_protocol.json

Example
-------
python scripts/validation/run_hotspot_validation_b3its_hvox_classwise_hne_pet.py \
  --study-tag pre_b4_fair_full_cv5_seed7 \
  --cv-manifest-csv data/splits/cv5_seed7/cv_manifest_long.csv \
  --hne-phenotypes-csv data/hne_phenotype_fractions.csv \
  --hne-continuous-cols frac_neoplastic,frac_Inflammatory,frac_Connective \
  --prototype-names aggressiveness,instability,suppression \
  --folds 1,2,3,4,5 \
  --top-fraction 0.20 \
  --attention-source hot_w

To export all train, validation and test patients per fold, use:
  --query-split all
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

EPS = 1e-8


# Import reusable functions/classes from the existing validation script.
try:
    from run_hotspot_validation_b3its_hvox import (
        read_csv,
        parse_list,
        parse_ints,
        seed_all,
        default_volume_manifest,
        default_hvox_root,
        default_out_dir,
        build_volume_manifest_if_needed,
        split_ids,
        resolve_volume_columns,
        load_nii,
        derive_bbox,
        load_student,
        run_patient,
        active_indices,
        score_locations,
        select,
        downsample,
    )
except Exception:
    # Try local scripts/validation path from repository root.
    here = Path(__file__).resolve()
    sys.path.append(str(here.parent))
    from run_hotspot_validation_b3its_hvox import (
        read_csv,
        parse_list,
        parse_ints,
        seed_all,
        default_volume_manifest,
        default_hvox_root,
        default_out_dir,
        build_volume_manifest_if_needed,
        split_ids,
        resolve_volume_columns,
        load_nii,
        derive_bbox,
        load_student,
        run_patient,
        active_indices,
        score_locations,
        select,
        downsample,
    )


def safe_zscore(df: pd.DataFrame, ref_ids: list[str]) -> pd.DataFrame:
    ref = df.loc[[x for x in ref_ids if x in df.index]]
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0).replace(0, 1).fillna(1)
    return (df - mu) / sd


def standardize_pet_for_model(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = x[mask > 0]
    if vals.size == 0:
        vals = x[np.isfinite(x)]
    if vals.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    med = float(np.nanmedian(vals))
    q1, q3 = np.nanpercentile(vals, [25, 75])
    scale = max(float(q3 - q1), 1e-6)
    return np.clip((x - med) / scale, -5, 8).astype(np.float32)


def crop_resize_with_raw(row: pd.Series,
                         pet_col: str,
                         seg_col: str,
                         fixed_shape: tuple[int, int, int],
                         bbox_margin: int,
                         axis_order: str,
                         tumour_label: int,
                         normal_label: int | None,
                         active_mode: str) -> dict[str, torch.Tensor]:
    """Crop PET/mask and preserve both standardised PET and original PET intensity.

    Existing validation often standardises PET before inference. For PET uptake
    validation, we additionally keep pet_raw_resized, i.e. the original PET signal
    after crop/resize but before intensity standardisation.
    """
    pet = load_nii(row[pet_col]).astype(np.float32)
    seg = load_nii(row[seg_col]).astype(np.float32)

    if all(c in row.index for c in ["z_min", "z_max", "y_min", "y_max", "x_min", "x_max"]):
        z0, z1, y0, y1, x0, x1 = [int(row[c]) for c in ["z_min", "z_max", "y_min", "y_max", "x_min", "x_max"]]
    else:
        labels = [tumour_label] + ([normal_label] if normal_label is not None else [])
        z0, z1, y0, y1, x0, x1 = derive_bbox(seg, labels)

    z0 = max(0, z0 - bbox_margin)
    y0 = max(0, y0 - bbox_margin)
    x0 = max(0, x0 - bbox_margin)
    z1 = min(pet.shape[0], z1 + bbox_margin)
    y1 = min(pet.shape[1], y1 + bbox_margin)
    x1 = min(pet.shape[2], x1 + bbox_margin)

    sl = np.s_[z0:z1, y0:y1, x0:x1] if axis_order == "zyx" else np.s_[x0:x1, y0:y1, z0:z1]
    pc_raw = pet[sl].astype(np.float32)
    sc = seg[sl].astype(np.float32)

    tumour = (sc == tumour_label).astype(np.float32)
    normal = np.zeros_like(tumour, dtype=np.float32) if normal_label is None else (sc == normal_label).astype(np.float32)
    active = tumour if active_mode == "tumour" else ((tumour > 0) | (normal > 0)).astype(np.float32)

    pc_std = standardize_pet_for_model(pc_raw, active if active.sum() > 0 else tumour)

    if axis_order == "xyz":
        pc_raw = np.transpose(pc_raw, (2, 1, 0))
        pc_std = np.transpose(pc_std, (2, 1, 0))
        tumour = np.transpose(tumour, (2, 1, 0))
        normal = np.transpose(normal, (2, 1, 0))
        active = np.transpose(active, (2, 1, 0))

    def resize(arr: np.ndarray, mode: str) -> torch.Tensor:
        t = torch.from_numpy(arr[None, None]).float()
        if mode == "nearest":
            return F.interpolate(t, size=fixed_shape, mode="nearest")[0].contiguous()
        return F.interpolate(t, size=fixed_shape, mode="trilinear", align_corners=False)[0].contiguous()

    return {
        "x": resize(pc_std, "trilinear"),
        "mask": resize(active, "nearest"),
        "tumour_mask": resize(tumour, "nearest"),
        "normal_mask": resize(normal, "nearest"),
        "pet_resized": resize(pc_std, "trilinear"),
        "pet_raw_resized": resize(pc_raw, "trilinear"),
    }


def spearman_safe(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    try:
        from scipy import stats
        rho, p = stats.spearmanr(x, y, nan_policy="omit")
        return float(rho), float(p)
    except Exception:
        xs = pd.Series(x).rank().to_numpy(float)
        ys = pd.Series(y).rank().to_numpy(float)
        if len(xs) < 3 or np.nanstd(xs) == 0 or np.nanstd(ys) == 0:
            return float("nan"), float("nan")
        return float(np.corrcoef(xs, ys)[0, 1]), float("nan")


def pearson_safe(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    try:
        from scipy import stats
        r, p = stats.pearsonr(x, y)
        return float(r), float(p)
    except Exception:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
            return float("nan"), float("nan")
        return float(np.corrcoef(x[ok], y[ok])[0, 1]), float("nan")


def summarise_mean_sem(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n"] = int(len(g))
        for m in metric_cols:
            vals = pd.to_numeric(g[m], errors="coerce").to_numpy(float) if m in g.columns else np.array([])
            vals = vals[np.isfinite(vals)]
            row[f"{m}_mean"] = float(np.mean(vals)) if vals.size else np.nan
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
            row[f"{m}_sem"] = float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def classwise_patient_rows(pid: str,
                           fold: int,
                           method_name: str,
                           out: dict[str, Any],
                           sample: dict[str, torch.Tensor],
                           hne_values: pd.Series,
                           hne_cols: list[str],
                           prototype_names: list[str],
                           top_fraction: float,
                           attention_source: str) -> list[dict[str, Any]]:
    """Compute per-patient, per-prototype hotspot/H&E/PET measurements."""
    q = np.asarray(out["q"], dtype=np.float32)  # K x D' x H' x W'
    hot_w = np.asarray(out["hot_w"], dtype=np.float32).reshape(-1)
    mask = np.asarray(out["mask_down"], dtype=np.float32).reshape(-1) > 0

    K = q.shape[0]
    q_flat = q.reshape(K, -1)
    qsum = np.maximum(q_flat.sum(axis=0, keepdims=True), EPS)
    qprob = q_flat / qsum

    proto_argmax = np.argmax(qprob, axis=0)
    proto_conf = np.max(qprob, axis=0)

    # PET intensity at feature-grid resolution.
    fshape = out["mask_down"].shape
    if "pet_raw_resized" in sample:
        pet_grid = downsample(sample["pet_raw_resized"], fshape, "trilinear").reshape(-1)
    else:
        pet_grid = downsample(sample["pet_resized"], fshape, "trilinear").reshape(-1)

    tumour_grid = downsample(sample["tumour_mask"], fshape, "nearest").reshape(-1) > 0
    active = np.where(mask)[0]
    if len(active) == 0:
        return []

    active_pet_mean = float(np.nanmean(pet_grid[active]))
    active_hot_mean = float(np.nanmean(hot_w[active]))

    n_top = max(1, int(round(top_fraction * len(active))))
    top_idx = active[np.argsort(-hot_w[active])[:n_top]]

    rows = []
    total_hot_mass = float(np.nansum(hot_w[active])) + EPS

    for k in range(K):
        cname = prototype_names[k] if k < len(prototype_names) else f"prototype_{k}"

        class_mask = active[proto_argmax[active] == k]
        top_class_mask = np.asarray([idx for idx in top_idx if proto_argmax[idx] == k], dtype=int)

        # Soft mass: how much hotspot weight is assigned to this prototype,
        # using qprob as soft class membership.
        soft_class_hot_mass = float(np.nansum(hot_w[active] * qprob[k, active]))
        hard_class_hot_mass = float(np.nansum(hot_w[class_mask])) if len(class_mask) else 0.0
        soft_class_fraction = soft_class_hot_mass / total_hot_mass
        hard_class_fraction = hard_class_hot_mass / total_hot_mass

        # PET uptake for class-specific selected cells.
        if len(class_mask):
            class_pet_mean = float(np.nanmean(pet_grid[class_mask]))
            class_hot_mean = float(np.nanmean(hot_w[class_mask]))
        else:
            class_pet_mean = np.nan
            class_hot_mean = np.nan

        if len(top_class_mask):
            top_class_pet_mean = float(np.nanmean(pet_grid[top_class_mask]))
            top_class_hot_mean = float(np.nanmean(hot_w[top_class_mask]))
        else:
            top_class_pet_mean = np.nan
            top_class_hot_mean = np.nan

        row = {
            "method": method_name,
            "fold": fold,
            "patient_id": pid,
            "prototype_index": k,
            "prototype_name": cname,
            "attention_source": attention_source,
            "top_fraction": top_fraction,
            "n_active_locations": int(len(active)),
            "n_class_locations": int(len(class_mask)),
            "n_top_locations": int(len(top_idx)),
            "n_top_class_locations": int(len(top_class_mask)),
            "soft_class_hotspot_fraction": soft_class_fraction,
            "hard_class_hotspot_fraction": hard_class_fraction,
            "class_pet_mean": class_pet_mean,
            "class_pet_minus_active_mean": class_pet_mean - active_pet_mean if np.isfinite(class_pet_mean) else np.nan,
            "class_pet_over_active_mean": class_pet_mean / (active_pet_mean + EPS) if np.isfinite(class_pet_mean) else np.nan,
            "top_class_pet_mean": top_class_pet_mean,
            "top_class_pet_minus_active_mean": top_class_pet_mean - active_pet_mean if np.isfinite(top_class_pet_mean) else np.nan,
            "top_class_pet_over_active_mean": top_class_pet_mean / (active_pet_mean + EPS) if np.isfinite(top_class_pet_mean) else np.nan,
            "class_hotspot_mean": class_hot_mean,
            "top_class_hotspot_mean": top_class_hot_mean,
            "active_pet_mean": active_pet_mean,
            "active_hotspot_mean": active_hot_mean,
        }
        for cc in hne_cols:
            row[cc] = float(hne_values[cc]) if cc in hne_values.index and pd.notna(hne_values[cc]) else np.nan
        rows.append(row)

    return rows


def correlation_matrix(class_df: pd.DataFrame,
                       hne_cols: list[str],
                       prototype_names: list[str],
                       x_metric: str) -> pd.DataFrame:
    rows = []
    for pname in prototype_names:
        d = class_df[class_df["prototype_name"].astype(str) == str(pname)].copy()
        if d.empty:
            continue
        x = pd.to_numeric(d[x_metric], errors="coerce").to_numpy(float)
        for hc in hne_cols:
            y = pd.to_numeric(d[hc], errors="coerce").to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 3:
                sr, sp, pr, pp = np.nan, np.nan, np.nan, np.nan
            else:
                sr, sp = spearman_safe(x[ok], y[ok])
                pr, pp = pearson_safe(x[ok], y[ok])
            rows.append({
                "prototype_name": pname,
                "hne_component": hc,
                "metric": x_metric,
                "n_patients": int(ok.sum()),
                "spearman_rho": sr,
                "spearman_p_value": sp,
                "pearson_r": pr,
                "pearson_p_value": pp,
            })
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", required=True)
    p.add_argument("--source-manifest-csv", default="")
    p.add_argument("--volume-manifest-csv", default="")
    p.add_argument("--cv-manifest-csv", required=True)
    p.add_argument("--hvox-results-root", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--out-root", default="results")
    p.add_argument("--data-root", default="data")
    p.add_argument("--windows-drive-map", action="append", default=[])
    p.add_argument("--force-rebuild-volume-manifest", action="store_true")
    p.add_argument("--dry-run", action="store_true")

    p.add_argument("--hne-phenotypes-csv", required=True)
    p.add_argument("--hne-continuous-cols", default="frac_neoplastic,frac_Inflammatory,frac_Connective")
    p.add_argument("--prototype-names", default="aggressiveness,instability,suppression")
    p.add_argument("--folds", default="1,2,3,4,5")
    p.add_argument("--query-split", default="test", choices=["train", "val", "validation", "test", "all", "train,val,test"],
                   help="Which split to export per fold. Use all or train,val,test to export train + val + test patients.")

    p.add_argument("--embedding-prefix", default="B3iTS_HVox")
    p.add_argument("--checkpoint-name", default="best_student_model.pt")
    p.add_argument("--method-name", default="B3iTS_HVox")
    p.add_argument("--attention-source", choices=["hot_w", "prototype_confidence", "prototype_entropy_inverse"], default="hot_w")
    p.add_argument("--top-fraction", type=float, default=0.20)

    p.add_argument("--active-mask-mode", choices=["tumour", "tumour_normal"], default="tumour")
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--normal-label", type=int, default=None)
    p.add_argument("--mask-axis-order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--fixed-shape", default="")
    p.add_argument("--bbox-margin", type=int, default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--allow-untrained-hotspot-score", action="store_true")

    args = p.parse_args()
    seed_all(args.seed)

    folds = parse_ints(args.folds)
    hne_cols = parse_list(args.hne_continuous_cols)
    prototype_names = parse_list(args.prototype_names)

    source = Path(args.source_manifest_csv) if args.source_manifest_csv.strip() else None
    vol = Path(args.volume_manifest_csv) if args.volume_manifest_csv.strip() else default_volume_manifest(args.study_tag, args.data_root)
    hvox_root = Path(args.hvox_results_root) if args.hvox_results_root.strip() else default_hvox_root(args.study_tag, args.out_root)
    out_dir = Path(args.out_dir) if args.out_dir.strip() else default_out_dir(args.study_tag, args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    build_volume_manifest_if_needed(
        source,
        vol,
        args.tumour_label,
        args.mask_axis_order,
        args.windows_drive_map,
        args.force_rebuild_volume_manifest,
        args.dry_run,
    )
    if args.dry_run:
        return

    man = read_csv(vol)
    man = man.loc[:, ~man.columns.duplicated()].copy()
    man["patient_id"] = man["patient_id"].astype(str).str.strip()
    if "status" in man.columns:
        man = man[man["status"].astype(str).str.lower().eq("ok")].copy()
    pet_col, seg_col = resolve_volume_columns(man)
    man_by_pid = man.drop_duplicates("patient_id").set_index("patient_id", drop=False)

    cv = read_csv(args.cv_manifest_csv)
    cv_col = "patient_id" if "patient_id" in cv.columns else "pid"
    cv[cv_col] = cv[cv_col].astype(str).str.strip()
    cv = cv.rename(columns={cv_col: "patient_id"})

    hne = read_csv(args.hne_phenotypes_csv)
    hne_id = "patient_id" if "patient_id" in hne.columns else ("pid" if "pid" in hne.columns else hne.columns[0])
    hne = hne.rename(columns={hne_id: "patient_id"})
    hne["patient_id"] = hne["patient_id"].astype(str).str.strip()
    missing = [c for c in hne_cols if c not in hne.columns]
    if missing:
        raise SystemExit(f"[FAIL] Missing H&E columns in {args.hne_phenotypes_csv}: {missing}")
    hne_by_pid = hne.set_index("patient_id")[hne_cols].apply(pd.to_numeric, errors="coerce")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    all_rows = []
    audit_rows = []

    for fold in folds:
        tr, va, te = split_ids(cv, fold)

        query_split = args.query_split.lower().replace(" ", "")
        if query_split in {"all", "train,val,test", "train,validation,test"}:
            split_id_pairs = (
                [("train", pid) for pid in tr]
                + [("val", pid) for pid in va]
                + [("test", pid) for pid in te]
            )
        elif query_split == "test":
            split_id_pairs = [("test", pid) for pid in te]
        elif query_split.startswith("val"):
            split_id_pairs = [("val", pid) for pid in va]
        elif query_split == "train":
            split_id_pairs = [("train", pid) for pid in tr]
        else:
            raise ValueError(f"Unsupported --query-split: {args.query_split}")

        # Keep split labels, but avoid duplicate patient/split rows if the manifest
        # contains repeated entries. This is important for all-splits export.
        seen_pairs = set()
        split_id_pairs_unique = []
        for split_name, pid in split_id_pairs:
            key = (split_name, str(pid))
            if key not in seen_pairs:
                split_id_pairs_unique.append((split_name, str(pid)))
                seen_pairs.add(key)

        split_id_pairs = [
            (split_name, pid)
            for split_name, pid in split_id_pairs_unique
            if pid in man_by_pid.index and pid in hne_by_pid.index
        ]
        query_ids = [pid for _, pid in split_id_pairs]

        ckpt = hvox_root / f"fold_{fold}" / "checkpoints" / args.checkpoint_name
        model, margs, K, meta = load_student(ckpt, device, args.allow_untrained_hotspot_score)

        if len(prototype_names) < K:
            prototype_names = prototype_names + [f"prototype_{i}" for i in range(len(prototype_names), K)]

        fixed = tuple(int(x) for x in (args.fixed_shape or str(margs.fixed_shape)).split(","))
        bbox_margin = int(args.bbox_margin if args.bbox_margin is not None else margs.bbox_margin)

        split_counts = pd.Series([s for s, _ in split_id_pairs]).value_counts().to_dict()
        audit_rows.append({
            "fold": fold,
            "checkpoint": str(ckpt),
            "query_split": args.query_split,
            "n_query": len(query_ids),
            "n_train": int(split_counts.get("train", 0)),
            "n_val": int(split_counts.get("val", 0)),
            "n_test": int(split_counts.get("test", 0)),
            "K": int(K),
            "prototype_names": "|".join(prototype_names[:K]),
            "missing_keys": "|".join(meta.get("missing_keys", [])),
        })

        for split_name, pid in split_id_pairs:
            try:
                sample = crop_resize_with_raw(
                    man_by_pid.loc[pid],
                    pet_col,
                    seg_col,
                    fixed,
                    bbox_margin,
                    args.mask_axis_order,
                    args.tumour_label,
                    args.normal_label,
                    args.active_mask_mode,
                )
                out = run_patient(model, sample, device)
                rows = classwise_patient_rows(
                    pid=pid,
                    fold=fold,
                    method_name=args.method_name,
                    out=out,
                    sample=sample,
                    hne_values=hne_by_pid.loc[pid],
                    hne_cols=hne_cols,
                    prototype_names=prototype_names[:K],
                    top_fraction=args.top_fraction,
                    attention_source=args.attention_source,
                )
                for r in rows:
                    r["split"] = split_name
                all_rows.extend(rows)
            except Exception as exc:
                all_rows.append({
                    "method": args.method_name,
                    "fold": fold,
                    "split": split_name,
                    "patient_id": pid,
                    "prototype_index": -1,
                    "prototype_name": "failed",
                    "message": f"{type(exc).__name__}: {exc}",
                })

    class_df = pd.DataFrame(all_rows)
    class_df.to_csv(out_dir / "hotspot_class_hne_pet_per_patient.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(out_dir / "hotspot_class_validation_audit.csv", index=False)

    if {"fold", "split", "patient_id"}.issubset(class_df.columns):
        split_summary = (
            class_df[class_df.get("prototype_index", pd.Series(index=class_df.index, dtype=float)).ge(0)]
            [["fold", "split", "patient_id"]]
            .drop_duplicates()
            .groupby(["fold", "split"], dropna=False)
            .size()
            .reset_index(name="n_patients")
        )
        split_summary.to_csv(out_dir / "hotspot_class_split_summary.csv", index=False)

    ok_df = class_df[class_df["prototype_index"].ge(0)] if "prototype_index" in class_df.columns else class_df

    # H&E confusion-matrix-style correlations.
    corr_metric_list = [
        "soft_class_hotspot_fraction",
        "hard_class_hotspot_fraction",
        "class_pet_minus_active_mean",
        "top_class_pet_minus_active_mean",
    ]
    corr_tables = []
    for metric in corr_metric_list:
        if metric in ok_df.columns:
            corr_tables.append(correlation_matrix(ok_df, hne_cols, prototype_names, metric))
    corr_df = pd.concat(corr_tables, ignore_index=True) if corr_tables else pd.DataFrame()
    corr_df.to_csv(out_dir / "hotspot_class_hne_correlation_matrix.csv", index=False)

    # PET uptake summary by prototype class.
    pet_metrics = [
        "soft_class_hotspot_fraction",
        "hard_class_hotspot_fraction",
        "class_pet_mean",
        "class_pet_minus_active_mean",
        "class_pet_over_active_mean",
        "top_class_pet_mean",
        "top_class_pet_minus_active_mean",
        "top_class_pet_over_active_mean",
        "class_hotspot_mean",
        "top_class_hotspot_mean",
    ]
    pet_metrics = [m for m in pet_metrics if m in ok_df.columns]
    pet_sum = summarise_mean_sem(ok_df, ["prototype_name"], pet_metrics)
    pet_sum.to_csv(out_dir / "hotspot_class_pet_intensity_summary.csv", index=False)

    protocol = {
        "study_tag": args.study_tag,
        "out_dir": str(out_dir),
        "hvox_results_root": str(hvox_root),
        "volume_manifest_csv": str(vol),
        "cv_manifest_csv": str(args.cv_manifest_csv),
        "query_split": args.query_split,
        "hne_phenotypes_csv": str(args.hne_phenotypes_csv),
        "hne_continuous_cols": hne_cols,
        "prototype_names": prototype_names,
        "top_fraction": args.top_fraction,
        "attention_source": args.attention_source,
        "interpretation_boundary": (
            "Class-aware hotspot validation compares PET-derived prototype-class distributions "
            "with patient-level H&E fractions and PET uptake. It is non-spatial and does not imply PET-H&E registration."
        ),
    }
    (out_dir / "hotspot_class_validation_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print(f"[OK] Wrote class-aware hotspot validation outputs to: {out_dir}")
    print(f"  - hotspot_class_hne_pet_per_patient.csv")
    print(f"  - hotspot_class_hne_correlation_matrix.csv")
    print(f"  - hotspot_class_pet_intensity_summary.csv")
    if (out_dir / "hotspot_class_split_summary.csv").exists():
        print(f"  - hotspot_class_split_summary.csv")


if __name__ == "__main__":
    main()
