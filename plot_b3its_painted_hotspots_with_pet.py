#!/usr/bin/env python3
"""Visualise B3iTS PET-only student painted hotspots beside original PET values.

Loads the PET-only student checkpoint from the teacher-student B3i branch and
plots side-by-side 3D tumour voxels:
  left  = original PET tumour values
  right = tumour voxels painted by B3iTS implicit prototype/hotspot labels

H&E is not required for this script.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PALETTE = [
    "#ff851b", "#0074d9", "#2ecc40", "#b10dc9",
    "#ff4136", "#39cccc", "#ffdc00", "#85144b",
    "#3d9970", "#f012be", "#7fdbff", "#aaaaaa",
]


def read_csv(path: str | Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(path)


def load_nifti(path: Path) -> np.ndarray:
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def numeric_key(value: Any) -> str:
    m = re.findall(r"\d+", str(value))
    return str(int(m[-1])) if m else ""


def zyx_to_array_slices(z0, z1, y0, y1, x0, x1, axis_order: str):
    if axis_order == "zyx":
        return np.s_[z0:z1, y0:y1, x0:x1]
    return np.s_[x0:x1, y0:y1, z0:z1]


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


def get_fold_patient_ids(cv: pd.DataFrame, fold: int, split: str) -> list[str]:
    pid_col = "patient_id" if "patient_id" in cv.columns else "pid"
    cv = cv.copy()
    cv[pid_col] = cv[pid_col].astype(str).str.strip()
    cv = cv[cv["fold"].astype(int) == int(fold)]

    if split.lower() != "all" and "split" in cv.columns:
        s = cv["split"].astype(str).str.lower()
        wanted = {
            "test": ["test", "heldout", "held_out", "held-out"],
            "val": ["val", "valid", "validation"],
            "train": ["train", "training"],
        }.get(split.lower(), [split.lower()])
        cv = cv[s.isin(wanted)]

    return sorted(cv[pid_col].dropna().astype(str).unique().tolist())


def draw_voxels(ax, coords_zyx: np.ndarray, colours, alpha: float = 1.0, size: float = 1.0):
    if coords_zyx is None or len(coords_zyx) == 0:
        return
    c = np.asarray(coords_zyx)
    ax.bar3d(
        c[:, 2], c[:, 1], c[:, 0],
        size, size, size,
        color=colours,
        alpha=alpha,
        edgecolor="none",
        linewidth=0,
        shade=False,
        zsort="average",
    )


def configure_axes(ax, coords_zyx: np.ndarray):
    c = np.asarray(coords_zyx)
    mn = c.min(axis=0)
    mx = c.max(axis=0) + 1
    cz, cy, cx = (mn + mx) / 2
    span = max(mx - mn)
    half = max(float(span) * 0.60, 1.0)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_zlim(cz - half, cz + half)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")


def sample_voxels(coords: np.ndarray, values: np.ndarray, labels: np.ndarray, max_voxels: int, mode: str):
    if len(coords) <= max_voxels:
        return coords, values, labels
    if mode == "top_pet":
        idx = np.argsort(-values)[:max_voxels]
    elif mode == "random":
        rng = np.random.default_rng(42)
        idx = rng.choice(np.arange(len(coords)), size=max_voxels, replace=False)
    else:
        step = max(1, len(coords) // max_voxels)
        idx = np.arange(0, len(coords), step)[:max_voxels]
    return coords[idx], values[idx], labels[idx]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--volume_manifest_csv", required=True)
    p.add_argument("--cv_manifest_csv", required=True)
    p.add_argument("--checkpoint_pt", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p.add_argument("--patient_ids", default="")
    p.add_argument("--tumour_label", type=int, default=1)
    p.add_argument("--mask_axis_order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--max_voxels", type=int, default=20000)
    p.add_argument("--sampling_mode", choices=["top_pet", "random", "stride"], default="top_pet")
    p.add_argument("--view_elev", type=float, default=22)
    p.add_argument("--view_azim", type=float, default=-58)
    p.add_argument("--save_npz", action="store_true")
    args = p.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    ckpt = torch.load(args.checkpoint_pt, map_location="cpu")
    cargs = ckpt.get("args", {})
    selected_k = int(ckpt.get("k", ckpt.get("selection_row", {}).get("k", 0)))
    if selected_k <= 0:
        raise SystemExit("[FAIL] Could not infer selected K from checkpoint.")

    fixed_shape = tuple(int(x) for x in str(cargs.get("fixed_shape", "48,48,48")).split(","))
    base_channels = int(cargs.get("base_channels", 8))
    projection_dim = int(cargs.get("projection_dim", 128))
    temperature = float(cargs.get("temperature", 0.15))
    bbox_margin = int(cargs.get("bbox_margin", 4))

    class ProtoPETBackbone(nn.Module):
        def __init__(self, k: int):
            super().__init__()
            c = base_channels
            dim = c * 4
            self.body = nn.Sequential(
                nn.Conv3d(1, c, 3, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c, 3, stride=2, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c * 2, 3, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
                nn.Conv3d(c * 2, c * 2, 3, stride=2, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
                nn.Conv3d(c * 2, c * 4, 3, padding=1), nn.InstanceNorm3d(c * 4), nn.GELU(),
            )
            self.proto = nn.Conv3d(dim, k, 1)
            self.pet_proj = nn.Sequential(nn.Linear(dim, projection_dim), nn.LayerNorm(projection_dim))

        def forward(self, x, mask):
            f = self.body(x)
            md = F.interpolate(mask, size=f.shape[-3:], mode="nearest")
            q = torch.softmax(self.proto(f) / temperature, dim=1) * md
            mass = q.flatten(2).sum(-1).clamp_min(1e-6)
            return {"q": q, "mass": mass, "mask_down": md}

    class Student(nn.Module):
        def __init__(self, k: int):
            super().__init__()
            self.pet = ProtoPETBackbone(k)

        def forward(self, x, mask):
            return self.pet(x, mask)

    model = Student(selected_k)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    vol = read_csv(args.volume_manifest_csv)
    vol = vol.loc[:, ~vol.columns.duplicated()].copy()
    vol["patient_id"] = vol["patient_id"].astype(str).str.strip()
    vol = vol[vol["status"].astype(str).eq("ok")].drop_duplicates("patient_id", keep="first")
    vol = vol.set_index("patient_id", drop=False)

    if args.patient_ids:
        patient_ids = [x.strip() for x in args.patient_ids.split(",") if x.strip()]
    else:
        cv = read_csv(args.cv_manifest_csv)
        patient_ids = get_fold_patient_ids(cv, args.fold, args.split)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_rows = []
    summary_rows = []

    for requested_pid in patient_ids:
        if requested_pid in vol.index:
            pid_lookup = requested_pid
        else:
            key = numeric_key(requested_pid)
            matches = [x for x in vol.index if numeric_key(x) == key]
            if len(matches) == 1:
                pid_lookup = matches[0]
            else:
                audit_rows.append({"patient_id": requested_pid, "status": f"missing_volume_manifest_match_{len(matches)}"})
                continue

        r = vol.loc[pid_lookup]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]

        try:
            pet_path = Path(str(r["pet_path"]))
            seg_path = Path(str(r["seg_path"]))
            pet = load_nifti(pet_path)
            seg = load_nifti(seg_path)

            z0 = max(0, int(r["z_min"]) - bbox_margin)
            z1 = int(r["z_max"]) + bbox_margin
            y0 = max(0, int(r["y_min"]) - bbox_margin)
            y1 = int(r["y_max"]) + bbox_margin
            x0 = max(0, int(r["x_min"]) - bbox_margin)
            x1 = int(r["x_max"]) + bbox_margin

            sl = zyx_to_array_slices(z0, z1, y0, y1, x0, x1, args.mask_axis_order)
            pet_c = pet[sl]
            seg_c = seg[sl]
            mask_c = seg_c == args.tumour_label

            if args.mask_axis_order == "xyz":
                pet_c = np.transpose(pet_c, (2, 1, 0))
                mask_c = np.transpose(mask_c, (2, 1, 0))

            if not np.any(mask_c):
                audit_rows.append({"patient_id": requested_pid, "status": "empty_tumour_crop"})
                continue

            pet_norm = standardize_pet(pet_c, mask_c.astype(np.float32))
            x = torch.from_numpy(pet_norm[None, None]).float()
            m = torch.from_numpy(mask_c.astype(np.float32)[None, None]).float()
            x_res = F.interpolate(x, size=fixed_shape, mode="trilinear", align_corners=False)
            m_res = F.interpolate(m, size=fixed_shape, mode="nearest")

            with torch.no_grad():
                out = model(x_res, m_res)
                q = out["q"]

            q_up = F.interpolate(q, size=mask_c.shape, mode="trilinear", align_corners=False)[0].numpy()
            proto_label = q_up.argmax(axis=0).astype(np.int16)
            active = mask_c.astype(bool)

            coords_crop = np.argwhere(active)
            values = pet_c[active].astype(float)
            labels = proto_label[active].astype(int)

            coords_native = coords_crop.copy()
            coords_native[:, 0] += z0
            coords_native[:, 1] += y0
            coords_native[:, 2] += x0

            coords_plot, vals_plot, labels_plot = sample_voxels(
                coords_native, values, labels, max_voxels=args.max_voxels, mode=args.sampling_mode
            )

            norm_vals = (vals_plot - np.nanmin(vals_plot)) / (np.nanmax(vals_plot) - np.nanmin(vals_plot) + 1e-8)
            pet_colours = list(plt.cm.hot(norm_vals))
            proto_colours = [PALETTE[int(l) % len(PALETTE)] for l in labels_plot]

            fig = plt.figure(figsize=(12.8, 6.0), dpi=160)
            fig.suptitle(
                f"{requested_pid} | B3iTS PET-only student painted hotspots | fold {args.fold}",
                fontweight="bold",
            )

            ax1 = fig.add_subplot(1, 2, 1, projection="3d")
            ax1.set_title("Original PET tumour values")
            draw_voxels(ax1, coords_plot, pet_colours, alpha=0.96, size=1)
            configure_axes(ax1, coords_native)
            ax1.view_init(elev=args.view_elev, azim=args.view_azim)

            sm = plt.cm.ScalarMappable(cmap="hot")
            sm.set_array(vals_plot)
            cbar = fig.colorbar(sm, ax=ax1, fraction=0.035, pad=0.02)
            cbar.set_label("PET intensity")

            ax2 = fig.add_subplot(1, 2, 2, projection="3d")
            ax2.set_title("Painted B3iTS implicit hotspot prototypes")
            draw_voxels(ax2, coords_plot, proto_colours, alpha=0.98, size=1)
            configure_axes(ax2, coords_native)
            ax2.view_init(elev=args.view_elev, azim=args.view_azim)

            handles = [Patch(color=PALETTE[k % len(PALETTE)], label=f"Prototype {k}")
                       for k in sorted(np.unique(labels).astype(int).tolist())]
            fig.legend(handles=handles, loc="upper right", fontsize=8, title="B3iTS hotspot")
            fig.tight_layout(rect=(0, 0.02, 0.98, 0.93))

            png = out_dir / f"{requested_pid}_fold{args.fold}_B3iTS_painted_hotspots_vs_pet.png"
            pdf = out_dir / f"{requested_pid}_fold{args.fold}_B3iTS_painted_hotspots_vs_pet.pdf"
            fig.savefig(png, dpi=300, bbox_inches="tight")
            fig.savefig(pdf, bbox_inches="tight")
            plt.close(fig)

            if args.save_npz:
                label_crop = np.full(mask_c.shape, fill_value=-1, dtype=np.int16)
                label_crop[active] = proto_label[active]
                np.savez_compressed(
                    out_dir / f"{requested_pid}_fold{args.fold}_B3iTS_painted_hotspot_labels.npz",
                    patient_id=requested_pid,
                    fold=args.fold,
                    selected_k=selected_k,
                    crop_bbox_zyx=np.asarray([z0, z1, y0, y1, x0, x1], dtype=np.int32),
                    pet_crop_zyx=pet_c.astype(np.float32),
                    tumour_mask_crop_zyx=mask_c.astype(np.uint8),
                    prototype_label_crop_zyx=label_crop,
                    prototype_probability_crop_zyx=q_up.astype(np.float32),
                )

            total = int(active.sum())
            for k in sorted(np.unique(labels).astype(int).tolist()):
                vals_k = values[labels == k]
                n = int(vals_k.size)
                summary_rows.append({
                    "patient_id": requested_pid,
                    "fold": args.fold,
                    "prototype_id": k,
                    "n_tumour_voxels": n,
                    "percent_tumour_voxels": round(100.0 * n / max(total, 1), 3),
                    "mean_pet_value": float(np.nanmean(vals_k)) if vals_k.size else np.nan,
                    "median_pet_value": float(np.nanmedian(vals_k)) if vals_k.size else np.nan,
                    "selected_K": selected_k,
                    "checkpoint": str(args.checkpoint_pt),
                })

            audit_rows.append({
                "patient_id": requested_pid,
                "manifest_patient_id": pid_lookup,
                "status": "plotted",
                "fold": args.fold,
                "selected_K": selected_k,
                "n_tumour_voxels": total,
                "n_displayed_voxels": int(len(coords_plot)),
                "sampling_mode": args.sampling_mode,
                "png": str(png),
                "pdf": str(pdf),
            })

        except Exception as exc:
            audit_rows.append({"patient_id": requested_pid, "status": f"failed:{type(exc).__name__}:{exc}", "fold": args.fold})

    pd.DataFrame(audit_rows).to_csv(out_dir / f"fold{args.fold}_B3iTS_painted_hotspot_figure_audit.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out_dir / f"fold{args.fold}_B3iTS_painted_hotspot_voxel_summary.csv", index=False)
    print(f"[OK] B3iTS painted hotspot figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
