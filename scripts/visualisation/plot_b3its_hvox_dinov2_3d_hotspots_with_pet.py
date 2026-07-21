#!/usr/bin/env python3
"""3D PET-style visualisation for B3iTS-HVox-DINO token hotspots.

Why this exists
---------------
The first DINO visualiser produced 2D slice panels because the DINO PET encoder is
a 2.5D slice-bag model. It exports patch tokens on selected PET slices, not a
native 3D CNN feature map.

This script maps those DINO slice-patch tokens back into approximate native PET
crop coordinates and plots them as 3D coloured token boxes next to the original
PET tumour voxels, so the figure style is consistent with the previous 3D HVox
visualisations.

Important interpretation
------------------------
This is an approximate 3D reconstruction of DINO token assignments:
  DINO token grid = selected z slice x 2D patch grid
  plotted box     = corresponding native PET crop x/y patch region and z slab

It is not a true dense 3D voxel feature map.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.patches import Patch

import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F


PALETTE = [
    "#ff851b",  # orange: aggressiveness
    "#0074d9",  # blue: instability
    "#2ecc40",  # green: suppression
    "#b10dc9",
    "#ff4136",
    "#39cccc",
]


ID_COLS = ["patient_id", "pid", "Patient_ID", "PatientID", "case_id"]


def read_csv_robust(path: str | Path) -> pd.DataFrame:
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path)


def first_col(df: pd.DataFrame, names: list[str]) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def numeric_key(x) -> str:
    m = re.findall(r"\d+", str(x))
    return str(int(m[-1])) if m else ""


def canon_id(x) -> str:
    k = numeric_key(x)
    return "N" + k if k else "S" + str(x).strip().lower()


def load_nifti(path: str | Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def zyx_slices(z0, z1, y0, y1, x0, x1, axis_order: str):
    if axis_order == "zyx":
        return np.s_[z0:z1, y0:y1, x0:x1]
    return np.s_[x0:x1, y0:y1, z0:z1]


def to_yxz_crop(crop: np.ndarray, axis_order: str) -> np.ndarray:
    if axis_order == "zyx":
        return np.transpose(crop, (1, 2, 0))
    return np.transpose(crop, (1, 0, 2))


def robust_pet_norm(pet_yxz: np.ndarray, mask_yxz: np.ndarray) -> tuple[np.ndarray, float, float]:
    vals = pet_yxz[(mask_yxz > 0) & np.isfinite(pet_yxz)]
    if vals.size == 0:
        vals = pet_yxz[np.isfinite(pet_yxz)]
    if vals.size == 0:
        return np.zeros_like(pet_yxz, dtype=np.float32), 0.0, 1.0
    lo, hi = np.percentile(vals, [1, 99])
    if not np.isfinite(lo):
        lo = float(np.nanmin(vals))
    if not np.isfinite(hi):
        hi = float(np.nanmax(vals))
    if hi <= lo:
        hi = lo + 1.0
    out = np.clip((pet_yxz - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)
    return out, float(lo), float(hi)


def get_cv_ids(cv: pd.DataFrame, fold: int, split: str) -> list[str]:
    pid_col = first_col(cv, ID_COLS)
    if pid_col is None:
        raise SystemExit(f"[FAIL] No patient id column found in CV manifest. Columns={list(cv.columns)}")
    out = cv.copy()
    out[pid_col] = out[pid_col].astype(str).str.strip()
    out = out[out["fold"].astype(int).eq(int(fold))]
    if split.lower() != "all" and "split" in out.columns:
        wanted = {
            "train": ["train", "training"],
            "val": ["val", "valid", "validation"],
            "test": ["test", "heldout", "held_out", "held-out"],
        }.get(split.lower(), [split.lower()])
        out = out[out["split"].astype(str).str.lower().isin(wanted)]
    return sorted(out[pid_col].dropna().astype(str).unique())


class DinoPETBackbone(nn.Module):
    def __init__(self, feature_dim: int, pet_hidden_dim: int, projection_dim: int, k: int, temperature: float):
        super().__init__()
        self.temperature = float(temperature)
        self.adapter = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, pet_hidden_dim),
            nn.GELU(),
            nn.LayerNorm(pet_hidden_dim),
        )
        self.proto = nn.Linear(pet_hidden_dim, k)
        self.pet_proj = nn.Sequential(nn.Linear(pet_hidden_dim, projection_dim), nn.LayerNorm(projection_dim))
        self.local_proj = nn.Sequential(nn.Linear(pet_hidden_dim, projection_dim), nn.LayerNorm(projection_dim))

    def forward(self, tokens, active):
        f = self.adapter(tokens)
        q = torch.softmax(self.proto(f) / self.temperature, dim=-1) * active[..., None]
        mass = q.sum(1).clamp_min(1e-6)
        mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
        proto_emb = torch.einsum("bnk,bnh->bkh", q, f) / mass[..., None]
        global_emb = (f * active[..., None]).sum(1) / active.sum(1, keepdim=True).clamp_min(1e-6)
        hot = (proto_emb * mass_norm[..., None]).sum(1)
        return {
            "q": q,
            "mass": mass,
            "mass_norm": mass_norm,
            "z_hot": F.normalize(self.pet_proj(hot), dim=-1),
            "z_global": F.normalize(self.pet_proj(global_emb), dim=-1),
        }


class Student(nn.Module):
    def __init__(self, feature_dim: int, pet_hidden_dim: int, projection_dim: int, k: int, temperature: float):
        super().__init__()
        self.pet = DinoPETBackbone(feature_dim, pet_hidden_dim, projection_dim, k, temperature)

    def forward(self, tokens, active):
        return self.pet(tokens, active)


def load_student(checkpoint_pt: Path, device: str):
    ckpt = torch.load(str(checkpoint_pt), map_location=device)
    cargs = ckpt.get("args", {})
    k = int(ckpt.get("k", 3))
    labels = ckpt.get("prototype_label_names", ckpt.get("label_names", [f"Prototype {i}" for i in range(k)]))
    feature_dim = int(ckpt.get("feature_dim", cargs.get("feature_dim", 768)))
    pet_hidden = int(cargs.get("pet_hidden_dim", 256))
    projection_dim = int(cargs.get("projection_dim", 128))
    temperature = float(cargs.get("temperature", 0.15))
    model = Student(feature_dim, pet_hidden, projection_dim, k, temperature).to(device)
    inc = model.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"[LOAD] {checkpoint_pt} | missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    model.eval()
    return model, labels, k


def compute_z_slabs(centers: np.ndarray, depth: int, fallback_half: int = 1) -> list[tuple[int, int]]:
    centers = np.asarray(centers, dtype=int)
    if centers.size == 0:
        return []
    if centers.size == 1:
        c = int(centers[0])
        return [(max(0, c - fallback_half), min(depth, c + fallback_half + 1))]
    slabs = []
    for i, c in enumerate(centers):
        c = int(c)
        if i == 0:
            lo = max(0, c - max(1, int(round((centers[i + 1] - c) / 2))))
        else:
            lo = int(round((centers[i - 1] + c) / 2))
        if i == len(centers) - 1:
            hi = min(depth, c + max(1, int(round((c - centers[i - 1]) / 2))) + 1)
        else:
            hi = int(round((c + centers[i + 1]) / 2))
        lo = max(0, min(depth - 1, lo))
        hi = max(lo + 1, min(depth, hi))
        slabs.append((lo, hi))
    return slabs


def token_boxes_from_dino_npz(npz, q: np.ndarray, active: np.ndarray, crop_bbox_zyx: np.ndarray,
                              crop_shape_yxz: tuple[int, int, int], max_boxes: int,
                              confidence_threshold: float = 0.0) -> pd.DataFrame:
    h, w, d = crop_shape_yxz
    z0, z1, y0, y1, x0, x1 = [int(v) for v in crop_bbox_zyx.tolist()]
    patch_tokens = npz["patch_tokens"]
    s_count, p_count, _ = patch_tokens.shape
    grid = int(npz["patch_grid"][0]) if "patch_grid" in npz.files else int(round(np.sqrt(p_count)))
    if grid * grid != p_count:
        raise RuntimeError(f"Cannot reshape patch tokens to square grid: P={p_count}")

    centers = np.asarray(npz["centers"], dtype=int) if "centers" in npz.files else np.arange(s_count)
    slabs = compute_z_slabs(centers, d)
    labels = q.argmax(axis=1)
    conf = q.max(axis=1)
    active_flat = active.reshape(-1).astype(bool)

    rows = []
    for s in range(s_count):
        zlo_rel, zhi_rel = slabs[s] if s < len(slabs) else (int(centers[s]), min(d, int(centers[s]) + 1))
        for rr in range(grid):
            ylo_rel = int(round(rr * h / grid))
            yhi_rel = int(round((rr + 1) * h / grid))
            for cc in range(grid):
                xlo_rel = int(round(cc * w / grid))
                xhi_rel = int(round((cc + 1) * w / grid))
                idx = s * p_count + rr * grid + cc
                if idx >= len(active_flat) or not active_flat[idx]:
                    continue
                if conf[idx] < confidence_threshold:
                    continue
                rows.append({
                    "idx": idx,
                    "slice_index": s,
                    "patch_row": rr,
                    "patch_col": cc,
                    "prototype_id": int(labels[idx]),
                    "confidence": float(conf[idx]),
                    "x": int(x0 + xlo_rel),
                    "y": int(y0 + ylo_rel),
                    "z": int(z0 + zlo_rel),
                    "dx": max(1, int(xhi_rel - xlo_rel)),
                    "dy": max(1, int(yhi_rel - ylo_rel)),
                    "dz": max(1, int(zhi_rel - zlo_rel)),
                })

    box_df = pd.DataFrame(rows)
    if box_df.empty:
        return box_df

    # Keep most confident boxes if too many. This improves speed and avoids overpainting.
    if max_boxes > 0 and len(box_df) > max_boxes:
        box_df = box_df.sort_values("confidence", ascending=False).head(max_boxes).sort_values(["z", "y", "x"])
    return box_df


def sample_pet_voxels(pet_yxz: np.ndarray, mask_yxz: np.ndarray, crop_bbox_zyx: np.ndarray,
                      max_voxels: int, mode: str = "top_pet") -> pd.DataFrame:
    z0, z1, y0, y1, x0, x1 = [int(v) for v in crop_bbox_zyx.tolist()]
    yy, xx, zz = np.where(mask_yxz > 0)
    if yy.size == 0:
        yy, xx, zz = np.where(np.isfinite(pet_yxz) & (pet_yxz != 0))
    vals = pet_yxz[yy, xx, zz]
    if vals.size == 0:
        return pd.DataFrame(columns=["x", "y", "z", "value"])

    if max_voxels > 0 and vals.size > max_voxels:
        if mode == "top_pet":
            idx = np.argsort(vals)[-max_voxels:]
        else:
            rng = np.random.default_rng(0)
            idx = rng.choice(np.arange(vals.size), size=max_voxels, replace=False)
        yy, xx, zz, vals = yy[idx], xx[idx], zz[idx], vals[idx]

    return pd.DataFrame({
        "x": x0 + xx.astype(int),
        "y": y0 + yy.astype(int),
        "z": z0 + zz.astype(int),
        "value": vals.astype(float),
    })


def set_3d_axes(ax, crop_bbox_zyx, title: str, elev: float, azim: float):
    z0, z1, y0, y1, x0, x1 = [int(v) for v in crop_bbox_zyx.tolist()]
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(z0, z1)
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_box_aspect((max(x1 - x0, 1), max(y1 - y0, 1), max(z1 - z0, 1)))
    except Exception:
        pass


def plot_pet_voxels(ax, vox_df: pd.DataFrame, alpha: float, cmap_name: str = "hot"):
    if vox_df.empty:
        return None
    vals = vox_df["value"].to_numpy(dtype=float)
    norm = Normalize(vmin=float(np.nanmin(vals)), vmax=float(np.nanmax(vals)) if np.nanmax(vals) > np.nanmin(vals) else float(np.nanmin(vals) + 1))
    cmap = cm.get_cmap(cmap_name)
    colors = cmap(norm(vals))
    colors[:, 3] = alpha
    ax.bar3d(
        vox_df["x"].to_numpy(),
        vox_df["y"].to_numpy(),
        vox_df["z"].to_numpy(),
        1, 1, 1,
        color=colors,
        edgecolor="none",
        shade=False,
        zsort="average",
    )
    return cm.ScalarMappable(norm=norm, cmap=cmap)


def plot_grey_context(ax, vox_df: pd.DataFrame, alpha: float = 0.05):
    if vox_df.empty:
        return
    ax.bar3d(
        vox_df["x"].to_numpy(),
        vox_df["y"].to_numpy(),
        vox_df["z"].to_numpy(),
        1, 1, 1,
        color=(0.65, 0.65, 0.65, alpha),
        edgecolor="none",
        shade=False,
        zsort="min",
    )


def plot_token_boxes(ax, box_df: pd.DataFrame, labels: list[str], alpha_min: float, alpha_max: float):
    if box_df.empty:
        return []
    handles = []
    for proto in sorted(box_df["prototype_id"].unique()):
        sub = box_df[box_df["prototype_id"].eq(proto)].copy()
        conf = sub["confidence"].to_numpy(dtype=float)
        if conf.size and np.nanmax(conf) > np.nanmin(conf):
            alphas = alpha_min + (alpha_max - alpha_min) * ((conf - np.nanmin(conf)) / (np.nanmax(conf) - np.nanmin(conf) + 1e-8))
        else:
            alphas = np.full(len(sub), alpha_max)
        base = matplotlib.colors.to_rgba(PALETTE[int(proto) % len(PALETTE)])
        colors = []
        for a in alphas:
            colors.append((base[0], base[1], base[2], float(a)))
        ax.bar3d(
            sub["x"].to_numpy(),
            sub["y"].to_numpy(),
            sub["z"].to_numpy(),
            sub["dx"].to_numpy(),
            sub["dy"].to_numpy(),
            sub["dz"].to_numpy(),
            color=colors,
            edgecolor="none",
            shade=False,
            zsort="average",
        )
    for i, lab in enumerate(labels):
        handles.append(Patch(facecolor=PALETTE[i % len(PALETTE)], edgecolor="none", label=str(lab)))
    return handles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature-manifest-csv", required=True)
    p.add_argument("--volume-manifest-csv", required=True)
    p.add_argument("--cv-manifest-csv", required=True)
    p.add_argument("--checkpoint-pt", required=True)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--patient-ids", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--mask-axis-order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--max-patients", type=int, default=30)
    p.add_argument("--max-pet-voxels", type=int, default=8000)
    p.add_argument("--max-token-boxes", type=int, default=1500)
    p.add_argument("--confidence-threshold", type=float, default=0.0)
    p.add_argument("--pet-sampling-mode", choices=["top_pet", "random"], default="top_pet")
    p.add_argument("--context-alpha", type=float, default=0.06)
    p.add_argument("--pet-alpha", type=float, default=0.80)
    p.add_argument("--token-alpha-min", type=float, default=0.45)
    p.add_argument("--token-alpha-max", type=float, default=0.92)
    p.add_argument("--view-elev", type=float, default=24)
    p.add_argument("--view-azim", type=float, default=-60)
    p.add_argument("--save-npz", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, proto_labels, k = load_student(Path(args.checkpoint_pt), args.device)

    fmap = read_csv_robust(args.feature_manifest_csv)
    fmap = fmap[fmap["status"].astype(str).eq("ok")].copy()
    fmap["patient_id"] = fmap["patient_id"].astype(str).str.strip()
    fmap["__canon"] = fmap["patient_id"].map(canon_id)
    fmap = fmap.set_index("__canon", drop=False)

    vmap = read_csv_robust(args.volume_manifest_csv)
    if "status" in vmap.columns:
        vmap = vmap[vmap["status"].astype(str).eq("ok")].copy()
    vmap["patient_id"] = vmap["patient_id"].astype(str).str.strip()
    vmap["__canon"] = vmap["patient_id"].map(canon_id)
    vmap = vmap.set_index("__canon", drop=False)

    if args.patient_ids.strip():
        patient_ids = [x.strip() for x in args.patient_ids.split(",") if x.strip()]
    else:
        patient_ids = get_cv_ids(read_csv_robust(args.cv_manifest_csv), args.fold, args.split)
    patient_ids = patient_ids[:args.max_patients]

    audit_rows = []
    all_summary_rows = []

    for pid in patient_ids:
        c = canon_id(pid)
        if c not in fmap.index or c not in vmap.index:
            audit_rows.append({"patient_id": pid, "status": "missing_feature_or_volume"})
            continue
        try:
            fr = fmap.loc[c]
            vr = vmap.loc[c]
            if isinstance(fr, pd.DataFrame):
                fr = fr.iloc[0]
            if isinstance(vr, pd.DataFrame):
                vr = vr.iloc[0]

            zfeat = np.load(str(fr["feature_npz"]), allow_pickle=True)
            patch = zfeat["patch_tokens"].astype(np.float32)
            active = zfeat["active_mask"].astype(np.float32).reshape(-1) if "active_mask" in zfeat.files else np.ones(patch.shape[0] * patch.shape[1], dtype=np.float32)
            tokens = patch.reshape(-1, patch.shape[-1])

            with torch.no_grad():
                out = model(torch.from_numpy(tokens)[None].to(args.device), torch.from_numpy(active)[None].to(args.device))
                q = out["q"][0].cpu().numpy()
                mass = out["mass"][0].cpu().numpy()
                mass_frac = mass / max(float(mass.sum()), 1e-8)

            # Prefer exact crop bbox used during DINO feature export; fall back to volume manifest.
            if "crop_bbox_zyx" in zfeat.files:
                crop_bbox_zyx = np.asarray(zfeat["crop_bbox_zyx"], dtype=int)
            else:
                crop_bbox_zyx = np.asarray([vr["z_min"], vr["z_max"], vr["y_min"], vr["y_max"], vr["x_min"], vr["x_max"]], dtype=int)

            z0, z1, y0, y1, x0, x1 = [int(v) for v in crop_bbox_zyx.tolist()]
            pet = load_nifti(vr["pet_path"])
            seg = load_nifti(vr["seg_path"])
            crop_sl = zyx_slices(z0, z1, y0, y1, x0, x1, args.mask_axis_order)
            pet_crop = pet[crop_sl]
            seg_crop = seg[crop_sl]
            pet_yxz = to_yxz_crop(pet_crop, args.mask_axis_order)
            mask_yxz = (to_yxz_crop(seg_crop, args.mask_axis_order) == args.tumour_label)

            pet_norm, pet_lo, pet_hi = robust_pet_norm(pet_yxz, mask_yxz)
            pet_vox = sample_pet_voxels(
                pet_norm,
                mask_yxz,
                crop_bbox_zyx,
                max_voxels=args.max_pet_voxels,
                mode=args.pet_sampling_mode,
            )

            box_df = token_boxes_from_dino_npz(
                zfeat,
                q=q,
                active=active,
                crop_bbox_zyx=crop_bbox_zyx,
                crop_shape_yxz=pet_yxz.shape,
                max_boxes=args.max_token_boxes,
                confidence_threshold=args.confidence_threshold,
            )

            for i, lab in enumerate(proto_labels):
                all_summary_rows.append({
                    "patient_id": pid,
                    "fold": args.fold,
                    "split": args.split,
                    "prototype_id": i,
                    "prototype_label": str(lab),
                    "prototype_mass_fraction": float(mass_frac[i]) if i < len(mass_frac) else np.nan,
                    "n_token_boxes_plotted": int((box_df["prototype_id"].eq(i)).sum()) if not box_df.empty else 0,
                })

            fig = plt.figure(figsize=(18, 7), dpi=160)
            ax_pet = fig.add_subplot(1, 2, 1, projection="3d")
            ax_hot = fig.add_subplot(1, 2, 2, projection="3d")

            sm = plot_pet_voxels(ax_pet, pet_vox, alpha=args.pet_alpha, cmap_name="hot")
            set_3d_axes(ax_pet, crop_bbox_zyx, "PET lesion\n(original native values)", args.view_elev, args.view_azim)

            plot_grey_context(ax_hot, pet_vox, alpha=args.context_alpha)
            handles = plot_token_boxes(ax_hot, box_df, proto_labels, args.token_alpha_min, args.token_alpha_max)
            set_3d_axes(ax_hot, crop_bbox_zyx, "B3iTS-HVox-DINO\npainted token prototypes", args.view_elev, args.view_azim)

            title = f"{pid} | fold {args.fold} | B3iTS-HVox-DINO 3D token-hotspot map"
            fig.suptitle(title, fontsize=14, fontweight="bold")

            if sm is not None:
                cbar = fig.colorbar(sm, ax=ax_pet, shrink=0.58, pad=0.04)
                cbar.set_label("PET intensity\nrobust-normalised")

            if handles:
                fig.legend(
                    handles=handles,
                    loc="upper right",
                    bbox_to_anchor=(0.985, 0.93),
                    title="Prototype",
                    fontsize=8,
                    title_fontsize=9,
                )

            fig.text(
                0.01,
                0.02,
                "Left: native PET tumour crop. Right: DINO patch-token prototype assignments mapped back to approximate PET crop coordinates. "
                "Grey = PET tumour context; colours = H&E-guided prototype labels.",
                fontsize=8,
            )
            fig.tight_layout(rect=(0.0, 0.04, 0.96, 0.93))

            base = out_dir / f"{pid}_fold{args.fold}_B3iTS_HVox_DINO_3D_token_hotspots"
            fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
            fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(fig)

            if args.save_npz:
                np.savez_compressed(
                    base.with_suffix(".npz"),
                    q=q.astype(np.float32),
                    active=active.astype(np.float32),
                    token_boxes=box_df.to_records(index=False) if not box_df.empty else np.asarray([]),
                    prototype_labels=np.asarray(proto_labels),
                    crop_bbox_zyx=crop_bbox_zyx.astype(np.int32),
                )

            audit_rows.append({
                "patient_id": pid,
                "status": "plotted",
                "png": str(base.with_suffix(".png")),
                "n_pet_voxels_plotted": int(len(pet_vox)),
                "n_token_boxes_plotted": int(len(box_df)),
                "pet_low_percentile_value": pet_lo,
                "pet_high_percentile_value": pet_hi,
                "feature_npz": str(fr["feature_npz"]),
            })
            print(f"[OK] {pid}: PET voxels={len(pet_vox)} token boxes={len(box_df)}", flush=True)

        except Exception as exc:
            audit_rows.append({"patient_id": pid, "status": f"failed:{type(exc).__name__}:{exc}"})
            print(f"[FAIL] {pid}: {type(exc).__name__}: {exc}", flush=True)

    pd.DataFrame(audit_rows).to_csv(out_dir / f"fold{args.fold}_B3iTS_HVox_DINO_3D_visualisation_audit.csv", index=False)
    pd.DataFrame(all_summary_rows).to_csv(out_dir / f"fold{args.fold}_B3iTS_HVox_DINO_3D_prototype_summary.csv", index=False)
    print(f"[OK] 3D visualisations saved to: {out_dir}")


if __name__ == "__main__":
    main()
