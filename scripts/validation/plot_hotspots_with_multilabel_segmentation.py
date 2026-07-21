#!/usr/bin/env python3
"""Plot held-out PET hotspot overlays with multi-label oesophagus segmentation boundaries.

This visualisation consumes a fold-specific ``tile_attention_test.csv`` exported
by hotspot validation and a source PET manifest whose segmentation has:
  label 1 = lesion / tumour ROI
  label 2 = normal oesophagus ROI

It draws PET with lesion and normal-oesophagus contours and top-attention tile
markers. It is intended for illustrative figures; quantitative validation must
use the repository's localisation/faithfulness output tables.
"""
from __future__ import annotations
import argparse
import re
import sys
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vb_agent.io_utils import read_csv_robust
from vb_agent.hotspot_validation import load_volume


def parse_maps(values) -> Dict[str, Path]:
    out = {}
    for raw in values:
        drive, root = raw.split("=", 1)
        out[drive.strip().rstrip(":").upper()] = Path(root.strip())
    return out


def resolve_path(raw, maps: Dict[str, Path]) -> Path:
    text = str(raw).strip()
    p = Path(text)
    if p.exists():
        return p
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if m:
        drive, tail = m.group(1).upper(), m.group(2).replace("\\", "/")
        return maps.get(drive, Path(f"/mnt/{drive.lower()}")) / tail
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--attention_csv", required=True)
    ap.add_argument("--source_pet_manifest_csv", required=True, help="CSV: patient_id,pet_path,mask_path; mask_path is multi-label segmentation.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--lesion_label", type=int, default=1)
    ap.add_argument("--normal_label", type=int, default=2)
    ap.add_argument("--windows_drive_map", action="append", default=[])
    ap.add_argument("--volume_axis_order", choices=["xyz", "zyx"], default="xyz", help="NIfTI arrays use xyz; tile coordinates are zyx.")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--only_evaluable_regions", action="store_true", help="Keep markers only on tumour or clean-normal tiles.")
    ap.add_argument(
        "--duplicate_patient_policy",
        choices=["error", "skip"],
        default="error",
        help=(
            "Handling of patient IDs occurring more than once in the source PET manifest. "
            "'error' stops plotting; 'skip' omits ambiguous patient IDs from figures "
            "and writes a duplicate-ID skip log in --out_dir."
        ),
    )
    ap.add_argument(
        "--duplicate_log_csv",
        default=None,
        help=(
            "Optional output CSV for duplicate-ID exclusions. Defaults to "
            "<out_dir>/duplicate_patient_ids_skipped_from_overlays.csv."
        ),
    )
    args = ap.parse_args()

    attn = read_csv_robust(args.attention_csv)
    manifest = read_csv_robust(args.source_pet_manifest_csv)
    required_a = {"patient_id", "z", "y", "x", "heat"}
    required_m = {"patient_id", "pet_path", "mask_path"}
    if not required_a.issubset(attn.columns):
        raise SystemExit(f"Attention CSV missing columns: {sorted(required_a - set(attn.columns))}")
    if not required_m.issubset(manifest.columns):
        raise SystemExit(f"Manifest missing columns: {sorted(required_m - set(manifest.columns))}")
    attn["patient_id"] = attn["patient_id"].astype(str)
    manifest["patient_id"] = manifest["patient_id"].astype(str)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    duplicate_rows = manifest[manifest.duplicated("patient_id", keep=False)].copy()
    duplicate_ids = set(duplicate_rows["patient_id"].astype(str))
    duplicate_log_path = (
        Path(args.duplicate_log_csv)
        if args.duplicate_log_csv
        else out / "duplicate_patient_ids_skipped_from_overlays.csv"
    )
    duplicate_row_log_path = out / "duplicate_manifest_rows_skipped_from_overlays.csv"

    if duplicate_ids:
        duplicate_rows.to_csv(duplicate_row_log_path, index=False)
        duplicate_summary = (
            duplicate_rows.groupby("patient_id", sort=True)
            .agg(
                n_manifest_rows=("patient_id", "size"),
                pet_paths=("pet_path", lambda x: " || ".join(str(v) for v in x.tolist())),
                mask_paths=("mask_path", lambda x: " || ".join(str(v) for v in x.tolist())),
            )
            .reset_index()
        )
        attention_counts = (
            attn[attn["patient_id"].isin(duplicate_ids)]
            .groupby("patient_id")
            .size()
            .rename("n_attention_tiles_in_fold")
            .reset_index()
        )
        duplicate_summary = duplicate_summary.merge(
            attention_counts, on="patient_id", how="left"
        )
        duplicate_summary["n_attention_tiles_in_fold"] = (
            duplicate_summary["n_attention_tiles_in_fold"].fillna(0).astype(int)
        )
        duplicate_summary["present_in_attention_file"] = (
            duplicate_summary["n_attention_tiles_in_fold"] > 0
        )
        duplicate_summary["overlay_action"] = "skipped_due_to_duplicate_source_manifest_id"
        duplicate_summary.to_csv(duplicate_log_path, index=False)

        if args.duplicate_patient_policy == "error":
            raise SystemExit(
                "Manifest contains duplicate patient IDs; provide a resolved source "
                "manifest before plotting or pass --duplicate_patient_policy skip. "
                f"Duplicate audit written to {duplicate_log_path}."
            )

        relevant_duplicate_ids = sorted(
            set(attn["patient_id"].astype(str)) & duplicate_ids
        )
        print(
            f"[WARNING] Source manifest contains {len(duplicate_ids)} duplicate patient ID(s); "
            f"skipping overlays for {len(relevant_duplicate_ids)} duplicate ID(s) present "
            "in this attention file."
        )
        print(f"[WARNING] Duplicate-ID overlay skip log: {duplicate_log_path}")
        attn = attn[~attn["patient_id"].isin(duplicate_ids)].copy()
    else:
        pd.DataFrame(
            columns=[
                "patient_id", "n_manifest_rows", "pet_paths", "mask_paths",
                "n_attention_tiles_in_fold", "present_in_attention_file", "overlay_action"
            ]
        ).to_csv(duplicate_log_path, index=False)

    maps = parse_maps(args.windows_drive_map)
    lookup = manifest[~manifest["patient_id"].isin(duplicate_ids)].set_index("patient_id")
    plotting_audit = []

    for pid, group in attn.groupby("patient_id", sort=False):
        if pid not in lookup.index:
            print(f"[SKIP] {pid}: absent from source manifest")
            plotting_audit.append({"patient_id": pid, "status": "skipped_absent_from_source_manifest"})
            continue
        source = lookup.loc[pid]
        pet_path = resolve_path(source["pet_path"], maps)
        mask_path = resolve_path(source["mask_path"], maps)
        if not pet_path.exists() or not mask_path.exists():
            print(f"[SKIP] {pid}: missing PET or segmentation at resolved paths")
            plotting_audit.append({"patient_id": pid, "status": "skipped_missing_pet_or_segmentation"})
            continue
        pet = load_volume(pet_path, args.volume_axis_order).astype(np.float32)
        labels = np.rint(load_volume(mask_path, args.volume_axis_order)).astype(np.int16)
        lesion = labels == args.lesion_label
        normal = labels == args.normal_label
        if not np.any(lesion):
            print(f"[SKIP] {pid}: no lesion label {args.lesion_label}")
            plotting_audit.append({"patient_id": pid, "status": "skipped_no_lesion_label"})
            continue
        use = group.copy()
        if args.only_evaluable_regions and "region" in use.columns:
            use = use[use["region"].isin(["tumour", "normal_clean"])]
        ranked = use.sort_values("heat", ascending=False).head(args.top_k)
        top_z = ranked["z"].astype(int).tolist()
        lesion_z = int(np.argmax(lesion.sum(axis=(1, 2))))
        normal_z = int(np.argmax(normal.sum(axis=(1, 2)))) if np.any(normal) else lesion_z
        hotspot_z = top_z[0] if top_z else lesion_z
        slices = [("Lesion-max slice", lesion_z), ("Normal-max slice", normal_z), ("Top-hotspot slice", hotspot_z)]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        vmax = float(np.nanpercentile(pet[np.isfinite(pet)], 99)) if np.any(np.isfinite(pet)) else 1.0
        for ax, (title, z) in zip(axes, slices):
            ax.imshow(pet[z], cmap="gray", origin="upper", vmin=0, vmax=max(vmax, 1e-8))
            if np.any(lesion[z]):
                ax.contour(lesion[z].astype(float), levels=[0.5], colors=["red"], linewidths=1.5)
            if np.any(normal[z]):
                ax.contour(normal[z].astype(float), levels=[0.5], colors=["cyan"], linewidths=1.3)
            on_slice = ranked[ranked["z"].astype(int) == z]
            for rank, row in enumerate(ranked.itertuples(index=False), start=1):
                if int(row.z) != z:
                    continue
                ax.scatter(float(row.x), float(row.y), s=64, facecolors="none", edgecolors="yellow", linewidths=1.5)
                ax.text(float(row.x) + 1, float(row.y) + 1, str(rank), color="yellow", fontsize=8, weight="bold")
            ax.set_title(f"{title} (z={z})")
            ax.set_xlabel("x voxel"); ax.set_ylabel("y voxel")
        fig.suptitle(f"{pid}: PET hotspot evidence; red=lesion label {args.lesion_label}, cyan=normal oesophagus label {args.normal_label}")
        fig.tight_layout()
        fig.savefig(out / f"{pid}_hotspots_with_label1_lesion_label2_normal.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        plotting_audit.append({"patient_id": pid, "status": "plotted"})
    pd.DataFrame(plotting_audit).to_csv(out / "overlay_plotting_audit.csv", index=False)
    print(f"[OK] Multi-label segmentation hotspot overlays written to {out}")
    print(f"[OK] Overlay plotting audit written to {out / 'overlay_plotting_audit.csv'}")


if __name__ == "__main__":
    main()
