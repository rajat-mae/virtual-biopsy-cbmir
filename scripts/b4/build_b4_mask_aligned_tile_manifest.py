#!/usr/bin/env python3
"""Create a mask-aligned B4 PET tile grid from original PET and label-1/label-2 masks.

Why this script exists
----------------------
Earlier imported PET embedding coordinates could not be mapped reliably to the
original full-volume mask grid. B4 constructs NEW PET pseudo-RGB inputs directly
from quantitative PET volumes and masks in one common coordinate system.

Input mask manifest columns:
    patient_id,tumour_mask_path,normal_mask_path,pet_volume_path

Regions:
    tumour       = candidate tile centre lies in the tumour mask.
    normal_clean = candidate tile centre lies in the normal-oesophagus mask
                   after excluding a dilation zone around tumour.

The generated region labels are suitable for ROI-restricted attention enrichment
validation; H&E is not spatially registered to PET.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vb_agent.io_utils import read_csv_robust
from vb_agent.hotspot_validation import load_volume, _parse_tile_size, _tile_slices, _overlap_fraction, _pet_features


def parse_triplet(value: str) -> tuple[int, int, int]:
    parts = tuple(int(x.strip()) for x in value.split(","))
    if len(parts) != 3 or any(x <= 0 for x in parts):
        raise ValueError("Expected three positive integers, e.g. 5,5,5.")
    return parts


def quantised_centres(mask: np.ndarray, stride: tuple[int, int, int]) -> np.ndarray:
    coords = np.argwhere(mask)
    if not len(coords):
        return np.zeros((0, 3), dtype=int)
    stride_arr = np.asarray(stride, dtype=int)
    keys = (coords // stride_arr) * stride_arr + (stride_arr // 2)
    keys = np.maximum(keys, 0)
    keys = np.minimum(keys, np.asarray(mask.shape, dtype=int) - 1)
    return np.unique(keys, axis=0)


def row_for_coord(
    pid: str, coord: np.ndarray, region: str, tumour: np.ndarray, normal: np.ndarray,
    clean_normal: np.ndarray, dilated: np.ndarray, pet: np.ndarray | None,
    tile_size: tuple[int, int, int], assignment_mode: str, source_mask_path: str,
    pet_path: str,
) -> dict[str, Any]:
    slices = _tile_slices(coord, tumour.shape, tile_size, "center")
    out: dict[str, Any] = {
        "patient_id": pid,
        "z": int(coord[0]), "y": int(coord[1]), "x": int(coord[2]),
        "score": 1.0,
        "region": region,
        "assignment_mode": assignment_mode,
        "tumour_overlap": _overlap_fraction(tumour, slices),
        "normal_overlap": _overlap_fraction(normal, slices),
        "clean_normal_overlap": _overlap_fraction(clean_normal, slices),
        "boundary_overlap": _overlap_fraction(dilated & ~tumour, slices),
        "pet_volume_path": pet_path,
        "source_mask_path": source_mask_path,
    }
    out.update(_pet_features(pet, slices))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mask_manifest_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tile_size", default="5,5,5")
    ap.add_argument("--stride", default="5,5,5")
    ap.add_argument("--mask_axis_order", choices=["xyz", "zyx"], default="xyz")
    ap.add_argument("--assignment_mode", choices=["centre_label", "majority_overlap"], default="centre_label")
    ap.add_argument("--min_overlap", type=float, default=0.50)
    ap.add_argument("--normal_boundary_dilation_voxels", type=int, default=2)
    ap.add_argument("--min_tiles_per_region", type=int, default=2)
    ap.add_argument("--max_normal_tiles_per_patient", type=int, default=0,
                    help="Optional deterministic cap; 0 keeps all normal-clean candidates.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not (0 < args.min_overlap <= 1):
        raise SystemExit("--min_overlap must be in (0, 1].")
    tile_size = parse_triplet(args.tile_size)
    stride = parse_triplet(args.stride)

    manifest = read_csv_robust(args.mask_manifest_csv)
    required = {"patient_id", "tumour_mask_path", "normal_mask_path", "pet_volume_path"}
    missing = required - set(manifest.columns)
    if missing:
        raise SystemExit(f"Mask manifest missing columns: {sorted(missing)}.")
    manifest["patient_id"] = manifest["patient_id"].astype(str)
    if manifest["patient_id"].duplicated().any():
        dups = manifest.loc[manifest["patient_id"].duplicated(keep=False), "patient_id"].tolist()
        raise SystemExit(f"Mask manifest contains duplicate patient IDs: {sorted(set(dups))}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)

    for record in manifest.itertuples(index=False):
        pid = str(record.patient_id)
        tumour = load_volume(record.tumour_mask_path, args.mask_axis_order).astype(bool)
        normal = load_volume(record.normal_mask_path, args.mask_axis_order).astype(bool)
        pet = load_volume(record.pet_volume_path, args.mask_axis_order).astype(np.float32)
        if tumour.shape != normal.shape or tumour.shape != pet.shape:
            audit_rows.append({"patient_id": pid, "status": "excluded_shape_mismatch",
                               "tumour_shape": str(tumour.shape), "normal_shape": str(normal.shape),
                               "pet_shape": str(pet.shape)})
            continue
        if not tumour.any() or not normal.any():
            audit_rows.append({"patient_id": pid, "status": "excluded_missing_region",
                               "tumour_voxels": int(tumour.sum()), "normal_voxels": int(normal.sum())})
            continue
        if np.any(tumour & normal):
            audit_rows.append({"patient_id": pid, "status": "excluded_overlapping_masks",
                               "overlap_voxels": int((tumour & normal).sum())})
            continue

        dilated = ndimage.binary_dilation(tumour, iterations=int(args.normal_boundary_dilation_voxels))
        clean_normal = normal & ~dilated
        if not clean_normal.any():
            audit_rows.append({"patient_id": pid, "status": "excluded_no_clean_normal_after_dilation"})
            continue

        tumour_centres = quantised_centres(tumour, stride)
        normal_centres = quantised_centres(clean_normal, stride)
        rows: list[dict[str, Any]] = []
        seen: set[tuple[int, int, int]] = set()
        for region, centres, mask_path in [
            ("tumour", tumour_centres, str(record.tumour_mask_path)),
            ("normal_clean", normal_centres, str(record.normal_mask_path)),
        ]:
            region_rows = []
            for coord in centres:
                key = tuple(int(x) for x in coord)
                if key in seen:
                    continue
                centre_is_valid = bool(tumour[key]) if region == "tumour" else bool(clean_normal[key])
                slices = _tile_slices(coord, tumour.shape, tile_size, "center")
                overlap = _overlap_fraction(tumour if region == "tumour" else clean_normal, slices)
                valid = centre_is_valid if args.assignment_mode == "centre_label" else overlap >= args.min_overlap
                if not valid:
                    continue
                region_rows.append(
                    row_for_coord(
                        pid, coord, region, tumour, normal, clean_normal, dilated, pet,
                        tile_size, args.assignment_mode, mask_path, str(record.pet_volume_path)
                    )
                )
                seen.add(key)
            if region == "normal_clean" and args.max_normal_tiles_per_patient > 0 and len(region_rows) > args.max_normal_tiles_per_patient:
                keep = np.sort(rng.choice(len(region_rows), size=args.max_normal_tiles_per_patient, replace=False))
                region_rows = [region_rows[i] for i in keep]
            rows.extend(region_rows)

        counts = pd.Series([r["region"] for r in rows]).value_counts()
        n_tumour = int(counts.get("tumour", 0))
        n_normal = int(counts.get("normal_clean", 0))
        eligible = n_tumour >= args.min_tiles_per_region and n_normal >= args.min_tiles_per_region
        audit_rows.append({
            "patient_id": pid,
            "status": "eligible" if eligible else "excluded_insufficient_region_tiles",
            "n_tumour_tiles": n_tumour,
            "n_normal_clean_tiles": n_normal,
            "tumour_voxels": int(tumour.sum()),
            "normal_voxels": int(normal.sum()),
            "clean_normal_voxels": int(clean_normal.sum()),
        })
        if eligible:
            all_rows.extend(rows)

    tiles = pd.DataFrame(all_rows)
    audit = pd.DataFrame(audit_rows)
    if tiles.empty:
        raise SystemExit("No patients produced evaluable B4 mask-aligned PET tiles.")
    eligible_ids = set(audit.loc[audit["status"] == "eligible", "patient_id"].astype(str))
    volume_manifest = (
        manifest.loc[manifest["patient_id"].isin(eligible_ids), ["patient_id", "pet_volume_path"]]
        .drop_duplicates("patient_id")
    )

    tiles.to_csv(out_dir / "b4_mask_aligned_tile_regions.csv", index=False)
    tiles.to_csv(out_dir / "b4_mask_aligned_tile_coords_broad.csv", index=False)
    tiles.loc[tiles["region"] == "tumour"].to_csv(out_dir / "b4_mask_aligned_tile_coords_tumour.csv", index=False)
    tiles.loc[tiles["region"] == "normal_clean"].to_csv(out_dir / "b4_mask_aligned_tile_coords_normal_clean.csv", index=False)
    volume_manifest.to_csv(out_dir / "b4_pet_volume_manifest.csv", index=False)
    audit.to_csv(out_dir / "b4_mask_aligned_tile_grid_audit.csv", index=False)
    pd.DataFrame({"patient_id": sorted(eligible_ids)}).to_csv(out_dir / "b4_eligible_patient_ids.csv", index=False)
    protocol = {
        "protocol": "B4_mask_aligned_pet_grid",
        "input_manifest": str(args.mask_manifest_csv),
        "tile_size": list(tile_size),
        "stride": list(stride),
        "mask_axis_order": args.mask_axis_order,
        "assignment_mode": args.assignment_mode,
        "min_overlap_if_majority_mode": args.min_overlap,
        "normal_boundary_dilation_voxels": args.normal_boundary_dilation_voxels,
        "min_tiles_per_region": args.min_tiles_per_region,
        "max_normal_tiles_per_patient": args.max_normal_tiles_per_patient,
        "n_input_patients": int(manifest["patient_id"].nunique()),
        "n_eligible_patients": int(len(eligible_ids)),
        "n_tiles": int(len(tiles)),
        "n_tumour_tiles": int((tiles["region"] == "tumour").sum()),
        "n_normal_clean_tiles": int((tiles["region"] == "normal_clean").sum()),
        "claim_boundary": (
            "Tiles are re-extracted in the original PET/mask coordinate system for "
            "ROI-restricted tumour-versus-normal attention enrichment. No spatial "
            "PET-to-H&E correspondence is asserted."
        ),
    }
    (out_dir / "b4_mask_aligned_tile_grid_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"[OK] B4 mask-aligned tile grid: {len(tiles)} tiles for {len(eligible_ids)} eligible patients.")
    print(f"[OK] Output directory: {out_dir}")
    print("[NOTE] Candidate tiles are derived from aligned PET/mask space; do not mix with legacy imported-coordinate B4 inputs.")


if __name__ == "__main__":
    main()
