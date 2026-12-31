#!/usr/bin/env python3
"""Render PET and nnFoundation-HVox phenotypes in one physical coordinate system.

The model predicts on a patch-token grid. This renderer inverts bbox extraction
and centre crop/pad, expands token assignments only to tumour voxels, and then
uses the PET NIfTI affine for common physical X/Y/Z axes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd

COLORS = np.asarray([[1.0, .45, .05, 1], [.03, .42, .78, 1], [.12, .76, .25, 1]])
NAMES = ["Tumour Aggressiveness", "Tumour Instability", "Tumour Suppression"]


def bbox_geometry(row, image_shape, margin, target_shape):
    z0, z1 = max(0, int(float(row.z_min)) - margin), int(float(row.z_max)) + margin + 1
    y0, y1 = max(0, int(float(row.y_min)) - margin), int(float(row.y_max)) + margin + 1
    x0, x1 = max(0, int(float(row.x_min)) - margin), int(float(row.x_max)) + margin + 1
    order = str(row.mask_axis_order).lower()
    if order == "zyx":
        z1, y1, x1 = min(image_shape[0], z1), min(image_shape[1], y1), min(image_shape[2], x1)
        origin = np.asarray([z0, y0, x0], dtype=np.int64)
        stop = np.asarray([z1, y1, x1], dtype=np.int64)
    elif order == "xyz":
        x1, y1, z1 = min(image_shape[0], x1), min(image_shape[1], y1), min(image_shape[2], z1)
        origin = np.asarray([x0, y0, z0], dtype=np.int64)
        stop = np.asarray([x1, y1, z1], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported mask_axis_order={order!r}")
    crop_shape = stop - origin
    copied = np.minimum(crop_shape, target_shape)
    source_start = np.maximum((crop_shape - copied) // 2, 0)
    target_start = np.maximum((target_shape - copied) // 2, 0)
    return origin, stop, source_start, target_start, order


def map_tumour_to_tokens(tumour_indices, origin, stop, source_start, target_start,
                         target_shape, patch_size, token_coordinates):
    local = tumour_indices - origin[None]
    in_crop = np.all((tumour_indices >= origin[None]) & (tumour_indices < stop[None]), axis=1)
    input_index = local - source_start[None] + target_start[None]
    in_target = np.all((input_index >= 0) & (input_index < target_shape[None]), axis=1)
    token_index = np.floor_divide(input_index, patch_size[None])
    lookup = {tuple(int(v) for v in coordinate): index
              for index, coordinate in enumerate(token_coordinates)}
    mapped = np.full(len(tumour_indices), -1, dtype=np.int64)
    for voxel_index in np.where(in_crop & in_target)[0]:
        mapped[voxel_index] = lookup.get(tuple(int(v) for v in token_index[voxel_index]), -1)
    return mapped, token_index


def set_equal_geometry(left, right, physical):
    limits = []
    for axis in range(3):
        low, high = np.nanmin(physical[:, axis]), np.nanmax(physical[:, axis])
        pad = max((high - low) * .08, 1.0)
        limits.append((low - pad, high + pad))
    for panel in (left, right):
        panel.set_xlim(*limits[0]); panel.set_ylim(*limits[1]); panel.set_zlim(*limits[2])
        panel.set_xlabel("Physical X (mm)"); panel.set_ylabel("Physical Y (mm)")
        panel.set_zlabel("Physical Z (mm)"); panel.view_init(elev=22, azim=-58)
        panel.set_box_aspect([max(b-a, 1) for a, b in limits])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--model-run", required=True, type=Path)
    parser.add_argument("--token-cache", type=Path, default=None,
                        help="Token cache root; defaults to MODEL_RUN/token_cache")
    parser.add_argument("--model-output-subdir", default="model_outputs/nnfoundation_hvox",
                        help="Model-output directory relative to MODEL_RUN")
    parser.add_argument("--model-title", default="nnFoundation-HVox bbox+8",
                        help="Method name written in the figure title and audit.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--folds", default="1,2,3,4,5")
    parser.add_argument("--patient-ids", default="",
                        help="Optional comma-separated patient subset.")
    parser.add_argument("--max-patients-per-fold", type=int, default=0)
    parser.add_argument("--max-pet-points", type=int, default=30000)
    parser.add_argument("--bbox-margin", type=int, default=8)
    parser.add_argument("--target-shape", default="192,192,192")
    parser.add_argument("--save-painted-npz", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_shape = np.asarray([int(value) for value in args.target_shape.split(",")], dtype=np.int64)
    if target_shape.shape != (3,):
        raise ValueError("--target-shape must contain three comma-separated integers")

    manifest = pd.read_csv(args.source_run / "model_inputs/b3i_volume_manifest.csv", dtype=str).set_index("patient_id")
    folds = pd.read_csv(args.source_run / "folds/cv_manifest_long.csv", dtype=str)
    audits = []
    requested = {value.strip() for value in args.patient_ids.split(",") if value.strip()}
    for fold in [int(value) for value in args.folds.split(",") if value.strip()]:
        patient_ids = folds[(folds.fold.astype(int) == fold) & folds.split.str.lower().eq("test")].patient_id.tolist()
        if requested:
            patient_ids = [patient_id for patient_id in patient_ids if patient_id in requested]
        if args.max_patients_per_fold:
            patient_ids = patient_ids[:args.max_patients_per_fold]
        fold_output = args.output_dir / f"fold_{fold}"
        fold_output.mkdir(exist_ok=True)
        for patient_id in patient_ids:
            audit = {"fold": fold, "patient_id": patient_id}
            try:
                row = manifest.loc[patient_id]
                pet_image = nib.load(str(row.pet_path)); seg_image = nib.load(str(row.seg_path))
                pet = np.asarray(pet_image.dataobj, dtype=np.float32)
                seg = np.asarray(seg_image.dataobj)
                if pet.shape != seg.shape:
                    raise ValueError(f"PET/SEG shape mismatch {pet.shape}/{seg.shape}")
                tumour_indices = np.argwhere(seg == int(float(row.tumour_label))).astype(np.int64)
                if not len(tumour_indices):
                    raise ValueError("Segmentation contains no tumour voxels")

                map_path = args.model_run / args.model_output_subdir / f"fold_{fold}/hotspots/{patient_id}_token_map.npz"
                cache_root = args.token_cache if args.token_cache is not None else args.model_run / "token_cache"
                # Frozen-token runs use one shared cache. QLoRA runs use a
                # fold-specific cache because each adapter is fitted without
                # access to that fold's outer-test patients.
                fold_cache = cache_root / f"fold_{fold}" / f"{patient_id}.npz"
                cache_path = fold_cache if fold_cache.exists() else cache_root / f"{patient_id}.npz"
                if not cache_path.exists():
                    raise FileNotFoundError(cache_path)
                with np.load(map_path, allow_pickle=True) as data:
                    token_coordinates = data["coordinates_zyx"].astype(np.int64)
                    probabilities = data["prototype_probabilities"].astype(np.float64)
                    attention = data["hotspot_attention"].astype(np.float64)
                with np.load(cache_path, allow_pickle=True) as data:
                    patch_size = data["patch_size"].astype(np.int64)
                    token_grid = data["token_grid"].astype(np.int64)

                origin, stop, source_start, target_start, order = bbox_geometry(
                    row, np.asarray(pet.shape), args.bbox_margin, target_shape)
                mapped, tumour_token_indices = map_tumour_to_tokens(
                    tumour_indices, origin, stop, source_start, target_start,
                    target_shape, patch_size, token_coordinates)
                represented = mapped >= 0
                coverage = float(represented.mean())
                if coverage < .999:
                    raise ValueError(f"Only {coverage:.3%} of tumour voxels map to cached tokens")

                mapped_rows = mapped[represented]
                phenotype = probabilities[mapped_rows].argmax(1)
                confidence = probabilities[mapped_rows].max(1)
                voxel_attention = attention[mapped_rows]
                represented_indices = tumour_indices[represented]
                intensity = pet[tuple(represented_indices.T)]
                physical = nib.affines.apply_affine(pet_image.affine, represented_indices.astype(np.float64))

                if len(physical) > args.max_pet_points:
                    rng = np.random.default_rng(10_000 + fold)
                    selected = np.sort(rng.choice(len(physical), args.max_pet_points, replace=False))
                else:
                    selected = np.arange(len(physical))
                points = physical[selected]; point_intensity = intensity[selected]
                point_phenotype = phenotype[selected]; point_confidence = confidence[selected]

                figure = plt.figure(figsize=(17, 7.5))
                left = figure.add_subplot(121, projection="3d")
                right = figure.add_subplot(122, projection="3d")
                intensity_order = np.argsort(point_intensity)
                scatter = left.scatter(points[intensity_order, 0], points[intensity_order, 1], points[intensity_order, 2],
                                       c=point_intensity[intensity_order], cmap="hot", s=13, marker="s", alpha=.76,
                                       linewidth=0)
                figure.colorbar(scatter, ax=left, fraction=.035, pad=.08, label="PET intensity")
                left.set_title("A. Original PET tumour voxels", fontsize=16, fontweight="bold")

                rgba = COLORS[point_phenotype].copy()
                rgba[:, 3] = np.clip(.30 + .70 * point_confidence, .30, 1.0)
                right.scatter(points[:, 0], points[:, 1], points[:, 2], c=rgba, s=13, marker="s", linewidth=0)
                right.set_title("B. H&E-informed phenotype painted on original PET grid",
                                fontsize=16, fontweight="bold")
                right.legend(handles=[Patch(facecolor=COLORS[index], label=NAMES[index]) for index in range(3)],
                             loc="upper left", bbox_to_anchor=(1.00, 1.0), frameon=True)
                set_equal_geometry(left, right, physical)
                figure.suptitle(f"{patient_id} | {args.model_title} | outer fold {fold}",
                                fontsize=20, fontweight="bold")
                figure.text(.5, .015,
                            "Phenotypes are patch-token assignments expanded only to tumour voxels; both panels use the same NIfTI affine and physical axes.",
                            ha="center", fontsize=11)
                figure.tight_layout(rect=[0, .04, 1, .95])
                target = fold_output / f"{patient_id}_nnfoundation_hvox_hotspots.png"
                figure.savefig(target, dpi=250, bbox_inches="tight")
                plt.close(figure)

                if args.save_painted_npz:
                    np.savez_compressed(
                        fold_output / f"{patient_id}_painted_tumour_grid.npz",
                        original_voxel_indices=represented_indices.astype(np.int32),
                        physical_xyz_mm=physical.astype(np.float32), phenotype_id=phenotype.astype(np.int8),
                        phenotype_probability=probabilities[mapped_rows].astype(np.float32),
                        hotspot_attention=voxel_attention.astype(np.float32), pet_intensity=intensity.astype(np.float32),
                        token_indices=tumour_token_indices[represented].astype(np.int16))

                affine_difference = float(np.max(np.abs(pet_image.affine - seg_image.affine)))
                audit.update({
                    "status": "plotted", "mask_axis_order": order,
                    "tumour_voxels": int(len(tumour_indices)),
                    "mapped_tumour_voxels": int(represented.sum()),
                    "unmapped_tumour_voxels": int((~represented).sum()),
                    "mapping_coverage": coverage, "cached_tumour_tokens": int(len(token_coordinates)),
                    "used_tumour_tokens": int(len(np.unique(mapped_rows))),
                    "patch_size_axis0_axis1_axis2": "x".join(map(str, patch_size.tolist())),
                    "token_grid": "x".join(map(str, token_grid.tolist())),
                    "bbox_origin_array_axes": "|".join(map(str, origin.tolist())),
                    "bbox_stop_array_axes": "|".join(map(str, stop.tolist())),
                    "pet_seg_affine_max_abs_difference": affine_difference,
                    "model_title": args.model_title,
                    "figure": str(target),
                })
                audits.append(audit)
            except Exception as error:
                audit["status"] = f"failed:{type(error).__name__}:{error}"
                audits.append(audit)

    audit_frame = pd.DataFrame(audits)
    audit_frame.to_csv(args.output_dir / "hotspot_figure_coordinate_audit.csv", index=False)
    if audit_frame.empty or not audit_frame.status.eq("plotted").all():
        failures = audit_frame[~audit_frame.status.eq("plotted")]
        raise SystemExit(f"Some figures failed; inspect hotspot_figure_coordinate_audit.csv\n{failures.to_string(index=False)}")
    if not np.allclose(audit_frame.mapping_coverage.astype(float), 1.0, atol=1e-6):
        raise SystemExit("Tumour-to-token coordinate coverage was not complete")
    print(f"[PASS] {len(audit_frame)} aligned hotspot figures -> {args.output_dir}")


if __name__ == "__main__":
    main()
