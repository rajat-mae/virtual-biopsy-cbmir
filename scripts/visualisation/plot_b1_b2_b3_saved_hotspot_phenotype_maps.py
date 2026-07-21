#!/usr/bin/env python3
"""Priority-volume native PET hotspot phenotype plotter.

This version fixes the next failure mode: label transfer.

Previous plotters made the geometry better, but they still transferred labels by
drawing each shifted top-k tile directly. With overlapping 5x5x5 tiles, later
tiles can overwrite earlier tiles visually, and the figure can look like an
incorrect phenotype transfer.

This script transfers labels into a 3D priority volume first:

  1. Build native PET lesion mask.
  2. Estimate JSON/local -> native shift.
  3. For each method, for each saved top-k hotspot tile:
       candidate voxels = PET_mask ∩ shifted_tile
  4. Assign voxel label by rank priority:
       top-rank hotspot wins over lower-rank overlapping hotspots.
  5. Draw the PET mask in grey and the final label volume in colour.

This means the panel shows a true voxel-level transfer of saved hotspot labels
onto the native PET lesion silhouette, not a stack of overlapping cuboids.

Important:
The plotter does not invent labels. It reads the saved label column from the CSV.
Use --label_col to specify the exact saved tile-label column.
If --label_col is not supplied, it auto-selects a likely tile phenotype column
and records the selected column in the audit.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


LABEL_COLOURS = {
    "Tumour Aggressiveness": "#ff851b",
    "Tumor Aggressiveness": "#ff851b",
    "Aggressiveness": "#ff851b",
    "aggressiveness": "#ff851b",
    "Tumour Instability": "#0074d9",
    "Tumor Instability": "#0074d9",
    "Instability": "#0074d9",
    "instability": "#0074d9",
    "Tumour Suppression": "#2ecc40",
    "Tumor Suppression": "#2ecc40",
    "Suppression": "#2ecc40",
    "suppression": "#2ecc40",
    "0": "#2ecc40",
    "1": "#0074d9",
    "2": "#ff851b",
    "Unknown": "#9467bd",
}

ID_TO_LABEL = {
    0: "Tumour Suppression",
    1: "Tumour Instability",
    2: "Tumour Aggressiveness",
}

# Deliberately prefer explicit tile/phenotype columns over generic "label".
AUTO_LABEL_COLS = [
    "phenotype_label",
    "saved_phenotype_label",
    "hotspot_phenotype_label",
    "inferred_phenotype_label",
    "inferred_label",
    "predicted_label",
    "tile_label",
    "top_pet_tile_subtype",
    "pet_tile_subtype",
    "subtype_label",
]

AUTO_LABEL_ID_COLS = [
    "phenotype_id",
    "saved_phenotype_id",
    "hotspot_phenotype_id",
    "predicted_class",
    "class_id",
    "subtype_id",
]

PROB_COL_TO_LABEL = {
    "p_aggressiveness": "Tumour Aggressiveness",
    "p_tumour_aggressiveness": "Tumour Aggressiveness",
    "prob_aggressiveness": "Tumour Aggressiveness",
    "p_instability": "Tumour Instability",
    "p_tumour_instability": "Tumour Instability",
    "prob_instability": "Tumour Instability",
    "p_suppression": "Tumour Suppression",
    "p_tumour_suppression": "Tumour Suppression",
    "prob_suppression": "Tumour Suppression",
}


def read_csv(path: str | Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_offset(text: str) -> tuple[int, int, int] | None:
    if not text:
        return None
    vals = [int(round(float(x.strip()))) for x in text.split(",") if x.strip()]
    if len(vals) != 3:
        raise SystemExit("--coord_offset_zyx must be dz,dy,dx")
    return vals[0], vals[1], vals[2]


def numeric_key(value: Any) -> str:
    m = re.findall(r"\d+", str(value))
    if not m:
        return ""
    return str(int(m[-1])) if m[-1].strip("0") else "0"


def find_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    lower = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    if required:
        raise SystemExit(f"[FAIL] Missing one of {candidates}. Available: {list(df.columns)}")
    return None


def select_label_columns(df: pd.DataFrame, requested: str = "", requested_id: str = "") -> tuple[str | None, str | None, dict[str, Any]]:
    if requested:
        if requested not in df.columns:
            raise SystemExit(f"[FAIL] --label_col '{requested}' not found. Available columns: {list(df.columns)}")
        return requested, requested_id or None, {"mode": "manual_label_col", "label_col": requested, "label_id_col": requested_id or ""}

    label_col = find_col(df, AUTO_LABEL_COLS, required=False)
    label_id_col = requested_id or find_col(df, AUTO_LABEL_ID_COLS, required=False)

    # Generic fallback only after phenotype-specific columns fail.
    if label_col is None and "label" in df.columns:
        label_col = "label"

    audit = {
        "mode": "auto",
        "label_col": label_col or "",
        "label_id_col": label_id_col or "",
        "available_columns": list(df.columns),
        "warning": "",
    }
    if label_col == "label":
        audit["warning"] = "Auto-selected generic column 'label'; verify this is a tile phenotype label, not a clinical label."
    if label_col is None and label_id_col is None:
        audit["warning"] = "No label column found; all tiles will be labelled Unknown."
    return label_col, label_id_col, audit


def norm_label(value: Any) -> str:
    if pd.isna(value):
        return "Unknown"
    s = str(value).strip()
    if not s:
        return "Unknown"
    if s == "Tumor Aggressiveness":
        return "Tumour Aggressiveness"
    if s == "Tumor Instability":
        return "Tumour Instability"
    if s == "Tumor Suppression":
        return "Tumour Suppression"
    low = s.lower()
    if "aggress" in low:
        return "Tumour Aggressiveness"
    if "instab" in low:
        return "Tumour Instability"
    if "supp" in low:
        return "Tumour Suppression"
    if s in ID_TO_LABEL:
        return ID_TO_LABEL[s]
    return s


def label_colour(label: str) -> str:
    return LABEL_COLOURS.get(norm_label(label), "#9467bd")


def parse_drive_maps(items: list[str]) -> dict[str, Path]:
    maps: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            continue
        drive, root = item.split("=", 1)
        maps[drive.strip().rstrip(":").upper()] = Path(root.strip())
    return maps


def map_path(raw: Any, drive_maps: dict[str, Path]) -> Path:
    text = str(raw).strip()
    p = Path(text)
    if p.exists():
        return p
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if m:
        drive = m.group(1).upper()
        tail = m.group(2).replace("\\", "/")
        return drive_maps.get(drive, Path(f"/mnt/{drive.lower()}")) / tail
    return p


def load_nifti(path: Path) -> np.ndarray:
    try:
        import nibabel as nib
    except Exception as exc:
        raise SystemExit(f"[FAIL] nibabel is required: {exc}")
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def find_json_path(folder: Path, patient_id: str) -> Path | None:
    nk = numeric_key(patient_id)
    candidates = [folder / f"{patient_id}_tile_embeddings.json", folder / f"{patient_id}.json"]
    if nk:
        candidates += [
            folder / f"{nk}_tile_embeddings.json",
            folder / f"{int(nk):03d}_tile_embeddings.json",
            folder / f"SOG{int(nk):03d}_tile_embeddings.json",
            folder / f"SOG{nk}_tile_embeddings.json",
        ]
    for p in candidates:
        if p.exists():
            return p
    if nk:
        for p in sorted(folder.glob("*.json")):
            if numeric_key(p.name) == nk:
                return p
    return None


def load_json_coords(folder: Path, patient_id: str) -> tuple[list[tuple[int, int, int]], str]:
    path = find_json_path(folder, patient_id)
    if path is None:
        return [], ""
    obj = json.loads(path.read_text(encoding="utf-8"))
    coords = []
    if isinstance(obj, list):
        for rec in obj:
            if isinstance(rec, dict) and isinstance(rec.get("coord"), (list, tuple)) and len(rec["coord"]) >= 3:
                z, y, x = rec["coord"][:3]
                coords.append((int(round(float(z))), int(round(float(y))), int(round(float(x)))))
    seen = set()
    unique = []
    for c in coords:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return unique, str(path)


def row_label(row: pd.Series, label_col: str | None, label_id_col: str | None) -> str:
    if label_col and label_col in row.index and pd.notna(row[label_col]):
        return norm_label(row[label_col])
    if label_id_col and label_id_col in row.index and pd.notna(row[label_id_col]):
        try:
            return ID_TO_LABEL.get(int(row[label_id_col]), str(int(row[label_id_col])))
        except Exception:
            return norm_label(row[label_id_col])
    return "Unknown"


def top_labels_from_row(row: pd.Series, label_bands_top_k: int, label_col: str | None, label_id_col: str | None) -> list[str]:
    if label_bands_top_k <= 1:
        return [row_label(row, label_col, label_id_col)]

    lower_to_actual = {str(c).lower(): c for c in row.index}
    vals = []
    for prob_col, lab in PROB_COL_TO_LABEL.items():
        actual = lower_to_actual.get(prob_col.lower())
        if actual is not None and pd.notna(row[actual]):
            try:
                vals.append((lab, float(row[actual])))
            except Exception:
                pass
    if vals:
        return [lab for lab, _ in sorted(vals, key=lambda x: x[1], reverse=True)[:label_bands_top_k]]
    return [row_label(row, label_col, label_id_col)]


def arr_index(z: int, y: int, x: int, axis_order: str) -> tuple[int, int, int]:
    if axis_order == "zyx":
        return z, y, x
    if axis_order == "xyz":
        return x, y, z
    raise ValueError(axis_order)


def coord_from_arr_index(idx: tuple[int, int, int], axis_order: str) -> tuple[int, int, int]:
    if axis_order == "zyx":
        return int(idx[0]), int(idx[1]), int(idx[2])
    if axis_order == "xyz":
        return int(idx[2]), int(idx[1]), int(idx[0])
    raise ValueError(axis_order)


def in_bounds(idx: tuple[int, int, int], shape: tuple[int, int, int]) -> bool:
    return all(0 <= idx[i] < shape[i] for i in range(3))


def build_pet_mask(vol: np.ndarray, threshold_frac: float, mode: str) -> np.ndarray:
    finite = np.isfinite(vol)
    if not np.any(finite):
        return np.zeros_like(vol, dtype=bool)
    if mode == "nonzero":
        mask = finite & (vol != 0)
        if np.any(mask):
            return mask
    vmax = float(np.nanmax(vol[finite]))
    mask = finite & (vol > threshold_frac * vmax)
    if not np.any(mask):
        mask = finite & (vol != 0)
    return mask


def bbox_zyx_from_mask(mask: np.ndarray, axis_order: str) -> tuple[np.ndarray, np.ndarray]:
    inds = np.argwhere(mask)
    if inds.size == 0:
        return np.zeros(3, dtype=int), np.zeros(3, dtype=int)
    if axis_order == "zyx":
        coords = inds[:, [0, 1, 2]]
    else:
        coords = inds[:, [2, 1, 0]]
    return coords.min(axis=0), coords.max(axis=0)


def bbox_from_coords(coords: list[tuple[int, int, int]], tile_size: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(coords, dtype=int)
    return arr.min(axis=0), arr.max(axis=0) + int(tile_size)


def estimate_shift(
    json_coords: list[tuple[int, int, int]],
    pet_mask: np.ndarray,
    tile_size: int,
    axis_order: str,
    mode: str,
    manual_offset: tuple[int, int, int] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    json_min, json_max = bbox_from_coords(json_coords, tile_size)
    pet_min, pet_max = bbox_zyx_from_mask(pet_mask, axis_order)

    if manual_offset is not None:
        shift = np.asarray(manual_offset, dtype=int)
        mode_used = "manual"
    elif mode == "none":
        shift = np.zeros(3, dtype=int)
        mode_used = "none"
    elif mode == "min":
        shift = pet_min - json_min
        mode_used = "auto_min"
    else:
        json_center = (json_min + json_max) / 2.0
        pet_center = (pet_min + pet_max) / 2.0
        shift = np.rint(pet_center - json_center).astype(int)
        mode_used = "auto_center"

    audit = {
        "shift_mode_used": mode_used,
        "shift_zyx": shift.astype(int).tolist(),
        "json_bbox_min_zyx": json_min.astype(int).tolist(),
        "json_bbox_max_zyx": json_max.astype(int).tolist(),
        "pet_bbox_min_zyx": pet_min.astype(int).tolist(),
        "pet_bbox_max_zyx": pet_max.astype(int).tolist(),
    }
    return shift, audit


def shifted(c: tuple[int, int, int], shift: np.ndarray) -> tuple[int, int, int]:
    return int(c[0] + shift[0]), int(c[1] + shift[1]), int(c[2] + shift[2])


def mask_voxel_display(mask: np.ndarray, vol: np.ndarray, axis_order: str, max_voxels: int) -> tuple[list[tuple[int, int, int]], np.ndarray]:
    inds = np.argwhere(mask)
    if inds.size == 0:
        return [], np.zeros((0,), dtype=float)
    vals = vol[tuple(inds.T)].astype(float)
    if max_voxels > 0 and len(inds) > max_voxels:
        order = np.argsort(-vals)[:max_voxels]
        inds = inds[order]
        vals = vals[order]
    coords = [coord_from_arr_index(tuple(idx), axis_order) for idx in inds]
    return coords, vals


def normalise(vals: np.ndarray) -> np.ndarray:
    vals = np.asarray(vals, dtype=float)
    if vals.size == 0:
        return vals
    finite = np.isfinite(vals)
    if not np.any(finite):
        return np.zeros_like(vals)
    lo = float(np.nanmin(vals[finite]))
    hi = float(np.nanmax(vals[finite]))
    return (vals - lo) / (hi - lo + 1e-8)


def draw_unit_voxels(ax, coords_zyx: list[tuple[int, int, int]], colours: Any, alpha: float, size: int = 1, shade: bool = False) -> None:
    if not coords_zyx:
        return
    zs = np.asarray([c[0] for c in coords_zyx], dtype=float)
    ys = np.asarray([c[1] for c in coords_zyx], dtype=float)
    xs = np.asarray([c[2] for c in coords_zyx], dtype=float)
    ax.bar3d(
        xs, ys, zs,
        size, size, size,
        color=colours,
        alpha=alpha,
        edgecolor="none",
        linewidth=0.0,
        shade=shade,
        zsort="average",
    )


def tile_mask_indices(
    mask: np.ndarray,
    z: int,
    y: int,
    x: int,
    tile_size: int,
    axis_order: str,
) -> list[tuple[int, int, int]]:
    idxs = []
    for zz in range(z, z + tile_size):
        for yy in range(y, y + tile_size):
            for xx in range(x, x + tile_size):
                idx = arr_index(zz, yy, xx, axis_order)
                if in_bounds(idx, mask.shape) and bool(mask[idx]):
                    idxs.append(idx)
    return idxs


def assign_priority_label_volume(
    mdf: pd.DataFrame,
    pet_mask: np.ndarray,
    axis_order: str,
    shift_vec: np.ndarray,
    tile_size: int,
    rank_col: str,
    z_col: str,
    y_col: str,
    x_col: str,
    label_col: str | None,
    label_id_col: str | None,
    label_bands_top_k: int,
) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    """Assign labels into a native array-indexed label volume.

    Returns label_idx_vol where -1 means unlabelled.
    Rank priority: smaller rank wins.
    """
    label_idx_vol = np.full(pet_mask.shape, fill_value=-1, dtype=np.int16)
    priority_vol = np.full(pet_mask.shape, fill_value=np.inf, dtype=np.float32)
    labels_seen: list[str] = []
    label_to_idx: dict[str, int] = {}
    audit_rows: list[dict[str, Any]] = []

    for _, row in mdf.sort_values(rank_col, ascending=True).iterrows():
        rank = float(row[rank_col])
        z0, y0, x0 = int(row[z_col]), int(row[y_col]), int(row[x_col])
        z, y, x = shifted((z0, y0, x0), shift_vec)

        labs = [norm_label(l) for l in top_labels_from_row(row, label_bands_top_k, label_col, label_id_col)]
        if not labs:
            labs = ["Unknown"]

        # Single-label priority transfer is the manuscript-clean default.
        lab = labs[0]
        if lab not in label_to_idx:
            label_to_idx[lab] = len(labels_seen)
            labels_seen.append(lab)

        idxs = tile_mask_indices(pet_mask, z, y, x, tile_size, axis_order)
        assigned = 0
        overwritten_existing = 0
        for idx in idxs:
            if rank < priority_vol[idx]:
                if label_idx_vol[idx] >= 0:
                    overwritten_existing += 1
                label_idx_vol[idx] = label_to_idx[lab]
                priority_vol[idx] = rank
                assigned += 1

        audit_rows.append(
            {
                "hotspot_rank": int(rank),
                "z_local": z0, "y_local": y0, "x_local": x0,
                "z_native": z, "y_native": y, "x_native": x,
                "phenotype_label": lab,
                "candidate_pet_mask_voxels_inside_tile": int(len(idxs)),
                "assigned_voxels_after_priority": int(assigned),
                "overwritten_existing_voxels": int(overwritten_existing),
                "label_col_used": label_col or "",
                "label_id_col_used": label_id_col or "",
            }
        )

    return label_idx_vol, labels_seen, audit_rows


def configure_axes(ax, mask_coords: list[tuple[int, int, int]]) -> None:
    arr = np.asarray(mask_coords, dtype=float)
    zmin, ymin, xmin = arr.min(axis=0)
    zmax, ymax, xmax = arr.max(axis=0) + 1
    cx, cy, cz = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, (zmin + zmax) / 2.0
    span = max(xmax - xmin, ymax - ymin, zmax - zmin)
    half = max(float(span) * 0.60, 1.0)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_zlim(cz - half, cz + half)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_xticks([round(cx - half), round(cx + half)])
    ax.set_yticks([round(cy - half), round(cy + half)])
    ax.set_zticks([round(cz - half), round(cz + half)])


def coords_for_label(label_idx_vol: np.ndarray, label_idx: int, axis_order: str) -> list[tuple[int, int, int]]:
    inds = np.argwhere(label_idx_vol == label_idx)
    return [coord_from_arr_index(tuple(idx), axis_order) for idx in inds]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hotspot_labels_csv", "--attention_csv", dest="hotspot_labels_csv", required=True)
    parser.add_argument("--pet_json_folder", required=True)
    parser.add_argument("--source_pet_manifest_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--patient_ids", default="")
    parser.add_argument("--methods", default="B1,B2,B3")
    parser.add_argument("--folds", default="")
    parser.add_argument("--top_k", type=int, default=30)
    parser.add_argument("--tile_size", type=int, default=5)
    parser.add_argument("--coord_mode", choices=["start"], default="start")
    parser.add_argument("--volume_axis_order", choices=["zyx", "xyz"], default="zyx")
    parser.add_argument("--coord_offset_zyx", default="", help="Manual dz,dy,dx override.")
    parser.add_argument("--align_coord_to_pet_bbox", choices=["center", "min", "none"], default="center")
    parser.add_argument("--pet_mask_mode", choices=["threshold", "nonzero"], default="threshold")
    parser.add_argument("--lesion_threshold", type=float, default=0.05)
    parser.add_argument("--label_col", default="", help="Exact saved tile phenotype label column to use.")
    parser.add_argument("--label_id_col", default="", help="Optional exact saved numeric tile label column.")
    parser.add_argument("--label_bands_top_k", type=int, default=1)
    parser.add_argument("--context_alpha", type=float, default=0.10)
    parser.add_argument("--max_context_voxels", type=int, default=25000)
    parser.add_argument("--windows_drive_map", action="append", default=[])
    parser.add_argument("--duplicate_patient_policy", choices=["skip", "first", "error"], default="skip")
    parser.add_argument("--save_subclass_percentages_csv", default="")
    # Backwards-compatible accepted args
    parser.add_argument("--pet_value_statistic", default="mean")
    parser.add_argument("--lesion_filter_mode", default="any")
    parser.add_argument("--min_frac", type=float, default=0.10)
    parser.add_argument("--mask_percentile", type=float, default=None)
    parser.add_argument("--no_restrict_to_lesion", action="store_true")
    parser.add_argument("--paint_outside_mask_when_no_overlap", action="store_true")
    args = parser.parse_args()

    labels = read_csv(args.hotspot_labels_csv)
    if labels.empty:
        raise SystemExit("[FAIL] Hotspot labels CSV is empty.")

    pid_col = find_col(labels, ["patient_id", "pid"])
    method_col = find_col(labels, ["method"], required=False)
    fold_col = find_col(labels, ["fold"], required=False)
    rank_col = find_col(labels, ["hotspot_rank", "rank", "attention_rank"], required=False)
    z_col = find_col(labels, ["z", "coord_z", "pet_z"])
    y_col = find_col(labels, ["y", "coord_y", "pet_y"])
    x_col = find_col(labels, ["x", "coord_x", "pet_x"])

    label_col, label_id_col, label_selection_audit = select_label_columns(labels, args.label_col, args.label_id_col)

    labels = labels.copy()
    labels[pid_col] = labels[pid_col].astype(str).str.strip()
    if method_col is None:
        labels["method"] = "B3"
        method_col = "method"
    labels[method_col] = labels[method_col].astype(str).str.upper().str.strip()
    if rank_col is None:
        labels["hotspot_rank"] = labels.groupby([pid_col, method_col]).cumcount() + 1
        rank_col = "hotspot_rank"
    labels[rank_col] = pd.to_numeric(labels[rank_col], errors="coerce").fillna(999999).astype(int)

    methods = [m.upper() for m in parse_list(args.methods)]
    labels = labels[labels[method_col].isin(methods)].copy()
    if args.folds and fold_col is not None:
        wanted = {int(x) for x in parse_list(args.folds)}
        labels = labels[labels[fold_col].astype(int).isin(wanted)].copy()
    if labels.empty:
        raise SystemExit("[FAIL] No hotspot rows remain after method/fold filtering.")

    labels = labels.sort_values([pid_col, method_col, rank_col]).groupby([pid_col, method_col], as_index=False).head(args.top_k)

    manifest = read_csv(args.source_pet_manifest_csv)
    man_pid_col = find_col(manifest, ["patient_id", "pid"])
    pet_col = find_col(manifest, ["pet_path", "PET_path", "image_path", "nii_path", "pet_nii", "pet"])
    manifest = manifest.copy()
    manifest[man_pid_col] = manifest[man_pid_col].astype(str).str.strip()

    dup = manifest[manifest[man_pid_col].duplicated(keep=False)]
    if not dup.empty:
        if args.duplicate_patient_policy == "error":
            raise SystemExit("[FAIL] Duplicate patient IDs in source PET manifest.")
        if args.duplicate_patient_policy == "skip":
            manifest = manifest[~manifest[man_pid_col].isin(set(dup[man_pid_col].astype(str)))].copy()
        else:
            manifest = manifest.drop_duplicates(man_pid_col, keep="first").copy()

    drive_maps = parse_drive_maps(args.windows_drive_map)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pet_json_folder = Path(args.pet_json_folder)
    manual_offset = parse_offset(args.coord_offset_zyx)

    (out_dir / "label_source_audit.json").write_text(json.dumps(label_selection_audit, indent=2), encoding="utf-8")

    patient_ids = parse_list(args.patient_ids) if args.patient_ids else sorted(labels[pid_col].astype(str).unique())

    fig_rows = []
    coord_rows = []
    comp_rows = []
    pct_rows = []
    align_rows = []

    for patient_id in patient_ids:
        patient_labels = labels[labels[pid_col].astype(str) == str(patient_id)].copy()
        if patient_labels.empty:
            fig_rows.append({"patient_id": patient_id, "status": "no_hotspot_rows"})
            continue

        json_coords, json_path = load_json_coords(pet_json_folder, patient_id)
        if not json_coords:
            fig_rows.append({"patient_id": patient_id, "status": "missing_or_empty_pet_json"})
            continue
        json_set = set(json_coords)

        man = manifest[manifest[man_pid_col].astype(str) == str(patient_id)]
        if man.empty:
            nk = numeric_key(patient_id)
            man = manifest[manifest[man_pid_col].map(numeric_key) == nk]
        if len(man) != 1:
            fig_rows.append({"patient_id": patient_id, "status": f"manifest_match_count_{len(man)}"})
            continue

        pet_path = map_path(man.iloc[0][pet_col], drive_maps)
        if not pet_path.exists():
            fig_rows.append({"patient_id": patient_id, "status": "pet_path_missing", "pet_path": str(pet_path)})
            continue

        try:
            vol = load_nifti(pet_path)
        except Exception as exc:
            fig_rows.append({"patient_id": patient_id, "status": "pet_load_failed", "message": str(exc), "pet_path": str(pet_path)})
            continue

        pet_mask = build_pet_mask(vol, args.lesion_threshold, args.pet_mask_mode)
        if not np.any(pet_mask):
            fig_rows.append({"patient_id": patient_id, "status": "empty_pet_mask", "pet_path": str(pet_path)})
            continue

        shift_vec, shift_audit = estimate_shift(
            json_coords=json_coords,
            pet_mask=pet_mask,
            tile_size=args.tile_size,
            axis_order=args.volume_axis_order,
            mode=args.align_coord_to_pet_bbox,
            manual_offset=manual_offset,
        )

        pet_context_coords, pet_context_vals = mask_voxel_display(pet_mask, vol, args.volume_axis_order, args.max_context_voxels)
        if not pet_context_coords:
            fig_rows.append({"patient_id": patient_id, "status": "empty_pet_context_after_sampling", "pet_path": str(pet_path)})
            continue

        shift_audit.update({
            "patient_id": patient_id,
            "pet_path": str(pet_path),
            "pet_json_path": json_path,
            "axis_order": args.volume_axis_order,
            "n_json_tiles": len(json_coords),
            "n_native_pet_context_voxels": len(pet_context_coords),
        })
        align_rows.append(shift_audit)

        fold_text = ""
        if fold_col is not None and fold_col in patient_labels.columns:
            folds = sorted(patient_labels[fold_col].dropna().astype(int).unique().tolist())
            if len(folds) == 1:
                fold_text = f" | fold {folds[0]}"

        ncols = 1 + len(methods)
        fig = plt.figure(figsize=(5.2 * ncols, 5.8), dpi=160)
        fig.suptitle(f"{patient_id}{fold_text} | top-{args.top_k} priority PET hotspot label transfer", fontsize=14, fontweight="bold")

        ax = fig.add_subplot(1, ncols, 1, projection="3d")
        ax.set_title("PET lesion\n(original native voxels)")
        draw_unit_voxels(ax, pet_context_coords, list(plt.cm.hot(normalise(pet_context_vals))), alpha=0.96, size=1)
        sm = plt.cm.ScalarMappable(cmap="hot")
        sm.set_array(pet_context_vals)
        cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02, location="left")
        cbar.set_label("PET intensity", fontsize=9)
        configure_axes(ax, pet_context_coords)

        total_rows = 0
        total_assigned_voxels = 0
        legend_labels = []
        pretty = {"B1": "B1: distilled baseline", "B2": "B2: raw-space pseudo-label", "B3": "B3: aligned pseudo-label"}

        for i, method in enumerate(methods, start=2):
            ax = fig.add_subplot(1, ncols, i, projection="3d")
            ax.set_title(pretty.get(method, method))
            draw_unit_voxels(ax, pet_context_coords, "#d9d9d9", alpha=args.context_alpha, size=1)

            mdf = patient_labels[patient_labels[method_col].astype(str).str.upper() == method].sort_values(rank_col).head(args.top_k)
            total_rows += int(len(mdf))

            label_idx_vol, labels_seen, audit_rows = assign_priority_label_volume(
                mdf=mdf,
                pet_mask=pet_mask,
                axis_order=args.volume_axis_order,
                shift_vec=shift_vec,
                tile_size=args.tile_size,
                rank_col=rank_col,
                z_col=z_col,
                y_col=y_col,
                x_col=x_col,
                label_col=label_col,
                label_id_col=label_id_col,
                label_bands_top_k=args.label_bands_top_k,
            )

            method_assigned = 0
            for lab_i, lab in enumerate(labels_seen):
                vox_coords = coords_for_label(label_idx_vol, lab_i, args.volume_axis_order)
                if vox_coords:
                    draw_unit_voxels(ax, vox_coords, label_colour(lab), alpha=0.98, size=1)
                    method_assigned += len(vox_coords)
                    legend_labels.append(lab)
                    comp_rows.append({
                        "patient_id": patient_id,
                        "method": method,
                        "phenotype_label": lab,
                        "assigned_pet_mask_voxels": int(len(vox_coords)),
                        "n_topk_rows": int(len(mdf)),
                        "n_native_pet_context_voxels": int(len(pet_context_coords)),
                        "percent_of_pet_context": round(100.0 * len(vox_coords) / max(1, len(pet_context_coords)), 3),
                        "label_col_used": label_col or "",
                        "label_id_col_used": label_id_col or "",
                    })

            total_assigned_voxels += method_assigned

            for ar in audit_rows:
                coord_rows.append({
                    "patient_id": patient_id,
                    "method": method,
                    **ar,
                    "coord_in_pet_json_local": bool((ar["z_local"], ar["y_local"], ar["x_local"]) in json_set),
                    "shift_zyx": json.dumps(shift_vec.astype(int).tolist()),
                })

            pct_row = {
                "patient_id": patient_id,
                "method": method,
                "n_native_pet_context_voxels": int(len(pet_context_coords)),
                "n_topk_rows": int(len(mdf)),
                "assigned_pet_mask_voxels": int(method_assigned),
                "percent_of_pet_context_assigned": round(100.0 * method_assigned / max(1, len(pet_context_coords)), 3),
                "label_col_used": label_col or "",
                "label_id_col_used": label_id_col or "",
            }
            for lab in ["Tumour Aggressiveness", "Tumour Instability", "Tumour Suppression", "Unknown"]:
                if lab in labels_seen:
                    pct_row[f"{lab}_assigned_voxels"] = int(np.count_nonzero(label_idx_vol == labels_seen.index(lab)))
                else:
                    pct_row[f"{lab}_assigned_voxels"] = 0
            pct_rows.append(pct_row)

            configure_axes(ax, pet_context_coords)

        if legend_labels:
            palette = {lab: label_colour(lab) for lab in sorted(set(legend_labels))}
            handles = [Patch(color=palette[lab], label=lab) for lab in palette]
            fig.legend(handles=handles, title="Inferred labels", bbox_to_anchor=(0.985, 0.90), loc="upper right", fontsize=8, title_fontsize=8)

        fig.text(
            0.01,
            0.02,
            f"Grey = native PET lesion; colours = rank-priority saved labels clipped to PET mask. Shift {shift_vec.astype(int).tolist()}; label column: {label_col or label_id_col or 'Unknown'}.",
            ha="left",
            fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.04, 0.985, 0.92))

        fold_part = fold_text.replace(" | ", "_").replace(" ", "") if fold_text else ""
        stem = f"{patient_id}{fold_part}_{'_'.join(methods)}_priority_labeltransfer_top{args.top_k}"
        png = out_dir / f"{stem}.png"
        pdf = out_dir / f"{stem}.pdf"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)

        fig_rows.append({
            "patient_id": patient_id,
            "status": "plotted",
            "pet_json_path": json_path,
            "pet_path": str(pet_path),
            "shift_zyx": json.dumps(shift_vec.astype(int).tolist()),
            "label_col_used": label_col or "",
            "label_id_col_used": label_id_col or "",
            "n_json_context_tiles": int(len(json_coords)),
            "n_native_pet_context_voxels": int(len(pet_context_coords)),
            "n_topk_label_rows": int(total_rows),
            "n_assigned_pet_mask_voxels": int(total_assigned_voxels),
            "png": str(png),
            "pdf": str(pdf),
        })

    fig_df = pd.DataFrame(fig_rows)
    coord_df = pd.DataFrame(coord_rows)
    comp_df = pd.DataFrame(comp_rows)
    pct_df = pd.DataFrame(pct_rows)
    align_df = pd.DataFrame(align_rows)

    fig_df.to_csv(out_dir / "legacy_native_hotspot_figure_audit.csv", index=False)
    coord_df.to_csv(out_dir / "legacy_native_hotspot_coordinate_overlap_audit.csv", index=False)
    comp_df.to_csv(out_dir / "legacy_native_hotspot_phenotype_composition.csv", index=False)
    align_df.to_csv(out_dir / "coordinate_alignment_audit.csv", index=False)

    pct_csv = Path(args.save_subclass_percentages_csv) if args.save_subclass_percentages_csv else out_dir / "panelc_subclass_percentages.csv"
    pct_df.to_csv(pct_csv, index=False)

    plotted = fig_df[fig_df["status"].astype(str) == "plotted"] if not fig_df.empty else pd.DataFrame()
    if plotted.empty:
        raise SystemExit(f"[FAIL] No figures plotted. Review {out_dir / 'legacy_native_hotspot_figure_audit.csv'}")

    print(f"[OK] Plotted {len(plotted)} patient figure(s) to {out_dir}")
    print(f"[OK] Label source audit: {out_dir / 'label_source_audit.json'}")
    print(f"[OK] Figure audit: {out_dir / 'legacy_native_hotspot_figure_audit.csv'}")
    print(f"[OK] Coordinate alignment audit: {out_dir / 'coordinate_alignment_audit.csv'}")
    print(f"[OK] Coordinate/priority audit: {out_dir / 'legacy_native_hotspot_coordinate_overlap_audit.csv'}")
    print(f"[OK] Phenotype composition: {out_dir / 'legacy_native_hotspot_phenotype_composition.csv'}")


if __name__ == "__main__":
    main()
