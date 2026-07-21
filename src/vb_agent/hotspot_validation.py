"""Held-out hotspot validation for the virtual-biopsy CBMIR framework.

This module implements three distinct validation questions:

1. Retrieval faithfulness: deletion of high-attention tiles should damage
   retrieval more than matched deletion of low-attention or random tiles.
2. Anatomical localisation: model attention is evaluated against held-out
   tumour and patient-matched normal-oesophagus masks; the masks are not used
   to train the student or derive attention values.
3. Non-spatial H&E concordance: without PET--H&E registration, pathology
   validation is performed at the patient-similarity level using independent
   H&E phenotypes that were not used in model training.

The code deliberately avoids claiming spatial histological correspondence.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .io_utils import read_csv_robust
import torch
import yaml
from scipy import ndimage, stats
from sklearn.metrics import average_precision_score, roc_auc_score

from .benchmarking import (
    EPS,
    _metrics_for_ranking,
    benjamini_hochberg,
    bootstrap_mean_ci,
    infer_id_column,
    l2_normalize_rows,
    paired_randomisation_pvalue,
)
from .model import VBPETStudent, load_checkpoint


# -----------------------------------------------------------------------------
# Input / geometry helpers
# -----------------------------------------------------------------------------


def _find_pet_json(folder: str | Path, pid: str) -> Path:
    root = Path(folder)
    candidates = [
        root / f"{pid}_tile_embeddings.json",
        root / f"{pid}_tile_embeddings_pet.json",
        root / f"{pid}_tile_embeddings(pet).json",
        root / f"{pid}.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"No PET tile-embedding JSON found for patient '{pid}' in {root}.")


def _coord_triplet(value: object) -> Optional[Tuple[int, int, int]]:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        try:
            return tuple(int(v) for v in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    return None


def read_pet_tile_json(folder: str | Path, pid: str, d_pet: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return all available PET tile embeddings and coordinates for a patient.

    Unlike the training loader, this function performs no Module-1 filtering;
    tumour and normal masks are reserved for downstream evaluation labels.
    """
    path = _find_pet_json(folder, pid)
    items = json.loads(path.read_text(encoding="utf-8"))
    embeddings: List[np.ndarray] = []
    coords: List[Tuple[int, int, int]] = []
    for item in items:
        coord = _coord_triplet(item.get("coord"))
        emb = np.asarray(item.get("embedding", []), dtype=np.float32)
        if coord is None or emb.ndim != 1 or emb.size == 0:
            continue
        if d_pet is not None:
            if emb.shape[0] < d_pet:
                continue
            emb = emb[:d_pet]
        embeddings.append(emb)
        coords.append(coord)
    if not embeddings:
        width = int(d_pet or 0)
        return np.zeros((0, width), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
    return np.stack(embeddings).astype(np.float32), np.asarray(coords, dtype=np.int64)


def load_volume(path: str | Path, axis_order: str = "zyx") -> np.ndarray:
    """Load NPY or NIfTI volume in coordinate order used by PET tile coords.

    `.npy` is assumed to already use Z,Y,X. NIfTI is returned by nibabel in
    X,Y,Z; use ``axis_order='xyz'`` to transpose it into Z,Y,X coordinates.
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    elif path.name.lower().endswith((".nii", ".nii.gz")):
        try:
            import nibabel as nib
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise ImportError("NIfTI input requires `pip install -e '.[medical-images]'`.") from exc
        arr = np.asarray(nib.load(str(path)).get_fdata())
    else:
        raise ValueError(f"Unsupported volume format: {path}; use .npy, .nii or .nii.gz.")
    if arr.ndim != 3:
        raise ValueError(f"Expected a 3-D volume at {path}; found shape {arr.shape}.")
    if axis_order.lower() == "xyz":
        arr = np.transpose(arr, (2, 1, 0))
    elif axis_order.lower() != "zyx":
        raise ValueError("axis_order must be 'zyx' or 'xyz'.")
    return arr


def _parse_tile_size(value: str | Sequence[int]) -> Tuple[int, int, int]:
    if isinstance(value, str):
        parts = [int(x.strip()) for x in value.split(",")]
    else:
        parts = [int(x) for x in value]
    if len(parts) != 3 or any(v <= 0 for v in parts):
        raise ValueError("tile_size must contain three positive integers, e.g. '5,5,5'.")
    return parts[0], parts[1], parts[2]


def _tile_slices(
    coord_zyx: Sequence[int], shape: Sequence[int], tile_size: Sequence[int], coord_mode: str
) -> Tuple[slice, slice, slice]:
    coord = np.asarray(coord_zyx, dtype=int)
    size = np.asarray(tile_size, dtype=int)
    if coord_mode == "center":
        start = coord - (size // 2)
    elif coord_mode == "start":
        start = coord
    else:
        raise ValueError("coord_mode must be 'center' or 'start'.")
    stop = start + size
    start = np.maximum(start, 0)
    stop = np.minimum(stop, np.asarray(shape, dtype=int))
    return tuple(slice(int(a), int(b)) for a, b in zip(start, stop))  # type: ignore[return-value]


def _overlap_fraction(mask: np.ndarray, slices: Tuple[slice, slice, slice]) -> float:
    tile = mask[slices]
    return float(np.mean(tile.astype(bool))) if tile.size else 0.0


def _pet_features(volume: Optional[np.ndarray], slices: Tuple[slice, slice, slice]) -> Dict[str, float]:
    if volume is None:
        return {}
    vals = np.asarray(volume[slices], dtype=float).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"suvmean": np.nan, "suvmax": np.nan, "pet_variance": np.nan, "pet_cv": np.nan}
    mean = float(np.mean(vals))
    return {
        "suvmean": mean,
        "suvmax": float(np.max(vals)),
        "pet_variance": float(np.var(vals)),
        "pet_cv": float(np.std(vals) / (abs(mean) + EPS)),
    }


def build_tile_region_manifest(
    mask_manifest_csv: str | Path,
    pet_json_folder: str | Path,
    output_csv: str | Path,
    tile_size: str | Sequence[int] = (5, 5, 5),
    coord_mode: str = "center",
    min_overlap: float = 0.50,
    boundary_dilation_voxels: int = 2,
    mask_axis_order: str = "zyx",
) -> pd.DataFrame:
    """Label PET tiles with held-out tumour/clean-normal regions.

    Required mask-manifest columns are ``patient_id``, ``tumour_mask_path`` and
    ``normal_mask_path``. Optional ``pet_volume_path`` enables within-tumour
    PET uptake/heterogeneity comparisons. Masks label attention after model
    inference; they are not used to compute attention.
    """
    if not 0 < min_overlap <= 1:
        raise ValueError("min_overlap must lie in (0, 1].")
    size = _parse_tile_size(tile_size)
    manifest = read_csv_robust(mask_manifest_csv).rename(columns={infer_id_column(read_csv_robust(mask_manifest_csv)): "patient_id"})
    required = {"patient_id", "tumour_mask_path", "normal_mask_path"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Mask manifest is missing required columns: {sorted(missing)}.")
    rows: List[dict] = []
    for _, record in manifest.iterrows():
        pid = str(record["patient_id"])
        tumour = load_volume(record["tumour_mask_path"], mask_axis_order).astype(bool)
        normal = load_volume(record["normal_mask_path"], mask_axis_order).astype(bool)
        if tumour.shape != normal.shape:
            raise ValueError(f"Mask shapes differ for {pid}: tumour={tumour.shape}, normal={normal.shape}.")
        if np.any(tumour & normal):
            raise ValueError(f"Tumour and normal masks overlap for patient {pid}; resolve this before validation.")
        dilated = (
            ndimage.binary_dilation(tumour, iterations=int(boundary_dilation_voxels))
            if int(boundary_dilation_voxels) > 0 else tumour.copy()
        )
        clean_normal = normal & ~dilated
        pet_volume: Optional[np.ndarray] = None
        if "pet_volume_path" in manifest.columns and pd.notna(record.get("pet_volume_path")) and str(record.get("pet_volume_path")).strip():
            pet_volume = load_volume(record["pet_volume_path"], mask_axis_order)
            if pet_volume.shape != tumour.shape:
                raise ValueError(f"PET/mask shape mismatch for {pid}: PET={pet_volume.shape}, masks={tumour.shape}.")
        _, coords = read_pet_tile_json(pet_json_folder, pid)
        for coord in coords:
            slices = _tile_slices(coord, tumour.shape, size, coord_mode)
            tumour_overlap = _overlap_fraction(tumour, slices)
            normal_overlap = _overlap_fraction(normal, slices)
            clean_normal_overlap = _overlap_fraction(clean_normal, slices)
            boundary_overlap = _overlap_fraction(dilated & ~tumour, slices)
            if tumour_overlap >= min_overlap:
                region = "tumour"
            elif clean_normal_overlap >= min_overlap:
                region = "normal_clean"
            elif normal_overlap > 0 or tumour_overlap > 0 or boundary_overlap > 0:
                region = "boundary_or_mixed"
            else:
                region = "other"
            out = {
                "patient_id": pid,
                "z": int(coord[0]), "y": int(coord[1]), "x": int(coord[2]),
                "region": region,
                "tumour_overlap": tumour_overlap,
                "normal_overlap": normal_overlap,
                "clean_normal_overlap": clean_normal_overlap,
                "boundary_overlap": boundary_overlap,
                "excluded_boundary": bool(region == "boundary_or_mixed"),
            }
            out.update(_pet_features(pet_volume, slices))
            rows.append(out)
    tiles = pd.DataFrame(rows)
    if tiles.empty:
        raise ValueError("No PET tiles could be matched to the supplied mask manifest.")
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    tiles.to_csv(output, index=False)
    return tiles


# -----------------------------------------------------------------------------
# Student inference and perturbation export
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationModelSpec:
    name: str
    config_template: str
    checkpoint_template: str

    @classmethod
    def parse(cls, spec: str) -> "ValidationModelSpec":
        if "=" not in spec or "::" not in spec:
            raise ValueError("Model must be METHOD=CONFIG_TEMPLATE::CHECKPOINT_TEMPLATE.")
        name, rest = spec.split("=", 1)
        config, checkpoint = rest.split("::", 1)
        return cls(name=name.strip(), config_template=config, checkpoint_template=checkpoint)

    def paths(self, fold: int) -> Tuple[Path, Path]:
        config = Path(self.config_template.format(fold=fold))
        checkpoint = Path(self.checkpoint_template.format(fold=fold))
        if not config.exists():
            raise FileNotFoundError(f"Missing configuration for {self.name}, fold {fold}: {config}")
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing checkpoint for {self.name}, fold {fold}: {checkpoint}")
        return config, checkpoint


def _load_student(config_path: Path, checkpoint_path: Path, device: str) -> Tuple[VBPETStudent, dict]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    m = config["model"]
    pre = config.get("preprocessing", {})
    if str(pre.get("pet_input", "emb")) != "emb" and str(pre.get("data_mode", "json_embeddings")) != "json_embeddings":
        raise ValueError("Hotspot validation currently expects per-tile PET JSON embeddings (pet_input='emb').")
    model = VBPETStudent(
        d_model=int(m["d_model"]), d_pet_in=int(m["d_pet_in"]), k_pet=int(m["k_pet"]),
        n_heads=int(m["n_heads"]), d_ff=int(m["d_ff"]), n_layers=int(m["n_layers"]), pet_input="emb",
    ).to(torch.device(device))
    load_checkpoint(model, str(checkpoint_path))
    model.eval()
    return model, config


def _normalised(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), EPS, None)


def _forward_embeddings(model: VBPETStudent, embeddings: np.ndarray, coords: np.ndarray) -> dict:
    if len(embeddings) == 0:
        raise ValueError("A patient has no input PET tiles after filtering/perturbation.")
    batch = {"pet_emb": [np.asarray(embeddings, dtype=np.float32)], "pet_coords": [np.asarray(coords, dtype=np.int64)]}
    with torch.no_grad():
        out = model.forward(batch)
    return {
        "z_hot": _normalised(out["z_hot"].detach().cpu().numpy())[0],
        "z_global": _normalised(out["z_global"].detach().cpu().numpy())[0],
        "heat": out["heat_tiles"].detach().cpu().numpy()[0, : len(embeddings)].astype(np.float32),
    }


def _fraction_token(fraction: float) -> str:
    return f"f{int(round(fraction * 1000)):03d}"


def _select_n(n_tiles: int, fraction: float) -> int:
    return max(1, min(n_tiles - 1 if n_tiles > 1 else 1, int(math.ceil(float(fraction) * n_tiles))))


def _safe_subset_forward(model: VBPETStudent, emb: np.ndarray, coords: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return _forward_embeddings(model, emb[indices], coords[indices])["z_hot"]


def export_validation_representations_cv(
    model_specs: Sequence[ValidationModelSpec],
    cv_manifest_csv: str | Path,
    tile_region_csv: str | Path,
    pet_json_folder: str | Path,
    output_dir: str | Path,
    fractions: Sequence[float] = (0.10,),
    random_repeats: int = 100,
    seed: int = 0,
    device: str = "cpu",
    input_scope: str = "all",
    candidate_scope: str = "all",
) -> List[Path]:
    """Run fold-specific PET students and export validation representations.

    ``input_scope='all'`` is the leakage-safe default: masks label attention but
    do not determine model inputs. ``input_scope='oesophagus'`` is allowed only
    as a declared sensitivity analysis because it uses annotation-derived ROI
    selection. ``candidate_scope`` controls tiles eligible for deletion/subset
    representation and can be ``all`` or ``oesophagus``.
    """
    if input_scope not in {"all", "oesophagus"} or candidate_scope not in {"all", "oesophagus"}:
        raise ValueError("input_scope and candidate_scope must be 'all' or 'oesophagus'.")
    manifest = read_csv_robust(cv_manifest_csv)
    required_manifest = {"patient_id", "fold", "split"}
    if not required_manifest.issubset(manifest.columns):
        raise ValueError(f"CV manifest must contain {sorted(required_manifest)}.")
    manifest["patient_id"] = manifest["patient_id"].astype(str)
    tiles = read_csv_robust(tile_region_csv)
    tiles["patient_id"] = tiles["patient_id"].astype(str)
    coordinate_columns = ["z", "y", "x"]
    required_tiles = {"patient_id", "region", *coordinate_columns}
    if not required_tiles.issubset(tiles.columns):
        raise ValueError(f"Tile-region file must contain {sorted(required_tiles)}.")
    folds = sorted(int(x) for x in manifest["fold"].unique())
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    for spec in model_specs:
        for fold in folds:
            cfg_path, ckpt_path = spec.paths(fold)
            model, config = _load_student(cfg_path, ckpt_path, device)
            d_pet = int(config["model"]["d_pet_in"])
            fold_people = manifest.loc[manifest["fold"] == fold, ["patient_id", "split"]].drop_duplicates("patient_id")
            all_pids = fold_people["patient_id"].tolist()
            test_set = set(fold_people.loc[fold_people["split"] == "test", "patient_id"])
            pids: List[str] = []
            original_hot: List[np.ndarray] = []
            original_global: List[np.ndarray] = []
            test_indices: List[int] = []
            attention_rows: List[dict] = []
            data_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            for pid in all_pids:
                emb, coords = read_pet_tile_json(pet_json_folder, pid, d_pet=d_pet)
                patient_regions = tiles.loc[tiles["patient_id"] == pid].copy()
                if patient_regions.empty:
                    raise ValueError(f"No tile-region assignments found for patient {pid}.")
                key_to_region = {
                    (int(r.z), int(r.y), int(r.x)): r
                    for r in patient_regions.itertuples(index=False)
                }
                keep_idx: List[int] = []
                region_records: List[object] = []
                for index, coord in enumerate(coords):
                    row = key_to_region.get(tuple(int(v) for v in coord))
                    if row is None:
                        continue
                    if input_scope == "oesophagus" and str(row.region) not in {"tumour", "normal_clean"}:
                        continue
                    keep_idx.append(index)
                    region_records.append(row)
                if len(keep_idx) < 2:
                    raise ValueError(f"Patient {pid} has fewer than two validation input tiles after input_scope={input_scope}.")
                emb_use = emb[np.asarray(keep_idx)]
                coords_use = coords[np.asarray(keep_idx)]
                out = _forward_embeddings(model, emb_use, coords_use)
                regions = np.asarray([str(row.region) for row in region_records], dtype=object)
                data_cache[pid] = (emb_use, coords_use, out["heat"])
                row_index = len(pids)
                pids.append(pid)
                original_hot.append(out["z_hot"])
                original_global.append(out["z_global"])
                if pid in test_set:
                    test_indices.append(row_index)
                    for local_i, row in enumerate(region_records):
                        record = {
                            "method": spec.name, "fold": fold, "split": "test", "patient_id": pid,
                            "z": int(coords_use[local_i, 0]), "y": int(coords_use[local_i, 1]), "x": int(coords_use[local_i, 2]),
                            "heat": float(out["heat"][local_i]), "region": str(row.region),
                        }
                        for feature in ["tumour_overlap", "normal_overlap", "clean_normal_overlap", "boundary_overlap", "suvmean", "suvmax", "pet_variance", "pet_cv"]:
                            if hasattr(row, feature):
                                record[feature] = getattr(row, feature)
                        attention_rows.append(record)
            test_pids = [pids[i] for i in test_indices]
            arrays: Dict[str, np.ndarray] = {
                "pids": np.asarray(pids, dtype=object),
                "test_pids": np.asarray(test_pids, dtype=object),
                "z_hot_full": np.stack(original_hot),
                "z_global_full": np.stack(original_global),
            }
            rng = np.random.default_rng(seed + fold * 1009 + sum(ord(c) for c in spec.name))
            for fraction in fractions:
                token = _fraction_token(fraction)
                delete_high: List[np.ndarray] = []
                delete_low: List[np.ndarray] = []
                delete_random = np.zeros((random_repeats, len(test_pids), model.d_model), dtype=np.float32)
                delete_suv: List[np.ndarray] = []
                top_subset: List[np.ndarray] = []
                low_subset: List[np.ndarray] = []
                random_subset = np.zeros((random_repeats, len(pids), model.d_model), dtype=np.float32)
                top_all: List[np.ndarray] = []
                low_all: List[np.ndarray] = []
                suv_available_for_all_test = True
                for patient_i, pid in enumerate(pids):
                    emb_use, coords_use, heat = data_cache[pid]
                    patient_rows = tiles.loc[tiles["patient_id"] == pid].set_index(["z", "y", "x"])
                    if candidate_scope == "oesophagus":
                        eligible = np.asarray([
                            (tuple(int(v) for v in c) in patient_rows.index and str(patient_rows.loc[tuple(int(v) for v in c), "region"]) in {"tumour", "normal_clean"})
                            for c in coords_use
                        ], dtype=bool)
                    else:
                        eligible = np.ones(len(coords_use), dtype=bool)
                    eligible_idx = np.flatnonzero(eligible)
                    if len(eligible_idx) < 2:
                        raise ValueError(f"Patient {pid} has fewer than two candidate tiles for {candidate_scope} perturbation.")
                    n_select = _select_n(len(eligible_idx), fraction)
                    ranked = eligible_idx[np.argsort(-heat[eligible_idx], kind="mergesort")]
                    top_idx, low_idx = ranked[:n_select], ranked[-n_select:]
                    top_all.append(_safe_subset_forward(model, emb_use, coords_use, top_idx))
                    low_all.append(_safe_subset_forward(model, emb_use, coords_use, low_idx))
                    for repeat in range(random_repeats):
                        random_idx = rng.choice(eligible_idx, size=n_select, replace=False)
                        random_subset[repeat, patient_i] = _safe_subset_forward(model, emb_use, coords_use, random_idx)
                    if pid in test_set:
                        query_i = test_pids.index(pid)
                        keep_high = np.ones(len(coords_use), dtype=bool); keep_high[top_idx] = False
                        keep_low = np.ones(len(coords_use), dtype=bool); keep_low[low_idx] = False
                        delete_high.append(_safe_subset_forward(model, emb_use, coords_use, np.flatnonzero(keep_high)))
                        delete_low.append(_safe_subset_forward(model, emb_use, coords_use, np.flatnonzero(keep_low)))
                        for repeat in range(random_repeats):
                            random_idx = rng.choice(eligible_idx, size=n_select, replace=False)
                            keep_random = np.ones(len(coords_use), dtype=bool); keep_random[random_idx] = False
                            delete_random[repeat, query_i] = _safe_subset_forward(model, emb_use, coords_use, np.flatnonzero(keep_random))
                        if "suvmean" in patient_rows.columns:
                            values = np.asarray([
                                patient_rows.loc[tuple(int(v) for v in coord), "suvmean"] if tuple(int(v) for v in coord) in patient_rows.index else np.nan
                                for coord in coords_use
                            ], dtype=float)
                            if np.isfinite(values[eligible_idx]).all():
                                suv_rank = eligible_idx[np.argsort(-values[eligible_idx], kind="mergesort")]
                                remove = suv_rank[:n_select]
                                keep_suv = np.ones(len(coords_use), dtype=bool); keep_suv[remove] = False
                                delete_suv.append(_safe_subset_forward(model, emb_use, coords_use, np.flatnonzero(keep_suv)))
                            else:
                                suv_available_for_all_test = False
                        else:
                            suv_available_for_all_test = False
                arrays[f"z_top_subset_{token}"] = np.stack(top_all)
                arrays[f"z_low_subset_{token}"] = np.stack(low_all)
                arrays[f"z_random_subset_{token}"] = random_subset
                arrays[f"z_delete_high_{token}"] = np.stack(delete_high)
                arrays[f"z_delete_low_{token}"] = np.stack(delete_low)
                arrays[f"z_delete_random_{token}"] = delete_random
                if suv_available_for_all_test and len(delete_suv) == len(test_pids):
                    arrays[f"z_delete_high_suv_{token}"] = np.stack(delete_suv)
            fold_dir = output_root / spec.name / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            output_npz = fold_dir / "hotspot_validation_embeddings.npz"
            np.savez_compressed(output_npz, **arrays)
            pd.DataFrame(attention_rows).to_csv(fold_dir / "tile_attention_test.csv", index=False)
            protocol = {
                "method": spec.name, "fold": fold, "config": str(cfg_path), "checkpoint": str(ckpt_path),
                "input_scope": input_scope, "candidate_scope": candidate_scope,
                "fractions": list(map(float, fractions)), "random_repeats": int(random_repeats),
                "note": "Tumour/normal masks are used only to label exported attention rows; no spatial PET-H&E correspondence is assumed.",
            }
            (fold_dir / "export_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
            outputs.append(output_npz)
    return outputs


# -----------------------------------------------------------------------------
# Retrieval faithfulness evaluation
# -----------------------------------------------------------------------------


def _patient_vectors(pids: Sequence[str], matrix: np.ndarray) -> Dict[str, np.ndarray]:
    return {str(pid): matrix[i] for i, pid in enumerate(pids)}


def _evaluate_query_gallery(
    method: str,
    condition: str,
    fold: int,
    query_map: Mapping[str, np.ndarray],
    gallery_map: Mapping[str, np.ndarray],
    labels: pd.DataFrame,
    label_col: str,
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    ks: Sequence[int],
) -> pd.DataFrame:
    label_map = labels.set_index("patient_id")[label_col].astype(str).to_dict()
    gallery = [str(p) for p in gallery_ids if str(p) in gallery_map and str(p) in label_map]
    rows: List[dict] = []
    max_k = max(ks)
    if not gallery:
        return pd.DataFrame()
    gallery_matrix = np.stack([gallery_map[p] for p in gallery])
    for qid in [str(x) for x in query_ids]:
        if qid not in query_map or qid not in label_map:
            continue
        q_label = label_map[qid]
        relevant = np.asarray([label_map[pid] == q_label for pid in gallery], dtype=bool)
        total_relevant = int(relevant.sum())
        if total_relevant == 0:
            continue
        scores = gallery_matrix @ query_map[qid]
        order = np.argsort(-scores, kind="mergesort")[:max_k]
        relevance = relevant[order].astype(np.int64)
        ranked_labels = [label_map[gallery[i]] for i in order]
        row = {"method": method, "condition": condition, "fold": fold, "label": label_col, "query_id": qid, "query_label": q_label}
        row.update(_metrics_for_ranking(relevance, ranked_labels, q_label, total_relevant, ks))
        rows.append(row)
    return pd.DataFrame(rows)


def _summary_with_ci(frame: pd.DataFrame, group_cols: Sequence[str], metric_cols: Sequence[str], n_boot: int, seed: int) -> pd.DataFrame:
    rows: List[dict] = []
    for group_values, group in frame.groupby(list(group_cols), dropna=False, sort=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        base = dict(zip(group_cols, group_values))
        for metric in metric_cols:
            values = group[metric].to_numpy(float)
            values = values[np.isfinite(values)]
            lo, hi = bootstrap_mean_ci(values, n_boot=n_boot, seed=seed)
            rows.append({**base, "metric": metric, "n_patients": int(len(values)), "mean": float(np.mean(values)) if len(values) else np.nan,
                         "std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def evaluate_retrieval_faithfulness_cv(
    method_names: Sequence[str],
    representation_root: str | Path,
    labels_csv: str | Path,
    cv_manifest_csv: str | Path,
    label_cols: Sequence[str],
    fractions: Sequence[float],
    ks: Sequence[int],
    output_dir: str | Path,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = read_csv_robust(labels_csv).rename(columns={infer_id_column(read_csv_robust(labels_csv)): "patient_id"})
    labels["patient_id"] = labels["patient_id"].astype(str)
    manifest = read_csv_robust(cv_manifest_csv); manifest["patient_id"] = manifest["patient_id"].astype(str)
    per_query: List[pd.DataFrame] = []
    root = Path(representation_root)
    for method in method_names:
        for fold in sorted(manifest["fold"].unique()):
            data = np.load(root / method / f"fold_{int(fold)}" / "hotspot_validation_embeddings.npz", allow_pickle=True)
            pids = data["pids"].astype(str); test_pids = data["test_pids"].astype(str)
            gallery_ids = manifest.loc[(manifest["fold"] == fold) & (manifest["split"] == "train"), "patient_id"].tolist()
            original = _patient_vectors(pids, data["z_hot_full"])
            query_original = {pid: original[pid] for pid in test_pids}
            gallery_original = {pid: original[pid] for pid in gallery_ids if pid in original}
            for label_col in label_cols:
                per_query.append(_evaluate_query_gallery(method, "original", int(fold), query_original, gallery_original, labels, label_col, test_pids, gallery_ids, ks))
                for fraction in fractions:
                    token = _fraction_token(fraction)
                    for condition, key in [("delete_high_attention", f"z_delete_high_{token}"), ("delete_low_attention", f"z_delete_low_{token}"), ("delete_high_suv", f"z_delete_high_suv_{token}")]:
                        if key not in data.files:
                            continue
                        qmap = _patient_vectors(test_pids, data[key])
                        result = _evaluate_query_gallery(method, f"{condition}_{token}", int(fold), qmap, gallery_original, labels, label_col, test_pids, gallery_ids, ks)
                        result["fraction_removed"] = float(fraction)
                        per_query.append(result)
                    random_key = f"z_delete_random_{token}"
                    for repeat in range(data[random_key].shape[0]):
                        qmap = _patient_vectors(test_pids, data[random_key][repeat])
                        result = _evaluate_query_gallery(method, f"delete_random_{token}", int(fold), qmap, gallery_original, labels, label_col, test_pids, gallery_ids, ks)
                        result["random_repeat"] = repeat; result["fraction_removed"] = float(fraction)
                        per_query.append(result)
    metric_frame = pd.concat([x for x in per_query if not x.empty], ignore_index=True)
    metric_cols = [c for c in metric_frame.columns if "@" in c]
    original = metric_frame.loc[metric_frame["condition"] == "original"].drop(columns=["condition"], errors="ignore")
    perturb = metric_frame.loc[metric_frame["condition"] != "original"].copy()
    join_cols = ["method", "fold", "label", "query_id"]
    merged = perturb.merge(original[join_cols + metric_cols], on=join_cols, suffixes=("", "_original"), how="left")
    for metric in metric_cols:
        merged[f"drop_{metric}"] = merged[f"{metric}_original"] - merged[metric]
    drop_cols = [f"drop_{metric}" for metric in metric_cols]
    summary = _summary_with_ci(merged, ["method", "label", "condition", "fraction_removed"], drop_cols, n_boot, seed)
    comparisons: List[dict] = []
    random_avg = merged.loc[merged["condition"].str.startswith("delete_random")].groupby(join_cols + ["fraction_removed"], as_index=False)[drop_cols].mean()
    for (method, label, frac), high in merged.loc[merged["condition"].str.startswith("delete_high_attention")].groupby(["method", "label", "fraction_removed"]):
        low = merged.loc[(merged["method"] == method) & (merged["label"] == label) & (merged["fraction_removed"] == frac) & merged["condition"].str.startswith("delete_low_attention")]
        for comparison_name, comparator in [("random", random_avg.loc[(random_avg["method"] == method) & (random_avg["label"] == label) & (random_avg["fraction_removed"] == frac)]), ("low_attention", low)]:
            pair = high.merge(comparator, on=join_cols + ["fraction_removed"], suffixes=("_high", "_comp"))
            for metric in drop_cols:
                delta = pair[f"{metric}_high"].to_numpy(float) - pair[f"{metric}_comp"].to_numpy(float)
                lo, hi = bootstrap_mean_ci(delta, n_boot, seed)
                comparisons.append({"method": method, "label": label, "fraction_removed": frac, "comparison": f"high_attention_minus_{comparison_name}",
                                    "metric": metric, "n_queries": len(delta), "mean_delta_drop": float(np.mean(delta)) if len(delta) else np.nan,
                                    "ci95_low": lo, "ci95_high": hi, "p_value": paired_randomisation_pvalue(delta, n_perm, seed)})
    tests = pd.DataFrame(comparisons)
    if not tests.empty:
        tests["p_value_bh_fdr"] = benjamini_hochberg(tests["p_value"].to_numpy(float))
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    metric_frame.to_csv(out / "faithfulness_metrics_per_query.csv", index=False)
    merged.to_csv(out / "faithfulness_metric_drops_per_query.csv", index=False)
    summary.to_csv(out / "faithfulness_drop_summary.csv", index=False)
    tests.to_csv(out / "faithfulness_paired_tests.csv", index=False)
    return metric_frame, summary, tests


# -----------------------------------------------------------------------------
# Anatomical localisation and intratumoural PET validation
# -----------------------------------------------------------------------------


def evaluate_localisation_cv(
    method_names: Sequence[str],
    representation_root: str | Path,
    output_dir: str | Path,
    top_fraction: float = 0.10,
    min_region_tiles: int = 2,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 0,
    reference_method: str = "B2",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = Path(representation_root)
    tiles = []
    for method in method_names:
        for path in sorted((root / method).glob("fold_*/tile_attention_test.csv")):
            tiles.append(read_csv_robust(path))
    if not tiles:
        raise ValueError("No tile_attention_test.csv files were found for localisation evaluation.")
    frame = pd.concat(tiles, ignore_index=True)
    patient_rows: List[dict] = []
    within_rows: List[dict] = []
    pet_features = [x for x in ["suvmean", "suvmax", "pet_variance", "pet_cv"] if x in frame.columns]
    for (method, fold, pid), patient in frame.groupby(["method", "fold", "patient_id"], sort=False):
        eval_tiles = patient.loc[patient["region"].isin(["tumour", "normal_clean"])].copy()
        tumour = eval_tiles.loc[eval_tiles["region"] == "tumour"]
        normal = eval_tiles.loc[eval_tiles["region"] == "normal_clean"]
        if len(tumour) < min_region_tiles or len(normal) < min_region_tiles:
            patient_rows.append({"method": method, "fold": fold, "patient_id": pid, "status": "insufficient_tumour_or_normal_tiles", "n_tumour": len(tumour), "n_normal": len(normal)})
            continue
        y = (eval_tiles["region"] == "tumour").astype(int).to_numpy()
        score = eval_tiles["heat"].to_numpy(float)
        n_top = max(1, int(math.ceil(top_fraction * len(eval_tiles))))
        top = eval_tiles.iloc[np.argsort(-score, kind="mergesort")[:n_top]]
        tumour_prevalence = len(tumour) / len(eval_tiles)
        top_precision = float((top["region"] == "tumour").mean())
        mean_t = float(tumour["heat"].mean()); mean_n = float(normal["heat"].mean())
        patient_rows.append({
            "method": method, "fold": fold, "patient_id": pid, "status": "evaluable", "n_tumour": len(tumour), "n_normal": len(normal),
            "log_tumour_normal_attention_enrichment": float(np.log((mean_t + EPS) / (mean_n + EPS))),
            "tumour_attention_mass": float(tumour["heat"].sum() / (eval_tiles["heat"].sum() + EPS)),
            "prevalence_adjusted_attention_mass": float((tumour["heat"].sum() / (normal["heat"].sum() + EPS)) / (len(tumour) / len(normal))),
            "attention_auroc": float(roc_auc_score(y, score)),
            "attention_auprc": float(average_precision_score(y, score)),
            "top_hotspot_tumour_precision": top_precision,
            "top_hotspot_precision_lift": float(top_precision / (tumour_prevalence + EPS)),
            "tumour_tile_prevalence": tumour_prevalence,
        })
        # Intratumour PET plausibility: compare highest- versus lowest-attention tumour tiles.
        n_tumour_select = max(1, int(math.ceil(top_fraction * len(tumour))))
        ranked_tumour = tumour.iloc[np.argsort(-tumour["heat"].to_numpy(float), kind="mergesort")]
        high = ranked_tumour.iloc[:n_tumour_select]
        low = ranked_tumour.iloc[-n_tumour_select:]
        for feature in pet_features:
            if high[feature].notna().all() and low[feature].notna().all():
                within_rows.append({"method": method, "fold": fold, "patient_id": pid, "feature": feature,
                                    "hotspot_mean": float(high[feature].mean()), "nonhotspot_mean": float(low[feature].mean()),
                                    "hotspot_minus_nonhotspot": float(high[feature].mean() - low[feature].mean())})
    per_patient = pd.DataFrame(patient_rows)
    evaluable = per_patient.loc[per_patient["status"] == "evaluable"].copy()
    metrics = [c for c in ["log_tumour_normal_attention_enrichment", "tumour_attention_mass", "prevalence_adjusted_attention_mass", "attention_auroc", "attention_auprc", "top_hotspot_tumour_precision", "top_hotspot_precision_lift"] if c in evaluable.columns]
    summary = _summary_with_ci(evaluable, ["method"], metrics, n_boot, seed) if not evaluable.empty else pd.DataFrame()
    tests: List[dict] = []
    if reference_method in set(evaluable.get("method", [])):
        ref = evaluable.loc[evaluable["method"] == reference_method]
        for comparator in sorted(set(evaluable["method"]) - {reference_method}):
            comp = evaluable.loc[evaluable["method"] == comparator]
            pair = ref.merge(comp, on=["fold", "patient_id"], suffixes=("_ref", "_comp"))
            for metric in metrics:
                delta = pair[f"{metric}_ref"].to_numpy(float) - pair[f"{metric}_comp"].to_numpy(float)
                lo, hi = bootstrap_mean_ci(delta, n_boot, seed)
                tests.append({"reference_method": reference_method, "comparator": comparator, "metric": metric, "n_patients": len(delta),
                              "mean_delta": float(np.mean(delta)) if len(delta) else np.nan, "ci95_low": lo, "ci95_high": hi,
                              "p_value": paired_randomisation_pvalue(delta, n_perm, seed)})
    tests_df = pd.DataFrame(tests)
    if not tests_df.empty:
        tests_df["p_value_bh_fdr"] = benjamini_hochberg(tests_df["p_value"].to_numpy(float))
    # Chance expectations are defined per patient wherever prevalence determines the null.
    null_map = {
        "log_tumour_normal_attention_enrichment": lambda g: np.zeros(len(g)),
        "tumour_attention_mass": lambda g: g["tumour_tile_prevalence"].to_numpy(float),
        "prevalence_adjusted_attention_mass": lambda g: np.ones(len(g)),
        "attention_auroc": lambda g: np.full(len(g), 0.5),
        "attention_auprc": lambda g: g["tumour_tile_prevalence"].to_numpy(float),
        "top_hotspot_tumour_precision": lambda g: g["tumour_tile_prevalence"].to_numpy(float),
        "top_hotspot_precision_lift": lambda g: np.ones(len(g)),
    }
    chance_rows: List[dict] = []
    for method, group in evaluable.groupby("method", sort=False):
        for metric in metrics:
            delta = group[metric].to_numpy(float) - null_map[metric](group)
            lo, hi = bootstrap_mean_ci(delta, n_boot, seed)
            chance_rows.append({"method": method, "metric": metric, "n_patients": len(delta),
                                "mean_minus_chance": float(np.mean(delta)) if len(delta) else np.nan,
                                "ci95_low": lo, "ci95_high": hi,
                                "p_value": paired_randomisation_pvalue(delta, n_perm, seed)})
    chance_df = pd.DataFrame(chance_rows)
    if not chance_df.empty:
        chance_df["p_value_bh_fdr"] = benjamini_hochberg(chance_df["p_value"].to_numpy(float))
    within = pd.DataFrame(within_rows)
    within_summary = _summary_with_ci(within, ["method", "feature"], ["hotspot_minus_nonhotspot"], n_boot, seed) if not within.empty else pd.DataFrame()
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    per_patient.to_csv(out / "localisation_per_patient.csv", index=False)
    summary.to_csv(out / "localisation_summary.csv", index=False)
    tests_df.to_csv(out / "localisation_method_comparison.csv", index=False)
    chance_df.to_csv(out / "localisation_against_chance.csv", index=False)
    within.to_csv(out / "intratumour_pet_plausibility_per_patient.csv", index=False)
    within_summary.to_csv(out / "intratumour_pet_plausibility_summary.csv", index=False)
    return per_patient, summary, tests_df


# -----------------------------------------------------------------------------
# Non-spatial held-out H&E phenotype concordance
# -----------------------------------------------------------------------------


def _standardised_hne_vectors(frame: pd.DataFrame, gallery_ids: Sequence[str], feature_cols: Sequence[str]) -> Dict[str, np.ndarray]:
    values = frame.set_index("patient_id")[list(feature_cols)].astype(float)
    gallery_values = values.loc[[p for p in gallery_ids if p in values.index]]
    if gallery_values.empty:
        raise ValueError("No training-gallery patients contain the requested independent H&E features.")
    mean = gallery_values.mean(axis=0); std = gallery_values.std(axis=0).replace(0, 1.0).fillna(1.0)
    z = (values - mean) / std
    z = z.dropna()
    return {str(pid): row.to_numpy(dtype=float) for pid, row in z.iterrows()}


def _spearman_patient_similarity(
    query_map: Mapping[str, np.ndarray], gallery_map: Mapping[str, np.ndarray], hne_map: Mapping[str, np.ndarray],
    query_ids: Sequence[str], gallery_ids: Sequence[str], method: str, representation: str, fold: int,
) -> pd.DataFrame:
    gallery = [p for p in map(str, gallery_ids) if p in gallery_map and p in hne_map]
    rows: List[dict] = []
    for qid in map(str, query_ids):
        if qid not in query_map or qid not in hne_map or len(gallery) < 3:
            continue
        pet_similarity = np.asarray([float(np.dot(query_map[qid], gallery_map[g])) for g in gallery], dtype=float)
        hne_similarity = np.asarray([-float(np.linalg.norm(hne_map[qid] - hne_map[g])) for g in gallery], dtype=float)
        rho, p_value = stats.spearmanr(pet_similarity, hne_similarity)
        rows.append({"method": method, "representation": representation, "fold": fold, "query_id": qid,
                     "n_gallery": len(gallery), "spearman_rho": float(rho), "spearman_p_value": float(p_value)})
    return pd.DataFrame(rows)


def evaluate_hne_concordance_cv(
    method_names: Sequence[str],
    representation_root: str | Path,
    hne_phenotypes_csv: str | Path,
    cv_manifest_csv: str | Path,
    continuous_feature_cols: Sequence[str],
    output_dir: str | Path,
    subset_fraction: float = 0.10,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 0,
    random_repeats_to_evaluate: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hne = read_csv_robust(hne_phenotypes_csv).rename(columns={infer_id_column(read_csv_robust(hne_phenotypes_csv)): "patient_id"})
    hne["patient_id"] = hne["patient_id"].astype(str)
    missing = [c for c in continuous_feature_cols if c not in hne.columns]
    if missing:
        raise ValueError(f"Independent H&E phenotype columns not found: {missing}.")
    manifest = read_csv_robust(cv_manifest_csv); manifest["patient_id"] = manifest["patient_id"].astype(str)
    root = Path(representation_root); token = _fraction_token(subset_fraction)
    all_rows: List[pd.DataFrame] = []
    for method in method_names:
        for fold in sorted(manifest["fold"].unique()):
            fold_rows = manifest.loc[manifest["fold"] == fold]
            query_ids = fold_rows.loc[fold_rows["split"] == "test", "patient_id"].tolist()
            gallery_ids = fold_rows.loc[fold_rows["split"] == "train", "patient_id"].tolist()
            hne_map = _standardised_hne_vectors(hne, gallery_ids, continuous_feature_cols)
            data = np.load(root / method / f"fold_{int(fold)}" / "hotspot_validation_embeddings.npz", allow_pickle=True)
            pids = data["pids"].astype(str)
            reps = {"z_hot_full": data["z_hot_full"], "z_global_full": data["z_global_full"],
                    "z_top_subset": data[f"z_top_subset_{token}"], "z_low_subset": data[f"z_low_subset_{token}"]}
            for rep_name, matrix in reps.items():
                vectors = _patient_vectors(pids, matrix)
                all_rows.append(_spearman_patient_similarity(vectors, vectors, hne_map, query_ids, gallery_ids, method, rep_name, int(fold)))
            random = data[f"z_random_subset_{token}"]
            repeats = random.shape[0] if random_repeats_to_evaluate is None else min(random.shape[0], int(random_repeats_to_evaluate))
            random_rows = []
            for repeat in range(repeats):
                vectors = _patient_vectors(pids, random[repeat])
                part = _spearman_patient_similarity(vectors, vectors, hne_map, query_ids, gallery_ids, method, "z_random_subset", int(fold))
                if not part.empty:
                    part["random_repeat"] = repeat
                    random_rows.append(part)
            if random_rows:
                random_combined = pd.concat(random_rows, ignore_index=True)
                random_mean = random_combined.groupby(["method", "representation", "fold", "query_id", "n_gallery"], as_index=False)["spearman_rho"].mean()
                all_rows.append(random_mean)
    per_query = pd.concat([x for x in all_rows if not x.empty], ignore_index=True)
    summary = _summary_with_ci(per_query, ["method", "representation"], ["spearman_rho"], n_boot, seed)
    comparisons: List[dict] = []
    for method, group in per_query.groupby("method"):
        top = group.loc[group["representation"] == "z_top_subset"]
        for comparator in ["z_random_subset", "z_low_subset", "z_hot_full", "z_global_full"]:
            comp = group.loc[group["representation"] == comparator]
            pair = top.merge(comp, on=["fold", "query_id"], suffixes=("_top", "_comp"))
            delta = pair["spearman_rho_top"].to_numpy(float) - pair["spearman_rho_comp"].to_numpy(float)
            lo, hi = bootstrap_mean_ci(delta, n_boot, seed)
            comparisons.append({"method": method, "reference_representation": "z_top_subset", "comparator": comparator,
                                "n_queries": len(delta), "mean_delta_rho": float(np.mean(delta)) if len(delta) else np.nan,
                                "ci95_low": lo, "ci95_high": hi, "p_value": paired_randomisation_pvalue(delta, n_perm, seed)})
    tests = pd.DataFrame(comparisons)
    if not tests.empty:
        tests["p_value_bh_fdr"] = benjamini_hochberg(tests["p_value"].to_numpy(float))
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    per_query.to_csv(out / "hne_similarity_concordance_per_query.csv", index=False)
    summary.to_csv(out / "hne_similarity_concordance_summary.csv", index=False)
    tests.to_csv(out / "hne_similarity_concordance_tests.csv", index=False)
    return per_query, summary, tests


def write_hotspot_validation_protocol(output_dir: str | Path, settings: Mapping[str, object]) -> None:
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "validation_claims": {
            "faithfulness": "Does deletion of high-attention PET evidence impair retrieval more than matched controls?",
            "localisation": "Is attention enriched in clinician-labelled tumour relative to patient-matched clean normal oesophagus?",
            "hne_concordance": "Does PET similarity derived from attention-selected regions agree with independent patient-level H&E phenotype similarity?",
        },
        "interpretation_boundary": "No spatial PET-H&E registration is available; results do not validate microscopic spatial correspondence or biopsy targeting.",
        "settings": dict(settings),
    }
    (out / "hotspot_validation_protocol.json").write_text(json.dumps(protocol, indent=2, default=str), encoding="utf-8")
