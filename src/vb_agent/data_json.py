"""Real-data loader for per-tile embedding JSONs.

This loader is designed to match the user's existing preprocessing convention:

  PET_JSON_FOLDER/<PID>_tile_embeddings.json  (list of {coord, embedding, ...})
  HNE_JSON_FOLDER/<PID>_tile_embeddings.json  (list of {coord, embedding, label, ...})
  MODULE1_TILES_CSV                           (patient_id, z, y, x, score, ...)

At load time we:
  1) build a per-patient set of PET tile coordinates to keep from MODULE1_TILES_CSV
     (optionally thresholded by score)
  2) load PET per-tile embeddings and filter to the kept coords
  3) optionally load H&E per-tile embeddings (skip via cfg.skip_hne)
  4) build a per-tile hotspot target from the MODULE1 score (scaled to [0,1] per patient)

Outputs are shaped to match the rest of the codebase (patient-level batches).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .io_utils import read_csv_robust
import torch


def _as_int_triplet(c) -> Optional[Tuple[int, int, int]]:
    """Convert coord to a (z,y,x) int triplet if possible."""
    if c is None:
        return None
    if isinstance(c, (list, tuple)) and len(c) == 3:
        try:
            return (int(c[0]), int(c[1]), int(c[2]))
        except Exception:
            return None
    return None


def _find_json_for_pid(folder: str, pid: str, *, kind: str) -> Optional[str]:
    """Try multiple common naming conventions for a PID json file."""
    cand = [
        f"{pid}_tile_embeddings.json",
        f"{pid}_tile_embeddings_{kind}.json",
        f"{pid}_tile_embeddings({kind}).json",
        f"{pid}.json",
    ]
    for name in cand:
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    return None


@dataclass
class Module1Keep:
    keep_coords: Dict[str, Set[Tuple[int, int, int]]]
    score_map: Dict[str, Dict[Tuple[int, int, int], float]]
    pet_file_map: Dict[str, str]


def load_module1_keep(
    module1_tiles_csv: str,
    *,
    score_threshold: float = 0.0,
    pid_col: str = "patient_id",
    z_col: str = "z",
    y_col: str = "y",
    x_col: str = "x",
    score_col: str = "score",
    pet_file_col: str = "pet_file",
) -> Module1Keep:
    """Parse MODULE1 tiles CSV into per-patient keep coords and score maps."""
    df = read_csv_robust(module1_tiles_csv)

    # Filter by score threshold
    if score_col in df.columns:
        df = df[df[score_col] >= float(score_threshold)].copy()

    keep: Dict[str, Set[Tuple[int, int, int]]] = {}
    scores: Dict[str, Dict[Tuple[int, int, int], float]] = {}
    pet_files: Dict[str, str] = {}

    for _, r in df.iterrows():
        pid = str(r[pid_col])
        c = (int(r[z_col]), int(r[y_col]), int(r[x_col]))
        keep.setdefault(pid, set()).add(c)
        scores.setdefault(pid, {})[c] = float(r[score_col]) if score_col in df.columns else 1.0
        if pet_file_col in df.columns and pid not in pet_files:
            pet_files[pid] = str(r[pet_file_col])

    return Module1Keep(keep_coords=keep, score_map=scores, pet_file_map=pet_files)


def list_pids_from_module1(module1_tiles_csv: str, pid_col: str = "patient_id") -> List[str]:
    df = read_csv_robust(module1_tiles_csv, usecols=[pid_col])
    return sorted(df[pid_col].astype(str).unique().tolist())


# -----------------------------------------------------------------------------
# Compatibility helpers
# -----------------------------------------------------------------------------

def list_pids_from_module1_csv(module1_tiles_csv: str, pid_col: str = "patient_id") -> List[str]:
    """Alias kept for script compatibility."""
    return list_pids_from_module1(module1_tiles_csv, pid_col=pid_col)


def split_patient_ids(pids: Sequence[str], train_frac: float = 0.9, seed: int = 0):
    """Deterministic patient-level split."""
    pids = list(map(str, pids))
    rng = np.random.default_rng(int(seed))
    rng.shuffle(pids)
    if len(pids) <= 1:
        return pids, []
    n_train = int(round(float(train_frac) * len(pids)))
    n_train = max(1, min(len(pids) - 1, n_train))
    return pids[:n_train], pids[n_train:]


def _scale01(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.size == 0:
        return x
    lo = float(x.min())
    hi = float(x.max())
    if hi - lo < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo + eps)).astype(np.float32)


def load_patient_pet_json(
    *,
    pet_json_folder: str,
    pid: str,
    keep: Module1Keep,
    d_pet: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and filter PET tile embeddings for one patient.

    Returns: (pet_emb [N,d_pet], pet_coords [N,3], pet_hot [N])
    """
    pet_path = _find_json_for_pid(pet_json_folder, pid, kind="pet")
    if pet_path is None:
        raise FileNotFoundError(f"No PET embeddings json found for pid={pid} in {pet_json_folder}")

    with open(pet_path, "r", encoding="utf-8") as f:
        pet_data = json.load(f)

    keep_coords = keep.keep_coords.get(pid, set())
    if not keep_coords:
        # no kept coords -> return empty
        return (
            np.zeros((0, d_pet), np.float32),
            np.zeros((0, 3), np.int64),
            np.zeros((0,), np.float32),
        )

    embs: List[np.ndarray] = []
    coords: List[Tuple[int, int, int]] = []
    hot_scores: List[float] = []
    score_map = keep.score_map.get(pid, {})

    for p in pet_data:
        c = _as_int_triplet(p.get("coord", None))
        if c is None:
            continue
        if c not in keep_coords:
            continue
        e = np.asarray(p.get("embedding", []), dtype=np.float32)
        if e.ndim != 1:
            continue
        if e.shape[0] != d_pet:
            # allow trailing dims, but try to coerce if possible
            if e.shape[0] > d_pet:
                e = e[:d_pet]
            else:
                continue
        embs.append(e)
        coords.append(c)
        hot_scores.append(float(score_map.get(c, 0.0)))

    if not embs:
        return (
            np.zeros((0, d_pet), np.float32),
            np.zeros((0, 3), np.int64),
            np.zeros((0,), np.float32),
        )

    pet_emb = np.stack(embs, axis=0).astype(np.float32)
    pet_coords = np.asarray(coords, dtype=np.int64)
    pet_hot = _scale01(np.asarray(hot_scores, dtype=np.float32))
    return pet_emb, pet_coords, pet_hot


def load_patient_hne_json(
    *,
    hne_json_folder: str,
    pid: str,
    d_he: int,
) -> Tuple[np.ndarray, List[str]]:
    """Load H&E tile embeddings and labels for one patient.

    Returns: (hne_emb [M,d_he], hne_labels [M])
    """
    hne_path = _find_json_for_pid(hne_json_folder, pid, kind="hne")
    if hne_path is None:
        raise FileNotFoundError(f"No H&E embeddings json found for pid={pid} in {hne_json_folder}")

    with open(hne_path, "r", encoding="utf-8") as f:
        hne_data = json.load(f)

    embs: List[np.ndarray] = []
    labels: List[str] = []
    for h in hne_data:
        e = np.asarray(h.get("embedding", []), dtype=np.float32)
        if e.ndim != 1:
            continue
        if e.shape[0] != d_he:
            if e.shape[0] > d_he:
                e = e[:d_he]
            else:
                continue
        embs.append(e)
        labels.append(str(h.get("label", "unknown")))

    if not embs:
        return np.zeros((0, d_he), np.float32), []
    return np.stack(embs, axis=0).astype(np.float32), labels


def _infer_patient_subtype(labels: Sequence[str]) -> Tuple[int, bool]:
    """Map tile labels -> patient-level subtype id (0/1/2) by majority vote.

    This is a convenience for weak supervision; for real studies you may want
    to plug in your own patient-level labels.
    """
    if not labels:
        return -1, False
    # heuristic mapping; extend as needed
    lab = [l.lower() for l in labels]
    buckets = {0: 0, 1: 0, 2: 0}
    for l in lab:
        if "supp" in l:
            buckets[0] += 1
        elif "instab" in l or "dna" in l:
            buckets[1] += 1
        elif "aggr" in l or "prolif" in l:
            buckets[2] += 1
    # if nothing matched, mark unlabeled
    if sum(buckets.values()) == 0:
        return -1, False
    subtype = max(buckets.keys(), key=lambda k: buckets[k])
    return int(subtype), True


def _label_to_subtype_id(label: str) -> int:
    """Map a weak histology label string -> subtype id in {0,1,2}, else -1."""
    if not label:
        return -1
    l = str(label).lower()
    if "supp" in l:
        return 0
    if "instab" in l or "dna" in l:
        return 1
    if "aggr" in l or "prolif" in l:
        return 2
    return -1


def _cosine_best_label(pet_emb: np.ndarray, he_emb: np.ndarray, he_labels: Sequence[str]) -> int:
    """B2 only: return a weak label using cosine similarity in the raw upstream embedding space."""
    if he_emb.size == 0 or len(he_labels) == 0:
        return -1
    p = pet_emb.astype(np.float32)
    h = he_emb.astype(np.float32)
    p = p / (np.linalg.norm(p) + 1e-12)
    h = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-12)
    sims = h @ p  # (M,)
    j = int(np.argmax(sims))
    return _label_to_subtype_id(he_labels[j])


def _aligned_best_labels(
    pet_emb: np.ndarray,
    he_emb: np.ndarray,
    he_labels: Sequence[str],
    cross_modal_aligner,
    alignment_device=None,
    minimum_similarity: float = -1.0,
) -> np.ndarray:
    """B3 only: assign weak tile labels after frozen train-fold PET--H&E alignment.

    The aligner is fitted before this loader is called, using paired patients in
    the training split only. No held-out patient contributes to its parameters.
    """
    if cross_modal_aligner is None:
        raise ValueError("B3 aligned pseudo-label generation requires a fitted frozen cross_modal_aligner.")
    if he_emb.size == 0 or len(he_labels) == 0 or pet_emb.size == 0:
        return np.full((pet_emb.shape[0],), -1, dtype=np.int64)
    from .alignment import aligned_tile_similarities
    sims = aligned_tile_similarities(cross_modal_aligner, pet_emb, he_emb, device=alignment_device)
    nearest = np.argmax(sims, axis=1)
    best = sims[np.arange(sims.shape[0]), nearest]
    labels = np.asarray([_label_to_subtype_id(he_labels[int(j)]) for j in nearest], dtype=np.int64)
    labels[best < float(minimum_similarity)] = -1
    return labels


def load_batch_json_embeddings(
    *,
    pids: Sequence[str],
    cfg,
    keep: Module1Keep,
    pet_only: bool = False,
    cross_modal_aligner=None,
    alignment_device=None,
    derive_tile_pseudo: bool = True,
) -> Dict[str, Any]:
    """Load a patient batch from JSON embeddings."""
    pet_emb_list: List[np.ndarray] = []
    pet_coords_list: List[np.ndarray] = []
    pet_hot_list: List[np.ndarray] = []
    he_list: List[torch.Tensor] = []
    pet_tile_sub_pseudo: List[np.ndarray] = []

    y_cancer: List[float] = []
    y_sub: List[int] = []
    has_sub: List[bool] = []

    for pid in pids:
        pet_emb, pet_coords, pet_hot = load_patient_pet_json(
            pet_json_folder=cfg.pet_json_folder,
            pid=pid,
            keep=keep,
            d_pet=int(cfg.d_pet_in),
        )
        pet_emb_list.append(pet_emb)
        pet_coords_list.append(pet_coords)
        pet_hot_list.append(pet_hot)

        he_emb = np.zeros((0, int(cfg.d_he_in)), np.float32)
        he_labels: List[str] = []
        if (not pet_only) and (not getattr(cfg, "skip_hne", False)) and cfg.hne_json_folder:
            he_emb, he_labels = load_patient_hne_json(
                hne_json_folder=cfg.hne_json_folder,
                pid=pid,
                d_he=int(cfg.d_he_in),
            )
            he_list.append(torch.from_numpy(he_emb))
            st, ok = _infer_patient_subtype(he_labels)
            y_sub.append(st)
            has_sub.append(ok)
        else:
            he_list.append(torch.zeros((0, int(cfg.d_he_in)), dtype=torch.float32))
            y_sub.append(-1)
            has_sub.append(False)

        # Optional weak PET-tile H&E-derived supervision.
        # B2 intentionally retains the supplied raw-space nearest-H&E mechanism
        # for ablation only. B3 uses a frozen, train-fold-fitted aligned space.
        use_b2_raw = bool(getattr(cfg, "tile_pseudo_from_he", False))
        use_b3_aligned = bool(getattr(cfg, "aligned_tile_pseudo_from_he", False))
        if use_b2_raw and use_b3_aligned:
            raise ValueError("Raw-space B2 and aligned-space B3 pseudo-label modes cannot be enabled together.")
        if derive_tile_pseudo and (not pet_only) and he_emb.size and len(he_labels) and use_b3_aligned:
            pet_tile_sub_pseudo.append(_aligned_best_labels(
                pet_emb, he_emb, he_labels, cross_modal_aligner, alignment_device=alignment_device,
                minimum_similarity=float(getattr(cfg, "aligned_min_similarity", -1.0))
            ))
        elif derive_tile_pseudo and (not pet_only) and he_emb.size and len(he_labels) and use_b2_raw:
            pseudo = np.full((pet_emb.shape[0],), -1, dtype=np.int64)
            for t in range(pet_emb.shape[0]):
                pseudo[t] = _cosine_best_label(pet_emb[t], he_emb, he_labels)
            pet_tile_sub_pseudo.append(pseudo)
        else:
            pet_tile_sub_pseudo.append(np.full((pet_emb.shape[0],), -1, dtype=np.int64))

        # For your current setting ("all cancer") we default to 1.
        # Replace with a real label table if you have controls.
        y_cancer.append(1.0)

    # RNA currently skipped (cfg.skip_rna). Provide a dummy pathway vector.
    rp = torch.zeros((len(pids), int(cfg.p_pathways)), dtype=torch.float32)

    return {
        "pids": list(pids),
        # JSON-embedding PET
        "pet_emb": pet_emb_list,
        "pet_coords": pet_coords_list,
        "pet_hot": pet_hot_list,
        # Keep legacy keys for compatibility (unused in embedding mode)
        "pet_tiles": [np.zeros((0, 1, 1, 1), np.float32) for _ in pids],
        "pet_scale": [np.zeros((0,), np.int64) for _ in pids],
        # optional modality
        "he_emb": he_list,
        "pet_tile_sub_pseudo": pet_tile_sub_pseudo,
        "rp": rp,
        "y_cancer": torch.tensor(y_cancer, dtype=torch.float32),
        "y_sub": torch.tensor(y_sub, dtype=torch.long),
        "has_sub": torch.tensor(has_sub, dtype=torch.bool),
    }
