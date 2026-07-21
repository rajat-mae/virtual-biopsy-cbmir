import os, json
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

def standardize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x - x.mean()) / (x.std() + eps)

def make_pet_tiles(
    vol: np.ndarray,
    mask: np.ndarray,
    pet_scale: int,
    stride: int,
    tumor_mask: np.ndarray = None,
    overlap_thr: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create ROI-constrained PET tiles and (optionally) tile-level hotspot labels.

    Args:
      vol: (Z,Y,X) PET volume
      mask: (Z,Y,X) oesophagus mask (nonzero defines ROI)
      pet_scale: tile edge length S (voxels)
      stride: sampling stride
      tumor_mask: OPTIONAL (Z,Y,X) tumour ROI mask. If provided, hotspot label is based on tumour overlap.
      overlap_thr: tumour overlap fraction threshold to call a tile "hot"

    Returns:
      tiles:  (N,S,S,S) float32
      scales: (N,) int64  (all equal to S; kept for compatibility)
      coords: (N,3) int64  tile center coordinates in original volume (Z,Y,X)
      hot:    (N,) float32 tile hotspot labels (tumour-overlap if tumour_mask provided; else toy pseudo-label)
    """
    zz, yy, xx = np.where(mask > 0)
    if zz.size == 0:
        # empty mask -> no tiles
        S = int(pet_scale)
        return (
            np.zeros((0, S, S, S), np.float32),
            np.zeros((0,), np.int64),
            np.zeros((0, 3), np.int64),
            np.zeros((0,), np.float32),
        )

    zmin, zmax = int(zz.min()), int(zz.max())
    ymin, ymax = int(yy.min()), int(yy.max())
    xmin, xmax = int(xx.min()), int(xx.max())

    vol_c = standardize(vol[zmin:zmax + 1, ymin:ymax + 1, xmin:xmax + 1])
    mask_c = mask[zmin:zmax + 1, ymin:ymax + 1, xmin:xmax + 1]

    tumor_c = None
    if tumor_mask is not None:
        tumor_c = tumor_mask[zmin:zmax + 1, ymin:ymax + 1, xmin:xmax + 1]

    S = int(pet_scale)
    half = S // 2
    Z, Y, X = vol_c.shape

    tiles: List[np.ndarray] = []
    coords: List[List[int]] = []
    hot: List[float] = []

    for z in range(half, Z - half, stride):
        for y in range(half, Y - half, stride):
            for x in range(half, X - half, stride):
                pm = mask_c[z - half:z + half + 1, y - half:y + half + 1, x - half:x + half + 1]
                if pm.sum() == 0:
                    continue

                z0, z1 = z - half, z + half + 1
                y0, y1 = y - half, y + half + 1
                x0, x1 = x - half, x + half + 1

                patch = vol_c[z0:z1, y0:y1, x0:x1].astype(np.float32)
                tiles.append(patch)
                coords.append([z + zmin, y + ymin, x + xmin])  # original coords

                if tumor_c is not None:
                    tm = tumor_c[z0:z1, y0:y1, x0:x1]
                    overlap = float((tm > 0).sum()) / float(tm.size + 1e-12)
                    hot.append(float(overlap > overlap_thr))
                else:
                    # toy pseudo-hotspot: strong max intensity inside tile
                    hot.append(float(patch.max() > 2.0))

    tiles_np = np.stack(tiles, axis=0).astype(np.float32) if tiles else np.zeros((0, S, S, S), np.float32)
    coords_np = np.array(coords, dtype=np.int64) if coords else np.zeros((0, 3), np.int64)
    hot_np = np.array(hot, dtype=np.float32) if hot else np.zeros((0,), np.float32)
    scales_np = np.full((tiles_np.shape[0],), S, dtype=np.int64)
    return tiles_np, scales_np, coords_np, hot_np

def load_patient_ids(data_root: str) -> List[str]:
    with open(os.path.join(data_root, "patients.json"), "r", encoding="utf-8") as f:
        return json.load(f)["patient_ids"]

def load_batch(
    data_root: str,
    pids: List[str],
    cfg,
    *,
    pet_only: bool = False,
) -> Dict[str, Any]:
    """Load a small 'batch' (list of patients).

    Folder layout (data_root):
      pet_npy/<pid>.npy
      pet_mask_npy/<pid>.npy
      pet_tumor_mask_npy/<pid>.npy      (optional at inference)
      he_emb_npy/<pid>.npy             (optional if pet_only)
      rna_pathway_npy/<pid>.npy        (optional if pet_only)
      labels/<pid>.json
    """
    ids = list(pids)

    pet_tiles_list: List[np.ndarray] = []
    pet_scale_list: List[np.ndarray] = []
    pet_coords_list: List[np.ndarray] = []
    pet_hot_list: List[np.ndarray] = []
    he_list: List[torch.Tensor] = []
    rp_list: List[torch.Tensor] = []

    y_cancer: List[float] = []
    y_sub: List[int] = []
    has_sub: List[bool] = []

    for pid in ids:
        pet_path = os.path.join(data_root, "pet_npy", f"{pid}.npy")
        mask_path = os.path.join(data_root, "pet_mask_npy", f"{pid}.npy")
        tumor_path = os.path.join(data_root, "pet_tumor_mask_npy", f"{pid}.npy")

        vol = np.load(pet_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.uint8)

        vol = standardize(vol)

        tumor_mask = None
        if os.path.exists(tumor_path):
            tumor_mask = np.load(tumor_path).astype(np.uint8)

        tiles_np, scale_np, coords_np, hot_np = make_pet_tiles(
            vol, mask, int(cfg.pet_scale), int(cfg.pet_tile_stride),
            tumor_mask=tumor_mask,
        )

        pet_tiles_list.append(tiles_np)
        pet_scale_list.append(scale_np)
        pet_coords_list.append(coords_np)
        pet_hot_list.append(hot_np)

        if not pet_only:
            he_path = os.path.join(data_root, "he_emb_npy", f"{pid}.npy")
            rp_path = os.path.join(data_root, "rna_pathway_npy", f"{pid}.npy")
            he = np.load(he_path).astype(np.float32)
            rp = np.load(rp_path).astype(np.float32)
            he_list.append(torch.from_numpy(he))
            rp_list.append(torch.from_numpy(rp))
        else:
            he_list.append(torch.zeros((0, int(cfg.d_he_in)), dtype=torch.float32))
            rp_list.append(torch.zeros((int(cfg.p_pathways),), dtype=torch.float32))

        with open(os.path.join(data_root, "labels", f"{pid}.json"), "r", encoding="utf-8") as f:
            labs = json.load(f)

        y_cancer.append(float(labs["cancer"]))
        if labs.get("subtype", None) is None:
            y_sub.append(-1)
            has_sub.append(False)
        else:
            y_sub.append(int(labs["subtype"]))
            has_sub.append(True)

    return {
        "pids": ids,
        "pet_tiles": pet_tiles_list,
        "pet_scale": pet_scale_list,
        "pet_coords": pet_coords_list,
        "pet_hot": pet_hot_list,
        "he_emb": he_list,
        "rp": torch.stack(rp_list, dim=0),
        "y_cancer": torch.tensor(y_cancer, dtype=torch.float32),
        "y_sub": torch.tensor(y_sub, dtype=torch.long),
        "has_sub": torch.tensor(has_sub, dtype=torch.bool),
    }

