from __future__ import annotations
from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn.functional as F

def info_nce(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE between two batches of embeddings (positives aligned by index)."""
    logits = (z_a @ z_b.t()) / float(temperature)
    targets = torch.arange(logits.shape[0], device=logits.device)
    loss_ab = F.cross_entropy(logits, targets)
    loss_ba = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_ab + loss_ba)

def train_one_epoch(
    model,
    batch: Dict[str, Any],
    *,
    lr: float,
    lam_hotspot: float = 1.0,
    lam_xm: float = 0.0,
    lam_tile_pseudo: float = 0.0,
    xm_temperature: float = 0.07,
    optimizer: torch.optim.Optimizer | None = None,
    weight_decay: float = 0.01,
) -> Dict[str, float]:
    """Single full-batch training epoch.

    ``optimizer`` should be constructed once by the caller and passed across
    epochs so AdamW momentum/variance state is retained. If omitted, a new
    optimiser is constructed for backward compatibility with legacy calls.
    """
    model.train()
    opt = optimizer if optimizer is not None else torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    out = model(batch)

    # cancer supervision
    y_cancer = batch["y_cancer"].to(out["cancer_logit"].device).float()
    loss_cancer = F.binary_cross_entropy_with_logits(out["cancer_logit"], y_cancer)

    # subtype supervision (only for labeled patients)
    has_sub = batch["has_sub"].to(out["cancer_logit"].device)
    y_sub = batch["y_sub"].to(out["cancer_logit"].device).long()
    if bool(has_sub.any().item()):
        loss_sub = F.cross_entropy(out["sub_logits"][has_sub], y_sub[has_sub])
    else:
        loss_sub = torch.zeros((), device=out["cancer_logit"].device)

    # hotspot loss: BCE on per-tile heat against pseudo hot labels (from tumor mask overlap in toy)
    loss_hotspot = torch.zeros((), device=out["cancer_logit"].device)
    if lam_hotspot and lam_hotspot > 0:
        hot_list = [torch.from_numpy(h).to(out["heat_tiles"].device).float() for h in batch["pet_hot"]]
        maxN = max(int(h.shape[0]) for h in hot_list) if hot_list else 0
        if maxN > 0:
            hot_pad = torch.zeros((len(hot_list), maxN), dtype=torch.float32, device=out["heat_tiles"].device)
            hot_mask = torch.zeros((len(hot_list), maxN), dtype=torch.bool, device=out["heat_tiles"].device)
            for i, h in enumerate(hot_list):
                hot_pad[i, : h.shape[0]] = h
                hot_mask[i, : h.shape[0]] = True
            heat = out["heat_tiles"][:, :maxN].clamp(1e-6, 1 - 1e-6)
            loss_hotspot = F.binary_cross_entropy(heat[hot_mask], hot_pad[hot_mask])

    # retrieval objective: patient-level PET↔H&E alignment (teacher only; may be disabled)
    loss_xm = torch.zeros((), device=out["cancer_logit"].device)
    if lam_xm and lam_xm > 0 and ("z_he" in out):
        loss_xm = info_nce(out["z_pet"], out["z_he"], temperature=float(xm_temperature))

    # Optional B2: PET-tile pseudo subtype supervision derived from nearest H&E tile labels.
    # Expects batch["pet_tile_sub_pseudo"]: List[np.ndarray (N,)] with values in {0,1,2} or -1 (unknown).
    loss_tile_pseudo = torch.zeros((), device=out["cancer_logit"].device)
    if lam_tile_pseudo and lam_tile_pseudo > 0 and ("pet_tile_sub_logits" in out) and ("pet_tile_sub_pseudo" in batch):
        # Pad pseudo labels
        pseudo_list = [torch.from_numpy(np.asarray(x)).to(out["cancer_logit"].device).long()
                       for x in batch.get("pet_tile_sub_pseudo", [])]
        if pseudo_list:
            maxN = max(int(x.shape[0]) for x in pseudo_list)
            if maxN > 0:
                pseudo_pad = torch.full((len(pseudo_list), maxN), -1, dtype=torch.long, device=out["cancer_logit"].device)
                pseudo_mask = torch.zeros((len(pseudo_list), maxN), dtype=torch.bool, device=out["cancer_logit"].device)
                for i, x in enumerate(pseudo_list):
                    pseudo_pad[i, : x.shape[0]] = x
                    pseudo_mask[i, : x.shape[0]] = True
                valid = pseudo_mask & (pseudo_pad >= 0)
                if bool(valid.any().item()):
                    logits = out["pet_tile_sub_logits"][:, :maxN, :]
                    loss_tile_pseudo = F.cross_entropy(logits[valid], pseudo_pad[valid])

    loss = (
        loss_cancer
        + loss_sub
        + float(lam_hotspot) * loss_hotspot
        + float(lam_xm) * loss_xm
        + float(lam_tile_pseudo) * loss_tile_pseudo
    )

    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

    return {
        "loss_total": float(loss.item()),
        "loss_cancer": float(loss_cancer.item()),
        "loss_sub": float(loss_sub.item()),
        "loss_hotspot": float(loss_hotspot.item()) if lam_hotspot else 0.0,
        "loss_xm": float(loss_xm.item()) if lam_xm else 0.0,
        "loss_tile_pseudo": float(loss_tile_pseudo.item()) if lam_tile_pseudo else 0.0,
    }

@torch.no_grad()
def infer(model, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run inference on a batch and return row dicts for CSV."""
    model.eval()
    out = model(batch)

    cancer_prob = torch.sigmoid(out["cancer_logit"]).detach().cpu().numpy()
    subtype_prob = torch.softmax(out["sub_logits"], dim=-1).detach().cpu().numpy()
    # Per-PET-tile weak histology subtype distribution (B,Nmax,3), may include padding.
    pet_tile_sub_probs = out.get("pet_tile_sub_probs", None)
    if pet_tile_sub_probs is not None:
        pet_tile_sub_probs = pet_tile_sub_probs.detach().cpu().numpy()

    ptr_pet = out["ptr_pet"].detach().cpu().numpy()
    ptr_he  = out.get("ptr_he", None)
    ptr_rna = out.get("ptr_rna", None)
    if ptr_he is not None:
        ptr_he = ptr_he.detach().cpu().numpy()
    if ptr_rna is not None:
        ptr_rna = ptr_rna.detach().cpu().numpy()

    rows: List[Dict[str, Any]] = []
    B = len(batch["pids"])
    for i in range(B):
        pid = batch["pids"][i]
        coords = np.asarray(batch.get("pet_coords", [])[i], dtype=np.int64) if "pet_coords" in batch else np.zeros((0,3), dtype=np.int64)

        ht_full = out.get("heat_tiles", None)
        ht = np.zeros((0,), dtype=np.float32)
        if ht_full is not None:
            ht = ht_full[i].detach().cpu().numpy().astype(np.float32).reshape(-1)

        ncoords = int(coords.shape[0]) if coords.ndim == 2 else 0
        ntiles_raw = int(ht.shape[0]) if ht.ndim == 1 else 0

        # Some models may pad heat scores; clip to available coordinates to avoid OOB.
        ntiles = int(min(ncoords, ntiles_raw)) if (ncoords and ntiles_raw) else 0
        if ntiles:
            ht = ht[:ntiles]
        else:
            ht = np.zeros((0,), dtype=np.float32)

        # Top tile (argmax over valid tiles)
        top_tile_idx = int(ht.argmax()) if ntiles else -1
        top_tile_center = coords[top_tile_idx].tolist() if (0 <= top_tile_idx < ncoords) else None
        pet_hot_list = batch.get("pet_hot", None)
        top_tile_hot = None
        if pet_hot_list is not None and 0 <= top_tile_idx < len(pet_hot_list[i]):
            top_tile_hot = float(pet_hot_list[i][top_tile_idx])

        def _tile_sub_info(tile_idx: int):
            if pet_tile_sub_probs is None:
                return None
            if tile_idx < 0 or tile_idx >= int(pet_tile_sub_probs.shape[1]):
                return None
            probs = pet_tile_sub_probs[i, tile_idx, :].astype(np.float32)
            lab = int(probs.argmax())
            conf = float(probs.max())
            return {"probs": probs.tolist(), "label": lab, "conf": conf}

        # Top-30 tiles for inspection
        top3_info = []
        if ntiles:
            top3 = np.argsort(-ht)[: min(30, ntiles)]
            for j in top3:
                j = int(j)
                top3_info.append({
                    "idx": j,
                    "center_zyx": coords[j].tolist() if j < ncoords else None,
                    "score": float(ht[j]),
                    "hot_label": float(pet_hot_list[i][j]) if (pet_hot_list is not None and j < len(pet_hot_list[i])) else None,
                    "subtype": _tile_sub_info(j),
                })

        row = {
            "pid": pid,
            "pet_coords_zyx": coords.tolist() if hasattr(coords, "tolist") else coords,
            "heat_tiles": ht.tolist() if hasattr(ht, "tolist") else [],
            "gt_cancer": float(batch["y_cancer"][i].item()) if "y_cancer" in batch else None,
            "pred_cancer_prob": float(cancer_prob[i]),
            "gt_subtype": int(batch["y_sub"][i].item()) if ("y_sub" in batch and "has_sub" in batch and bool(batch["has_sub"][i].item())) else None,
            "pred_subtype_probs": subtype_prob[i].tolist(),
            "top_pet_token": int(ptr_pet[i].argmax()),
            "top_pet_tile": {"idx": top_tile_idx, "center_zyx": top_tile_center, "hot_label": top_tile_hot},
            "top_pet_tile_subtype": _tile_sub_info(top_tile_idx),
            "top3_pet_tiles": top3_info,
            "top_he_token": int(ptr_he[i].argmax()) if ptr_he is not None else None,
            "top_rna_token": int(ptr_rna[i].argmax()) if ptr_rna is not None else None,
        }
        rows.append(row)
    return rows

