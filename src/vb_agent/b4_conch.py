"""CONCH-anchored PET adaptation for B4a and B4b.

B4a does not assume PET and H&E tiles are spatially registered.  A frozen CONCH
H&E representation is treated as the patient-level phenotype anchor; a
trainable PET adapter and attention pooler operate on cached CONCH embeddings of
PET pseudo-RGB tiles and are fitted using paired *training-fold patients only*.
B4b distils B4a hotspot evidence into the existing lightweight PET-only student
that consumes the original PET embeddings used by B1--B3.

The module does not distribute CONCH weights and does not claim that CONCH is a
validated PET encoder.  PET-to-CONCH transfer is an experimental comparison.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

EPS = 1e-12


def l2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=EPS)


def l2_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), EPS, None)


def find_embedding_json(folder: str | Path, pid: str) -> Path:
    root = Path(folder)
    for name in (f"{pid}_tile_embeddings.json", f"{pid}_tile_embeddings_pet.json", f"{pid}_tile_embeddings_hne.json", f"{pid}.json"):
        path = root / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find embedding JSON for {pid} below {root}.")


def read_pet_conch_json(folder: str | Path, pid: str, d_in: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    items = json.loads(find_embedding_json(folder, pid).read_text(encoding="utf-8"))
    emb, coords = [], []
    for item in items:
        vec = np.asarray(item.get("embedding", []), dtype=np.float32)
        coord = item.get("coord")
        if vec.ndim != 1 or vec.size == 0 or not isinstance(coord, (list, tuple)) or len(coord) != 3:
            continue
        if d_in is not None and vec.shape[0] != int(d_in):
            raise ValueError(f"{pid}: expected CONCH PET dimension {d_in}, found {vec.shape[0]}.")
        emb.append(vec); coords.append([int(v) for v in coord])
    if not emb:
        return np.zeros((0, int(d_in or 0)), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
    return np.stack(emb), np.asarray(coords, dtype=np.int64)


def read_hne_conch_json(folder: str | Path, pid: str, d_in: Optional[int] = None) -> np.ndarray:
    items = json.loads(find_embedding_json(folder, pid).read_text(encoding="utf-8"))
    emb = []
    for item in items:
        vec = np.asarray(item.get("embedding", []), dtype=np.float32)
        if vec.ndim != 1 or vec.size == 0:
            continue
        if d_in is not None and vec.shape[0] != int(d_in):
            raise ValueError(f"{pid}: expected CONCH H&E dimension {d_in}, found {vec.shape[0]}.")
        emb.append(vec)
    return np.stack(emb) if emb else np.zeros((0, int(d_in or 0)), dtype=np.float32)


@dataclass(frozen=True)
class B4AConfig:
    d_conch_in: int = 512
    d_latent: int = 128
    hidden_dim: int = 256
    dropout: float = 0.10
    epochs: int = 250
    lr: float = 1e-3
    weight_decay: float = 1e-2
    temperature: float = 0.07
    anchor_mse_weight: float = 0.10
    seed: int = 0

    def validate(self) -> None:
        if min(self.d_conch_in, self.d_latent, self.hidden_dim, self.epochs) <= 0:
            raise ValueError("B4a dimensions and epochs must be positive.")
        if self.lr <= 0 or self.temperature <= 0 or self.weight_decay < 0:
            raise ValueError("B4a optimiser/temperature values are invalid.")
        if not 0 <= self.dropout < 1:
            raise ValueError("B4a dropout must be in [0,1).")


class FrozenHNEAnchor(nn.Module):
    """Deterministic patient aggregation for frozen H&E CONCH embeddings."""
    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        if tiles.ndim != 2 or tiles.shape[0] == 0:
            raise ValueError("A non-empty 2-D H&E CONCH tile tensor is required.")
        return l2(tiles.float().mean(dim=0))


class B4APETAdapter(nn.Module):
    """PET adapter trained towards frozen H&E-CONCH patient anchors.

    Input tile vectors are extracted from PET pseudo-RGB images with the frozen
    CONCH vision encoder.  Only this adapter/attention module is trained.
    """
    def __init__(self, d_conch_in: int = 512, d_latent: int = 128, hidden_dim: int = 256, dropout: float = 0.10):
        super().__init__()
        self.d_conch_in = int(d_conch_in)
        self.d_latent = int(d_latent)
        self.pet_adapter = nn.Sequential(
            nn.LayerNorm(self.d_conch_in),
            nn.Linear(self.d_conch_in, int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), self.d_latent),
        )
        self.hne_anchor_projection = nn.Linear(self.d_conch_in, self.d_latent, bias=False)
        self.attention = nn.Sequential(
            nn.Linear(self.d_latent, max(16, self.d_latent // 2)),
            nn.Tanh(),
            nn.Linear(max(16, self.d_latent // 2), 1),
        )

    def encode_hne_anchor(self, hne_tiles: torch.Tensor) -> torch.Tensor:
        # H&E CONCH tile vectors are frozen inputs; only shared low-capacity
        # comparison projection is fitted with training patients.
        fixed = l2(hne_tiles.float().mean(dim=0))
        return l2(self.hne_anchor_projection(fixed))

    def forward_patient(self, pet_tiles: torch.Tensor) -> Dict[str, torch.Tensor]:
        if pet_tiles.ndim != 2 or pet_tiles.shape[0] == 0:
            raise ValueError("B4a requires non-empty PET-CONCH tile embeddings.")
        tile_z = l2(self.pet_adapter(pet_tiles.float()))
        logits = self.attention(tile_z).squeeze(-1)
        heat = torch.softmax(logits, dim=0)
        z_hot = l2((heat.unsqueeze(-1) * tile_z).sum(dim=0))
        z_global = l2(tile_z.mean(dim=0))
        return {"tile_z": tile_z, "heat": heat, "z_hot": z_hot, "z_global": z_global}


def symmetric_infonce(pet: torch.Tensor, hne: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = pet @ hne.t() / float(temperature)
    target = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def train_b4a(
    *, train_pids: Sequence[str], pet_json_folder: str | Path, hne_json_folder: str | Path,
    config: B4AConfig, device: str = "cpu",
) -> tuple[B4APETAdapter, pd.DataFrame, List[str]]:
    config.validate()
    torch.manual_seed(int(config.seed)); np.random.seed(int(config.seed))
    dev = torch.device(device)
    model = B4APETAdapter(config.d_conch_in, config.d_latent, config.hidden_dim, config.dropout).to(dev)
    valid: List[str] = []
    pet_tensors: List[torch.Tensor] = []
    hne_tensors: List[torch.Tensor] = []
    for pid in map(str, train_pids):
        pet, _ = read_pet_conch_json(pet_json_folder, pid, config.d_conch_in)
        hne = read_hne_conch_json(hne_json_folder, pid, config.d_conch_in)
        if len(pet) and len(hne):
            valid.append(pid)
            pet_tensors.append(torch.from_numpy(pet).to(dev))
            hne_tensors.append(torch.from_numpy(hne).to(dev))
    if len(valid) < 2:
        raise ValueError("B4a requires at least two training-fold patients with both PET-CONCH and H&E-CONCH embeddings.")
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    history: List[dict] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        z_pet = torch.stack([model.forward_patient(x)["z_hot"] for x in pet_tensors])
        z_hne = torch.stack([model.encode_hne_anchor(x) for x in hne_tensors])
        loss_nce = symmetric_infonce(z_pet, z_hne, config.temperature)
        loss_anchor = F.mse_loss(z_pet, z_hne.detach())
        loss = loss_nce + config.anchor_mse_weight * loss_anchor
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            matched = float(((z_pet @ z_hne.t()).argmax(dim=1) == torch.arange(len(valid), device=dev)).float().mean())
        history.append({"epoch": epoch, "loss_total": float(loss.item()), "loss_infonce": float(loss_nce.item()),
                        "loss_anchor_mse": float(loss_anchor.item()), "train_pet_to_hne_top1": matched})
    model.eval()
    return model, pd.DataFrame(history), valid


def infer_b4a(model: B4APETAdapter, pet_json_folder: str | Path, pids: Sequence[str], device: str = "cpu") -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    dev = torch.device(device); model.to(dev).eval()
    hot, glob, rows = [], [], []
    for pid in map(str, pids):
        pet, coords = read_pet_conch_json(pet_json_folder, pid, model.d_conch_in)
        if not len(pet):
            raise ValueError(f"No PET-CONCH input tiles available for patient {pid}.")
        with torch.no_grad():
            out = model.forward_patient(torch.from_numpy(pet).to(dev))
        hot.append(out["z_hot"].cpu().numpy()); glob.append(out["z_global"].cpu().numpy())
        heat = out["heat"].cpu().numpy()
        for coord, value in zip(coords, heat):
            rows.append({"patient_id": pid, "z": int(coord[0]), "y": int(coord[1]), "x": int(coord[2]), "heat": float(value)})
    return np.stack(hot).astype(np.float32), np.stack(glob).astype(np.float32), pd.DataFrame(rows)


def save_b4a_artifacts(model: B4APETAdapter, config: B4AConfig, history: pd.DataFrame, train_pids: Sequence[str], out_dir: str | Path, split_manifest: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(config)}, out / "b4a_pet_conch_adapter.pt")
    history.to_csv(out / "b4a_training_history.csv", index=False)
    pd.DataFrame({"patient_id": list(map(str, train_pids)), "split": "train"}).to_csv(out / "b4a_training_patients.csv", index=False)
    metadata = {
        "strategy": "B4a_CONCH_anchored_PET_adapter",
        "conch_role": "frozen_feature_extractor_for_H&E_and_PET_pseudo_RGB_tiles",
        "trainable_components": ["pet_adapter", "attention_pooler", "low_capacity_hne_anchor_projection"],
        "training_partition_only": True,
        "spatial_pet_hne_correspondence_claimed": False,
        "split_manifest": str(split_manifest),
        "config": asdict(config),
        "n_training_patients": len(train_pids),
    }
    (out / "b4a_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_b4a_checkpoint(path: str | Path, device: str = "cpu") -> tuple[B4APETAdapter, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload.get("config", {})
    model = B4APETAdapter(cfg.get("d_conch_in", 512), cfg.get("d_latent", 128), cfg.get("hidden_dim", 256), cfg.get("dropout", 0.10))
    model.load_state_dict(payload["state_dict"]); model.to(torch.device(device)); model.eval()
    return model, cfg


def align_by_coordinates(source_coords: np.ndarray, source_values: np.ndarray, target_coords: np.ndarray) -> np.ndarray:
    lookup = {tuple(map(int, c)): v for c, v in zip(source_coords, source_values)}
    values = []
    for coord in target_coords:
        key = tuple(map(int, coord))
        if key not in lookup:
            raise ValueError(f"Coordinate {key} required by the B4b student does not exist in B4a PET-CONCH input.")
        values.append(lookup[key])
    return np.asarray(values, dtype=np.float32)
