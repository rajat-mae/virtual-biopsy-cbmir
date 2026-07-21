"""Fold-specific PET--H&E alignment for the B3 training strategy.

B3 is intentionally conservative: the alignment model is trained only on paired
patients in the training partition of an outer cross-validation fold. The model
learns modality-specific projections using a patient-level symmetric InfoNCE
objective. Once fitted, the projection heads are frozen and may be used to
derive within-patient H&E-informed PET tile pseudo-labels in an aligned latent
space. Held-out evaluation uses only the distilled PET student.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class AlignmentConfig:
    d_pet_in: int
    d_he_in: int
    d_alignment: int = 32
    hidden_dim: int = 0
    epochs: int = 250
    lr: float = 1e-3
    weight_decay: float = 1e-2
    temperature: float = 0.07
    seed: int = 0

    def validate(self) -> None:
        for name in ("d_pet_in", "d_he_in", "d_alignment", "epochs"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.hidden_dim < 0:
            raise ValueError("hidden_dim must be non-negative.")
        if self.lr <= 0 or self.temperature <= 0 or self.weight_decay < 0:
            raise ValueError("Alignment learning rate/temperature must be positive and weight decay non-negative.")


class CrossModalAligner(nn.Module):
    """Modality-specific projections into a shared, L2-normalised latent space."""

    def __init__(self, d_pet_in: int, d_he_in: int, d_alignment: int, hidden_dim: int = 0):
        super().__init__()
        self.d_pet_in = int(d_pet_in)
        self.d_he_in = int(d_he_in)
        self.d_alignment = int(d_alignment)
        self.hidden_dim = int(hidden_dim)
        self.pet_projection = self._projection(self.d_pet_in)
        self.hne_projection = self._projection(self.d_he_in)

    def _projection(self, d_in: int) -> nn.Module:
        if self.hidden_dim > 0:
            return nn.Sequential(
                nn.Linear(d_in, self.hidden_dim),
                nn.GELU(),
                nn.Linear(self.hidden_dim, self.d_alignment),
            )
        return nn.Linear(d_in, self.d_alignment)

    def project_pet_tiles(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.pet_projection(x.float()), dim=-1, eps=1e-12)

    def project_hne_tiles(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.hne_projection(x.float()), dim=-1, eps=1e-12)

    def patient_pet_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.project_pet_tiles(x).mean(dim=0), dim=-1, eps=1e-12)

    def patient_hne_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.project_hne_tiles(x).mean(dim=0), dim=-1, eps=1e-12)


def _symmetric_infonce(z_pet: torch.Tensor, z_hne: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = z_pet @ z_hne.t() / float(temperature)
    target = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def _valid_paired_data(
    pids: Sequence[str], pet_embeddings: Sequence[np.ndarray], hne_embeddings: Sequence[torch.Tensor | np.ndarray]
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    valid_pids: List[str] = []
    valid_pet: List[np.ndarray] = []
    valid_hne: List[np.ndarray] = []
    for pid, pet, hne in zip(pids, pet_embeddings, hne_embeddings):
        pet_arr = np.asarray(pet, dtype=np.float32)
        hne_arr = np.asarray(hne.detach().cpu().numpy() if isinstance(hne, torch.Tensor) else hne, dtype=np.float32)
        if pet_arr.ndim != 2 or hne_arr.ndim != 2 or pet_arr.shape[0] == 0 or hne_arr.shape[0] == 0:
            continue
        valid_pids.append(str(pid))
        valid_pet.append(pet_arr)
        valid_hne.append(hne_arr)
    return valid_pids, valid_pet, valid_hne


def fit_patient_level_aligner(
    *,
    pids: Sequence[str],
    pet_embeddings: Sequence[np.ndarray],
    hne_embeddings: Sequence[torch.Tensor | np.ndarray],
    cfg: AlignmentConfig,
    device: torch.device,
) -> tuple[CrossModalAligner, pd.DataFrame, List[str]]:
    """Fit B3 projections on paired training patients only.

    Tile-level correspondence is never used in this objective. Each patient is
    represented by a mean of its projected tile embeddings, and paired patients
    form positive PET--H&E pairs for symmetric InfoNCE.
    """
    cfg.validate()
    torch.manual_seed(int(cfg.seed))
    valid_pids, pet_list, hne_list = _valid_paired_data(pids, pet_embeddings, hne_embeddings)
    if len(valid_pids) < 2:
        raise ValueError("B3 alignment requires at least two training patients with non-empty paired PET and H&E embeddings.")

    model = CrossModalAligner(cfg.d_pet_in, cfg.d_he_in, cfg.d_alignment, cfg.hidden_dim).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    pet_tensors = [torch.from_numpy(x).to(device) for x in pet_list]
    hne_tensors = [torch.from_numpy(x).to(device) for x in hne_list]
    history = []
    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        z_pet = torch.stack([model.patient_pet_embedding(x) for x in pet_tensors])
        z_hne = torch.stack([model.patient_hne_embedding(x) for x in hne_tensors])
        loss = _symmetric_infonce(z_pet, z_hne, float(cfg.temperature))
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            top1_pet_to_hne = (z_pet @ z_hne.t()).argmax(dim=1)
            paired_top1 = float((top1_pet_to_hne == torch.arange(len(valid_pids), device=device)).float().mean().item())
        history.append({"epoch": epoch, "alignment_loss": float(loss.item()), "paired_retrieval_top1_train": paired_top1})

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, pd.DataFrame(history), valid_pids


def aligned_tile_similarities(
    model: CrossModalAligner,
    pet_embeddings: np.ndarray,
    hne_embeddings: np.ndarray,
    device: torch.device | None = None,
) -> np.ndarray:
    """Calculate frozen aligned-space PET-tile to H&E-tile cosine similarities."""
    if pet_embeddings.ndim != 2 or hne_embeddings.ndim != 2:
        raise ValueError("PET and H&E tile arrays must both be two-dimensional.")
    if pet_embeddings.shape[0] == 0 or hne_embeddings.shape[0] == 0:
        return np.zeros((pet_embeddings.shape[0], hne_embeddings.shape[0]), dtype=np.float32)
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        pet = model.project_pet_tiles(torch.from_numpy(pet_embeddings.astype(np.float32)).to(device))
        hne = model.project_hne_tiles(torch.from_numpy(hne_embeddings.astype(np.float32)).to(device))
        return (pet @ hne.t()).detach().cpu().numpy().astype(np.float32)


def save_aligner_artifacts(
    *,
    model: CrossModalAligner,
    config: AlignmentConfig,
    history: pd.DataFrame,
    training_pids: Sequence[str],
    out_dir: str | Path,
    fold_source_manifest: str | None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / "cross_modal_aligner.pt"
    history_path = out / "alignment_training_history.csv"
    patient_path = out / "alignment_training_patients.csv"
    metadata_path = out / "alignment_metadata.json"
    torch.save({"state_dict": model.state_dict(), "alignment_config": asdict(config)}, checkpoint_path)
    history.to_csv(history_path, index=False)
    pd.DataFrame({"patient_id": list(map(str, training_pids)), "split": "train"}).to_csv(patient_path, index=False)
    metadata = {
        "strategy": "B3_aligned_tile_pseudo_supervision",
        "objective": "patient_level_symmetric_infonce",
        "tile_pseudo_label_space": "frozen_aligned_projection_space",
        "training_partition_only": True,
        "frozen_before_teacher_supervision_and_held_out_evaluation": True,
        "spatial_pet_hne_correspondence_claimed": False,
        "fold_source_manifest": fold_source_manifest,
        "alignment_config": asdict(config),
        "number_of_paired_training_patients": len(training_pids),
        "training_patients": list(map(str, training_pids)),
        "files": {
            "checkpoint": str(checkpoint_path),
            "history": str(history_path),
            "training_patients": str(patient_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
