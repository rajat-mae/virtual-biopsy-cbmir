"""Explicit configuration for the virtual-biopsy prototype.

Values here are defaults for backward compatibility. For reported experiments,
use the YAML files in ``configs/`` and archive the resolved JSON emitted by the
training script rather than relying on implicit defaults.
"""
from dataclasses import asdict, dataclass
from typing import Dict, Any


@dataclass
class Config:
    # Shared architecture dimensions.
    d_model: int = 32
    d_pet_in: int = 16             # Override to 512 for supplied JSON PET embeddings.
    d_he_in: int = 256             # Override to 512 for supplied JSON H&E embeddings.
    p_pathways: int = 256

    # Numbers of learned compressed tokens; inherited lightweight prototype values.
    k_pet: int = 4
    k_he: int = 4
    k_rna: int = 2

    # Raw-PET toy-mode tiling only; JSON-mode tiles are produced upstream.
    pet_scale: int = 5
    pet_tile_stride: int = 2

    # Data backend.
    data_mode: str = "toy_npy"    # "toy_npy" or "json_embeddings"
    pet_json_folder: str = ""
    hne_json_folder: str = ""
    module1_tiles_csv: str = ""
    module1_score_threshold: float = 0.0
    skip_hne: bool = False
    skip_rna: bool = True
    pet_input: str = "tiles"      # "tiles" or "emb"

    # Token reasoner.
    n_layers: int = 1
    n_heads: int = 2
    d_ff: int = 128

    # Optimisation/loss weights.
    lr: float = 3e-3
    weight_decay: float = 0.01
    lam_hotspot: float = 1.0
    lam_xm: float = 0.2
    xm_temperature: float = 0.07
    lam_tile_sub: float = 1.0
    lam_tile_pseudo: float = 0.0
    tile_pseudo_from_he: bool = False
    aligned_tile_pseudo_from_he: bool = False  # B3: requires a train-fold-fitted frozen PET--H&E aligner.
    aligned_min_similarity: float = -1.0       # B3: ignore aligned assignments below this cosine score.
    seed: int = 0

    def validate(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be positive and divisible by n_heads.")
        for name in ["k_pet", "k_he", "k_rna", "n_layers", "d_ff", "d_pet_in", "d_he_in"]:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.data_mode not in {"toy_npy", "json_embeddings"}:
            raise ValueError("data_mode must be 'toy_npy' or 'json_embeddings'.")
        if self.pet_input not in {"tiles", "emb"}:
            raise ValueError("pet_input must be 'tiles' or 'emb'.")
        if self.lr <= 0 or self.xm_temperature <= 0 or self.weight_decay < 0:
            raise ValueError("Learning rate/temperature must be positive and weight decay non-negative.")
        if not -1.0 <= float(self.aligned_min_similarity) <= 1.0:
            raise ValueError("aligned_min_similarity must be a cosine threshold in [-1, 1].")
        if self.tile_pseudo_from_he and self.aligned_tile_pseudo_from_he:
            raise ValueError("Raw-space B2 and aligned-space B3 pseudo-label modes are mutually exclusive.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
