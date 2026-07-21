import math
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)

def pad_tokens(seqs: List[torch.Tensor], pad_value: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
    B = len(seqs)
    D = seqs[0].shape[-1]
    Nmax = max(s.shape[0] for s in seqs)
    out = torch.full((B, Nmax, D), pad_value, dtype=seqs[0].dtype, device=seqs[0].device)
    mask = torch.zeros((B, Nmax), dtype=torch.bool, device=seqs[0].device)
    for i, s in enumerate(seqs):
        out[i, : s.shape[0]] = s
        mask[i, : s.shape[0]] = True
    return out, mask

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()) * self.scale

class CrossAttention(nn.Module):
    """
    Cross-attention that returns attention weights averaged over heads.
    Returns:
      out: (B,K,D)
      attn_mean: (B,K,N)
    """
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.dh = d_model // n_heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, q_in: torch.Tensor, x_in: torch.Tensor, x_mask: torch.Tensor):
        B, K, D = q_in.shape
        N = x_in.shape[1]

        q = self.q(q_in).view(B, K, self.h, self.dh).transpose(1, 2)  # (B,h,K,dh)
        k = self.k(x_in).view(B, N, self.h, self.dh).transpose(1, 2)  # (B,h,N,dh)
        v = self.v(x_in).view(B, N, self.h, self.dh).transpose(1, 2)  # (B,h,N,dh)

        attn = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)          # (B,h,K,N)
        attn = attn.masked_fill(~x_mask[:, None, None, :], float("-inf"))
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, K, D)
        out = self.o(out)

        attn_mean = attn.mean(dim=1)  # (B,K,N)
        return out, attn_mean

class PerceiverResampler(nn.Module):
    """
    CHANGE: returns (tokens, attn_weights) where attn_weights is (B,K,N_tiles).
    """
    def __init__(self, d_model: int, k: int, n_heads: int):
        super().__init__()
        self.k = k
        self.queries = nn.Parameter(torch.randn(1, k, d_model) / math.sqrt(d_model))
        self.nq = RMSNorm(d_model)
        self.nx = RMSNorm(d_model)
        self.xattn = CrossAttention(d_model, n_heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )
        self.n2 = RMSNorm(d_model)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor):
        B = x.shape[0]
        q = self.queries.expand(B, -1, -1)
        y, attn = self.xattn(self.nq(q), self.nx(x), x_mask)
        q = q + y
        q = q + self.ff(self.n2(q))
        return q, attn

class SelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.h=n_heads; self.dh=d_model//n_heads
        self.q=nn.Linear(d_model,d_model,bias=False)
        self.k=nn.Linear(d_model,d_model,bias=False)
        self.v=nn.Linear(d_model,d_model,bias=False)
        self.o=nn.Linear(d_model,d_model,bias=False)
    def forward(self,x: torch.Tensor) -> torch.Tensor:
        B,N,D=x.shape
        q=self.q(x).view(B,N,self.h,self.dh).transpose(1,2)
        k=self.k(x).view(B,N,self.h,self.dh).transpose(1,2)
        v=self.v(x).view(B,N,self.h,self.dh).transpose(1,2)
        attn=(q@k.transpose(-1,-2))/math.sqrt(self.dh)
        attn=attn.softmax(-1)
        out=(attn@v).transpose(1,2).contiguous().view(B,N,D)
        return self.o(out)

class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.a = SelfAttn(d_model, n_heads)
        self.n2 = RMSNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
    def forward(self,x: torch.Tensor) -> torch.Tensor:
        x = x + self.a(self.n1(x))
        x = x + self.ff(self.n2(x))
        return x

class Reasoner(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.n = RMSNorm(d_model)
    def forward(self,x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return self.n(x)

class PETEnc(nn.Module):
    def __init__(self, d_pet_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.fc = nn.Linear(8, d_pet_in)
        self.scale_emb = nn.Embedding(64, d_pet_in)
    def forward(self, tiles: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        B, N = tiles.shape[:2]
        x = tiles.view(B*N, *tiles.shape[2:])
        h = self.net(x).view(B*N, -1)
        e = self.fc(h).view(B, N, -1)
        return e + self.scale_emb(scale.clamp(0, 63))

class VBEfficientMLLM(nn.Module):
    """
    Minimal toy implementation:
      PET/H&E/RNA -> compressed tokens -> reasoner -> heads + PET heatmap.
    """
    def __init__(self, *, d_model: int, d_pet_in: int, d_he_in: int, p_pathways: int,
                 k_pet: int, k_he: int, k_rna: int, n_heads: int, d_ff: int, n_layers: int,
                 pet_input: str = "tiles"):
        super().__init__()
        self.d_model = d_model
        self.k_pet = k_pet
        self.k_he = k_he
        self.k_rna = k_rna

        self.pet_input = str(pet_input)
        if self.pet_input == "emb":
            # PET is already a per-tile embedding (e.g., 512-dim), so just project.
            self.pet_enc = None
            self.pet_proj = nn.Linear(d_pet_in, d_model)
        else:
            # PET is raw voxel tiles -> Conv3D encoder -> project.
            self.pet_enc = PETEnc(d_pet_in)
            self.pet_proj = nn.Linear(d_pet_in, d_model)
        self.he_proj = nn.Linear(d_he_in, d_model)
        self.rna_proj = nn.Linear(p_pathways, k_rna * d_model)

        self.pet_res = PerceiverResampler(d_model, k_pet, n_heads)
        self.he_res = PerceiverResampler(d_model, k_he, n_heads)

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.reasoner = Reasoner(d_model, n_heads, d_ff, n_layers)

        self.head_cancer = nn.Linear(d_model, 1)
        self.head_sub = nn.Linear(d_model, 3)
        # PET-tile subtype head (predicts weak histology subtype distribution per PET tile)
        self.head_pet_tile_sub = nn.Linear(d_model, 3)

        # token pointers (over modality tokens)
        self.ptr_pet = nn.Linear(d_model, d_model, bias=False)
        self.ptr_he = nn.Linear(d_model, d_model, bias=False)
        self.ptr_rna = nn.Linear(d_model, d_model, bias=False)

    def _encode_pet_batch(self, batch: Dict[str, Any], device: torch.device):
        """Encode PET inputs into a padded sequence.

        Supports two modes:
          - pet_input == "tiles": expects batch["pet_tiles"], batch["pet_scale"]
          - pet_input == "emb":   expects batch["pet_emb"] (list of [N,d_pet_in] arrays)
        """
        seqs: List[torch.Tensor] = []
        if self.pet_input == "emb":
            for emb_np in batch.get("pet_emb", []):
                emb = torch.from_numpy(np.asarray(emb_np)).to(device).float()
                seqs.append(self.pet_proj(emb))
        else:
            pet_tiles = batch["pet_tiles"]
            pet_scales = batch["pet_scale"]
            for tiles_np, scales_np in zip(pet_tiles, pet_scales):
                tiles = torch.from_numpy(tiles_np).to(device).float().unsqueeze(0).unsqueeze(2)  # (1,N,1,S,S,S)
                scale = torch.from_numpy(scales_np).to(device).long().unsqueeze(0)               # (1,N)
                e = self.pet_proj(self.pet_enc(tiles, scale)).squeeze(0)                          # (N,D)
                seqs.append(e)
        # handle empty sequences gracefully
        if not seqs:
            seqs = [torch.zeros((0, self.d_model), device=device)]
        return pad_tokens(seqs)

    
    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        device = next(self.parameters()).device

        # PET -> K_pet compressed tokens + attention to original tiles
        pet_x, pet_m = self._encode_pet_batch(batch, device)
        pet_tile_sub_logits = self.head_pet_tile_sub(pet_x)  # (B,Nmax,3)
        pet_tile_sub_probs = torch.softmax(pet_tile_sub_logits, dim=-1)
        pet_tok, attn_pet = self.pet_res(pet_x, pet_m)  # (B,Kpet,D), attn_pet: (B,Kpet,Ntiles)

        B = pet_tok.shape[0]

        # H&E -> K_he tokens (optional at inference)
        he_list = batch.get("he_emb", None)
        if he_list is None or len(he_list) == 0:
            he_tok = torch.zeros((B, self.k_he, self.d_model), device=device)
        else:
            he_seqs = [self.he_proj(h.to(device).float()) for h in he_list]
            if all(int(s.shape[0]) == 0 for s in he_seqs):
                he_tok = torch.zeros((len(he_seqs), self.k_he, self.d_model), device=device)
            else:
                he_x, he_m = pad_tokens(he_seqs)
                he_tok, _ = self.he_res(he_x, he_m)

        # RNA -> K_rna tokens (optional at inference)
        rp = batch.get("rp", None)
        if rp is None:
            rp = torch.zeros((B, self.p_pathways), device=device, dtype=torch.float32)
        else:
            rp = rp.to(device).float()
            B = rp.shape[0]
        rna_tok = self.rna_proj(rp).view(B, self.k_rna, self.d_model)

        cls = self.cls.expand(B, -1, -1)
        seq = torch.cat([cls, pet_tok, he_tok, rna_tok], dim=1)
        y = self.reasoner(seq)[:, 0, :]  # CLS output

        cancer_logit = self.head_cancer(y).squeeze(-1)
        sub_logits = self.head_sub(y)

        ptr_pet = F.softmax((self.ptr_pet(y).unsqueeze(1) * pet_tok).sum(-1), dim=-1)  # (B,Kpet)
        ptr_he  = F.softmax((self.ptr_he(y).unsqueeze(1)  * he_tok).sum(-1), dim=-1)   # (B,Khe)
        ptr_rna = F.softmax((self.ptr_rna(y).unsqueeze(1) * rna_tok).sum(-1), dim=-1)  # (B,Krna)

        # PET tile heatmap (B,Ntiles): evidence pointers over tokens projected back to tiles
        heat_tiles = torch.einsum("bk,bkn->bn", ptr_pet, attn_pet)

        # pooled modality embeddings for retrieval/alignment
        z_pet = l2_normalize(pet_tok.mean(dim=1))
        z_he  = l2_normalize(he_tok.mean(dim=1))
        z_rna = l2_normalize(rna_tok.mean(dim=1))
        z_global = l2_normalize(y)
        # hotspot-conditioned embedding: token-evidence weighted PET token mixture
        z_hot = l2_normalize((ptr_pet.unsqueeze(-1) * pet_tok).sum(dim=1))

        return {
            "cancer_logit": cancer_logit,
            "sub_logits": sub_logits,
            "pet_tile_sub_logits": pet_tile_sub_logits,
            "pet_tile_sub_probs": pet_tile_sub_probs,
            "ptr_pet": ptr_pet,
            "ptr_he": ptr_he,
            "ptr_rna": ptr_rna,
            "heat_tiles": heat_tiles,
            # extra fields
            "y_cls": y,
            "pet_tok": pet_tok,
            "he_tok": he_tok,
            "rna_tok": rna_tok,
            "z_pet": z_pet,
            "z_he": z_he,
            "z_rna": z_rna,
            "z_global": z_global,
            "z_hot": z_hot,
        }



class VBPETStudent(nn.Module):
    """PET-only student distilled from the multimodal teacher.

    Inputs: PET tiles + scale indices.
    Outputs: cancer/subtype + PET pointers + tile heat + retrieval embeddings.
    """
    def __init__(
        self,
        *,
        d_model: int,
        d_pet_in: int,
        k_pet: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        pet_input: str = "tiles",
    ):
        super().__init__()
        self.d_model = d_model
        self.k_pet = k_pet

        self.pet_input = str(pet_input)
        if self.pet_input == "emb":
            self.pet_enc = None
            self.pet_proj = nn.Linear(d_pet_in, d_model)
        else:
            self.pet_enc = PETEnc(d_pet_in)
            self.pet_proj = nn.Linear(d_pet_in, d_model)
        self.pet_res = PerceiverResampler(d_model, k_pet, n_heads)

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.reasoner = Reasoner(d_model, n_heads, d_ff, n_layers)

        self.head_cancer = nn.Linear(d_model, 1)
        self.head_sub = nn.Linear(d_model, 3)
        self.head_pet_tile_sub = nn.Linear(d_model, 3)

        self.ptr_pet = nn.Linear(d_model, d_model, bias=False)

    def _encode_pet_batch(self, batch: Dict[str, Any], device: torch.device):
        seqs: List[torch.Tensor] = []
        if self.pet_input == "emb":
            for emb_np in batch.get("pet_emb", []):
                emb = torch.from_numpy(np.asarray(emb_np)).to(device).float()
                seqs.append(self.pet_proj(emb))
        else:
            for tiles_np, scales_np in zip(batch["pet_tiles"], batch["pet_scale"]):
                tiles = torch.from_numpy(tiles_np).to(device).float().unsqueeze(0).unsqueeze(2)  # (1,N,1,S,S,S)
                scale = torch.from_numpy(scales_np).to(device).long().unsqueeze(0)               # (1,N)
                e = self.pet_proj(self.pet_enc(tiles, scale)).squeeze(0)                          # (N,D)
                seqs.append(e)
        if not seqs:
            seqs = [torch.zeros((0, self.d_model), device=device)]
        return pad_tokens(seqs)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        device = next(self.parameters()).device
        pet_x, pet_m = self._encode_pet_batch(batch, device)
        pet_tile_sub_logits = self.head_pet_tile_sub(pet_x)
        pet_tile_sub_probs = torch.softmax(pet_tile_sub_logits, dim=-1)
        pet_tok, attn_pet = self.pet_res(pet_x, pet_m)  # (B,Kpet,D), attn (B,Kpet,Ntiles)

        B = pet_tok.shape[0]
        cls = self.cls.expand(B, -1, -1)
        seq = torch.cat([cls, pet_tok], dim=1)
        y = self.reasoner(seq)[:, 0, :]

        cancer_logit = self.head_cancer(y).squeeze(-1)
        sub_logits = self.head_sub(y)

        ptr_pet = F.softmax((self.ptr_pet(y).unsqueeze(1) * pet_tok).sum(-1), dim=-1)  # (B,Kpet)
        heat_tiles = torch.einsum("bk,bkn->bn", ptr_pet, attn_pet)

        z_pet = l2_normalize(pet_tok.mean(dim=1))
        z_global = l2_normalize(y)
        z_hot = l2_normalize((ptr_pet.unsqueeze(-1) * pet_tok).sum(dim=1))

        return {
            "cancer_logit": cancer_logit,
            "sub_logits": sub_logits,
            "pet_tile_sub_logits": pet_tile_sub_logits,
            "pet_tile_sub_probs": pet_tile_sub_probs,
            "ptr_pet": ptr_pet,
            "heat_tiles": heat_tiles,
            "y_cls": y,
            "pet_tok": pet_tok,
            "z_pet": z_pet,
            "z_global": z_global,
            "z_hot": z_hot,
        }

def load_checkpoint(model: nn.Module, ckpt_path: str) -> nn.Module:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=False)
    return model
