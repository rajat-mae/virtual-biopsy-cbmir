#!/usr/bin/env python3
"""Export PET DINOv2 feature caches for B3iTS-HVox-DINO.

Run this script in the `dinov2_rad` environment because it imports the local
DINOv2 code/checkpoint used by the notebook.

It converts each PET tumour crop into the same 2.5D slice-bag representation used
in the notebook, loads the saved SSL teacher checkpoint, and exports per-patient
DINO features:

  features/<patient_id>.npz
  feature_manifest.csv

The downstream HVox trainer runs in the normal vb_b4 environment and consumes
these cached DINO features, avoiding DINOv2 dependency during HVox training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF


IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


@dataclass
class DinoExportConfig:
    dinov2_repo_dir: str
    backbone_name: str = "dinov2_vitb14_reg"
    checkpoint_pt: str = ""
    base_resize: int = 336
    backbone_native_img_size: int = 0  # 0 = infer from checkpoint pos_embed
    pad_multiple: int = 14
    bag_size_eval: int = 8
    clip_percentiles: tuple[float, float] = (1.0, 99.0)
    min_nonzero_pixels_per_slice: int = 16
    eval_chunk_size: int = 4
    use_amp: bool = True
    amp_dtype: str = "float16"
    head_out_dim: int = 1024
    head_hidden_dim: int = 1024
    head_bottleneck_dim: int = 256
    head_nlayers: int = 3
    norm_last_layer: bool = True


def read_csv_robust(path: str | Path) -> pd.DataFrame:
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path)


def safe_id(x: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x).strip())


def load_nifti(path: Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def zyx_to_array_slices(z0, z1, y0, y1, x0, x1, axis_order: str):
    if axis_order == "zyx":
        return np.s_[z0:z1, y0:y1, x0:x1]
    return np.s_[x0:x1, y0:y1, z0:z1]


def lesion_percentile_normalize(volume: np.ndarray, mask: np.ndarray | None, p_low=1.0, p_high=99.0) -> np.ndarray:
    vol = np.asarray(volume, dtype=np.float32)
    finite = np.isfinite(vol)
    if not finite.any():
        return np.zeros_like(vol, dtype=np.uint8)

    if mask is not None and np.any(mask):
        vals = vol[finite & (mask > 0)]
    else:
        vals = vol[finite & (vol != 0)]
    if vals.size == 0:
        vals = vol[finite]

    lo, hi = np.percentile(vals, [p_low, p_high])
    if not np.isfinite(lo):
        lo = float(np.min(vals))
    if not np.isfinite(hi):
        hi = float(np.max(vals))
    if hi <= lo:
        return np.zeros_like(vol, dtype=np.uint8)

    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / (hi - lo + 1e-8)
    return np.clip(vol * 255.0, 0, 255).astype(np.uint8)


def get_valid_slices(mask_yxz: np.ndarray, pet_u8_yxz: np.ndarray, min_nonzero: int) -> list[int]:
    valid = []
    for z in range(mask_yxz.shape[2]):
        if int(np.count_nonzero(mask_yxz[:, :, z])) >= int(min_nonzero):
            valid.append(z)
    if not valid:
        for z in range(pet_u8_yxz.shape[2]):
            if int(np.count_nonzero(pet_u8_yxz[:, :, z])) >= int(min_nonzero):
                valid.append(z)
    if not valid:
        valid = list(range(pet_u8_yxz.shape[2]))
    return valid


def choose_centers(valid_slices: list[int], bag_size: int) -> list[int]:
    if len(valid_slices) >= bag_size:
        grid = np.linspace(0, len(valid_slices) - 1, bag_size)
        return [valid_slices[int(round(g))] for g in grid]
    return [valid_slices[i % len(valid_slices)] for i in range(bag_size)]


def make_triplet(volume_yxz: np.ndarray, center_z: int) -> np.ndarray:
    zmax = volume_yxz.shape[2] - 1
    z0 = max(center_z - 1, 0)
    z1 = center_z
    z2 = min(center_z + 1, zmax)
    return np.stack([volume_yxz[:, :, z0], volume_yxz[:, :, z1], volume_yxz[:, :, z2]], axis=-1)


class ResizePadToPatchMultiple:
    def __init__(self, base_resize=336, multiple=14):
        self.base_resize = int(base_resize)
        self.multiple = int(multiple)

    def __call__(self, img):
        img = transforms.Resize((self.base_resize, self.base_resize))(img)
        w, h = img.size
        pad_w = (self.multiple - (w % self.multiple)) % self.multiple
        pad_h = (self.multiple - (h % self.multiple)) % self.multiple
        if pad_w == 0 and pad_h == 0:
            return img
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        return TF.pad(img, [left, top, right, bottom], fill=0)


def build_eval_transform(cfg: DinoExportConfig):
    return transforms.Compose([
        ResizePadToPatchMultiple(cfg.base_resize, cfg.pad_multiple),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])


def resize_mask_to_model(mask2d: np.ndarray, cfg: DinoExportConfig) -> torch.Tensor:
    """Return 1 x H x W float mask after same resize/pad as image."""
    img = Image.fromarray((mask2d.astype(np.uint8) * 255)).convert("L")
    img = ResizePadToPatchMultiple(cfg.base_resize, cfg.pad_multiple)(img)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy((arr > 0).astype(np.float32))[None]


def patch_active_from_mask(mask_tensor: torch.Tensor, grid_h: int, grid_w: int) -> np.ndarray:
    # mask_tensor: 1 x H x W
    x = mask_tensor[None]  # 1 x 1 x H x W
    pooled = F.adaptive_avg_pool2d(x, (grid_h, grid_w))[0, 0]
    return (pooled > 0.01).cpu().numpy().astype(bool).reshape(-1)


def _ensure_repo_on_syspath(repo_dir: Optional[Path]):
    if repo_dir is None:
        return
    repo_dir = Path(repo_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))


def _get_vit_constructors(repo_dir: Optional[Path] = None):
    last_err = None
    if repo_dir is not None and Path(repo_dir).exists():
        _ensure_repo_on_syspath(repo_dir)
        try:
            from dinov2.models.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
            return vit_small, vit_base, vit_large, vit_giant2
        except Exception as e:
            last_err = e
    try:
        from dinov2.models.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
        return vit_small, vit_base, vit_large, vit_giant2
    except Exception as e:
        last_err = e
    raise ImportError("Could not import DINOv2 constructors. Check --dinov2-repo-dir or dinov2_rad env.") from last_err


def build_dinov2_backbone(cfg: DinoExportConfig, img_size: int):
    vit_small, vit_base, vit_large, vit_giant2 = _get_vit_constructors(Path(cfg.dinov2_repo_dir))
    ctor_map = {
        "dinov2_vits14_reg": (vit_small, 384, 4),
        "dinov2_vitb14_reg": (vit_base, 768, 4),
        "dinov2_vitl14_reg": (vit_large, 1024, 4),
        "dinov2_vitg14_reg": (vit_giant2, 1536, 4),
        "dinov2_vits14": (vit_small, 384, 0),
        "dinov2_vitb14": (vit_base, 768, 0),
        "dinov2_vitl14": (vit_large, 1024, 0),
        "dinov2_vitg14": (vit_giant2, 1536, 0),
    }
    if cfg.backbone_name not in ctor_map:
        raise ValueError(f"Unsupported backbone: {cfg.backbone_name}")
    ctor, embed_dim, n_reg = ctor_map[cfg.backbone_name]
    model = ctor(patch_size=14, img_size=img_size, init_values=1.0, num_register_tokens=n_reg, block_chunks=0)
    return model, embed_dim


class SliceAttentionPool(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or max(128, embed_dim // 2)
        self.score_net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, slice_tokens: torch.Tensor):
        scores = self.score_net(slice_tokens).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        lesion_token = torch.einsum("bs,bsd->bd", weights, slice_tokens)
        return lesion_token, weights


class DINOProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=1024, hidden_dim=1024, bottleneck_dim=256, nlayers=3, norm_last_layer=True):
        super().__init__()
        nlayers = max(int(nlayers), 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
            for _ in range(nlayers - 2):
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
            layers += [nn.Linear(hidden_dim, bottleneck_dim)]
            self.mlp = nn.Sequential(*layers)
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def forward(self, x):
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, p=2)
        return self.last_layer(x)


class LesionPatchDepthSSLWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, embed_dim: int, cfg: DinoExportConfig):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = embed_dim
        self.cfg = cfg
        self.slice_pool = SliceAttentionPool(embed_dim)
        self.slice_norm = nn.LayerNorm(embed_dim)
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.lesion_head = DINOProjectionHead(embed_dim, cfg.head_out_dim, cfg.head_hidden_dim, cfg.head_bottleneck_dim, cfg.head_nlayers, cfg.norm_last_layer)
        self.patch_head = DINOProjectionHead(embed_dim, cfg.head_out_dim, cfg.head_hidden_dim, cfg.head_bottleneck_dim, cfg.head_nlayers, cfg.norm_last_layer)
        self.depth_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, max(128, embed_dim // 2)),
            nn.GELU(),
            nn.Linear(max(128, embed_dim // 2), 1),
        )

    def _forward_backbone_flat(self, flat: torch.Tensor, chunk_size: int):
        cls_parts, patch_parts = [], []
        for chunk in flat.split(chunk_size, dim=0):
            feats = self.backbone.forward_features(chunk)
            cls_parts.append(feats["x_norm_clstoken"])
            patch_parts.append(feats["x_norm_patchtokens"])
        return torch.cat(cls_parts, dim=0), torch.cat(patch_parts, dim=0)

    def forward_bag_features(self, bag: torch.Tensor):
        B, S, C, H, W = bag.shape
        flat = bag.view(B * S, C, H, W)
        cls, patch = self._forward_backbone_flat(flat, max(1, int(self.cfg.eval_chunk_size)))
        D = cls.shape[-1]
        P = patch.shape[1]
        slice_tokens = self.slice_norm(cls.view(B, S, D))
        patch_tokens = self.patch_norm(patch.view(B, S, P, D))
        lesion_token, slice_weights = self.slice_pool(slice_tokens)
        depth_pred = self.depth_head(slice_tokens).squeeze(-1)
        return {
            "slice_tokens": slice_tokens,
            "patch_tokens": patch_tokens,
            "lesion_token": lesion_token,
            "slice_weights": slice_weights,
            "depth_pred": depth_pred,
            "patch_grid_tokens": P,
        }


def infer_backbone_native_img_size_from_checkpoint(ckpt_path: Path, patch_size: int = 14) -> int | None:
    """Infer native DINOv2 image size from teacher.backbone.pos_embed.

    DINOv2 ViT position embedding length is normally:
      1 + (H / patch_size) * (W / patch_size)

    For example:
      pos_embed length 1370 -> 1 + 37*37 -> native image size 37*14 = 518.
      pos_embed length 577  -> 1 + 24*24 -> native image size 24*14 = 336.
    """
    payload = torch.load(str(ckpt_path), map_location="cpu")
    state = payload.get("teacher", payload)
    pos = state.get("backbone.pos_embed", None)
    if pos is None:
        return None
    n = int(pos.shape[1])
    n_patch = n - 1
    grid = int(round(math.sqrt(n_patch)))
    if grid * grid != n_patch:
        return None
    return int(grid * patch_size)


def load_teacher_checkpoint_payload(ckpt_path: Path, device: torch.device):
    payload = torch.load(str(ckpt_path), map_location=device)
    if "teacher" not in payload:
        raise KeyError(f"'teacher' not found in checkpoint: {ckpt_path}")
    return payload


def load_teacher(model: nn.Module, ckpt_path: Path, device: torch.device):
    payload = torch.load(str(ckpt_path), map_location=device)
    if "teacher" not in payload:
        raise KeyError(f"'teacher' not found in checkpoint: {ckpt_path}")
    missing, unexpected = model.load_state_dict(payload["teacher"], strict=True)
    print(f"[OK] loaded teacher checkpoint: {ckpt_path}")
    print(f"[OK] missing={len(missing)} unexpected={len(unexpected)} epoch={payload.get('epoch','NA')}")
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--volume-manifest-csv", required=True)
    p.add_argument("--cv-manifest-csv", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--checkpoint-pt", required=True)
    p.add_argument("--dinov2-repo-dir", required=True)
    p.add_argument("--backbone-name", default="dinov2_vitb14_reg")
    p.add_argument("--base-resize", type=int, default=336)
    p.add_argument("--backbone-native-img-size", default="auto", help="DINOv2 native pos_embed image size. Use auto to infer from checkpoint, e.g. 518 for pos_embed length 1370.")
    p.add_argument("--bag-size", type=int, default=8)
    p.add_argument("--eval-chunk-size", type=int, default=4)
    p.add_argument("--clip-percentiles", default="1,99")
    p.add_argument("--min-nonzero-pixels-per-slice", type=int, default=16)
    p.add_argument("--bbox-margin", type=int, default=4)
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--mask-axis-order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--device", default="cuda")
    p.add_argument("--use-amp", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-existing", action="store_true", help="Resume export by skipping valid existing per-patient feature NPZ files.")
    p.add_argument("--feature-dtype", choices=["float32", "float16"], default="float16", help="Storage dtype for exported DINO tokens. float16 greatly reduces disk use; trainer casts back to float32.")
    p.add_argument("--manifest-every", type=int, default=10, help="Write feature_manifest.csv every N patients so progress is preserved if disk fills or run is interrupted.")
    args = p.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    pcts = tuple(float(x) for x in args.clip_percentiles.split(","))
    out_dir = Path(args.out_dir)
    feat_dir = out_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    cfg = DinoExportConfig(
        dinov2_repo_dir=args.dinov2_repo_dir,
        backbone_name=args.backbone_name,
        checkpoint_pt=args.checkpoint_pt,
        base_resize=args.base_resize,
        backbone_native_img_size=0,
        bag_size_eval=args.bag_size,
        clip_percentiles=pcts,
        min_nonzero_pixels_per_slice=args.min_nonzero_pixels_per_slice,
        eval_chunk_size=args.eval_chunk_size,
        use_amp=args.use_amp,
    )

    # IMPORTANT:
    # The checkpoint was trained with a DINOv2 backbone native positional grid that
    # can differ from the inference transform size. In the provided notebook,
    # base_resize=336 but backbone_native_img_size=518. The checkpoint therefore has
    # backbone.pos_embed length 1370 = 1 + 37*37, while a model built with img_size=336
    # has length 577 = 1 + 24*24 and fails to load. Build the backbone at the native
    # checkpoint size, but keep --base-resize for the actual input transform.
    if str(args.backbone_native_img_size).lower() == "auto":
        inferred = infer_backbone_native_img_size_from_checkpoint(Path(args.checkpoint_pt), patch_size=14)
        if inferred is None:
            model_img_size = 518
            print("[WARN] Could not infer native image size from checkpoint; using 518.", flush=True)
        else:
            model_img_size = inferred
            print(f"[OK] inferred DINOv2 native image size from checkpoint: {model_img_size}", flush=True)
    else:
        model_img_size = int(args.backbone_native_img_size)
        print(f"[OK] using user-specified DINOv2 native image size: {model_img_size}", flush=True)

    cfg.backbone_native_img_size = int(model_img_size)
    backbone, embed_dim = build_dinov2_backbone(cfg, img_size=model_img_size)
    model = LesionPatchDepthSSLWrapper(backbone, embed_dim, cfg).to(device)
    model.eval()
    payload = load_teacher(model, Path(args.checkpoint_pt), device)
    transform = build_eval_transform(cfg)
    save_dtype = np.float16 if args.feature_dtype == "float16" else np.float32
    print(f"[INFO] exporting DINO feature dtype: {args.feature_dtype}", flush=True)

    manifest = read_csv_robust(args.volume_manifest_csv)
    manifest = manifest.loc[:, ~manifest.columns.duplicated()].copy()
    manifest["patient_id"] = manifest["patient_id"].astype(str).str.strip()
    if "status" in manifest.columns:
        manifest = manifest[manifest["status"].astype(str).eq("ok")].copy()
    manifest = manifest.drop_duplicates("patient_id", keep="first").reset_index(drop=True)
    if args.limit > 0:
        manifest = manifest.head(args.limit).copy()

    cv_map = {}
    if args.cv_manifest_csv:
        cv = read_csv_robust(args.cv_manifest_csv)
        pid_col = "patient_id" if "patient_id" in cv.columns else "pid" if "pid" in cv.columns else None
        if pid_col and "fold" in cv.columns:
            for _, r in cv.iterrows():
                cv_map[str(r[pid_col]).strip()] = {"fold": r.get("fold", ""), "split": r.get("split", "")}

    amp_enabled = bool(args.use_amp and torch.cuda.is_available())
    autocast = torch.cuda.amp.autocast if amp_enabled else torch.cpu.amp.autocast

    rows = []
    for i, r in manifest.iterrows():
        pid = str(r["patient_id"]).strip()
        outfile = feat_dir / f"{safe_id(pid)}.npz"
        try:
            if args.skip_existing and outfile.exists():
                try:
                    zold = np.load(outfile, allow_pickle=True)
                    patch_old = zold["patch_tokens"]
                    active_old = zold["active_mask"] if "active_mask" in zold.files else np.ones(patch_old.shape[:2], dtype=np.uint8)
                    cv_meta = cv_map.get(pid, {})
                    rows.append({
                        "patient_id": pid,
                        "status": "ok",
                        "feature_npz": str(outfile),
                        "embed_dim": int(patch_old.shape[-1]),
                        "n_slices": int(patch_old.shape[0]),
                        "patch_tokens_per_slice": int(patch_old.shape[1]),
                        "n_tokens": int(patch_old.shape[0] * patch_old.shape[1]),
                        "n_active_tokens": int(np.asarray(active_old).sum()),
                        "fold": cv_meta.get("fold", ""),
                        "split": cv_meta.get("split", ""),
                        "pet_path": str(r.get("pet_path", "")),
                        "seg_path": str(r.get("seg_path", "")),
                        "resumed_from_existing": True,
                    })
                    print(f"[SKIP] {i+1}/{len(manifest)} {pid}: existing valid feature cache", flush=True)
                    if args.manifest_every > 0 and len(rows) % args.manifest_every == 0:
                        pd.DataFrame(rows).to_csv(out_dir / "feature_manifest.csv", index=False)
                    continue
                except Exception as exc:
                    print(f"[WARN] Existing cache is unreadable for {pid}; regenerating: {type(exc).__name__}: {exc}", flush=True)

            pet = load_nifti(Path(str(r["pet_path"])))
            seg = load_nifti(Path(str(r["seg_path"])))
            z0 = max(0, int(r["z_min"]) - args.bbox_margin)
            z1 = int(r["z_max"]) + args.bbox_margin
            y0 = max(0, int(r["y_min"]) - args.bbox_margin)
            y1 = int(r["y_max"]) + args.bbox_margin
            x0 = max(0, int(r["x_min"]) - args.bbox_margin)
            x1 = int(r["x_max"]) + args.bbox_margin
            sl = zyx_to_array_slices(z0, z1, y0, y1, x0, x1, args.mask_axis_order)
            pet_c = pet[sl]
            mask_c = (seg[sl] == args.tumour_label).astype(np.uint8)

            # Convert crop to image-like y,x,z for 2.5D DINO input.
            if args.mask_axis_order == "zyx":
                pet_yxz = np.transpose(pet_c, (1, 2, 0))
                mask_yxz = np.transpose(mask_c, (1, 2, 0))
            else:
                pet_yxz = np.transpose(pet_c, (1, 0, 2))
                mask_yxz = np.transpose(mask_c, (1, 0, 2))

            pet_u8 = lesion_percentile_normalize(pet_yxz, mask_yxz, *cfg.clip_percentiles)
            valid = get_valid_slices(mask_yxz, pet_u8, cfg.min_nonzero_pixels_per_slice)
            centers = choose_centers(valid, cfg.bag_size_eval)
            zmin, zmax = min(valid), max(valid)
            zrange = max(zmax - zmin, 1)
            z_norm = np.asarray([(c - zmin) / zrange for c in centers], dtype=np.float32)

            bag_tensors = []
            active_masks = []
            for c in centers:
                trip = make_triplet(pet_u8, c)
                img = Image.fromarray(trip).convert("RGB")
                bag_tensors.append(transform(img))
                # use union of central +/-1 tumour masks for patch activity
                zlo = max(c - 1, 0)
                zhi = min(c + 1, mask_yxz.shape[2] - 1)
                mask2d = np.any(mask_yxz[:, :, zlo:zhi + 1] > 0, axis=2)
                active_masks.append(resize_mask_to_model(mask2d, cfg))

            bag = torch.stack(bag_tensors, dim=0)[None].to(device)
            with torch.no_grad():
                if amp_enabled:
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        out = model.forward_bag_features(bag)
                else:
                    out = model.forward_bag_features(bag)

            patch_tokens = F.normalize(out["patch_tokens"][0], dim=-1).float().cpu().numpy()  # S,P,D
            slice_tokens = F.normalize(out["slice_tokens"][0], dim=-1).float().cpu().numpy()
            lesion_token = F.normalize(out["lesion_token"][0], dim=-1).float().cpu().numpy()
            slice_weights = out["slice_weights"][0].float().cpu().numpy()
            depth_pred = out["depth_pred"][0].float().cpu().numpy()

            S, P, D = patch_tokens.shape
            grid = int(round(math.sqrt(P)))
            if grid * grid != P:
                raise RuntimeError(f"Patch token count is not square: P={P}")

            active = []
            for mt in active_masks:
                active.append(patch_active_from_mask(mt, grid, grid))
            active = np.stack(active, axis=0)  # S,P

            rr, cc = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
            token_slice = np.repeat(np.arange(S), P)
            token_row = np.tile(rr.reshape(-1), S)
            token_col = np.tile(cc.reshape(-1), S)
            token_z_center = np.repeat(np.asarray(centers), P)
            token_z_norm = np.repeat(z_norm, P)

            np.savez_compressed(
                outfile,
                patient_id=np.asarray(pid),
                patch_tokens=patch_tokens.astype(save_dtype),
                slice_tokens=slice_tokens.astype(save_dtype),
                lesion_token=lesion_token.astype(save_dtype),
                active_mask=active.astype(np.uint8),
                centers=np.asarray(centers, dtype=np.int32),
                z_norm=z_norm.astype(np.float32),
                slice_weights=slice_weights.astype(np.float32),
                depth_pred=depth_pred.astype(np.float32),
                token_slice=token_slice.astype(np.int32),
                token_row=token_row.astype(np.int32),
                token_col=token_col.astype(np.int32),
                token_z_center=token_z_center.astype(np.int32),
                token_z_norm=token_z_norm.astype(np.float32),
                crop_bbox_zyx=np.asarray([z0, z1, y0, y1, x0, x1], dtype=np.int32),
                patch_grid=np.asarray([grid, grid], dtype=np.int32),
                embed_dim=np.asarray(D, dtype=np.int32),
            )
            cv_meta = cv_map.get(pid, {})
            rows.append({
                "patient_id": pid,
                "status": "ok",
                "feature_npz": str(outfile),
                "embed_dim": D,
                "n_slices": S,
                "patch_tokens_per_slice": P,
                "n_tokens": int(S * P),
                "n_active_tokens": int(active.sum()),
                "feature_dtype": args.feature_dtype,
                "fold": cv_meta.get("fold", ""),
                "split": cv_meta.get("split", ""),
                "pet_path": str(r["pet_path"]),
                "seg_path": str(r["seg_path"]),
            })
            print(f"[OK] {i+1}/{len(manifest)} {pid}: tokens={S*P}, active={int(active.sum())}", flush=True)
        except Exception as exc:
            rows.append({"patient_id": pid, "status": f"failed:{type(exc).__name__}:{exc}", "feature_npz": ""})
            print(f"[FAIL] {pid}: {type(exc).__name__}: {exc}", flush=True)

        if args.manifest_every > 0 and len(rows) % args.manifest_every == 0:
            pd.DataFrame(rows).to_csv(out_dir / "feature_manifest.csv", index=False)

    pd.DataFrame(rows).to_csv(out_dir / "feature_manifest.csv", index=False)
    meta = {
        "checkpoint_pt": str(args.checkpoint_pt),
        "dinov2_repo_dir": str(args.dinov2_repo_dir),
        "backbone_name": args.backbone_name,
        "base_resize": args.base_resize,
        "backbone_native_img_size": int(model_img_size),
        "feature_dtype": args.feature_dtype,
        "bag_size": args.bag_size,
        "embed_dim": int(embed_dim),
        "model_img_size": int(model_img_size),
        "source_volume_manifest_csv": str(args.volume_manifest_csv),
        "cv_manifest_csv": str(args.cv_manifest_csv),
    }
    (out_dir / "dinov2_export_config.json").write_text(json.dumps(meta, indent=2))
    print(f"[OK] feature manifest written: {out_dir / 'feature_manifest.csv'}")


if __name__ == "__main__":
    main()
