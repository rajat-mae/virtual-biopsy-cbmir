#!/usr/bin/env python3
"""Extract PET patient embeddings using zero-shot 2-D feature backbones.

This is a PET-adapted comparator protocol: each 3-D PET lesion is converted to
three orthogonal maximum-intensity projections (MIPs) used as RGB channels.
The protocol makes off-the-shelf 2-D CBMIR feature extractors executable on PET;
it is not claimed to reproduce their original non-PET datasets.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust


def robust_scale(vol: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    values = vol[mask > 0] if mask is not None and np.any(mask > 0) else vol[np.isfinite(vol) & (vol != 0)]
    if values.size == 0:
        values = vol[np.isfinite(vol)]
    lo, hi = np.percentile(values, [1, 99]) if values.size else (0.0, 1.0)
    if hi <= lo:
        return np.zeros_like(vol, dtype=np.float32)
    return np.clip((vol - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def pet_triptych(vol: np.ndarray, mask: np.ndarray | None, image_size: int):
    import torch
    import torch.nn.functional as F
    if mask is not None:
        vol = vol * (mask > 0)
    v = robust_scale(vol, mask)
    views = [np.max(v, axis=0), np.max(v, axis=1), np.max(v, axis=2)]
    channels = []
    for view in views:
        t = torch.from_numpy(view).float()[None, None, ...]
        t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)[0, 0]
        channels.append(t)
    return torch.stack(channels, dim=0)


def build_model(name: str, device):
    import torch
    import torch.nn as nn
    from torchvision import models
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=weights); model.fc = nn.Identity(); size = 224; norm = weights.transforms()
    elif name == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT
        model = models.densenet121(weights=weights); model.classifier = nn.Identity(); size = 224; norm = weights.transforms()
    elif name == "efficientnet_v2_m":
        weights = models.EfficientNet_V2_M_Weights.DEFAULT
        model = models.efficientnet_v2_m(weights=weights); model.classifier = nn.Identity(); size = 480; norm = weights.transforms()
    elif name == "vit_b_16":
        weights = models.ViT_B_16_Weights.DEFAULT
        model = models.vit_b_16(weights=weights); model.heads = nn.Identity(); size = 224; norm = weights.transforms()
    elif name == "dinov2_vits14":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        size = 224
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        norm = lambda x: (x - mean) / std
    else:
        raise ValueError(f"Unknown model {name}")
    return model.eval().to(device), size, norm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest_csv", required=True, help="CSV columns: patient_id, pet_path and optionally mask_path.")
    ap.add_argument("--model", choices=["resnet50", "densenet121", "efficientnet_v2_m", "vit_b_16", "dinov2_vits14"], required=True)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--mask_label", type=int, default=None, help="Optional label value to isolate in a multi-label segmentation, e.g. 1 for lesion ROI. If omitted, all non-zero voxels are used.")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()
    import nibabel as nib
    import torch
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    manifest = read_csv_robust(args.manifest_csv)
    for c in ["patient_id", "pet_path"]:
        if c not in manifest.columns:
            raise SystemExit(f"Manifest missing required column: {c}")
    model, image_size, transform = build_model(args.model, device)
    pids, vectors, skipped = [], [], []
    with torch.inference_mode():
        for _, row in manifest.iterrows():
            pid = str(row["patient_id"]); pet_path = Path(str(row["pet_path"]))
            if not pet_path.exists():
                skipped.append({"patient_id": pid, "reason": "missing PET", "path": str(pet_path)}); continue
            vol = np.asarray(nib.load(str(pet_path)).get_fdata(), dtype=np.float32)
            mask = None
            if "mask_path" in manifest.columns and pd.notna(row.get("mask_path", None)):
                mask_path = Path(str(row["mask_path"]))
                if mask_path.exists():
                    raw_mask = np.rint(np.asarray(nib.load(str(mask_path)).get_fdata())).astype(np.int16)
                    mask = (raw_mask == args.mask_label) if args.mask_label is not None else (raw_mask > 0)
                    if not np.any(mask):
                        skipped.append({"patient_id": pid, "reason": "empty selected mask", "path": str(mask_path), "mask_label": args.mask_label}); continue
            x = pet_triptych(vol, mask, image_size)
            x = transform(x).unsqueeze(0).to(device)
            z = model(x)
            if isinstance(z, dict):
                z = z.get("x_norm_clstoken", next(iter(z.values())))
            vectors.append(z.detach().cpu().numpy().reshape(-1).astype(np.float32)); pids.append(pid)
    if not vectors:
        raise SystemExit("No PET images processed.")
    out = Path(args.out_npz); out.parent.mkdir(parents=True, exist_ok=True)
    protocol = "PET orthogonal MIP triptych; robust ROI p1-p99 scaling; zero-shot feature extraction" + (f"; mask_label={args.mask_label}" if args.mask_label is not None else "; mask=all_nonzero")
    np.savez_compressed(out, pids=np.asarray(pids, dtype=str), embeddings=np.stack(vectors), protocol=np.asarray(protocol), backbone=np.asarray(args.model), mask_label=np.asarray(args.mask_label if args.mask_label is not None else -1))
    out.with_suffix(".audit.json").write_text(json.dumps({"method": args.model, "n_processed": len(pids), "n_skipped": len(skipped), "skipped": skipped, "mask_label": args.mask_label, "warning": "PET-adapted off-the-shelf 2-D protocol; not an exact reproduction on the original literature datasets."}, indent=2), encoding="utf-8")
    print(f"[OK] {args.model}: {len(pids)} PET embeddings -> {out}")

if __name__ == "__main__":
    main()
