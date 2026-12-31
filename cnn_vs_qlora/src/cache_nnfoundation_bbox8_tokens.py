#!/usr/bin/env python3
"""Cache local nnFoundation bbox+8 tokens for nnFoundation-HVox.

The complete bbox+8 PET crop is passed through the frozen official encoder.
Only tokens whose receptive patch overlaps tumour are stored, but the tokens
retain bbox-context information because selection happens *after* the global
transformer forward pass.  Outer-fold labels are never read by this program.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("nnfoundation_pet_source", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def crop(row, target_shape, margin, source):
    import nibabel as nib
    import torch

    pet = np.asarray(nib.load(str(row.pet_path)).dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(str(row.seg_path)).dataobj)
    if pet.shape != seg.shape or pet.ndim != 3:
        raise ValueError(f"PET/SEG mismatch {pet.shape}/{seg.shape}")
    z0, z1 = max(0, int(float(row.z_min)) - margin), int(float(row.z_max)) + margin + 1
    y0, y1 = max(0, int(float(row.y_min)) - margin), int(float(row.y_max)) + margin + 1
    x0, x1 = max(0, int(float(row.x_min)) - margin), int(float(row.x_max)) + margin + 1
    order = str(row.mask_axis_order).lower()
    if order == "zyx":
        z1, y1, x1 = min(pet.shape[0], z1), min(pet.shape[1], y1), min(pet.shape[2], x1)
        sl = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    elif order == "xyz":
        x1, y1, z1 = min(pet.shape[0], x1), min(pet.shape[1], y1), min(pet.shape[2], z1)
        sl = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
    else:
        raise ValueError(f"unknown mask_axis_order={order}")
    image = pet[sl]
    tumour = (seg[sl] == int(float(row.tumour_label))).astype(np.float32)
    if not tumour.any():
        raise ValueError("bbox crop has no tumour")
    finite = np.isfinite(image)
    mean = float(image[finite].mean(dtype=np.float64))
    std = float(image[finite].std(dtype=np.float64))
    if not np.isfinite(std) or std <= 1e-8:
        raise ValueError(f"invalid PET std={std}")
    norm = np.zeros_like(image, dtype=np.float32)
    norm[finite] = (image[finite] - mean) / std
    norm, valid = source.center_crop_or_pad(norm, target_shape)
    tumour, _ = source.center_crop_or_pad(tumour, target_shape)
    return (torch.from_numpy(norm[None, None]),
            torch.from_numpy(valid[None, None].astype(np.float32)),
            torch.from_numpy((tumour > 0)[None, None].astype(np.float32)),
            {"crop_shape": "x".join(map(str, image.shape)),
             "bbox_with_margin": f"{z0}:{z1}|{y0}:{y1}|{x0}:{x1}",
             "tumour_voxels": int(tumour.sum()), "crop_mean": mean, "crop_std": std})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume-manifest", required=True, type=Path)
    parser.add_argument("--fold-dir", required=True, type=Path)
    parser.add_argument("--source-encoder-script", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--max-patients", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    source = load_module(args.source_encoder_script)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, plan, dtype = source.build_encoder(args.checkpoint, device)
    shape = tuple(int(x) for x in plan["recommended_downstream_patchsize"])
    manifest = pd.read_csv(args.volume_manifest, dtype=str)
    manifest = manifest[manifest.status.eq("ok")].drop_duplicates("patient_id")
    manifest["patient_id"] = manifest.patient_id.str.strip()
    expected = pd.read_csv(args.fold_dir / "fold_1.csv", dtype=str).patient_id.str.strip().tolist()
    rows = manifest.set_index("patient_id", drop=False)
    if set(expected) - set(rows.index):
        raise SystemExit(f"manifest missing {sorted(set(expected)-set(rows.index))}")
    if args.max_patients:
        expected = expected[:args.max_patients]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audits = []
    for index, patient_id in enumerate(expected, 1):
        target = args.output_dir / f"{patient_id}.npz"
        if target.exists() and not args.force:
            with np.load(target) as cached:
                audits.append({"patient_id": patient_id, "status": "reused",
                               "tumour_tokens": int(cached["tokens"].shape[0])})
            continue
        row = rows.loc[patient_id]
        image, valid, tumour, audit = crop(row, shape, args.margin, source)
        image = image.to(device=device, dtype=dtype)
        valid = valid.to(device=device, dtype=torch.float32)
        tumour = tumour.to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            tokens = model.encode_tokens(image, keep_indices=None).float()
            valid_patch = F.max_pool3d(valid, model.patch_size, model.patch_size).flatten(1) > 0
            tumour_patch = F.max_pool3d(tumour, model.patch_size, model.patch_size).flatten(1) > 0
            active = valid_patch & tumour_patch
            if not active.any():
                raise ValueError(f"{patient_id}: no tumour-overlap tokens")
            global_embedding = (tokens * valid_patch[..., None]).sum(1) / valid_patch.sum(1, keepdim=True)
            selected = tokens[0, active[0]]
            indices = torch.where(active[0])[0]
            grid = tuple(s // p for s, p in zip(shape, model.patch_size))
            z = indices // (grid[1] * grid[2])
            y = (indices // grid[2]) % grid[1]
            x = indices % grid[2]
            coords = torch.stack([z, y, x], dim=1)
        np.savez_compressed(target, patient_id=np.asarray(patient_id),
                            tokens=selected.cpu().numpy().astype(np.float16),
                            coordinates_zyx=coords.cpu().numpy().astype(np.int16),
                            global_embedding=global_embedding[0].cpu().numpy().astype(np.float32),
                            token_grid=np.asarray(grid, dtype=np.int16),
                            patch_size=np.asarray(model.patch_size, dtype=np.int16))
        audits.append({"patient_id": patient_id, "status": "written",
                       "tumour_tokens": int(selected.shape[0]),
                       "valid_tokens": int(valid_patch.sum()), **audit})
        print(f"[tokens] {index}/{len(expected)} {patient_id}: {selected.shape[0]}", flush=True)
        del image, valid, tumour, tokens, selected
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(audits).to_csv(args.output_dir / "token_cache_audit.csv", index=False)
    protocol = {"model": "MIC-DKFZ/nnFoundationViT", "architecture": "PrimusX",
                "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
                "encoder_source": str(args.source_encoder_script),
                "input": "original PET tumour bbox+8, surrounding PET retained",
                "normalization": "per-crop z-score", "input_shape": list(shape),
                "local_token_policy": "select tumour-overlap tokens after full contextual forward",
                "encoder_frozen": True, "clinical_labels_read": False,
                "outer_test_used_for_fit": False, "seed": args.seed}
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
