#!/usr/bin/env python3
"""Extract frozen PrimusX embeddings from original PET tumour bbox+8 context."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_source_module(path: Path):
    spec = importlib.util.spec_from_file_location("nnfoundation_pet_source", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load encoder source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def crop_original_pet(row, target_shape, margin, tumour_label, axis_order, source):
    import nibabel as nib
    import torch

    pet = np.asarray(nib.load(str(row.pet_path)).dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(str(row.seg_path)).dataobj)
    if pet.ndim != 3 or seg.ndim != 3 or pet.shape != seg.shape:
        raise ValueError(f"PET/SEG shape mismatch: {pet.shape} / {seg.shape}")
    z0, z1 = max(0, int(float(row.z_min))-margin), int(float(row.z_max))+margin+1
    y0, y1 = max(0, int(float(row.y_min))-margin), int(float(row.y_max))+margin+1
    x0, x1 = max(0, int(float(row.x_min))-margin), int(float(row.x_max))+margin+1
    if axis_order == "zyx":
        z1, y1, x1 = min(pet.shape[0],z1), min(pet.shape[1],y1), min(pet.shape[2],x1)
        slices = (slice(z0,z1), slice(y0,y1), slice(x0,x1))
    elif axis_order == "xyz":
        x1, y1, z1 = min(pet.shape[0],x1), min(pet.shape[1],y1), min(pet.shape[2],z1)
        slices = (slice(x0,x1), slice(y0,y1), slice(z0,z1))
    else:
        raise ValueError(f"Unsupported mask_axis_order: {axis_order}")
    crop = pet[slices]
    seg_crop = seg[slices]
    tumour_voxels = int(np.sum(seg_crop == tumour_label))
    if crop.size == 0 or tumour_voxels == 0:
        raise ValueError(f"Empty crop or no tumour: crop={crop.shape}, tumour_voxels={tumour_voxels}")
    finite = np.isfinite(crop)
    if not finite.any(): raise ValueError("Crop has no finite PET voxels")
    mean = float(crop[finite].mean(dtype=np.float64)); std = float(crop[finite].std(dtype=np.float64))
    if not np.isfinite(std) or std <= 1e-8: raise ValueError(f"PET std too small: {std}")
    normalized = np.zeros_like(crop, dtype=np.float32)
    normalized[finite] = (crop[finite] - mean) / std
    normalized, valid = source.center_crop_or_pad(normalized, target_shape)
    image = torch.from_numpy(normalized[None,None])
    valid_tensor = torch.from_numpy(valid[None,None].astype(np.float32, copy=False))
    audit = {"original_shape": "x".join(map(str,pet.shape)), "crop_shape": "x".join(map(str,crop.shape)),
             "bbox_with_margin": f"{z0}:{z1}|{y0}:{y1}|{x0}:{x1}", "tumour_voxels_in_crop": tumour_voxels,
             "crop_mean": mean, "crop_std": std}
    return image, valid_tensor, audit


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--max-patients", type=int, default=None)
    args = p.parse_args()

    import torch
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    study, conf = cfg["study"], cfg["nnfoundation_bbox8"]
    root = Path(study["project_root"]); checkpoint = Path(conf["checkpoint"])
    source_path = Path(conf["source_encoder_script"])
    if not checkpoint.is_file(): raise SystemExit(f"Checkpoint missing: {checkpoint}")
    if not source_path.is_file(): raise SystemExit(f"Encoder source missing: {source_path}")
    source = load_source_module(source_path)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, plan, dtype = source.build_encoder(checkpoint, device)
    target_shape = tuple(map(int, conf["input_shape"]))
    if tuple(plan["recommended_downstream_patchsize"]) != target_shape:
        raise SystemExit("Configured input shape differs from checkpoint recommendation")

    volume_manifest = pd.read_csv(root / study["volume_manifest_csv"], dtype=str)
    volume_manifest = volume_manifest[volume_manifest["status"].eq("ok")].drop_duplicates("patient_id")
    rows = {r.patient_id: r for r in volume_manifest.itertuples(index=False)}
    fold_ids = {}
    for fold in range(1, int(study["expected_folds"])+1):
        f = pd.read_csv(root / study["fold_dir"] / f"fold_{fold}.csv", dtype=str)
        fold_ids[fold] = f["patient_id"].astype(str).str.strip().tolist()
    ids = fold_ids[1]
    for fold in fold_ids:
        if set(fold_ids[fold]) != set(ids): raise SystemExit(f"Fold {fold} patient set differs")
    missing = [pid for pid in ids if pid not in rows]
    if missing: raise SystemExit(f"Volume manifest missing locked patients: {missing}")
    if args.max_patients is not None: ids = ids[:args.max_patients]

    vectors, audits = [], []
    for i,pid in enumerate(ids,1):
        row = rows[pid]
        image, valid, audit = crop_original_pet(row, target_shape, int(conf["bbox_margin"]),
                                                int(conf["tumour_label"]), str(conf["mask_axis_order"]), source)
        vector, valid_patches, sampled_patches = source.extract_patient_embedding(
            model=model, image=image, valid_voxels=valid, patient_id=pid, device=device, dtype=dtype,
            mask_ratio=float(conf["mask_ratio"]), views=int(conf["views"]),
            base_seed=int(cfg["analysis"]["seed"]), l2_normalize=False)
        if not np.isfinite(vector).all() or vector.shape != (1056,):
            raise SystemExit(f"Invalid embedding for {pid}: {vector.shape}")
        vectors.append(vector.astype(np.float32)); audits.append({"patient_id":pid,"pet_path":row.pet_path,
            "seg_path":row.seg_path,"status":"PASS","valid_patch_count":valid_patches,
            "sampled_patch_count":sampled_patches,**audit})
        print(f"[bbox+8 nnFoundation] {i}/{len(ids)} {pid}",flush=True)
    embeddings=np.stack(vectors); output_root=args.output_root or root/conf["output_root"]
    output_root.mkdir(parents=True,exist_ok=True); pd.DataFrame(audits).to_csv(output_root/"bbox8_input_audit.csv",index=False)
    if args.max_patients is not None:
        np.savez_compressed(output_root/"smoke_embeddings.npz",pids=np.asarray(ids),embeddings=embeddings)
        print(f"[smoke] wrote {output_root/'smoke_embeddings.npz'} {embeddings.shape}"); return 0

    by_id={pid:embeddings[i] for i,pid in enumerate(ids)}; checkpoint_hash=sha256(checkpoint)
    for fold,ordered_ids in fold_ids.items():
        out=output_root/f"fold_{fold}"; out.mkdir(parents=True,exist_ok=True)
        ordered=np.stack([by_id[pid] for pid in ordered_ids])
        np.savez_compressed(out/"embeddings.npz",pids=np.asarray(ordered_ids),embeddings=ordered)
        (out/"protocol.json").write_text(json.dumps({"study":study["id"],"fold":fold,
            "model":"MIC-DKFZ/nnFoundationViT","architecture":"PrimusX","pretrained":True,"frozen":True,
            "input_mode":"original_pet_seg_tumour_bbox_plus_8","bbox_margin":int(conf["bbox_margin"]),
            "pet_outside_tumour_retained":True,"mask_applied_to_pet":False,"mask_axis_order":conf["mask_axis_order"],
            "normalization":"per-crop Z-score","spatial_operation":"center crop/pad 192^3; no resampling",
            "pooling":"mean over valid patch tokens","mask_ratio":float(conf["mask_ratio"]),
            "embedding_dim":1056,"checkpoint":str(checkpoint),"checkpoint_sha256":checkpoint_hash,
            "encoder_source":str(source_path),"encoder_source_sha256":sha256(source_path),
            "fit_patients":[],"test_patients_used_for_fit":False},indent=2)+"\n",encoding="utf-8")
        print(f"[fold {fold}] wrote {ordered.shape} -> {out/'embeddings.npz'}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
