#!/usr/bin/env python3
"""Extract frozen CONCH embeddings for PET pseudo-RGB or H&E tile images.

B4a uses CONCH as a frozen pathology-derived image embedding anchor. CONCH
weights are not bundled with this repository. Use the same model, checkpoint,
``proj_contrast`` and normalisation settings for PET and H&E inputs.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from PIL import Image
from vb_agent.io_utils import read_csv_robust


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest_csv", required=True, help="CSV columns: patient_id,image_path; PET may include z,y,x,region.")
    ap.add_argument("--out_json_dir", required=True)
    ap.add_argument("--checkpoint_path", default=None, help="Local authorised CONCH checkpoint path.")
    ap.add_argument("--hf_model", default=None, help="Authorised Hugging Face model reference, e.g. hf_hub:MahmoodLab/conch.")
    ap.add_argument("--hf_token_env", default="HF_TOKEN")
    ap.add_argument("--proj_contrast", action="store_true", default=False)
    ap.add_argument("--normalize", action="store_true", default=False)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--input_modality", choices=["PET_pseudoRGB", "H&E"], required=True)
    args = ap.parse_args()

    try:
        from conch.open_clip_custom import create_model_from_pretrained
    except ImportError as exc:
        raise SystemExit(
            "CONCH is not installed. Install the official mahmoodlab/CONCH package in the active environment."
        ) from exc
    if not args.checkpoint_path and not args.hf_model:
        raise SystemExit("Supply --checkpoint_path or --hf_model for authorised CONCH loading.")
    if args.checkpoint_path and args.hf_model:
        raise SystemExit("Supply only one of --checkpoint_path and --hf_model.")

    if args.checkpoint_path:
        model, preprocess = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=args.checkpoint_path)
        weight_source = "local_checkpoint"
    else:
        token = os.environ.get(args.hf_token_env, "")
        if not token:
            raise SystemExit(f"Missing Hugging Face token in environment variable {args.hf_token_env}.")
        model, preprocess = create_model_from_pretrained("conch_ViT-B-16", args.hf_model, hf_auth_token=token)
        weight_source = "huggingface_authorised"

    device = torch.device(args.device)
    model.to(device).eval()
    table = read_csv_robust(args.manifest_csv)
    required = {"patient_id", "image_path"}
    missing = required - set(table.columns)
    if missing:
        raise SystemExit(f"Manifest missing columns: {sorted(missing)}.")
    table["patient_id"] = table["patient_id"].astype(str)
    out = Path(args.out_json_dir)
    out.mkdir(parents=True, exist_ok=True)
    preserve = [c for c in ["region", "assignment_mode", "tumour_overlap", "clean_normal_overlap", "label"] if c in table.columns]

    dimension = None
    for pid, group in table.groupby("patient_id", sort=False):
        records: list[dict] = []
        rows = list(group.itertuples(index=False))
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            images = torch.stack([
                preprocess(Image.open(getattr(row, "image_path")).convert("RGB")) for row in batch
            ]).to(device)
            with torch.inference_mode():
                features = model.encode_image(
                    images, proj_contrast=bool(args.proj_contrast), normalize=bool(args.normalize)
                ).cpu().numpy().astype(np.float32)
            dimension = int(features.shape[1])
            for row, feature in zip(batch, features):
                rec = {"embedding": feature.tolist(), "image_path": str(getattr(row, "image_path"))}
                if all(hasattr(row, key) for key in ("z", "y", "x")):
                    rec["coord"] = [int(row.z), int(row.y), int(row.x)]
                for col in preserve:
                    rec[col] = str(getattr(row, col)) if col in {"region", "assignment_mode", "label"} else float(getattr(row, col))
                records.append(rec)
        (out / f"{pid}_tile_embeddings.json").write_text(json.dumps(records), encoding="utf-8")

    metadata = {
        "encoder": "CONCH conch_ViT-B-16",
        "input_modality": args.input_modality,
        "weights_supplied_by_user": True,
        "weight_source": weight_source,
        "proj_contrast": bool(args.proj_contrast),
        "normalize": bool(args.normalize),
        "embedding_dimension": dimension,
        "manifest": str(args.manifest_csv),
        "encoder_trainable_in_b4a": False,
        "note": (
            "PET and H&E inputs used together in B4a must share this extraction mode. "
            "CONCH is a pathology foundation model; PET transfer is experimental."
        ),
    }
    (out / "conch_embedding_extraction_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[OK] Extracted frozen CONCH embeddings for {table['patient_id'].nunique()} patients into {out}.")


if __name__ == "__main__":
    main()
