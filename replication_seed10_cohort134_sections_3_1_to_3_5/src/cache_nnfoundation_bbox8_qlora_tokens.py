#!/usr/bin/env python3
"""Export fold-specific nnFoundation bbox+8 tokens from a fitted QLoRA adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cache_nnfoundation_bbox8_tokens import crop
from train_nnfoundation_bbox8_qlora import build_qlora_encoder, load_source, selected_token_indices


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load_adapter(model, adapter_dir: Path) -> None:
    from peft import set_peft_model_state_dict
    safetensor = adapter_dir / "adapter_model.safetensors"
    binary = adapter_dir / "adapter_model.bin"
    if safetensor.exists():
        from safetensors.torch import load_file
        state = load_file(str(safetensor), device="cpu")
    elif binary.exists():
        import torch
        state = torch.load(binary, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No PEFT adapter weights in {adapter_dir}")
    result = set_peft_model_state_dict(model, state)
    missing = list(getattr(result, "missing_keys", []))
    unexpected = list(getattr(result, "unexpected_keys", []))
    if unexpected:
        raise RuntimeError(f"Unexpected adapter keys: {unexpected[:8]}")
    # Missing keys from the frozen base are expected; missing LoRA keys are not.
    bad = [key for key in missing if "lora_" in key]
    if bad:
        raise RuntimeError(f"Missing LoRA keys while loading adapter: {bad[:8]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume-manifest", required=True, type=Path)
    parser.add_argument("--cv-manifest", required=True, type=Path)
    parser.add_argument("--source-encoder-script", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--adapter-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--last-blocks", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--context-halo", type=int, default=2)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    import torch
    source = load_source(args.source_encoder_script)
    device = torch.device(args.device)
    model, plan, dtype, model_audit = build_qlora_encoder(
        source, args.checkpoint, device, args.rank, args.alpha,
        args.dropout, args.last_blocks)
    load_adapter(model, args.adapter_dir)
    model.eval()
    base = model.base_model.model
    target_shape = tuple(int(value) for value in plan["recommended_downstream_patchsize"])

    volumes = pd.read_csv(args.volume_manifest, dtype=str)
    volumes = volumes[volumes.status.eq("ok")].drop_duplicates("patient_id")
    volumes.patient_id = volumes.patient_id.str.strip()
    rows = volumes.set_index("patient_id", drop=False)
    cv = pd.read_csv(args.cv_manifest, dtype=str)
    patient_ids = sorted(set(cv.patient_id.str.strip()) & set(rows.index))
    missing = sorted(set(cv.patient_id.str.strip()) - set(rows.index))
    if missing:
        raise ValueError(f"Volume manifest misses {len(missing)} CV patients: {missing[:8]}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audits = []

    for number, patient_id in enumerate(patient_ids, 1):
        target = args.output_dir / f"{patient_id}.npz"
        if target.exists() and not args.force:
            with np.load(target) as saved:
                audits.append({"patient_id": patient_id, "status": "reused",
                               "tumour_tokens": int(saved["tokens"].shape[0])})
            continue
        image, valid, tumour, crop_audit = crop(rows.loc[patient_id], target_shape, args.margin, source)
        image = image.to(device=device, dtype=dtype)
        valid = valid.to(device=device)
        tumour = tumour.to(device=device)
        keep, coordinates, tumour_count, grid = selected_token_indices(
            valid, tumour, base.patch_size, args.max_tokens, args.context_halo)
        with torch.inference_mode():
            contextual = base.encode_tokens(image, keep_indices=keep.to(device)).float()[0]
        tumour_tokens = contextual[:tumour_count]
        global_embedding = contextual.mean(0)
        np.savez_compressed(
            target,
            patient_id=np.asarray(patient_id),
            tokens=tumour_tokens.cpu().numpy().astype(np.float16),
            coordinates_zyx=coordinates.cpu().numpy().astype(np.int16),
            global_embedding=global_embedding.cpu().numpy().astype(np.float32),
            token_grid=np.asarray(grid, dtype=np.int16),
            patch_size=np.asarray(base.patch_size, dtype=np.int16),
        )
        audits.append({"patient_id": patient_id, "status": "written",
                       "tumour_tokens": tumour_count,
                       "context_tokens": int(contextual.shape[0] - tumour_count), **crop_audit})
        print(f"[QLoRA tokens] {number}/{len(patient_ids)} {patient_id}: "
              f"tumour={tumour_count} context={contextual.shape[0]-tumour_count}", flush=True)
        del image, valid, tumour, contextual, tumour_tokens
        torch.cuda.empty_cache()

    pd.DataFrame(audits).to_csv(args.output_dir / "token_cache_audit.csv", index=False)
    adapter_weight = (args.adapter_dir / "adapter_model.safetensors")
    if not adapter_weight.exists():
        adapter_weight = args.adapter_dir / "adapter_model.bin"
    protocol = {
        "method": "nnFoundation bbox+8 NF4 QLoRA token export",
        "patients": len(patient_ids), "seed": args.seed,
        "adapter_dir": str(args.adapter_dir),
        "adapter_sha256": digest(adapter_weight),
        "checkpoint_sha256": digest(args.checkpoint),
        "clinical_labels_read": False, "retrieval_labels_read": False,
        "token_policy": "tumour tokens plus deterministic bbox-context halo during transformer forward; tumour tokens retained",
        "max_tokens": args.max_tokens, "context_halo": args.context_halo,
        **model_audit,
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
