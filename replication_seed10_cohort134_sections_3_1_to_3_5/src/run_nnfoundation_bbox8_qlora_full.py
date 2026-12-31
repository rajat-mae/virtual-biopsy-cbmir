#!/usr/bin/env python3
"""Controlled Seed-10 nnFoundation bbox+8 QLoRA-HVox experiment.

The locked CNN Habitat-v2 fold-specific head hyperparameters are reused. Thus
the experimental contrast changes the nnFoundation encoder adaptation only;
retrieval and clinical labels cannot influence QLoRA or head selection.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import yaml


def call(command, log: Path) -> None:
    command = [str(value) for value in command]
    print("[RUN] " + " ".join(command), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); log={log}")


def selected_candidate(args, fold: int) -> dict:
    path = args.cnn_v2_run / f"analysis/habitat_v2_hyperparameter_selection/selected/fold_{fold}.json"
    payload = json.loads(path.read_text())
    if payload.get("selection_uses_retrieval") or payload.get("selection_uses_clinical_labels"):
        raise ValueError(f"Invalid CNN Habitat-v2 selection provenance: {path}")
    return payload["candidate"]


def preflight(args, config) -> None:
    paths = [args.volume_manifest, args.hne_dir, args.encoder_source, args.checkpoint,
             args.source_run / "folds/cv_manifest_long.csv",
             args.package / "src/train_nnfoundation_bbox8_qlora.py",
             args.package / "src/cache_nnfoundation_bbox8_qlora_tokens.py",
             args.package / "src/train_nnfoundation_hvox_spatial.py"]
    paths += [args.cnn_v2_run / f"analysis/habitat_v2_hyperparameter_selection/selected/fold_{fold}.json"
              for fold in range(1, 6)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))
    volumes = pd.read_csv(args.volume_manifest, dtype=str)
    usable = volumes[volumes.status.str.lower().eq("ok")].patient_id.nunique()
    if usable != 134:
        raise ValueError(f"Expected 134 usable patients, found {usable}")
    leakage = pd.read_csv(args.source_run / "nested_cv/leakage_audit_summary.csv")
    if not leakage.status.eq("PASS").all() or not leakage.held_out_overlap_count.eq(0).all():
        raise ValueError("Existing nested-CV leakage audit did not pass")
    import bitsandbytes, peft, torch  # noqa: F401
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for nnFoundation QLoRA")
    args.output_run.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.config, args.output_run / args.config.name)
    report = {
        "status": "PASS", "patients": usable,
        "experimental_contrast": "frozen nnFoundation bbox+8 versus fold-specific NF4 QLoRA nnFoundation bbox+8",
        "head_hyperparameters": "locked fold-specific CNN Habitat-v2 selections",
        "qlora_selection": "outer-fold validation spatial/H&E objective only",
        "outer_test_used_for_fit_or_selection": False,
        "clinical_labels_used_for_fit_or_selection": False,
        "retrieval_used_for_fit_or_selection": False,
        "retrieval_role": "held-out post-selection test only",
        "config_protocol": config["protocol"],
    }
    target = args.output_run / "analysis/preflight/preflight.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    print("[PASS] QLoRA controlled-comparison preflight")


def adapt_one(args, config, fold: int, device: str) -> None:
    cv = args.source_run / "folds/cv_manifest_long.csv"
    root = args.output_run / f"qlora/final/fold_{fold}"
    adapter = root / "adapter"
    q = config["qlora"]; n = config["nnfoundation"]
    if not (root / "protocol.json").exists() or args.force:
        call([
            args.python, args.package / "src/train_nnfoundation_bbox8_qlora.py",
            "--volume-manifest", args.volume_manifest, "--cv-manifest", cv,
            "--fold", fold, "--hne-dir", args.hne_dir,
            "--source-encoder-script", args.encoder_source, "--checkpoint", args.checkpoint,
            "--output-dir", root, "--device", device, "--seed", config["study"]["seed"],
            "--margin", n["crop_margin_voxels"], "--epochs", q["epochs"],
            "--patience", q["patience"], "--lr", q["learning_rate"],
            "--weight-decay", q["weight_decay"], "--rank", q["rank"],
            "--alpha", q["alpha"], "--dropout", q["dropout"],
            "--last-blocks", q["last_blocks"], "--max-tokens", n["max_tokens"],
            "--context-halo", 2, "--projection-dim", config["head_training"]["projection_dim"],
            "--composition-weight", q["composition_weight"],
            "--patch-anchor-weight", q["hne_patch_anchor_weight"],
            "--cross-modal-weight", q["cross_modal_local_weight"],
            "--spatial-weight", q["spatial_tv_weight"],
        ], args.output_run / f"logs/qlora_fold{fold}.log")
    cache = args.output_run / f"token_cache/fold_{fold}"
    if not (cache / "protocol.json").exists() or args.force:
        call([
            args.python, args.package / "src/cache_nnfoundation_bbox8_qlora_tokens.py",
            "--volume-manifest", args.volume_manifest, "--cv-manifest", cv,
            "--source-encoder-script", args.encoder_source, "--checkpoint", args.checkpoint,
            "--adapter-dir", adapter, "--output-dir", cache, "--device", device,
            "--margin", n["crop_margin_voxels"], "--rank", q["rank"],
            "--alpha", q["alpha"], "--dropout", q["dropout"],
            "--last-blocks", q["last_blocks"], "--max-tokens", n["max_tokens"],
            "--context-halo", 2, "--seed", config["study"]["seed"],
        ] + (["--force"] if args.force else []), args.output_run / f"logs/cache_fold{fold}.log")


def adapt_cache(args, config) -> None:
    devices = [f"cuda:{value.strip()}" for value in args.gpus.split(",") if value.strip()]
    if not devices:
        raise ValueError("No GPU supplied")
    queues = [[] for _ in devices]
    for fold in range(1, 6):
        queues[(fold - 1) % len(devices)].append(fold)
    def worker(device, folds):
        for fold in folds:
            adapt_one(args, config, fold, device)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, device, queue) for device, queue in zip(devices, queues) if queue]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    print("[OK] five fold-specific QLoRA adapters and token caches")


def head_command(args, config, fold: int, device: str):
    candidate = selected_candidate(args, fold)
    training = config["head_training"]
    command = [
        args.python, args.package / "src/train_nnfoundation_hvox_spatial.py",
        "--token-cache", args.output_run / f"token_cache/fold_{fold}",
        "--cv-manifest", args.source_run / "folds/cv_manifest_long.csv", "--fold", fold,
        "--out-dir", args.output_run / "model_outputs/nnfoundation_bbox8_qlora_habitat_v2",
        "--hne-dir", args.hne_dir, "--condition", "distillation", "--strict-habitat-v2",
        "--teacher-epochs", training["teacher_epochs"], "--student-epochs", training["student_epochs"],
        "--patience", training["patience"], "--batch-size", training["batch_size"],
        "--projection-dim", training["projection_dim"], "--head-hidden-dim", training["head_hidden_dim"],
        "--max-hne-patches", 256, "--max-pet-tokens", 1024,
        "--seed", config["study"]["seed"], "--device", device,
    ]
    mapping = {
        "lr": "--lr", "weight_decay": "--weight-decay",
        "anchor_temperature": "--anchor-temperature",
        "hotspot_pooling_temperature": "--hotspot-temperature",
        "hotspot_confidence_weight": "--hotspot-confidence-weight",
        "assignment_temperature": "--assignment-temperature", "ot_epsilon": "--ot-epsilon",
        "marginal_scheme": "--marginal", "teacher_label_weight": "--teacher-label-weight",
        "student_label_weight": "--student-label-weight", "teacher_ot_weight": "--teacher-ot-weight",
        "student_ot_weight": "--student-ot-weight", "teacher_fusion_weight": "--fusion-weight",
        "distill_embedding_weight": "--distill-embedding-weight",
        "distill_proto_weight": "--distill-prototype-weight",
        "student_hne_contrastive_weight": "--student-hne-weight",
        "hne_patch_anchor_weight": "--hne-patch-anchor-weight",
        "pet_anchor_weight": "--pet-anchor-weight",
        "cross_modal_local_weight": "--cross-modal-local-weight",
        "diversity_weight": "--diversity-weight", "spatial_tv_weight": "--spatial-tv-weight",
        "spatial_edge_sigma": "--spatial-edge-sigma", "spatial_neighbourhood": "--spatial-neighbourhood",
    }
    for key, flag in mapping.items():
        if key in candidate:
            command += [flag, candidate[key]]
    return command


def heads(args, config) -> None:
    devices = [f"cuda:{value.strip()}" for value in args.gpus.split(",") if value.strip()]
    queues = [[] for _ in devices]
    for fold in range(1, 6):
        expected = args.output_run / f"model_outputs/nnfoundation_bbox8_qlora_habitat_v2/fold_{fold}/embeddings/nnfoundation_hvox_hotspot.npz"
        if expected.exists() and not args.force:
            continue
        queues[(fold - 1) % len(devices)].append(fold)
    def worker(device, folds):
        for fold in folds:
            call(head_command(args, config, fold, device), args.output_run / f"logs/head_fold{fold}.log")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(worker, device, queue) for device, queue in zip(devices, queues) if queue]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    print("[OK] QLoRA-HVox fold models")


def evaluation_config(args, replace_bbox_with_cnn: bool) -> tuple[Path, Path]:
    out = args.output_run / ("configs/direct_cnn_comparison" if replace_bbox_with_cnn else "configs/external")
    out.mkdir(parents=True, exist_ok=True)
    clinical = yaml.safe_load((args.cnn_v2_run / "configs/clinical_endpoints.yaml").read_text())
    qlora_path = str(args.output_run / "model_outputs/nnfoundation_bbox8_qlora_habitat_v2/fold_{fold}/embeddings/nnfoundation_hvox_hotspot.npz")
    clinical["methods"]["proposed_hvox"] = {
        "display_name": "nnFoundation bbox+8 QLoRA-HVox",
        "path": qlora_path, "embedding_key": "embeddings", "family": "Proposed"}
    if replace_bbox_with_cnn:
        clinical["methods"]["nnfoundation_bbox8"] = {
            "display_name": "Locked CNN-HVox Habitat-v2",
            "path": str(args.cnn_v2_run / "model_outputs/cnn_hvox_habitat_v2/fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz"),
            "embedding_key": "embeddings", "family": "External"}
    clinical_path = out / "clinical_endpoints.yaml"
    clinical_path.write_text(yaml.safe_dump(clinical, sort_keys=False))
    ablation = yaml.safe_load((args.cnn_v2_run / "configs/section_3_3_3_4.yaml").read_text())
    ablation["study"]["reference_full_model"] = qlora_path
    ablation_path = out / "section_3_3_3_4.yaml"
    ablation_path.write_text(yaml.safe_dump(ablation, sort_keys=False))
    return clinical_path, ablation_path


def evaluate(args, _config) -> None:
    for direct in (False, True):
        clinical, ablation = evaluation_config(args, direct)
        name = "direct_cnn_vs_qlora" if direct else "external_all_methods"
        call([
            args.python, args.package / "src/evaluate_endpoint_external_internal_all134.py",
            "--clinical-config", clinical, "--ablation-config", ablation,
            "--output-dir", args.output_run / f"analysis/{name}",
        ], args.output_run / f"logs/evaluate_{name}.log")
    print("[OK] external comparison and direct paired CNN-vs-QLoRA comparison")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "adapt-cache", "heads", "evaluate", "all"])
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--cnn-v2-run", required=True, type=Path)
    parser.add_argument("--output-run", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--volume-manifest", required=True, type=Path)
    parser.add_argument("--hne-dir", required=True, type=Path)
    parser.add_argument("--encoder-source", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--python", required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(); config = yaml.safe_load(args.config.read_text())
    stages = ["preflight", "adapt-cache", "heads", "evaluate"] if args.stage == "all" else [args.stage]
    dispatch = {"preflight": preflight, "adapt-cache": adapt_cache,
                "heads": heads, "evaluate": evaluate}
    for stage in stages:
        dispatch[stage](args, config)


if __name__ == "__main__":
    main()
