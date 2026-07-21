#!/usr/bin/env python3
"""Export held-out PET-only hotspot phenotype labels for B1/B2/B3.

This script runs fold-trained PET-only student checkpoints on the held-out
test patients defined in the stored outer-CV manifest. It exports the hotspot
coordinates, heat scores and PET-student-inferred weak phenotype labels already
produced by inference. It does not reload H&E tiles and does not recompute
nearest H&E matches for visualisation.

Current repository weak phenotype ID convention:
    0 = Tumour Suppression
    1 = Tumour Instability
    2 = Tumour Aggressiveness
This follows ``src/vb_agent/data_json.py::_label_to_subtype_id``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vb_agent.config import Config
from vb_agent.data_json import load_module1_keep, load_batch_json_embeddings
from vb_agent.io_utils import read_csv_robust
from vb_agent.model import VBPETStudent, load_checkpoint
from vb_agent.train import infer


PHENOTYPE_LABELS = {
    0: "Tumour Suppression",
    1: "Tumour Instability",
    2: "Tumour Aggressiveness",
    -1: "Unknown",
}


def json_cell(value: Any) -> Any:
    return json.dumps(value) if isinstance(value, (dict, list)) else value


def write_prediction_csv(rows: list[dict[str, Any]], output: Path) -> None:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_cell(row.get(key)) for key in fields})


def config_from_yaml(config_path: Path, device: str) -> tuple[Config, dict[str, Any]]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = Config()
    paths = raw["paths"]
    model = raw["model"]
    training = raw.get("training", {})
    preprocessing = raw.get("preprocessing", {})

    cfg.data_mode = str(preprocessing.get("data_mode", "json_embeddings"))
    cfg.pet_input = "emb"
    cfg.pet_json_folder = str(paths["pet_json_folder"])
    cfg.hne_json_folder = str(paths.get("hne_json_folder", ""))
    cfg.module1_tiles_csv = str(paths["module1_tiles_csv"])
    cfg.module1_score_threshold = float(preprocessing.get("module1_score_threshold", 0.0))
    cfg.skip_hne = True
    cfg.skip_rna = True

    for key in ["d_pet_in", "d_he_in", "d_model", "k_pet", "k_he", "k_rna",
                "n_layers", "n_heads", "d_ff"]:
        if key in model:
            setattr(cfg, key, int(model[key]))
    cfg.seed = int(training.get("seed", 0))
    cfg.validate()
    return cfg, raw


def parse_hotspot_rows(
    inference_rows: list[dict[str, Any]],
    method: str,
    fold: int,
    top_k: int,
) -> list[dict[str, Any]]:
    long_rows: list[dict[str, Any]] = []
    for patient_row in inference_rows:
        pid = str(patient_row["pid"])
        top_tiles = patient_row.get("top3_pet_tiles", []) or []
        for rank, tile in enumerate(top_tiles[:top_k], start=1):
            subtype = tile.get("subtype") or {}
            subtype_id = int(subtype.get("label", -1)) if subtype else -1
            probs = subtype.get("probs", [np.nan, np.nan, np.nan]) if subtype else [np.nan] * 3
            probs = list(probs) + [np.nan] * max(0, 3 - len(probs))
            coord = tile.get("center_zyx", [np.nan, np.nan, np.nan])
            long_rows.append({
                "method": method,
                "fold": int(fold),
                "split": "test",
                "patient_id": pid,
                "hotspot_rank": int(rank),
                "z": int(coord[0]),
                "y": int(coord[1]),
                "x": int(coord[2]),
                "heat_score": float(tile.get("score", np.nan)),
                "module1_hot_label": tile.get("hot_label", np.nan),
                "phenotype_id": subtype_id,
                "phenotype_label": PHENOTYPE_LABELS.get(subtype_id, "Unknown"),
                "phenotype_confidence": float(subtype.get("conf", np.nan)) if subtype else np.nan,
                "p_suppression": float(probs[0]),
                "p_instability": float(probs[1]),
                "p_aggressiveness": float(probs[2]),
            })
    return long_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv_manifest_csv", required=True)
    parser.add_argument("--config_template", required=True,
                        help="Example: configs/<STUDY_TAG>/cv/{method_lower}_fold_{fold}.yaml")
    parser.add_argument("--checkpoint_template", required=True,
                        help="Example: results/<STUDY_TAG>/internal_cv/fold_{fold}/{method}/student_pet_only.pt")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--methods", default="B1,B2,B3")
    parser.add_argument("--folds", default="", help="Comma-separated folds; empty uses every fold in manifest.")
    parser.add_argument("--top_k", type=int, default=10, help="Top hotspots exported; model stores up to 30.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pet_json_folder", default=None,
                        help="Optional override; otherwise uses each fold YAML path.")
    parser.add_argument("--module1_tiles_csv", default=None,
                        help="Optional override; otherwise uses each fold YAML path.")
    args = parser.parse_args()

    if not (1 <= args.top_k <= 30):
        raise SystemExit("--top_k must be in [1, 30], because inference stores up to 30 hotspots.")

    methods = [x.strip().upper() for x in args.methods.split(",") if x.strip()]
    if not methods or any(m not in {"B1", "B2", "B3"} for m in methods):
        raise SystemExit("--methods must contain only B1,B2,B3.")

    manifest = read_csv_robust(args.cv_manifest_csv)
    required = {"patient_id", "fold", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise SystemExit(f"CV manifest missing required columns: {sorted(missing)}")
    manifest["patient_id"] = manifest["patient_id"].astype(str)
    available_folds = sorted(manifest["fold"].astype(int).unique().tolist())
    folds = [int(x) for x in args.folds.split(",") if x.strip()] if args.folds else available_folds

    torch_device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    output_root = Path(args.out_dir)
    audit_rows: list[dict[str, Any]] = []
    combined_long: list[pd.DataFrame] = []

    for method in methods:
        for fold in folds:
            test_ids = (
                manifest.loc[(manifest["fold"].astype(int) == fold)
                             & (manifest["split"].astype(str).str.lower() == "test"), "patient_id"]
                .astype(str).tolist()
            )
            if not test_ids:
                raise SystemExit(f"No held-out test patients defined for fold {fold}.")

            config_path = Path(args.config_template.format(method=method, method_lower=method.lower(), fold=fold))
            ckpt_path = Path(args.checkpoint_template.format(method=method, method_lower=method.lower(), fold=fold))
            if not config_path.exists():
                raise SystemExit(f"Missing configuration: {config_path}")
            if not ckpt_path.exists():
                raise SystemExit(f"Missing PET-only checkpoint: {ckpt_path}")

            cfg, raw = config_from_yaml(config_path, args.device)
            if args.pet_json_folder:
                cfg.pet_json_folder = str(args.pet_json_folder)
            if args.module1_tiles_csv:
                cfg.module1_tiles_csv = str(args.module1_tiles_csv)
            if not Path(cfg.pet_json_folder).exists():
                raise SystemExit(f"{method} fold {fold}: PET JSON folder not found: {cfg.pet_json_folder}")
            if not Path(cfg.module1_tiles_csv).exists():
                raise SystemExit(f"{method} fold {fold}: Module-1 CSV not found: {cfg.module1_tiles_csv}")

            keep = load_module1_keep(
                cfg.module1_tiles_csv,
                score_threshold=float(cfg.module1_score_threshold),
            )
            batch = load_batch_json_embeddings(pids=test_ids, cfg=cfg, keep=keep, pet_only=True)
            observed_input_ids = list(map(str, batch["pids"]))
            missing_input = sorted(set(test_ids) - set(observed_input_ids))
            if missing_input:
                raise SystemExit(
                    f"{method} fold {fold}: held-out patients absent after PET input loading: {missing_input[:20]}"
                )

            for key in ["rp", "y_cancer", "y_sub", "has_sub"]:
                if key in batch:
                    batch[key] = batch[key].to(torch_device)
            model = VBPETStudent(
                d_model=cfg.d_model,
                d_pet_in=cfg.d_pet_in,
                k_pet=cfg.k_pet,
                n_heads=cfg.n_heads,
                d_ff=cfg.d_ff,
                n_layers=cfg.n_layers,
                pet_input=cfg.pet_input,
            ).to(torch_device)
            load_checkpoint(model, str(ckpt_path))
            inference_rows = infer(model, batch)
            observed_output_ids = sorted(str(row["pid"]) for row in inference_rows)
            if set(observed_output_ids) != set(test_ids):
                raise SystemExit(
                    f"{method} fold {fold}: inference IDs do not match held-out test IDs. "
                    f"Expected={sorted(test_ids)}; observed={observed_output_ids}"
                )

            fold_dir = output_root / method / f"fold_{fold}"
            pred_csv = fold_dir / "pet_only_test_predictions_with_tile_subtype.csv"
            long_csv = fold_dir / "hotspot_labels_test_long.csv"
            write_prediction_csv(inference_rows, pred_csv)
            long_df = pd.DataFrame(parse_hotspot_rows(inference_rows, method, fold, args.top_k))
            long_df.to_csv(long_csv, index=False)
            combined_long.append(long_df)
            audit_rows.append({
                "method": method,
                "fold": int(fold),
                "n_expected_test_patients": len(test_ids),
                "n_inference_patients": len(observed_output_ids),
                "n_hotspot_rows": len(long_df),
                "top_k": int(args.top_k),
                "config": str(config_path),
                "checkpoint": str(ckpt_path),
                "pet_json_folder": str(cfg.pet_json_folder),
                "module1_tiles_csv": str(cfg.module1_tiles_csv),
                "prediction_csv": str(pred_csv),
                "hotspot_long_csv": str(long_csv),
                "status": "complete",
            })
            print(f"[OK] {method} fold {fold}: {len(observed_output_ids)} test patients, {len(long_df)} saved hotspot labels.")

    combined = pd.concat(combined_long, ignore_index=True) if combined_long else pd.DataFrame()
    combined.to_csv(output_root / "b1_b2_b3_hotspot_labels_test_long_all_folds.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(output_root / "heldout_hotspot_label_export_audit.csv", index=False)
    protocol = {
        "methods": methods,
        "folds": folds,
        "top_k": int(args.top_k),
        "phenotype_id_map": PHENOTYPE_LABELS,
        "visualisation_input": "PET-only student inference outputs on outer held-out test patients.",
        "scientific_boundary": (
            "Phenotype labels are PET-student-inferred weak histology phenotype classes; "
            "they are not spatial histopathology ground truth and are not independently validated biopsy labels."
        ),
        "no_recomputed_hne_matching": True,
    }
    (output_root / "heldout_hotspot_label_export_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(f"[OK] Combined hotspot label export: {output_root / 'b1_b2_b3_hotspot_labels_test_long_all_folds.csv'}")


if __name__ == "__main__":
    main()
