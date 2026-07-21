#!/usr/bin/env python3
"""Standalone PET-only inference for a new patient using trained B1/B2/B3 students.

Default use is B3, the preferred aligned pseudo-label strategy. With the
currently validated CV models, ``--folds 1,2,3,4,5`` runs a research-use
five-model ensemble. For deployment, a final locked B3 model should ultimately
be refit on the complete development cohort and indexed separately.

Inputs required for a new patient
---------------------------------
- PET tile-embedding JSON with records ``{"coord": [z,y,x], "embedding": [...]}``.
- Continuous lesion-masked PET NIfTI for visualisation.
- Optional upstream Module-1 tile CSV. If omitted, all JSON tile coordinates
  are retained with score=1.0 and this is explicitly logged.

Outputs
-------
- Per-fold model predictions.
- Ensemble top-30 hotspot phenotype attribution CSV.
- Fold-wise retrieval neighbours from the fold-specific gallery indices.
- Research-use retrieval consensus summary.
- Native-coordinate PET hotspot visualisation via the validated plotter.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vb_agent.config import Config
from vb_agent.data_json import load_batch_json_embeddings, load_module1_keep
from vb_agent.model import VBPETStudent, load_checkpoint


PHENOTYPES = {
    0: "Tumour Suppression",
    1: "Tumour Instability",
    2: "Tumour Aggressiveness",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--patient-id", required=True)
    p.add_argument("--query-pet-json", required=True)
    p.add_argument("--query-pet-nii", required=True)
    p.add_argument("--query-module1-csv", default="",
                   help="Recommended. If omitted, all JSON tiles are retained with score=1.0.")
    p.add_argument("--study-tag", default="pre_b4_common_cohort_cv5_seed2")
    p.add_argument("--config-root", required=True)
    p.add_argument("--results-root", required=True,
                   help="Directory containing internal_cv/fold_<n>/<method> checkpoints and indices.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--methods", default="B3",
                   help="Use B3 for proposed-method inference; use B1,B2,B3 for research comparison.")
    p.add_argument("--folds", default="1,2,3,4,5")
    p.add_argument("--top-k-hotspots", type=int, default=30)
    p.add_argument("--retrieval-k", type=int, default=5)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--skip-retrieval", action="store_true")
    p.add_argument("--plotter", default="scripts/visualisation/plot_b1_b2_b3_saved_hotspot_phenotype_maps.py")
    p.add_argument("--lesion-threshold", type=float, default=0.05)
    return p.parse_args()


def cfg_from_yaml(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = Config()
    model = raw["model"]
    pre = raw.get("preprocessing", {})
    cfg.data_mode = "json_embeddings"
    cfg.pet_input = "emb"
    cfg.d_pet_in = int(model["d_pet_in"])
    cfg.d_he_in = int(model.get("d_he_in", cfg.d_he_in))
    cfg.d_model = int(model["d_model"])
    cfg.k_pet = int(model["k_pet"])
    cfg.k_he = int(model.get("k_he", cfg.k_he))
    cfg.k_rna = int(model.get("k_rna", cfg.k_rna))
    cfg.n_layers = int(model["n_layers"])
    cfg.n_heads = int(model["n_heads"])
    cfg.d_ff = int(model["d_ff"])
    cfg.module1_score_threshold = float(pre.get("module1_score_threshold", 0.0))
    cfg.skip_hne = True
    cfg.skip_rna = True
    cfg.validate()
    return cfg


def load_query_coords(path: Path) -> list[tuple[int, int, int]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, list):
        raise SystemExit("[FAIL] Query PET JSON must contain a list of tile records.")
    coords = []
    for record in obj:
        if isinstance(record, dict) and isinstance(record.get("coord"), (list, tuple)) and len(record["coord"]) == 3:
            coords.append(tuple(int(value) for value in record["coord"]))
    coords = sorted(set(coords))
    if not coords:
        raise SystemExit("[FAIL] No valid PET tile coordinates found in query JSON.")
    return coords


def write_all_tile_module1(path: Path, patient_id: str, coords: list[tuple[int, int, int]]) -> None:
    pd.DataFrame([
        {"patient_id": patient_id, "z": z, "y": y, "x": x, "score": 1.0}
        for z, y, x in coords
    ]).to_csv(path, index=False)


def norm01(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32)
    if not values.size:
        return values
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.ones_like(values)
    return (values - lo) / (hi - lo)


def cosine_rank(query: np.ndarray, gallery: np.ndarray, pids: list[str], k: int) -> list[dict[str, Any]]:
    q = query / (np.linalg.norm(query) + 1e-12)
    g = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-12)
    scores = g @ q
    order = np.argsort(-scores)[:min(k, len(scores))]
    return [
        {"rank": rank + 1, "retrieved_patient_id": pids[int(idx)], "cosine_similarity": float(scores[int(idx)])}
        for rank, idx in enumerate(order)
    ]


@torch.no_grad()
def infer_one_model(config_path: Path, checkpoint: Path, staging_pet_dir: Path,
                    module1_csv: Path, patient_id: str, device: torch.device) -> dict[str, Any]:
    cfg = cfg_from_yaml(config_path)
    cfg.pet_json_folder = str(staging_pet_dir)
    cfg.module1_tiles_csv = str(module1_csv)
    keep = load_module1_keep(str(module1_csv), score_threshold=cfg.module1_score_threshold)
    batch = load_batch_json_embeddings(pids=[patient_id], cfg=cfg, keep=keep, pet_only=True)
    if not batch["pids"]:
        raise SystemExit(f"[FAIL] No tiles loaded for query patient {patient_id}.")
    for key in ("rp", "y_cancer", "y_sub", "has_sub"):
        if key in batch:
            batch[key] = batch[key].to(device)
    model = VBPETStudent(
        d_model=cfg.d_model, d_pet_in=cfg.d_pet_in, k_pet=cfg.k_pet,
        n_heads=cfg.n_heads, d_ff=cfg.d_ff, n_layers=cfg.n_layers,
        pet_input=cfg.pet_input,
    ).to(device)
    load_checkpoint(model, str(checkpoint))
    model.eval()
    output = model(batch)
    coords = np.asarray(batch["pet_coords"][0], dtype=int)
    heat = output["heat_tiles"][0].detach().cpu().numpy().astype(np.float32)[:len(coords)]
    probs = output.get("pet_tile_sub_probs")
    if probs is None:
        raise SystemExit("[FAIL] Student checkpoint does not expose per-tile subtype probabilities.")
    tile_probs = probs[0].detach().cpu().numpy().astype(np.float32)[:len(coords)]
    patient_sub_probs = torch.softmax(output["sub_logits"], dim=-1)[0].detach().cpu().numpy()
    cancer_prob = float(torch.sigmoid(output["cancer_logit"])[0].detach().cpu().item())
    z_hot = output["z_hot"][0].detach().cpu().numpy().astype(np.float32)
    z_hot = z_hot / (np.linalg.norm(z_hot) + 1e-12)
    return {
        "coords": coords,
        "heat": heat,
        "heat_norm": norm01(heat),
        "tile_probs": tile_probs,
        "patient_sub_probs": patient_sub_probs,
        "cancer_prob": cancer_prob,
        "z_hot": z_hot,
    }


def main() -> None:
    args = parse_args()
    if not (1 <= args.top_k_hotspots <= 30):
        raise SystemExit("[FAIL] --top-k-hotspots must be in [1,30].")
    methods = [value.strip().upper() for value in args.methods.split(",") if value.strip()]
    if any(method not in {"B1", "B2", "B3"} for method in methods):
        raise SystemExit("[FAIL] --methods may contain only B1,B2,B3.")
    folds = [int(value) for value in args.folds.split(",") if value.strip()]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    query_json = Path(args.query_pet_json).resolve()
    query_nii = Path(args.query_pet_nii).resolve()
    config_root = Path(args.config_root).resolve()
    results_root = Path(args.results_root).resolve()
    for path, label in ((query_json, "query PET JSON"), (query_nii, "query PET NIfTI")):
        if not path.exists():
            raise SystemExit(f"[FAIL] Missing {label}: {path}")

    staging_pet = out_dir / "query_input" / "PET"
    staging_pet.mkdir(parents=True, exist_ok=True)
    staged_json = staging_pet / f"{args.patient_id}_tile_embeddings.json"
    shutil.copy2(query_json, staged_json)
    coords = load_query_coords(staged_json)

    if args.query_module1_csv:
        module1_csv = Path(args.query_module1_csv).resolve()
        if not module1_csv.exists():
            raise SystemExit(f"[FAIL] Missing query Module-1 CSV: {module1_csv}")
        module1_mode = "user_supplied_upstream_module1"
    else:
        module1_csv = out_dir / "query_input" / f"{args.patient_id}_module1_all_json_tiles.csv"
        write_all_tile_module1(module1_csv, args.patient_id, coords)
        module1_mode = "all_json_tiles_score_1.0_no_upstream_module1_filter"
        print("[WARNING] No --query-module1-csv supplied; using all PET JSON tiles with score=1.0.")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    fold_outputs: dict[str, list[dict[str, Any]]] = {method: [] for method in methods}
    retrieval_rows: list[dict[str, Any]] = []

    for method in methods:
        for fold in folds:
            config_path = config_root / f"{method.lower()}_fold_{fold}.yaml"
            checkpoint = results_root / "internal_cv" / f"fold_{fold}" / method / "student_pet_only.pt"
            if not config_path.exists() or not checkpoint.exists():
                raise SystemExit(f"[FAIL] Missing config/checkpoint for {method} fold {fold}.")
            result = infer_one_model(config_path, checkpoint, staging_pet, module1_csv,
                                     args.patient_id, device)
            result["fold"] = fold
            fold_outputs[method].append(result)
            if not args.skip_retrieval:
                index_path = results_root / "internal_cv" / f"fold_{fold}" / method / "retrieval_index" / "index.npz"
                if not index_path.exists():
                    raise SystemExit(f"[FAIL] Missing gallery index: {index_path}")
                index = np.load(index_path, allow_pickle=True)
                gallery_pids = [str(pid) for pid in index["pids"].tolist()]
                gallery = index["z_hot"].astype(np.float32)
                for row in cosine_rank(result["z_hot"], gallery, gallery_pids, args.retrieval_k):
                    row.update({"method": method, "fold": fold, "query_patient_id": args.patient_id})
                    retrieval_rows.append(row)

    top30_rows: list[dict[str, Any]] = []
    patient_rows: list[dict[str, Any]] = []
    for method, outputs in fold_outputs.items():
        coord_reference = outputs[0]["coords"]
        for output in outputs[1:]:
            if not np.array_equal(coord_reference, output["coords"]):
                raise SystemExit(f"[FAIL] Query coordinate order changed across {method} fold models.")
        mean_heat = np.mean(np.stack([output["heat_norm"] for output in outputs]), axis=0)
        mean_probs = np.mean(np.stack([output["tile_probs"] for output in outputs]), axis=0)
        order = np.argsort(-mean_heat)[:min(args.top_k_hotspots, len(mean_heat))]
        for rank, index in enumerate(order, start=1):
            probs = mean_probs[int(index)]
            phenotype_id = int(np.argmax(probs))
            z, y, x = coord_reference[int(index)].tolist()
            top30_rows.append({
                "method": method, "fold": 0, "split": "new_patient_ensemble",
                "patient_id": args.patient_id, "hotspot_rank": rank,
                "z": int(z), "y": int(y), "x": int(x),
                "heat_score": float(mean_heat[int(index)]),
                "phenotype_id": phenotype_id,
                "phenotype_label": PHENOTYPES[phenotype_id],
                "phenotype_confidence": float(probs[phenotype_id]),
                "p_suppression": float(probs[0]), "p_instability": float(probs[1]),
                "p_aggressiveness": float(probs[2]),
            })
        patient_probs = np.mean(np.stack([output["patient_sub_probs"] for output in outputs]), axis=0)
        patient_rows.append({
            "method": method, "patient_id": args.patient_id,
            "n_fold_models": len(outputs),
            "mean_pred_cancer_prob": float(np.mean([output["cancer_prob"] for output in outputs])),
            "p_suppression": float(patient_probs[0]), "p_instability": float(patient_probs[1]),
            "p_aggressiveness": float(patient_probs[2]),
            "predicted_phenotype": PHENOTYPES[int(np.argmax(patient_probs))],
            "phenotype_confidence": float(np.max(patient_probs)),
        })

    top30_csv = out_dir / "new_patient_top30_hotspot_phenotype_attributions.csv"
    pd.DataFrame(top30_rows).to_csv(top30_csv, index=False)
    pd.DataFrame(patient_rows).to_csv(out_dir / "new_patient_patient_level_predictions.csv", index=False)
    if retrieval_rows:
        retrieval = pd.DataFrame(retrieval_rows)
        retrieval.to_csv(out_dir / "new_patient_foldwise_retrieval.csv", index=False)
        consensus = (
            retrieval.groupby(["method", "retrieved_patient_id"], as_index=False)
            .agg(n_folds_retrieved=("fold", "nunique"),
                 mean_rank=("rank", "mean"),
                 mean_cosine_similarity=("cosine_similarity", "mean"))
            .sort_values(["method", "n_folds_retrieved", "mean_rank"],
                         ascending=[True, False, True])
        )
        consensus.to_csv(out_dir / "new_patient_retrieval_consensus_research_use.csv", index=False)

    visual_input = out_dir / "query_input"
    pet_manifest = visual_input / "query_pet_manifest.csv"
    pd.DataFrame([{"patient_id": args.patient_id, "pet_path": str(query_nii)}]).to_csv(pet_manifest, index=False)
    plotter = (REPO_ROOT / args.plotter).resolve()
    if not plotter.exists():
        raise SystemExit(f"[FAIL] Missing visualisation plotter: {plotter}")
    figure_dir = out_dir / "visualisation"
    cmd = [
        sys.executable, str(plotter),
        "--hotspot_labels_csv", str(top30_csv),
        "--pet_json_folder", str(staging_pet),
        "--source_pet_manifest_csv", str(pet_manifest),
        "--out_dir", str(figure_dir),
        "--patient_ids", args.patient_id,
        "--methods", ",".join(methods),
        "--top_k", str(args.top_k_hotspots),
        "--tile_size", "5", "--coord_mode", "start",
        "--pet_mask_mode", "threshold", "--lesion_threshold", str(args.lesion_threshold),
        "--title_context", "new_patient",
        "--duplicate_patient_policy", "skip",
    ]
    print("[RUN] visualisation\n      " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)

    (out_dir / "standalone_inference_protocol.json").write_text(
        json.dumps({
            "patient_id": args.patient_id,
            "methods": methods,
            "folds": folds,
            "ensemble_type": "mean tile phenotype probabilities and mean fold-normalised attention scores",
            "top_k_hotspots": args.top_k_hotspots,
            "module1_query_mode": module1_mode,
            "retrieval_note": (
                "Retrieval is reported fold-wise. Consensus across fold-specific embedding spaces "
                "is exploratory and should not replace a final full-cohort locked deployment index."
            ),
            "visualisation_note": (
                "Top-30 is an expanded attribution map; PET-visible voxels outside selected tiles may remain grey."
            ),
        }, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] Standalone inference completed: {out_dir}")


if __name__ == "__main__":
    main()
