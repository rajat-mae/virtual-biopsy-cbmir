#!/usr/bin/env python3
"""Attention faithfulness through PET tile deletion.

This held-out validation tests whether high-attention PET tiles are functionally
important for PET-only student predictions and retrieval. It deletes selected
tiles from the query patient's PET tile set and re-runs the trained fold model
without retraining.

Deletion strategies
-------------------
top_attention:
    remove the highest-attention tiles from the original full-tile pass.

low_attention:
    remove the lowest-attention tiles from the original full-tile pass.

random:
    remove randomly selected tiles; repeated to estimate a null distribution.

Metrics
-------
For each deletion fraction r:

Delta confidence:
    original predicted-class confidence - post-deletion confidence

Delta embedding:
    1 - cosine(z_hot_original, z_hot_deleted)

Retrieval stability@k:
    |TopK_original intersection TopK_deleted| / k

A faithful attention mechanism is expected to show:
    top_attention delta_confidence > random delta_confidence
    top_attention delta_embedding   > random delta_embedding
    top_attention stability@k       < random stability@k

This script is designed for the fair Pre-B4 B1/B2/B3 pipeline and writes
patient-level long-form results plus method-level summaries.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vb_agent.config import Config
from vb_agent.data_json import load_batch_json_embeddings, load_module1_keep
from vb_agent.model import VBPETStudent, load_checkpoint


def read_csv(path: str | Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_floats(text: str) -> list[float]:
    vals = [float(x) for x in parse_list(text)]
    if not vals:
        raise SystemExit("[FAIL] fraction list is empty.")
    for v in vals:
        if v <= 0 or v >= 1:
            raise SystemExit(f"[FAIL] deletion fractions must be in (0,1), got {v}")
    return vals


def parse_ints(text: str) -> list[int]:
    vals = [int(x) for x in parse_list(text)]
    if not vals:
        raise SystemExit("[FAIL] integer list is empty.")
    return vals


def cfg_from_yaml(path: Path, pet_json_folder: Path, module1_csv: Path) -> Config:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = raw["model"]
    pre = raw.get("preprocessing", {})

    cfg = Config()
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
    cfg.pet_json_folder = str(pet_json_folder)
    cfg.module1_tiles_csv = str(module1_csv)
    cfg.validate()
    return cfg


def normalise01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.ones_like(x, dtype=np.float32)
    return (x - lo) / (hi - lo)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))


def topk_ids(query: np.ndarray, gallery: np.ndarray, pids: list[str], k: int, exclude_pid: str = "") -> list[str]:
    q = np.asarray(query, dtype=np.float32)
    g = np.asarray(gallery, dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-12)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
    sims = g @ q
    order = np.argsort(-sims)
    out = []
    for idx in order:
        pid = str(pids[int(idx)])
        if exclude_pid and pid == exclude_pid:
            continue
        out.append(pid)
        if len(out) >= k:
            break
    return out


def get_index_array(npz: np.lib.npyio.NpzFile) -> np.ndarray:
    for key in ("z_hot", "z", "X", "embeddings", "z_global"):
        if key in npz.files:
            return np.asarray(npz[key], dtype=np.float32)
    raise SystemExit(f"[FAIL] No usable embedding array found in index keys={npz.files}")


def get_index_pids(npz: np.lib.npyio.NpzFile) -> list[str]:
    for key in ("pids", "patient_ids"):
        if key in npz.files:
            return [str(x) for x in npz[key].tolist()]
    raise SystemExit(f"[FAIL] No pids/patient_ids found in index keys={npz.files}")


def instantiate_model(cfg: Config, checkpoint_path: Path, device: torch.device) -> VBPETStudent:
    model = VBPETStudent(
        d_model=cfg.d_model,
        d_pet_in=cfg.d_pet_in,
        k_pet=cfg.k_pet,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_layers=cfg.n_layers,
        pet_input=cfg.pet_input,
    ).to(device)
    load_checkpoint(model, str(checkpoint_path))
    model.eval()
    return model


def write_subset_module1(source_module1: pd.DataFrame, pid: str, keep_coords: set[tuple[int, int, int]], out_csv: Path) -> None:
    df = source_module1[source_module1["patient_id"].astype(str) == str(pid)].copy()
    if df.empty:
        raise ValueError(f"No Module-1 rows for {pid}")
    tuples = list(zip(df["z"].astype(int), df["y"].astype(int), df["x"].astype(int)))
    mask = [t in keep_coords for t in tuples]
    sub = df.loc[mask].copy()
    sub.to_csv(out_csv, index=False)


@torch.no_grad()
def run_model_for_patient(
    model: VBPETStudent,
    cfg: Config,
    module1_csv: Path,
    pid: str,
    device: torch.device,
) -> dict[str, Any]:
    cfg.module1_tiles_csv = str(module1_csv)
    keep = load_module1_keep(str(module1_csv), score_threshold=cfg.module1_score_threshold)
    batch = load_batch_json_embeddings(pids=[pid], cfg=cfg, keep=keep, pet_only=True)
    if not batch["pids"]:
        raise RuntimeError(f"No PET tiles loaded for {pid} using {module1_csv}")

    for key in ("rp", "y_cancer", "y_sub", "has_sub"):
        if key in batch:
            batch[key] = batch[key].to(device)

    out = model(batch)

    coords = np.asarray(batch["pet_coords"][0], dtype=int)
    heat = out["heat_tiles"][0].detach().cpu().numpy().astype(np.float32)[: len(coords)]
    sub_probs = torch.softmax(out["sub_logits"], dim=-1)[0].detach().cpu().numpy().astype(np.float32)
    pred_class = int(np.argmax(sub_probs))
    confidence = float(sub_probs[pred_class])
    z_hot = out["z_hot"][0].detach().cpu().numpy().astype(np.float32)
    z_hot = z_hot / (np.linalg.norm(z_hot) + 1e-12)

    return {
        "coords": coords,
        "coord_tuples": [tuple(map(int, c)) for c in coords.tolist()],
        "heat": heat,
        "heat_norm": normalise01(heat),
        "sub_probs": sub_probs,
        "pred_class": pred_class,
        "confidence": confidence,
        "z_hot": z_hot,
    }


def deletion_indices(
    strategy: str,
    heat: np.ndarray,
    n_delete: int,
    rng: random.Random,
) -> list[int]:
    n = len(heat)
    if strategy == "top_attention":
        return np.argsort(-heat)[:n_delete].astype(int).tolist()
    if strategy == "low_attention":
        return np.argsort(heat)[:n_delete].astype(int).tolist()
    if strategy == "random":
        return rng.sample(list(range(n)), n_delete)
    raise ValueError(strategy)


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    if n_boot <= 0:
        return float("nan"), float("nan")
    means = []
    for _ in range(n_boot):
        sample = rng.choice(values, size=values.size, replace=True)
        means.append(float(np.mean(sample)))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(long_df: pd.DataFrame, ks: list[int], n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    group_cols = ["method", "deletion_strategy", "deletion_fraction"]
    rows = []
    for keys, g in long_df.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        row["n_rows"] = int(len(g))
        row["n_patients"] = int(g["patient_id"].astype(str).nunique())
        for metric in ["delta_confidence", "delta_embedding"]:
            vals = g[metric].to_numpy(float)
            lo, hi = bootstrap_ci(vals, rng, n_boot)
            row[f"{metric}_mean"] = float(np.nanmean(vals))
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        for k in ks:
            col = f"stability_at_{k}"
            if col in g.columns:
                vals = g[col].to_numpy(float)
                lo, hi = bootstrap_ci(vals, rng, n_boot)
                row[f"{col}_mean"] = float(np.nanmean(vals))
                row[f"{col}_ci_low"] = lo
                row[f"{col}_ci_high"] = hi
        rows.append(row)
    summary = pd.DataFrame(rows)

    # Paired top-vs-random effect. Random repeats are averaged per patient first.
    effect_rows = []
    for (method, frac), g in long_df.groupby(["method", "deletion_fraction"]):
        top = g[g["deletion_strategy"] == "top_attention"]
        rand = g[g["deletion_strategy"] == "random"]
        if top.empty or rand.empty:
            continue
        top_patient = top.groupby("patient_id", as_index=False).agg(
            top_delta_confidence=("delta_confidence", "mean"),
            top_delta_embedding=("delta_embedding", "mean"),
            **{f"top_stability_at_{k}": (f"stability_at_{k}", "mean") for k in ks if f"stability_at_{k}" in top.columns},
        )
        rand_patient = rand.groupby("patient_id", as_index=False).agg(
            random_delta_confidence=("delta_confidence", "mean"),
            random_delta_embedding=("delta_embedding", "mean"),
            **{f"random_stability_at_{k}": (f"stability_at_{k}", "mean") for k in ks if f"stability_at_{k}" in rand.columns},
        )
        m = top_patient.merge(rand_patient, on="patient_id", how="inner")
        if m.empty:
            continue
        row = {
            "method": method,
            "deletion_fraction": frac,
            "n_patients": int(len(m)),
            "top_minus_random_delta_confidence_mean": float((m["top_delta_confidence"] - m["random_delta_confidence"]).mean()),
            "top_minus_random_delta_embedding_mean": float((m["top_delta_embedding"] - m["random_delta_embedding"]).mean()),
        }
        for k in ks:
            tc, rc = f"top_stability_at_{k}", f"random_stability_at_{k}"
            if tc in m.columns and rc in m.columns:
                row[f"top_minus_random_stability_at_{k}_mean"] = float((m[tc] - m[rc]).mean())
        effect_rows.append(row)
    effects = pd.DataFrame(effect_rows)
    return summary, effects


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", required=True)
    p.add_argument("--clinical-csv", required=True)
    p.add_argument("--cv-manifest-csv", required=True)
    p.add_argument("--module1-csv", required=True)
    p.add_argument("--pet-json-folder", required=True)
    p.add_argument("--config-root", required=True)
    p.add_argument("--results-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--methods", default="B1,B2,B3")
    p.add_argument("--folds", default="1,2,3,4,5")
    p.add_argument("--fractions", default="0.05,0.10,0.20,0.30")
    p.add_argument("--deletion-strategies", default="top_attention,random,low_attention")
    p.add_argument("--random-repeats", type=int, default=25)
    p.add_argument("--ks", default="5,10")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--max-patients-per-fold", type=int, default=0, help="0 means all held-out patients.")
    p.add_argument("--min-remaining-tiles", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    methods = [m.upper() for m in parse_list(args.methods)]
    folds = parse_ints(args.folds)
    fractions = parse_floats(args.fractions)
    strategies = parse_list(args.deletion_strategies)
    ks = parse_ints(args.ks)

    unknown = sorted(set(strategies) - {"top_attention", "random", "low_attention"})
    if unknown:
        raise SystemExit(f"[FAIL] Unknown deletion strategies: {unknown}")

    clinical_csv = Path(args.clinical_csv)
    cv_manifest_csv = Path(args.cv_manifest_csv)
    module1_csv = Path(args.module1_csv)
    pet_json_folder = Path(args.pet_json_folder)
    config_root = Path(args.config_root)
    results_root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path, label, is_dir in [
        (clinical_csv, "clinical CSV", False),
        (cv_manifest_csv, "CV manifest", False),
        (module1_csv, "Module-1 CSV", False),
        (pet_json_folder, "PET JSON folder", True),
        (config_root, "config root", True),
        (results_root, "results root", True),
    ]:
        ok = path.is_dir() if is_dir else path.is_file()
        if not ok:
            raise SystemExit(f"[FAIL] Missing {label}: {path}")

    module1 = read_csv(module1_csv)
    if not {"patient_id", "z", "y", "x", "score"}.issubset(module1.columns):
        raise SystemExit("[FAIL] Module-1 CSV must contain patient_id,z,y,x,score")
    module1["patient_id"] = module1["patient_id"].astype(str)

    cv = read_csv(cv_manifest_csv)
    if not {"patient_id", "fold", "split"}.issubset(cv.columns):
        raise SystemExit("[FAIL] CV manifest must contain patient_id,fold,split")
    cv["patient_id"] = cv["patient_id"].astype(str)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and device.type != "cuda":
        print("[WARNING] CUDA requested but unavailable; using CPU.")

    rng_main = random.Random(args.seed)
    long_rows = []
    audit_rows = []

    with tempfile.TemporaryDirectory(prefix="attention_deletion_") as tmp:
        tmp_dir = Path(tmp)

        for fold in folds:
            fold_patients = cv.loc[
                (cv["fold"].astype(int) == int(fold))
                & (cv["split"].astype(str).str.lower() == "test"),
                "patient_id",
            ].astype(str).tolist()
            if args.max_patients_per_fold and len(fold_patients) > args.max_patients_per_fold:
                fold_patients = fold_patients[: args.max_patients_per_fold]

            for method in methods:
                cfg_path = config_root / f"{method.lower()}_fold_{fold}.yaml"
                ckpt_path = results_root / "internal_cv" / f"fold_{fold}" / method / "student_pet_only.pt"
                index_path = results_root / "internal_cv" / f"fold_{fold}" / method / "retrieval_index" / "index.npz"

                if not cfg_path.exists() or not ckpt_path.exists():
                    raise SystemExit(f"[FAIL] Missing {method} fold {fold} config/checkpoint.")

                cfg = cfg_from_yaml(cfg_path, pet_json_folder, module1_csv)
                model = instantiate_model(cfg, ckpt_path, device)

                gallery = None
                gallery_pids = None
                if index_path.exists():
                    idx = np.load(index_path, allow_pickle=True)
                    gallery = get_index_array(idx)
                    gallery_pids = get_index_pids(idx)
                else:
                    print(f"[WARNING] Missing retrieval index for {method} fold {fold}; stability metrics skipped.")

                for pid in fold_patients:
                    pid_dir = tmp_dir / f"{method}_fold{fold}_{pid}"
                    pid_dir.mkdir(parents=True, exist_ok=True)
                    original_module1 = pid_dir / "module1_original.csv"

                    try:
                        full_rows = module1[module1["patient_id"].astype(str) == str(pid)].copy()
                        if full_rows.empty:
                            audit_rows.append({"method": method, "fold": fold, "patient_id": pid, "status": "missing_module1"})
                            continue
                        full_rows.to_csv(original_module1, index=False)
                        original = run_model_for_patient(model, cfg, original_module1, pid, device)
                        n_tiles = len(original["coord_tuples"])
                        if n_tiles <= args.min_remaining_tiles:
                            audit_rows.append({"method": method, "fold": fold, "patient_id": pid, "status": "too_few_tiles", "n_tiles": n_tiles})
                            continue

                        orig_topk = {}
                        if gallery is not None and gallery_pids is not None:
                            for k in ks:
                                orig_topk[k] = topk_ids(original["z_hot"], gallery, gallery_pids, k, exclude_pid=pid)

                        for frac in fractions:
                            n_delete = max(1, int(round(frac * n_tiles)))
                            n_delete = min(n_delete, n_tiles - args.min_remaining_tiles)
                            if n_delete <= 0:
                                continue

                            for strategy in strategies:
                                repeats = args.random_repeats if strategy == "random" else 1
                                for rep in range(repeats):
                                    rng = random.Random(args.seed + fold * 100000 + rep * 1000 + len(pid))
                                    delete_idx = deletion_indices(strategy, original["heat_norm"], n_delete, rng)
                                    delete_coords = {original["coord_tuples"][i] for i in delete_idx}
                                    keep_coords = set(original["coord_tuples"]) - delete_coords

                                    subset_csv = pid_dir / f"module1_{strategy}_{frac}_{rep}.csv"
                                    write_subset_module1(module1, pid, keep_coords, subset_csv)

                                    try:
                                        deleted = run_model_for_patient(model, cfg, subset_csv, pid, device)
                                    except Exception as exc:
                                        audit_rows.append({
                                            "method": method, "fold": fold, "patient_id": pid,
                                            "status": "deleted_run_failed", "deletion_strategy": strategy,
                                            "deletion_fraction": frac, "repeat": rep, "message": str(exc),
                                        })
                                        continue

                                    cos_sim = cosine(original["z_hot"], deleted["z_hot"])
                                    row = {
                                        "method": method,
                                        "fold": fold,
                                        "patient_id": pid,
                                        "deletion_strategy": strategy,
                                        "deletion_fraction": frac,
                                        "random_repeat": rep if strategy == "random" else -1,
                                        "n_tiles_original": n_tiles,
                                        "n_tiles_deleted": int(n_delete),
                                        "n_tiles_remaining": int(len(deleted["coord_tuples"])),
                                        "original_pred_class": int(original["pred_class"]),
                                        "deleted_pred_class": int(deleted["pred_class"]),
                                        "original_confidence": float(original["confidence"]),
                                        "deleted_confidence": float(deleted["confidence"]),
                                        "delta_confidence": float(original["confidence"] - deleted["confidence"]),
                                        "embedding_cosine_similarity": float(cos_sim),
                                        "delta_embedding": float(1.0 - cos_sim),
                                    }
                                    if gallery is not None and gallery_pids is not None:
                                        for k in ks:
                                            deleted_topk = topk_ids(deleted["z_hot"], gallery, gallery_pids, k, exclude_pid=pid)
                                            denom = max(1, min(k, len(orig_topk.get(k, []))))
                                            row[f"stability_at_{k}"] = float(len(set(orig_topk[k]) & set(deleted_topk)) / denom)
                                    long_rows.append(row)
                        audit_rows.append({"method": method, "fold": fold, "patient_id": pid, "status": "ok", "n_tiles": n_tiles})
                    except Exception as exc:
                        audit_rows.append({"method": method, "fold": fold, "patient_id": pid, "status": "failed", "message": str(exc)})

    long_df = pd.DataFrame(long_rows)
    audit = pd.DataFrame(audit_rows)
    long_csv = out_dir / "attention_tile_deletion_long.csv"
    audit_csv = out_dir / "attention_tile_deletion_audit.csv"
    long_df.to_csv(long_csv, index=False)
    audit.to_csv(audit_csv, index=False)

    if long_df.empty:
        raise SystemExit(f"[FAIL] No attention deletion rows were produced. Review {audit_csv}")

    summary, effects = summarise(long_df, ks=ks, n_boot=args.n_boot, seed=args.seed)
    summary.to_csv(out_dir / "attention_tile_deletion_summary.csv", index=False)
    effects.to_csv(out_dir / "attention_tile_deletion_top_vs_random_effects.csv", index=False)

    protocol = {
        "study_tag": args.study_tag,
        "methods": methods,
        "folds": folds,
        "fractions": fractions,
        "deletion_strategies": strategies,
        "random_repeats": args.random_repeats,
        "ks": ks,
        "metric_interpretation": {
            "delta_confidence": "higher means deletion reduced model confidence more",
            "delta_embedding": "higher means deletion perturbed z_hot more",
            "stability_at_k": "lower means deletion changed retrieved neighbours more",
        },
        "faithfulness_expectation": [
            "top_attention delta_confidence > random delta_confidence",
            "top_attention delta_embedding > random delta_embedding",
            "top_attention stability_at_k < random stability_at_k",
        ],
    }
    (out_dir / "attention_tile_deletion_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    print(f"[OK] Attention tile deletion long results: {long_csv}")
    print(f"[OK] Summary: {out_dir / 'attention_tile_deletion_summary.csv'}")
    print(f"[OK] Top-vs-random effects: {out_dir / 'attention_tile_deletion_top_vs_random_effects.csv'}")
    print(f"[OK] Audit: {audit_csv}")


if __name__ == "__main__":
    main()
