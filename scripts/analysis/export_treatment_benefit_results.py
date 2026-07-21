#!/usr/bin/env python3
"""Export treatment-benefit evidence results into one folder.

This standalone script is designed for the B1/B2/B3 virtual-biopsy repository.
It saves all treatment-benefit result tables and figures in a single output
folder.

Core analyses
-------------
1. Treatment_Group retrieval performance
   - held-out test-set mAP/mMV/Accuracy across B1/B2/B3, external, ablation methods.

2. Survival/outcome retrieval performance
   - held-out test-set Survival retrieval performance using the same methods.

3. Neighbour-derived treatment-benefit score
   For each held-out query patient:
       BenefitScore(i) =
           mean over top-k retrieved neighbours of
           1[neighbour has same Treatment_Group as query AND favourable outcome]

   This is computed from:
       benchmark/fold_test_label_tables/per_query_retrieval_long.csv

4. Benefit-stratum enrichment
   - high versus low benefit score using within-method median split.
   - favourable outcome rate by stratum, fold, method and treatment group.

5. Kaplan-Meier survival plots, if duration/event columns are supplied.
   - high versus low benefit-score strata overall and within treatment groups.

6. Cox treatment-interaction model, if duration/event columns are supplied.
   - duration ~ benefit_score + treatment dummies + benefit_score × treatment dummies
   - optionally adjusted for clinical covariates such as Clinical_Stage and Sex.

7. Attention/tile-deletion faithfulness, if available.
   - copies/summarises deletion tables and generates simple plots.

All outputs are saved under:
    results/<study_tag>/visualisations/treatment_benefit_results/

Important interpretation
------------------------
This script demonstrates treatment-associated benefit signals in retrospective
observational data. It does not prove causal treatment efficacy.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_METHODS = [
    "B3_hotspot",
    "B3_global",
    "B2_hotspot",
    "B2_global",
    "B1_hotspot",
    "B1_global",
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
]

DEFAULT_INTERNAL = {
    "B3_hotspot", "B3_global",
    "B2_hotspot", "B2_global",
    "B1_hotspot", "B1_global",
}

DEFAULT_EXTERNAL = {
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
}

DEFAULT_FAVOURABLE_VALUES = [
    "Alive with NSR",
    "Alive with disease",
    "Complete response",
    "Responder",
    "Benefit",
    "Benefited",
    "Favourable",
    "Favorable",
    "Long survival",
]

METRIC_COLS = ["Accuracy@k_mean", "mMV@k_mean", "mAP@k_mean"]


def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def safe_name(text: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_") or "item"


def read_csv_robust(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": out_dir,
        "tables": out_dir / "tables",
        "figures": out_dir / "figures",
        "audits": out_dir / "audits",
        "copied_inputs": out_dir / "copied_inputs",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.study_tag:
        results_dir = Path(args.results_root) / args.study_tag
    else:
        results_dir = Path(args.results_dir)

    benchmark_dir = Path(args.benchmark_dir) if args.benchmark_dir else results_dir / "benchmark"
    fold_tables_dir = Path(args.fold_tables_dir) if args.fold_tables_dir else benchmark_dir / "fold_test_label_tables"
    deletion_dir = Path(args.deletion_dir) if args.deletion_dir else results_dir / "attention_faithfulness_tile_deletion"

    clinical_csv = Path(args.clinical_csv) if args.clinical_csv else Path("data") / "fair_pre_b4" / args.study_tag / "clinical_labels_common.csv"
    if args.clinical_csv == "" and not clinical_csv.exists() and args.study_tag:
        alt = Path("data") / "common_cohorts" / args.study_tag / "clinical_labels_common.csv"
        if alt.exists():
            clinical_csv = alt

    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "visualisations" / "treatment_benefit_results"

    return {
        "results_dir": results_dir,
        "benchmark_dir": benchmark_dir,
        "fold_tables_dir": fold_tables_dir,
        "per_fold_metrics": fold_tables_dir / "per_fold_metrics_long.csv",
        "per_query_retrieval": fold_tables_dir / "per_query_retrieval_long.csv",
        "clinical_csv": clinical_csv,
        "deletion_dir": deletion_dir,
        "out_dir": out_dir,
    }


def copy_if_exists(path: Path, dest_dir: Path) -> str:
    if path.exists():
        dest = dest_dir / path.name
        shutil.copy2(path, dest)
        return str(dest)
    return ""


def method_group(method: str) -> str:
    if method in DEFAULT_INTERNAL:
        return "Internal"
    if method in DEFAULT_EXTERNAL:
        return "External"
    return "Other"


def method_order_key(method: str, order: list[str]) -> tuple[int, str]:
    try:
        return order.index(method), method
    except ValueError:
        return len(order) + 1, method


def metric_short(metric: str) -> str:
    if "mAP" in metric:
        return "mAP"
    if "mMV" in metric:
        return "mMV"
    if "Accuracy" in metric:
        return "Accuracy"
    return safe_name(metric)


def load_required_inputs(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    missing = []
    for key in ["per_fold_metrics", "per_query_retrieval", "clinical_csv"]:
        if not paths[key].exists():
            missing.append((key, str(paths[key])))
    if missing:
        msg = "\n".join([f"  {k}: {p}" for k, p in missing])
        raise SystemExit(f"[FAIL] Missing required inputs:\n{msg}")

    metrics = read_csv_robust(paths["per_fold_metrics"])
    queries = read_csv_robust(paths["per_query_retrieval"])
    clinical = read_csv_robust(paths["clinical_csv"])

    for col in ["method", "fold", "label_col", "k"]:
        if col not in metrics.columns:
            raise SystemExit(f"[FAIL] per_fold_metrics is missing column: {col}")
    for col in ["method", "fold", "label_col", "k", "query_patient_id", "retrieved_patient_ids"]:
        if col not in queries.columns:
            raise SystemExit(f"[FAIL] per_query_retrieval is missing column: {col}")
    if "patient_id" not in clinical.columns:
        raise SystemExit("[FAIL] clinical_csv must contain patient_id")

    clinical["patient_id"] = clinical["patient_id"].astype(str).str.strip()
    queries["query_patient_id"] = queries["query_patient_id"].astype(str).str.strip()
    metrics["method"] = metrics["method"].astype(str)
    queries["method"] = queries["method"].astype(str)
    return metrics, queries, clinical


def derive_favourable_outcome(
    clinical: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = clinical.copy()
    audit = {
        "favourable_definition": "",
        "favourable_col": args.favourable_col,
        "favourable_positive_values": parse_list(args.favourable_positive_values),
        "time_col": args.time_col,
        "event_col": args.event_col,
        "survival_col": args.survival_col,
    }

    if args.favourable_col:
        if args.favourable_col not in out.columns:
            raise SystemExit(f"[FAIL] favourable_col not found: {args.favourable_col}")
        positives = set(parse_list(args.favourable_positive_values))
        if positives:
            out["favourable_outcome"] = out[args.favourable_col].astype(str).str.strip().isin(positives).astype(int)
            audit["favourable_definition"] = f"{args.favourable_col} in {sorted(positives)}"
        else:
            out["favourable_outcome"] = pd.to_numeric(out[args.favourable_col], errors="coerce").fillna(0).astype(int)
            audit["favourable_definition"] = f"numeric {args.favourable_col} == 1"
        return out, audit

    if args.time_col and args.time_col in out.columns:
        times = pd.to_numeric(out[args.time_col], errors="coerce")
        median_time = float(times.dropna().median())
        out["favourable_outcome"] = (times > median_time).astype("Int64")
        audit["favourable_definition"] = f"{args.time_col} > cohort median ({median_time:.3f})"
        audit["median_time"] = median_time
        return out, audit

    if args.survival_col and args.survival_col in out.columns:
        positives = set(parse_list(args.favourable_positive_values) or DEFAULT_FAVOURABLE_VALUES)
        out["favourable_outcome"] = out[args.survival_col].astype(str).str.strip().isin(positives).astype(int)
        audit["favourable_definition"] = f"{args.survival_col} in {sorted(positives)}"
        return out, audit

    # Fallback: if Survival column exists.
    if "Survival" in out.columns:
        positives = set(parse_list(args.favourable_positive_values) or DEFAULT_FAVOURABLE_VALUES)
        out["favourable_outcome"] = out["Survival"].astype(str).str.strip().isin(positives).astype(int)
        audit["survival_col"] = "Survival"
        audit["favourable_definition"] = f"Survival in {sorted(positives)}"
        return out, audit

    raise SystemExit(
        "[FAIL] Could not derive favourable_outcome. Provide --favourable-col or --time-col, "
        "or ensure a Survival column is present."
    )


def split_ids(text: Any) -> list[str]:
    if pd.isna(text):
        return []
    s = str(text)
    if not s:
        return []
    # per_query_retrieval_long uses semicolon-separated IDs
    if ";" in s:
        return [x.strip() for x in s.split(";") if x.strip()]
    if "," in s:
        return [x.strip() for x in s.split(",") if x.strip()]
    return [s.strip()]


def compute_benefit_scores(
    queries: pd.DataFrame,
    clinical: pd.DataFrame,
    args: argparse.Namespace,
    methods: list[str],
) -> pd.DataFrame:
    clinical_idx = clinical.set_index("patient_id", drop=False)
    rows = []

    q = queries[
        (queries["label_col"].astype(str) == args.treatment_col)
        & (queries["k"].astype(int) == int(args.primary_k))
        & (queries["method"].isin(methods))
    ].copy()

    if q.empty:
        raise SystemExit(
            f"[FAIL] No per-query retrieval rows found for label_col={args.treatment_col} "
            f"and k={args.primary_k}."
        )

    for _, r in q.iterrows():
        qid = str(r["query_patient_id"]).strip()
        if qid not in clinical_idx.index:
            continue

        qclin = clinical_idx.loc[qid]
        if isinstance(qclin, pd.DataFrame):
            qclin = qclin.iloc[0]

        q_treatment = str(qclin.get(args.treatment_col, "")).strip()
        q_fav = qclin.get("favourable_outcome", np.nan)
        q_time = qclin.get(args.time_col, np.nan) if args.time_col else np.nan
        q_event = qclin.get(args.event_col, np.nan) if args.event_col else np.nan

        retrieved = split_ids(r.get("retrieved_patient_ids", ""))
        neighbour_rows = []
        for rank, nid in enumerate(retrieved, start=1):
            if nid not in clinical_idx.index:
                continue
            nclin = clinical_idx.loc[nid]
            if isinstance(nclin, pd.DataFrame):
                nclin = nclin.iloc[0]
            n_treatment = str(nclin.get(args.treatment_col, "")).strip()
            n_fav = nclin.get("favourable_outcome", np.nan)
            same_treat = int(n_treatment == q_treatment and q_treatment != "")
            fav = int(n_fav) if pd.notna(n_fav) else np.nan
            neighbour_rows.append({
                "neighbour_patient_id": nid,
                "rank": rank,
                "neighbour_treatment": n_treatment,
                "same_treatment": same_treat,
                "neighbour_favourable": fav,
                "same_treatment_and_favourable": same_treat * fav if pd.notna(fav) else np.nan,
            })

        n_neigh = len(neighbour_rows)
        if n_neigh:
            stf = [x["same_treatment_and_favourable"] for x in neighbour_rows if pd.notna(x["same_treatment_and_favourable"])]
            st = [x["same_treatment"] for x in neighbour_rows if pd.notna(x["same_treatment"])]
            favs = [x["neighbour_favourable"] for x in neighbour_rows if pd.notna(x["neighbour_favourable"])]
            benefit_score = float(np.mean(stf)) if stf else np.nan
            same_treatment_rate = float(np.mean(st)) if st else np.nan
            favourable_rate = float(np.mean(favs)) if favs else np.nan
        else:
            benefit_score = np.nan
            same_treatment_rate = np.nan
            favourable_rate = np.nan

        row = {
            "patient_id": qid,
            "method": r["method"],
            "fold": int(r["fold"]),
            "k": int(r["k"]),
            "treatment_group": q_treatment,
            "observed_favourable_outcome": q_fav,
            "benefit_score": benefit_score,
            "same_treatment_rate_in_neighbours": same_treatment_rate,
            "favourable_rate_in_neighbours": favourable_rate,
            "n_retrieved_neighbours_with_clinical": int(n_neigh),
            "retrieved_patient_ids": ";".join([x["neighbour_patient_id"] for x in neighbour_rows]),
        }
        if args.time_col:
            row[args.time_col] = q_time
        if args.event_col:
            row[args.event_col] = q_event
        for cov in parse_list(args.covariates):
            if cov in qclin.index:
                row[cov] = qclin[cov]
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("[FAIL] No benefit-score rows could be created after clinical merge.")

    # Within-method median split avoids one method's score scale dominating.
    out["benefit_stratum"] = ""
    for method, g in out.groupby("method"):
        med = float(pd.to_numeric(g["benefit_score"], errors="coerce").dropna().median())
        out.loc[g.index, "benefit_score_median_within_method"] = med
        out.loc[g.index, "benefit_stratum"] = np.where(
            pd.to_numeric(g["benefit_score"], errors="coerce") >= med,
            "High benefit-score",
            "Low benefit-score",
        )
    return out


def summarize_retrieval_metrics(
    metrics: pd.DataFrame,
    methods: list[str],
    labels: list[str],
    ks: list[int],
) -> pd.DataFrame:
    df = metrics[
        metrics["method"].isin(methods)
        & metrics["label_col"].astype(str).isin(labels)
        & metrics["k"].astype(int).isin(ks)
    ].copy()

    rows = []
    for (label, method, k), g in df.groupby(["label_col", "method", "k"], dropna=False):
        row = {
            "label_col": label,
            "method": method,
            "method_group": method_group(method),
            "k": int(k),
            "n_folds": int(g["fold"].nunique()),
            "n_queries_total": int(pd.to_numeric(g.get("n_queries", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if "n_queries" in g.columns else np.nan,
        }
        for metric in METRIC_COLS:
            if metric in g.columns:
                vals = pd.to_numeric(g[metric], errors="coerce").dropna().astype(float).values
                row[f"{metric}_mean_percent"] = round(float(np.mean(vals)) * 100.0, 1) if vals.size else np.nan
                row[f"{metric}_sd_percent"] = round(float(np.std(vals, ddof=1)) * 100.0, 1) if vals.size > 1 else 0.0 if vals.size == 1 else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["method_order"] = out["method"].map(lambda x: method_order_key(x, methods)[0])
    return out.sort_values(["label_col", "k", "method_order"]).drop(columns=["method_order"])


def summarize_benefit_scores(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Overall stratum enrichment
    rows = []
    for (method, fold, stratum), g in scores.groupby(["method", "fold", "benefit_stratum"], dropna=False):
        fav = pd.to_numeric(g["observed_favourable_outcome"], errors="coerce")
        rows.append({
            "method": method,
            "fold": int(fold),
            "benefit_stratum": stratum,
            "n": int(len(g)),
            "mean_benefit_score": float(pd.to_numeric(g["benefit_score"], errors="coerce").mean()),
            "favourable_rate_percent": round(float(fav.mean()) * 100.0, 1) if fav.notna().any() else np.nan,
        })
    per_fold = pd.DataFrame(rows)

    summary_rows = []
    for (method, stratum), g in scores.groupby(["method", "benefit_stratum"], dropna=False):
        fav = pd.to_numeric(g["observed_favourable_outcome"], errors="coerce")
        summary_rows.append({
            "method": method,
            "benefit_stratum": stratum,
            "n": int(len(g)),
            "mean_benefit_score": round(float(pd.to_numeric(g["benefit_score"], errors="coerce").mean()), 3),
            "favourable_rate_percent": round(float(fav.mean()) * 100.0, 1) if fav.notna().any() else np.nan,
            "favourable_rate_sd_across_folds_percent": round(float(per_fold[(per_fold["method"] == method) & (per_fold["benefit_stratum"] == stratum)]["favourable_rate_percent"].std()), 1),
        })
    summary = pd.DataFrame(summary_rows)
    return per_fold, summary


def summarize_benefit_by_treatment(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, treatment, stratum), g in scores.groupby(["method", "treatment_group", "benefit_stratum"], dropna=False):
        fav = pd.to_numeric(g["observed_favourable_outcome"], errors="coerce")
        rows.append({
            "method": method,
            "treatment_group": treatment,
            "benefit_stratum": stratum,
            "n": int(len(g)),
            "mean_benefit_score": round(float(pd.to_numeric(g["benefit_score"], errors="coerce").mean()), 3),
            "favourable_rate_percent": round(float(fav.mean()) * 100.0, 1) if fav.notna().any() else np.nan,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["method", "treatment_group", "benefit_stratum"])


def save_fig(fig: plt.Figure, base: Path) -> list[str]:
    paths = []
    for ext in ["png", "pdf"]:
        p = base.with_suffix(f".{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(str(p))
    plt.close(fig)
    return paths


def plot_retrieval_bar(summary: pd.DataFrame, figures: Path, label: str, metric: str, k: int, methods: list[str]) -> list[str]:
    df = summary[(summary["label_col"] == label) & (summary["k"] == k)].copy()
    if df.empty:
        return []
    mean_col = f"{metric}_mean_percent"
    sd_col = f"{metric}_sd_percent"
    if mean_col not in df.columns:
        return []
    df["order"] = df["method"].map(lambda x: method_order_key(x, methods)[0])
    df = df.sort_values("order")
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(df) + 1.2)))
    ax.barh(y, df[mean_col].astype(float), xerr=df[sd_col].fillna(0).astype(float), capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(df["method"])
    ax.invert_yaxis()
    ax.set_xlabel(f"{metric_short(metric)}@{k} (%)")
    ax.set_title(f"Test-set retrieval: {label} ({metric_short(metric)}@{k})", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    fig.tight_layout()
    return save_fig(fig, figures / f"retrieval_{safe_name(label)}_{safe_name(metric_short(metric))}_k{k}")


def plot_benefit_enrichment(summary: pd.DataFrame, figures: Path, methods: list[str]) -> list[str]:
    if summary.empty:
        return []
    df = summary.copy()
    df["method_order"] = df["method"].map(lambda x: method_order_key(x, methods)[0])
    df = df.sort_values(["method_order", "benefit_stratum"])
    methods_present = df["method"].drop_duplicates().tolist()
    x = np.arange(len(methods_present))
    width = 0.36

    high = df[df["benefit_stratum"].str.contains("High", case=False, na=False)].set_index("method")
    low = df[df["benefit_stratum"].str.contains("Low", case=False, na=False)].set_index("method")

    high_vals = [high.loc[m, "favourable_rate_percent"] if m in high.index else np.nan for m in methods_present]
    low_vals = [low.loc[m, "favourable_rate_percent"] if m in low.index else np.nan for m in methods_present]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width / 2, low_vals, width, label="Low benefit-score")
    ax.bar(x + width / 2, high_vals, width, label="High benefit-score")
    ax.set_xticks(x)
    ax.set_xticklabels(methods_present, rotation=30, ha="right")
    ax.set_ylabel("Observed favourable outcome (%)")
    ax.set_title("Observed favourable outcome by neighbour-derived benefit stratum", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend()
    fig.tight_layout()
    return save_fig(fig, figures / "benefit_score_favourable_outcome_enrichment")


def plot_benefit_by_treatment(by_treatment: pd.DataFrame, figures: Path, reference_method: str) -> list[str]:
    df = by_treatment[by_treatment["method"] == reference_method].copy()
    if df.empty:
        return []
    treatments = df["treatment_group"].dropna().astype(str).unique().tolist()
    if not treatments:
        return []
    x = np.arange(len(treatments))
    width = 0.36
    low = df[df["benefit_stratum"].str.contains("Low", case=False, na=False)].set_index("treatment_group")
    high = df[df["benefit_stratum"].str.contains("High", case=False, na=False)].set_index("treatment_group")
    low_vals = [low.loc[t, "favourable_rate_percent"] if t in low.index else np.nan for t in treatments]
    high_vals = [high.loc[t, "favourable_rate_percent"] if t in high.index else np.nan for t in treatments]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width / 2, low_vals, width, label="Low benefit-score")
    ax.bar(x + width / 2, high_vals, width, label="High benefit-score")
    ax.set_xticks(x)
    ax.set_xticklabels(treatments, rotation=30, ha="right")
    ax.set_ylabel("Observed favourable outcome (%)")
    ax.set_title(f"{reference_method}: benefit strata within treatment groups", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend()
    fig.tight_layout()
    return save_fig(fig, figures / f"benefit_by_treatment_{safe_name(reference_method)}")


def km_curve_arrays(duration: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Simple Kaplan-Meier implementation.
    order = np.argsort(duration)
    t = duration[order]
    e = event[order]
    unique_times = np.unique(t[e == 1])
    surv = []
    times = []
    s = 1.0
    for ut in unique_times:
        at_risk = np.sum(t >= ut)
        events = np.sum((t == ut) & (e == 1))
        if at_risk > 0:
            s *= (1.0 - events / at_risk)
        times.append(ut)
        surv.append(s)
    if not times:
        return np.array([0.0]), np.array([1.0])
    return np.asarray([0.0] + times), np.asarray([1.0] + surv)


def plot_km(scores: pd.DataFrame, figures: Path, args: argparse.Namespace, method: str) -> list[str]:
    if not args.time_col or not args.event_col:
        return []
    if args.time_col not in scores.columns or args.event_col not in scores.columns:
        return []
    df = scores[scores["method"] == method].copy()
    df[args.time_col] = pd.to_numeric(df[args.time_col], errors="coerce")
    df[args.event_col] = pd.to_numeric(df[args.event_col], errors="coerce")
    df = df.dropna(subset=[args.time_col, args.event_col, "benefit_stratum"])
    if df.empty:
        return []

    paths = []
    # Overall
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for stratum, g in df.groupby("benefit_stratum"):
        t, s = km_curve_arrays(g[args.time_col].values.astype(float), g[args.event_col].values.astype(int))
        ax.step(t, s, where="post", label=f"{stratum} (n={len(g)})")
    ax.set_xlabel(args.time_col)
    ax.set_ylabel("Survival probability")
    ax.set_title(f"{method}: survival by benefit-score stratum", fontweight="bold")
    ax.grid(linestyle=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    paths.extend(save_fig(fig, figures / f"km_overall_{safe_name(method)}"))

    # Per treatment group
    for treatment, gtr in df.groupby("treatment_group"):
        if gtr["benefit_stratum"].nunique() < 2 or len(gtr) < args.min_km_group_size:
            continue
        fig, ax = plt.subplots(figsize=(7, 5.2))
        for stratum, g in gtr.groupby("benefit_stratum"):
            if len(g) < 2:
                continue
            t, s = km_curve_arrays(g[args.time_col].values.astype(float), g[args.event_col].values.astype(int))
            ax.step(t, s, where="post", label=f"{stratum} (n={len(g)})")
        ax.set_xlabel(args.time_col)
        ax.set_ylabel("Survival probability")
        ax.set_title(f"{method}: {treatment}", fontweight="bold")
        ax.grid(linestyle=":", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        paths.extend(save_fig(fig, figures / f"km_{safe_name(method)}_{safe_name(treatment)}"))

    return paths


def run_cox_interaction(scores: pd.DataFrame, args: argparse.Namespace, tables: Path) -> pd.DataFrame:
    if not args.time_col or not args.event_col:
        return pd.DataFrame([{"status": "skipped", "reason": "time/event columns not supplied"}])

    try:
        from lifelines import CoxPHFitter
    except Exception as exc:
        return pd.DataFrame([{"status": "skipped", "reason": f"lifelines not available: {exc}"}])

    rows = []
    covariates = parse_list(args.covariates)
    for method, g in scores.groupby("method"):
        df = g.copy()
        df[args.time_col] = pd.to_numeric(df[args.time_col], errors="coerce")
        df[args.event_col] = pd.to_numeric(df[args.event_col], errors="coerce")
        df["benefit_score"] = pd.to_numeric(df["benefit_score"], errors="coerce")
        df = df.dropna(subset=[args.time_col, args.event_col, "benefit_score", "treatment_group"])
        if df.empty or df["treatment_group"].nunique() < 2:
            rows.append({"method": method, "status": "skipped", "reason": "insufficient treatment groups/events"})
            continue

        # z-score benefit
        sd = df["benefit_score"].std()
        df["benefit_score_z"] = (df["benefit_score"] - df["benefit_score"].mean()) / (sd if sd and np.isfinite(sd) else 1.0)

        model_cols = [args.time_col, args.event_col, "benefit_score_z", "treatment_group"]
        for cov in covariates:
            if cov in df.columns:
                model_cols.append(cov)
        mdf = df[model_cols].copy()

        # One-hot treatment and covariates.
        cat_cols = ["treatment_group"] + [c for c in covariates if c in mdf.columns and not pd.api.types.is_numeric_dtype(mdf[c])]
        mdf = pd.get_dummies(mdf, columns=cat_cols, drop_first=True)

        # Numeric covariates.
        for c in list(mdf.columns):
            if c not in [args.time_col, args.event_col]:
                mdf[c] = pd.to_numeric(mdf[c], errors="coerce")

        # Add interactions benefit_score_z × treatment dummies.
        treatment_dummy_cols = [c for c in mdf.columns if c.startswith("treatment_group_")]
        for c in treatment_dummy_cols:
            mdf[f"benefit_x_{c}"] = mdf["benefit_score_z"] * mdf[c]

        mdf = mdf.replace([np.inf, -np.inf], np.nan).dropna()
        if len(mdf) < 10:
            rows.append({"method": method, "status": "skipped", "reason": "too few complete Cox rows"})
            continue

        try:
            cph = CoxPHFitter(penalizer=args.cox_penalizer)
            cph.fit(mdf, duration_col=args.time_col, event_col=args.event_col)
            summ = cph.summary.reset_index().rename(columns={"covariate": "term", "index": "term"})
            summ["method"] = method
            summ["status"] = "fit"
            summ.to_csv(tables / f"cox_interaction_{safe_name(method)}.csv", index=False)
            rows.extend(summ.to_dict("records"))
        except Exception as exc:
            rows.append({"method": method, "status": "failed", "reason": str(exc)})

    return pd.DataFrame(rows)


def plot_cox_forest(cox: pd.DataFrame, figures: Path, reference_method: str) -> list[str]:
    if cox.empty or "status" not in cox.columns:
        return []
    df = cox[(cox["status"] == "fit")].copy()
    if df.empty or "term" not in df.columns:
        return []
    df = df[df["term"].astype(str).str.startswith("benefit_x_treatment_group_") | (df["term"].astype(str) == "benefit_score_z")]
    if df.empty:
        return []

    # Prefer reference method if available.
    if reference_method in set(df["method"]):
        dfp = df[df["method"] == reference_method].copy()
    else:
        dfp = df.copy()

    if "exp(coef)" not in dfp.columns:
        return []
    term_col = "term"
    lower_col = "exp(coef) lower 95%" if "exp(coef) lower 95%" in dfp.columns else None
    upper_col = "exp(coef) upper 95%" if "exp(coef) upper 95%" in dfp.columns else None

    y = np.arange(len(dfp))
    hr = pd.to_numeric(dfp["exp(coef)"], errors="coerce").values
    if lower_col and upper_col:
        lo = pd.to_numeric(dfp[lower_col], errors="coerce").values
        hi = pd.to_numeric(dfp[upper_col], errors="coerce").values
        xerr = np.vstack([hr - lo, hi - hr])
    else:
        xerr = None

    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(dfp) + 1.5)))
    ax.errorbar(hr, y, xerr=xerr, fmt="o", capsize=3)
    ax.axvline(1.0, linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(dfp[term_col].astype(str).str.replace("benefit_x_treatment_group_", "Benefit × ", regex=False))
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Hazard ratio")
    ax.set_title(f"Cox treatment-interaction terms: {dfp['method'].iloc[0] if dfp['method'].nunique()==1 else 'all methods'}", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    return save_fig(fig, figures / f"cox_interaction_forest_{safe_name(reference_method)}")


def process_deletion(paths: dict[str, Path], dirs: dict[str, Path]) -> tuple[pd.DataFrame, list[str]]:
    ddir = paths["deletion_dir"]
    rows = []
    fig_paths = []
    if not ddir.exists():
        return pd.DataFrame([{"status": "not_found", "deletion_dir": str(ddir)}]), fig_paths

    candidates = [
        "attention_tile_deletion_long.csv",
        "attention_tile_deletion_summary.csv",
        "attention_tile_deletion_top_vs_random_effects.csv",
        "attention_tile_deletion_audit.csv",
    ]
    for fname in candidates:
        src = ddir / fname
        copied = copy_if_exists(src, dirs["copied_inputs"])
        rows.append({"file": fname, "source": str(src), "copied_to": copied, "exists": src.exists()})

    long_path = ddir / "attention_tile_deletion_long.csv"
    if long_path.exists():
        df = read_csv_robust(long_path)
        df.to_csv(dirs["tables"] / "deletion_faithfulness_long.csv", index=False)
        # Simple plot for first numeric metric.
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in {"fold", "k", "seed"}]
        cond_col = None
        for c in ["deletion_condition", "condition", "deletion_type", "strategy", "mask_type"]:
            if c in df.columns:
                cond_col = c
                break
        if numeric_cols and cond_col:
            metric = numeric_cols[0]
            conds = sorted(df[cond_col].astype(str).unique())
            data = [pd.to_numeric(df[df[cond_col].astype(str) == c][metric], errors="coerce").dropna().values for c in conds]
            fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(conds) + 2), 5))
            ax.boxplot(data, labels=conds, showmeans=True)
            ax.set_title("Attention/tile-deletion faithfulness", fontweight="bold")
            ax.set_ylabel(metric)
            ax.grid(axis="y", linestyle=":", alpha=0.4)
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
            fig.tight_layout()
            fig_paths.extend(save_fig(fig, dirs["figures"] / f"deletion_faithfulness_{safe_name(metric)}"))
    return pd.DataFrame(rows), fig_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-tag", default="")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--results-dir", default="")
    parser.add_argument("--benchmark-dir", default="")
    parser.add_argument("--fold-tables-dir", default="")
    parser.add_argument("--deletion-dir", default="")
    parser.add_argument("--clinical-csv", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--reference-method", default="B3_hotspot")
    parser.add_argument("--primary-k", type=int, default=5)
    parser.add_argument("--ks", default="1,3,5,7,10")
    parser.add_argument("--treatment-col", default="Treatment_Group")
    parser.add_argument("--survival-col", default="Survival")
    parser.add_argument("--favourable-col", default="")
    parser.add_argument("--favourable-positive-values", default=",".join(DEFAULT_FAVOURABLE_VALUES))
    parser.add_argument("--time-col", default="")
    parser.add_argument("--event-col", default="")
    parser.add_argument("--covariates", default="Clinical_Stage,Sex")
    parser.add_argument("--min-km-group-size", type=int, default=5)
    parser.add_argument("--cox-penalizer", type=float, default=0.1)
    parser.add_argument("--skip-deletion", action="store_true")
    args = parser.parse_args()

    paths = resolve_paths(args)
    dirs = ensure_dirs(paths["out_dir"])
    methods = parse_list(args.methods)
    ks = [int(x) for x in parse_list(args.ks)]

    metrics, queries, clinical = load_required_inputs(paths)
    clinical, fav_audit = derive_favourable_outcome(clinical, args)

    # Save copied inputs/audits.
    for key in ["per_fold_metrics", "per_query_retrieval", "clinical_csv"]:
        copy_if_exists(paths[key], dirs["copied_inputs"])

    (dirs["audits"] / "input_paths.json").write_text(json.dumps({k: str(v) for k, v in paths.items()}, indent=2), encoding="utf-8")
    (dirs["audits"] / "favourable_outcome_definition.json").write_text(json.dumps(fav_audit, indent=2), encoding="utf-8")

    # 1-2. Retrieval summaries for treatment and survival.
    retrieval_summary = summarize_retrieval_metrics(
        metrics=metrics,
        methods=methods,
        labels=[args.treatment_col, args.survival_col],
        ks=ks,
    )
    retrieval_summary.to_csv(dirs["tables"] / "retrieval_treatment_survival_summary.csv", index=False)

    figure_manifest = []

    for label in [args.treatment_col, args.survival_col]:
        for metric in ["mAP@k_mean", "mMV@k_mean", "Accuracy@k_mean"]:
            figure_manifest += plot_retrieval_bar(retrieval_summary, dirs["figures"], label, metric, args.primary_k, methods)

    # 3. Benefit scores.
    benefit_scores = compute_benefit_scores(
        queries=queries,
        clinical=clinical,
        args=args,
        methods=methods,
    )
    benefit_scores.to_csv(dirs["tables"] / "neighbour_treatment_benefit_scores.csv", index=False)

    # 4. Enrichment.
    benefit_per_fold, benefit_summary = summarize_benefit_scores(benefit_scores)
    by_treatment = summarize_benefit_by_treatment(benefit_scores)
    benefit_per_fold.to_csv(dirs["tables"] / "benefit_stratum_enrichment_per_fold.csv", index=False)
    benefit_summary.to_csv(dirs["tables"] / "benefit_stratum_enrichment_summary.csv", index=False)
    by_treatment.to_csv(dirs["tables"] / "benefit_stratum_by_treatment_group.csv", index=False)

    figure_manifest += plot_benefit_enrichment(benefit_summary, dirs["figures"], methods)
    figure_manifest += plot_benefit_by_treatment(by_treatment, dirs["figures"], args.reference_method)

    # 5. KM plots.
    figure_manifest += plot_km(benefit_scores, dirs["figures"], args, args.reference_method)

    # 6. Cox interaction.
    cox = run_cox_interaction(benefit_scores, args, dirs["tables"])
    cox.to_csv(dirs["tables"] / "cox_treatment_interaction_summary.csv", index=False)
    figure_manifest += plot_cox_forest(cox, dirs["figures"], args.reference_method)

    # 7. Deletion faithfulness.
    if not args.skip_deletion:
        deletion_audit, deletion_figs = process_deletion(paths, dirs)
        deletion_audit.to_csv(dirs["tables"] / "deletion_faithfulness_file_audit.csv", index=False)
        figure_manifest += deletion_figs

    # High-level manifest.
    table_manifest = []
    for p in sorted(dirs["tables"].glob("*.csv")):
        try:
            n = len(pd.read_csv(p))
        except Exception:
            n = np.nan
        table_manifest.append({"table": str(p), "n_rows": n})
    pd.DataFrame(table_manifest).to_csv(dirs["root"] / "table_manifest.csv", index=False)
    pd.DataFrame({"figure": figure_manifest}).to_csv(dirs["root"] / "figure_manifest.csv", index=False)

    report = {
        "status": "ok",
        "out_dir": str(dirs["root"]),
        "reference_method": args.reference_method,
        "primary_k": args.primary_k,
        "favourable_outcome_definition": fav_audit,
        "n_benefit_score_rows": int(len(benefit_scores)),
        "n_tables": int(len(table_manifest)),
        "n_figures": int(len(figure_manifest)),
        "interpretation_note": (
            "These are treatment-associated benefit signals from retrospective observational data; "
            "they should not be interpreted as causal treatment efficacy."
        ),
    }
    (dirs["root"] / "treatment_benefit_results_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[OK] Treatment-benefit result folder: {dirs['root']}")
    print(f"[OK] Tables: {dirs['tables']}")
    print(f"[OK] Figures: {dirs['figures']}")
    print(f"[OK] Manifest: {dirs['root'] / 'treatment_benefit_results_manifest.json'}")


if __name__ == "__main__":
    main()
