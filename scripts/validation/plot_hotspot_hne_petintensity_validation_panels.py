#!/usr/bin/env python3
"""Plot panel figures for B3iTS-HVox hotspot validation outputs.

This script visualises whether model-identified hotspots are biologically and
metabolically plausible by combining three validation axes:

1) H&E phenotype concordance:
   Do hotspot-derived PET representations retrieve or resemble patients with
   similar H&E phenotype composition?

2) PET intensity plausibility:
   Do high-hotspot PET pseudo-voxels show higher original PET uptake than low
   or control regions?

3) Attention faithfulness:
   Does deleting high-hotspot pseudo-voxels perturb the hotspot embedding or
   retrieval stability more than deleting random or low-hotspot pseudo-voxels?

Expected input directory
------------------------
Use the output directory from the hotspot validation script, for example:

  results/<study_tag>/hotspot_validation_b3its_hvox

The script automatically uses whichever of the following files are present:

Core files from run_hotspot_validation_b3its_hvox.py:
  - faithfulness_pseudovoxel_deletion_long.csv
  - faithfulness_pseudovoxel_deletion_summary.csv
  - localisation_pseudovoxel_per_patient.csv
  - localisation_pseudovoxel_summary.csv
  - hne_similarity_concordance_per_query.csv
  - hne_similarity_concordance_summary.csv

Additional files from the amended H&E/PET-intensity validation script:
  - hotspot_hne_dominant_phenotype_retrieval_per_query.csv
  - hotspot_hne_dominant_phenotype_retrieval_summary.csv
  - hotspot_pet_intensity_per_patient.csv
  - hotspot_pet_intensity_summary.csv

Outputs
-------
  - hotspot_hne_petintensity_validation_panel.png
  - hotspot_hne_petintensity_validation_panel.pdf
  - panel_plot_summary_tables/*.csv
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STRATEGY_ORDER = ["top_attention", "random", "low_attention"]
REP_ORDER = ["z_top_subset", "z_hot_full", "z_global_full", "z_random_subset", "z_low_subset"]
REP_LABELS = {
    "z_top_subset": "Top-hotspot subset",
    "z_hot_full": "Full hotspot",
    "z_global_full": "Global",
    "z_random_subset": "Random subset",
    "z_low_subset": "Low-hotspot subset",
}
STRATEGY_LABELS = {
    "top_attention": "Top hotspot",
    "random": "Random",
    "low_attention": "Low hotspot",
}


def read_csv_optional(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    last = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            return df.loc[:, ~df.columns.duplicated()].copy()
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def sem(x: Iterable[float]) -> float:
    arr = np.asarray(list(x), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size <= 1:
        return np.nan
    return float(np.std(arr, ddof=1) / math.sqrt(arr.size))


def mean_ci_from_raw(df: pd.DataFrame | None, group_cols: list[str], metric: str) -> pd.DataFrame:
    if df is None or df.empty or metric not in df.columns:
        return pd.DataFrame()
    d = df.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    out = (
        d.groupby(group_cols, dropna=False)[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_std", "count": "n"})
    )
    out[f"{metric}_sem"] = out[f"{metric}_std"] / np.sqrt(out["n"].clip(lower=1))
    return out


def first_existing_col(df: pd.DataFrame | None, candidates: list[str]) -> str | None:
    if df is None:
        return None
    for c in candidates:
        if c in df.columns:
            return c
    return None


def clean_label(text: str) -> str:
    text = str(text)
    return REP_LABELS.get(text, STRATEGY_LABELS.get(text, text.replace("_", " ")))


def panel_missing(ax, title: str, message: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=9,
            color="0.35", wrap=True, transform=ax.transAxes)


def errorbar_line(ax, df: pd.DataFrame, x: str, y: str, group: str, yerr: str | None,
                  title: str, ylabel: str, xlabel: str = "Deletion fraction (%)") -> None:
    if df.empty or x not in df.columns or y not in df.columns or group not in df.columns:
        panel_missing(ax, title, "Required columns not available.")
        return
    order = STRATEGY_ORDER + [v for v in sorted(df[group].dropna().unique()) if v not in STRATEGY_ORDER]
    for g in order:
        sub = df[df[group] == g].sort_values(x)
        if sub.empty:
            continue
        xx = pd.to_numeric(sub[x], errors="coerce").to_numpy(float) * 100.0
        yy = pd.to_numeric(sub[y], errors="coerce").to_numpy(float)
        ee = None
        if yerr and yerr in sub.columns:
            ee = pd.to_numeric(sub[yerr], errors="coerce").to_numpy(float)
        ax.errorbar(xx, yy, yerr=ee, marker="o", capsize=3, linewidth=1.5, label=clean_label(g))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="both", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)


def horizontal_bar(ax, df: pd.DataFrame, label_col: str, value_col: str, err_col: str | None,
                   title: str, xlabel: str, order: list[str] | None = None) -> None:
    if df.empty or label_col not in df.columns or value_col not in df.columns:
        panel_missing(ax, title, "Required columns not available.")
        return
    d = df.copy()
    if order is not None:
        d["_order"] = d[label_col].map({v: i for i, v in enumerate(order)}).fillna(999)
        d = d.sort_values(["_order", value_col], ascending=[True, False])
    else:
        d = d.sort_values(value_col, ascending=True)
    d = d[np.isfinite(pd.to_numeric(d[value_col], errors="coerce"))]
    if d.empty:
        panel_missing(ax, title, "No finite values available.")
        return
    labels = [clean_label(x) for x in d[label_col].astype(str)]
    y = np.arange(len(d))
    vals = pd.to_numeric(d[value_col], errors="coerce").to_numpy(float)
    errs = None
    if err_col and err_col in d.columns:
        errs = pd.to_numeric(d[err_col], errors="coerce").to_numpy(float)
    ax.barh(y, vals, xerr=errs, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.axvline(0, linewidth=1, color="0.3")


def prepare_faithfulness(long_df: pd.DataFrame | None, summary_df: pd.DataFrame | None,
                         metric: str) -> pd.DataFrame:
    if long_df is not None and not long_df.empty and metric in long_df.columns:
        return mean_ci_from_raw(long_df, ["deletion_strategy", "deletion_fraction"], metric)
    if summary_df is not None and not summary_df.empty:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        n_col = "n_rows"
        if mean_col in summary_df.columns:
            d = summary_df.copy()
            if std_col in d.columns and n_col in d.columns:
                d[f"{metric}_sem"] = pd.to_numeric(d[std_col], errors="coerce") / np.sqrt(pd.to_numeric(d[n_col], errors="coerce").clip(lower=1))
            return d
    return pd.DataFrame()


def prepare_hne_concordance(per_query: pd.DataFrame | None, summary: pd.DataFrame | None) -> pd.DataFrame:
    if per_query is not None and not per_query.empty and {"representation", "spearman_rho"}.issubset(per_query.columns):
        return mean_ci_from_raw(per_query, ["representation"], "spearman_rho")
    if summary is not None and not summary.empty and "spearman_rho_mean" in summary.columns:
        d = summary.copy()
        if "spearman_rho_std" in d.columns and "n_rows" in d.columns:
            d["spearman_rho_sem"] = pd.to_numeric(d["spearman_rho_std"], errors="coerce") / np.sqrt(pd.to_numeric(d["n_rows"], errors="coerce").clip(lower=1))
        return d
    return pd.DataFrame()


def prepare_dominant_hne(summary: pd.DataFrame | None, per_query: pd.DataFrame | None, primary_k: int) -> tuple[pd.DataFrame, str | None]:
    candidates = [
        f"precision_at_{primary_k}", f"precision@{primary_k}", f"hit_at_{primary_k}",
        f"mrr_at_{primary_k}", f"ndcg_at_{primary_k}", "precision_at_k",
        "dominant_match_rate", "dominant_hne_match_rate", "same_dominant_hne_rate",
        "hit_at_k", "mrr_at_k", "ndcg_at_k",
    ]
    df = per_query if per_query is not None and not per_query.empty else summary
    metric = first_existing_col(df, candidates)
    if df is None or df.empty or metric is None:
        return pd.DataFrame(), None
    group_col = first_existing_col(df, ["representation", "embedding", "method", "subset", "hotspot_representation"])
    if group_col is None:
        group_col = "all"
        df = df.copy()
        df[group_col] = "All"
    if per_query is not None and df is per_query:
        out = mean_ci_from_raw(df, [group_col], metric)
    else:
        out = df.copy()
        if f"{metric}_mean" not in out.columns:
            out = mean_ci_from_raw(out, [group_col], metric)
    if f"{metric}_mean" not in out.columns and metric in out.columns:
        out = out.rename(columns={metric: f"{metric}_mean"})
    out = out.rename(columns={group_col: "representation"})
    return out, metric


def prepare_pet_intensity(summary: pd.DataFrame | None, per_patient: pd.DataFrame | None) -> tuple[pd.DataFrame, str | None]:
    candidates = [
        "selected_minus_active_raw_pet_mean", "selected_over_active_raw_pet_mean",
        "intratumour_top_minus_low_pet_mean", "top_minus_low_pet_mean",
        "top_hotspot_minus_low_hotspot_pet_mean", "spearman_hotspot_vs_raw_pet",
    ]
    df = per_patient if per_patient is not None and not per_patient.empty else summary
    metric = first_existing_col(df, candidates)
    if df is None or df.empty or metric is None:
        return pd.DataFrame(), None
    group_col = first_existing_col(df, ["selection", "comparison", "region", "status", "method"])
    if group_col is None:
        group_col = "all"
        df = df.copy()
        df[group_col] = "All patients"
    if per_patient is not None and df is per_patient:
        out = mean_ci_from_raw(df, [group_col], metric)
    else:
        out = df.copy()
        if f"{metric}_mean" not in out.columns:
            out = mean_ci_from_raw(out, [group_col], metric)
    out = out.rename(columns={group_col: "comparison"})
    return out, metric


def prepare_top_minus_random(long_df: pd.DataFrame | None, metric: str) -> pd.DataFrame:
    if long_df is None or long_df.empty or metric not in long_df.columns:
        return pd.DataFrame()
    d = long_df.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d0 = d.groupby(["fold", "patient_id", "deletion_fraction", "deletion_strategy"], dropna=False)[metric].mean().reset_index()
    wide = d0.pivot_table(index=["fold", "patient_id", "deletion_fraction"], columns="deletion_strategy", values=metric, aggfunc="mean").reset_index()
    if "top_attention" not in wide.columns or "random" not in wide.columns:
        return pd.DataFrame()
    wide["top_minus_random"] = wide["top_attention"] - wide["random"]
    return mean_ci_from_raw(wide, ["deletion_fraction"], "top_minus_random")


def save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    if df is not None and not df.empty:
        (out_dir / "panel_plot_summary_tables").mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "panel_plot_summary_tables" / name, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", required=True, help="Hotspot validation output directory.")
    ap.add_argument("--out-dir", default="", help="Figure output directory. Defaults to <in-dir>/figures.")
    ap.add_argument("--primary-k", type=int, default=5)
    ap.add_argument("--fig-prefix", default="hotspot_hne_petintensity_validation_panel")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--title", default="B3iTS-HVox hotspot validation against H&E phenotype heterogeneity and PET uptake")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    faith_long = read_csv_optional(in_dir / "faithfulness_pseudovoxel_deletion_long.csv")
    faith_sum = read_csv_optional(in_dir / "faithfulness_pseudovoxel_deletion_summary.csv")
    loc_patient = read_csv_optional(in_dir / "localisation_pseudovoxel_per_patient.csv")
    hne_query = read_csv_optional(in_dir / "hne_similarity_concordance_per_query.csv")
    hne_sum = read_csv_optional(in_dir / "hne_similarity_concordance_summary.csv")
    hne_dom_query = read_csv_optional(in_dir / "hotspot_hne_dominant_phenotype_retrieval_per_query.csv")
    hne_dom_sum = read_csv_optional(in_dir / "hotspot_hne_dominant_phenotype_retrieval_summary.csv")
    pet_int_patient = read_csv_optional(in_dir / "hotspot_pet_intensity_per_patient.csv")
    pet_int_sum = read_csv_optional(in_dir / "hotspot_pet_intensity_summary.csv")

    delta_emb = prepare_faithfulness(faith_long, faith_sum, "delta_embedding")
    stability_metric = f"stability_at_{args.primary_k}"
    stability = prepare_faithfulness(faith_long, faith_sum, stability_metric)
    hne_conc = prepare_hne_concordance(hne_query, hne_sum)
    hne_dom, hne_dom_metric = prepare_dominant_hne(hne_dom_sum, hne_dom_query, args.primary_k)
    pet_int, pet_int_metric = prepare_pet_intensity(pet_int_sum, pet_int_patient)
    top_minus_random = prepare_top_minus_random(faith_long, "delta_embedding")

    save_table(delta_emb, out_dir, "panel_delta_embedding.csv")
    save_table(stability, out_dir, f"panel_stability_at_{args.primary_k}.csv")
    save_table(hne_conc, out_dir, "panel_hne_similarity_concordance.csv")
    save_table(hne_dom, out_dir, "panel_hne_dominant_retrieval.csv")
    save_table(pet_int, out_dir, "panel_pet_intensity_plausibility.csv")
    save_table(top_minus_random, out_dir, "panel_top_minus_random_delta_embedding.csv")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(args.title, fontsize=15, fontweight="bold", y=0.98)

    if not hne_conc.empty:
        horizontal_bar(axes[0, 0], hne_conc, "representation", "spearman_rho_mean",
                       "spearman_rho_sem" if "spearman_rho_sem" in hne_conc.columns else None,
                       "A. PET similarity vs H&E phenotype similarity", "Spearman rho", REP_ORDER)
    else:
        panel_missing(axes[0, 0], "A. PET similarity vs H&E phenotype similarity", "Missing hne_similarity_concordance CSVs.")

    if not hne_dom.empty and hne_dom_metric:
        horizontal_bar(axes[0, 1], hne_dom, "representation", f"{hne_dom_metric}_mean",
                       f"{hne_dom_metric}_sem" if f"{hne_dom_metric}_sem" in hne_dom.columns else None,
                       "B. Dominant H&E phenotype retrieval", clean_label(hne_dom_metric), REP_ORDER)
    else:
        panel_missing(axes[0, 1], "B. Dominant H&E phenotype retrieval", "Missing hotspot_hne_dominant_phenotype_retrieval CSVs.")

    if not pet_int.empty and pet_int_metric:
        horizontal_bar(axes[0, 2], pet_int, "comparison", f"{pet_int_metric}_mean",
                       f"{pet_int_metric}_sem" if f"{pet_int_metric}_sem" in pet_int.columns else None,
                       "C. Hotspots vs original PET uptake", clean_label(pet_int_metric), None)
    else:
        fallback_metric = "intratumour_top_minus_low_pet_mean"
        fallback = mean_ci_from_raw(loc_patient, ["status"], fallback_metric) if loc_patient is not None else pd.DataFrame()
        if not fallback.empty:
            horizontal_bar(axes[0, 2], fallback, "status", f"{fallback_metric}_mean", f"{fallback_metric}_sem",
                           "C. Hotspots vs original PET uptake", "Top minus low hotspot PET uptake", None)
        else:
            panel_missing(axes[0, 2], "C. Hotspots vs original PET uptake", "Missing PET-intensity columns.")

    errorbar_line(axes[1, 0], delta_emb, "deletion_fraction", "delta_embedding_mean", "deletion_strategy",
                  "delta_embedding_sem", "D. Hotspot embedding perturbation", "1 - cosine(original, deleted)")

    if stability.empty:
        panel_missing(axes[1, 1], f"E. Retrieval stability@{args.primary_k}", f"Missing stability_at_{args.primary_k}.")
    else:
        errorbar_line(axes[1, 1], stability, "deletion_fraction", f"{stability_metric}_mean", "deletion_strategy",
                      f"{stability_metric}_sem", f"E. Retrieval stability@{args.primary_k}", f"Stability@{args.primary_k}")
        axes[1, 1].set_ylim(-0.02, 1.02)

    if not top_minus_random.empty:
        axes[1, 2].errorbar(pd.to_numeric(top_minus_random["deletion_fraction"], errors="coerce").to_numpy(float) * 100,
                            pd.to_numeric(top_minus_random["top_minus_random_mean"], errors="coerce").to_numpy(float),
                            yerr=pd.to_numeric(top_minus_random.get("top_minus_random_sem", pd.Series(np.nan, index=top_minus_random.index)), errors="coerce").to_numpy(float),
                            marker="o", capsize=3, linewidth=1.5)
        axes[1, 2].axhline(0, color="0.35", linewidth=1)
        axes[1, 2].set_title("F. Top-hotspot minus random deletion", fontsize=11, fontweight="bold")
        axes[1, 2].set_xlabel("Deletion fraction (%)")
        axes[1, 2].set_ylabel("Δ hotspot perturbation")
        axes[1, 2].grid(True, axis="both", alpha=0.25)
    else:
        panel_missing(axes[1, 2], "F. Top-hotspot minus random deletion", "Missing paired top/random deletion data.")

    fig.text(0.01, 0.01,
             "Interpretation: positive H&E concordance and higher top-hotspot PET uptake support biological/metabolic plausibility; "
             "larger top-hotspot deletion effects support functional faithfulness. These are non-spatial patient-level validations.",
             fontsize=9, color="0.35")
    fig.tight_layout(rect=[0, 0.035, 1, 0.955])

    png = out_dir / f"{args.fig_prefix}.png"
    pdf = out_dir / f"{args.fig_prefix}.pdf"
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved panel figure: {png}")
    print(f"[OK] Saved panel figure: {pdf}")
    print(f"[OK] Saved numeric summaries: {out_dir / 'panel_plot_summary_tables'}")


if __name__ == "__main__":
    main()
