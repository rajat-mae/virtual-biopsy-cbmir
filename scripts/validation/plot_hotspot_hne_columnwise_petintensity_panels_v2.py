#!/usr/bin/env python3
"""Plot H&E phenotype-column and PET-intensity hotspot validation panels.

This amended plotting script is intended for outputs from the amended
B3iTS-HVox hotspot validation script that compares hotspots against:

  1. patient-level H&E fractions:
       frac_neoplastic, frac_Inflammatory, frac_Connective

  2. original PET uptake/intensity values in hotspot-selected regions

  3. deletion faithfulness metrics

Why this version exists
-----------------------
A dominant-phenotype precision@k value can be artificially high, sometimes 1.0,
when most patients share the same dominant H&E phenotype class. Therefore this
script adds continuous, column-wise H&E resemblance plots. It evaluates whether
retrieved hotspot-neighbour patients resemble the query patient separately for:

  - frac_neoplastic
  - frac_Inflammatory
  - frac_Connective

It tries to use columns such as:
  query_frac_neoplastic, topk_mean_frac_neoplastic
  query_frac_Inflammatory, topk_mean_frac_Inflammatory
  query_frac_Connective, topk_mean_frac_Connective

If those are unavailable, it still produces the faithfulness and PET-intensity
panels from the available CSV files.

Expected input files
--------------------
The script will use whichever files are available in --in-dir:

  hotspot_hne_dominant_phenotype_retrieval_per_query.csv
  hotspot_hne_dominant_phenotype_retrieval_summary.csv
  hotspot_pet_intensity_per_patient.csv
  hotspot_pet_intensity_summary.csv
  faithfulness_pseudovoxel_deletion_long.csv
  faithfulness_pseudovoxel_deletion_summary.csv
  localisation_pseudovoxel_per_patient.csv
  hne_similarity_concordance_per_query.csv
  hne_similarity_concordance_summary.csv

Outputs
-------
  hotspot_hne_columnwise_petintensity_panel.png
  hotspot_hne_columnwise_petintensity_panel.pdf
  panel_plot_summary_tables/*.csv

Example
-------
python plot_hotspot_hne_columnwise_petintensity_panels.py \
  --in-dir results/pre_b4_fair_full_cv5_seed0/hotspot_validation_b3its_hvox \
  --out-dir results/pre_b4_fair_full_cv5_seed0/hotspot_validation_b3its_hvox/figures \
  --primary-k 5
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


HNE_COLS_DEFAULT = ["frac_neoplastic", "frac_Inflammatory", "frac_Connective"]
HNE_LABELS = {
    "frac_neoplastic": "Neoplastic",
    "frac_Inflammatory": "Inflammatory",
    "frac_Connective": "Connective",
}
REP_ORDER = ["z_top_subset", "z_hot_full", "z_global_full", "z_random_subset", "z_low_subset"]
REP_LABELS = {
    "z_top_subset": "Top-hotspot subset",
    "z_hot_full": "Full hotspot",
    "z_global_full": "Global",
    "z_random_subset": "Random subset",
    "z_low_subset": "Low-hotspot subset",
    "top_hotspot": "Top hotspot",
    "full_hotspot": "Full hotspot",
    "global": "Global",
    "random": "Random",
    "low_hotspot": "Low hotspot",
}
STRATEGY_ORDER = ["top_attention", "random", "low_attention"]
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
            return pd.read_csv(path, encoding=enc).loc[:, lambda d: ~d.columns.duplicated()].copy()
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def clean_label(text: str) -> str:
    text = str(text)
    return REP_LABELS.get(text, STRATEGY_LABELS.get(text, text.replace("_", " ")))


def sem(vals: Iterable[float]) -> float:
    x = np.asarray(list(vals), dtype=float)
    x = x[np.isfinite(x)]
    if x.size <= 1:
        return np.nan
    return float(np.std(x, ddof=1) / math.sqrt(x.size))


def mean_sem(df: pd.DataFrame, group_cols: list[str], metric: str) -> pd.DataFrame:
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


def representation_col(df: pd.DataFrame | None) -> str | None:
    return first_existing_col(df, ["representation", "embedding", "hotspot_representation", "subset", "method"])


def panel_missing(ax, title: str, message: str) -> None:
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")
    ax.text(
        0.5, 0.5, message,
        ha="center", va="center", fontsize=9, color="0.35",
        wrap=True, transform=ax.transAxes,
    )


def horizontal_bar(ax, df: pd.DataFrame, label_col: str, value_col: str, err_col: str | None,
                   title: str, xlabel: str, order: list[str] | None = None, zero_line: bool = True) -> None:
    if df is None or df.empty or label_col not in df.columns or value_col not in df.columns:
        panel_missing(ax, title, "Required columns not available.")
        return
    d = df.copy()
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d[np.isfinite(d[value_col])]
    if d.empty:
        panel_missing(ax, title, "No finite values available.")
        return
    if order:
        d["_order"] = d[label_col].map({v: i for i, v in enumerate(order)}).fillna(999)
        d = d.sort_values(["_order", value_col], ascending=[True, False])
    else:
        d = d.sort_values(value_col, ascending=True)

    y = np.arange(len(d))
    vals = d[value_col].to_numpy(float)
    errs = None
    if err_col and err_col in d.columns:
        errs = pd.to_numeric(d[err_col], errors="coerce").to_numpy(float)

    ax.barh(y, vals, xerr=errs, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels([clean_label(x) for x in d[label_col].astype(str)], fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    if zero_line:
        ax.axvline(0, linewidth=1, color="0.35")


def line_panel(ax, df: pd.DataFrame, x: str, y: str, group: str, yerr: str | None,
               title: str, ylabel: str, xlabel: str = "Deletion fraction (%)") -> None:
    if df is None or df.empty or x not in df.columns or y not in df.columns or group not in df.columns:
        panel_missing(ax, title, "Required columns not available.")
        return

    all_groups = STRATEGY_ORDER + [g for g in sorted(df[group].dropna().astype(str).unique()) if g not in STRATEGY_ORDER]
    for g in all_groups:
        sub = df[df[group].astype(str) == g].sort_values(x)
        if sub.empty:
            continue
        xx = pd.to_numeric(sub[x], errors="coerce").to_numpy(float)
        if np.nanmax(xx) <= 1.0:
            xx = xx * 100.0
        yy = pd.to_numeric(sub[y], errors="coerce").to_numpy(float)
        ee = None
        if yerr and yerr in sub.columns:
            ee = pd.to_numeric(sub[yerr], errors="coerce").to_numpy(float)
        ax.errorbar(xx, yy, yerr=ee, marker="o", capsize=3, linewidth=1.5, label=clean_label(g))
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=False)


def prepare_faithfulness(long_df: pd.DataFrame | None, summary_df: pd.DataFrame | None, metric: str) -> pd.DataFrame:
    if long_df is not None and not long_df.empty and metric in long_df.columns:
        return mean_sem(long_df, ["deletion_strategy", "deletion_fraction"], metric)

    if summary_df is not None and not summary_df.empty and f"{metric}_mean" in summary_df.columns:
        d = summary_df.copy()
        if f"{metric}_std" in d.columns and "n_rows" in d.columns:
            d[f"{metric}_sem"] = pd.to_numeric(d[f"{metric}_std"], errors="coerce") / np.sqrt(
                pd.to_numeric(d["n_rows"], errors="coerce").clip(lower=1)
            )
        return d
    return pd.DataFrame()


def prepare_top_minus_random(long_df: pd.DataFrame | None, metric: str) -> pd.DataFrame:
    if long_df is None or long_df.empty or metric not in long_df.columns:
        return pd.DataFrame()
    d = long_df.copy()
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d0 = (
        d.groupby(["fold", "patient_id", "deletion_fraction", "deletion_strategy"], dropna=False)[metric]
        .mean()
        .reset_index()
    )
    wide = d0.pivot_table(
        index=["fold", "patient_id", "deletion_fraction"],
        columns="deletion_strategy",
        values=metric,
        aggfunc="mean",
    ).reset_index()
    if "top_attention" not in wide.columns or "random" not in wide.columns:
        return pd.DataFrame()
    wide["top_minus_random"] = wide["top_attention"] - wide["random"]
    return mean_sem(wide, ["deletion_fraction"], "top_minus_random")


def prepare_hne_similarity_concordance(per_query: pd.DataFrame | None, summary: pd.DataFrame | None) -> pd.DataFrame:
    if per_query is not None and not per_query.empty and {"representation", "spearman_rho"}.issubset(per_query.columns):
        return mean_sem(per_query, ["representation"], "spearman_rho")
    if summary is not None and not summary.empty and "spearman_rho_mean" in summary.columns:
        d = summary.copy()
        if "spearman_rho_std" in d.columns and "n_rows" in d.columns:
            d["spearman_rho_sem"] = pd.to_numeric(d["spearman_rho_std"], errors="coerce") / np.sqrt(
                pd.to_numeric(d["n_rows"], errors="coerce").clip(lower=1)
            )
        return d
    return pd.DataFrame()


def prepare_hne_column_resemblance(per_query: pd.DataFrame | None,
                                   hne_cols: list[str],
                                   metric_mode: str = "negative_mae") -> pd.DataFrame:
    """Compute column-wise H&E resemblance.

    Required per-query columns are:
      query_<col> and topk_mean_<col>

    metric_mode:
      - negative_mae: value = -abs(query - topk_mean); closer to zero is better.
      - similarity: value = 1 - abs(query - topk_mean); larger is better if fractions are 0..1.
      - mae: value = abs(query - topk_mean); smaller is better.
    """
    if per_query is None or per_query.empty:
        return pd.DataFrame()

    rep_col = representation_col(per_query)
    if rep_col is None:
        rep_col = "representation"
        per_query = per_query.copy()
        per_query[rep_col] = "All"

    rows = []
    for col in hne_cols:
        q_col = f"query_{col}"
        t_col = f"topk_mean_{col}"
        alt_t_cols = [
            f"retrieved_mean_{col}",
            f"top_k_mean_{col}",
            f"gallery_mean_{col}",
            f"neighbor_mean_{col}",
        ]
        if t_col not in per_query.columns:
            t_col = first_existing_col(per_query, alt_t_cols)
        if q_col not in per_query.columns or t_col is None:
            continue

        d = per_query[[rep_col, q_col, t_col]].copy()
        d[q_col] = pd.to_numeric(d[q_col], errors="coerce")
        d[t_col] = pd.to_numeric(d[t_col], errors="coerce")
        d["abs_error"] = (d[q_col] - d[t_col]).abs()
        if metric_mode == "mae":
            d["value"] = d["abs_error"]
        elif metric_mode == "similarity":
            d["value"] = 1.0 - d["abs_error"]
        else:
            d["value"] = -d["abs_error"]
        d["hne_component"] = col
        d = d.rename(columns={rep_col: "representation"})
        rows.append(d[["representation", "hne_component", "value", "abs_error"]])

    if not rows:
        return pd.DataFrame()
    all_d = pd.concat(rows, ignore_index=True)
    out = (
        all_d.groupby(["representation", "hne_component"], dropna=False)
        .agg(value_mean=("value", "mean"),
             value_std=("value", "std"),
             n=("value", "count"),
             mae_mean=("abs_error", "mean"),
             mae_std=("abs_error", "std"))
        .reset_index()
    )
    out["value_sem"] = out["value_std"] / np.sqrt(out["n"].clip(lower=1))
    out["mae_sem"] = out["mae_std"] / np.sqrt(out["n"].clip(lower=1))
    return out


def plot_hne_component_grouped(ax, df: pd.DataFrame, title: str, metric_mode: str) -> None:
    if df is None or df.empty:
        panel_missing(
            ax,
            title,
            "Missing query/top-k H&E fraction columns.\nExpected query_frac_* and topk_mean_frac_* columns."
        )
        return

    # Use top-hotspot rows when available; otherwise all representations.
    if "z_top_subset" in set(df["representation"].astype(str)):
        d = df[df["representation"].astype(str) == "z_top_subset"].copy()
        subtitle = "Top-hotspot subset"
    else:
        d = df.copy()
        subtitle = "All available representations"

    d["_label"] = d["hne_component"].map(HNE_LABELS).fillna(d["hne_component"].astype(str))
    d = d.sort_values("_label")
    x = np.arange(len(d))

    if metric_mode == "mae":
        vals = pd.to_numeric(d["mae_mean"], errors="coerce").to_numpy(float)
        errs = pd.to_numeric(d["mae_sem"], errors="coerce").to_numpy(float)
        ylabel = "Mean absolute difference"
        ax.set_ylim(bottom=0)
    else:
        vals = pd.to_numeric(d["value_mean"], errors="coerce").to_numpy(float)
        errs = pd.to_numeric(d["value_sem"], errors="coerce").to_numpy(float)
        ylabel = "Resemblance score"
        ax.axhline(0, color="0.35", linewidth=1)

    ax.bar(x, vals, yerr=errs, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(d["_label"].tolist(), rotation=0, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title + f"\n({subtitle})", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)


def prepare_pet_intensity(summary: pd.DataFrame | None, per_patient: pd.DataFrame | None) -> tuple[pd.DataFrame, str | None]:
    candidates = [
        "selected_minus_active_raw_pet_mean",
        "selected_over_active_raw_pet_mean",
        "intratumour_top_minus_low_pet_mean",
        "top_minus_low_pet_mean",
        "top_hotspot_minus_low_hotspot_pet_mean",
        "spearman_hotspot_vs_raw_pet",
    ]
    df = per_patient if per_patient is not None and not per_patient.empty else summary
    metric = first_existing_col(df, candidates)
    if df is None or df.empty or metric is None:
        return pd.DataFrame(), None
    group_col = first_existing_col(df, ["selection", "comparison", "region", "status", "method"])
    if group_col is None:
        group_col = "comparison"
        df = df.copy()
        df[group_col] = "All patients"
    if per_patient is not None and df is per_patient:
        out = mean_sem(df, [group_col], metric)
    else:
        out = df.copy()
        if f"{metric}_mean" not in out.columns:
            out = mean_sem(out, [group_col], metric)
    out = out.rename(columns={group_col: "comparison"})
    return out, metric


def save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    if df is not None and not df.empty:
        table_dir = out_dir / "panel_plot_summary_tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(table_dir / name, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in-dir", required=True, help="Hotspot validation output directory.")
    ap.add_argument("--out-dir", default="", help="Figure output directory. Defaults to <in-dir>/figures.")
    ap.add_argument("--primary-k", type=int, default=5)
    ap.add_argument("--hne-cols", default=",".join(HNE_COLS_DEFAULT))
    ap.add_argument("--hne-metric-mode", choices=["negative_mae", "similarity", "mae"], default="negative_mae",
                    help="Column-wise H&E resemblance metric. negative_mae plots values closer to 0 as better.")
    ap.add_argument("--fig-prefix", default="hotspot_hne_columnwise_petintensity_panel")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--title", default="B3iTS-HVox hotspot validation against H&E components and PET uptake")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    hne_cols = [x.strip() for x in args.hne_cols.split(",") if x.strip()]

    # Read inputs.
    faith_long = read_csv_optional(in_dir / "faithfulness_pseudovoxel_deletion_long.csv")
    faith_sum = read_csv_optional(in_dir / "faithfulness_pseudovoxel_deletion_summary.csv")
    loc_patient = read_csv_optional(in_dir / "localisation_pseudovoxel_per_patient.csv")
    hne_query = read_csv_optional(in_dir / "hne_similarity_concordance_per_query.csv")
    hne_sum = read_csv_optional(in_dir / "hne_similarity_concordance_summary.csv")
    hne_dom_query = read_csv_optional(in_dir / "hotspot_hne_component_resemblance_per_query.csv")
    if hne_dom_query is None:
        hne_dom_query = read_csv_optional(in_dir / "hotspot_hne_dominant_phenotype_retrieval_per_query.csv")
    hne_dom_sum = read_csv_optional(in_dir / "hotspot_hne_component_resemblance_summary.csv")
    if hne_dom_sum is None:
        hne_dom_sum = read_csv_optional(in_dir / "hotspot_hne_dominant_phenotype_retrieval_summary.csv")
    pet_int_patient = read_csv_optional(in_dir / "hotspot_pet_intensity_per_patient.csv")
    pet_int_sum = read_csv_optional(in_dir / "hotspot_pet_intensity_summary.csv")

    # Prepare panels.
    hne_conc = prepare_hne_similarity_concordance(hne_query, hne_sum)
    hne_comp = prepare_hne_column_resemblance(hne_dom_query, hne_cols, metric_mode=args.hne_metric_mode)
    pet_int, pet_int_metric = prepare_pet_intensity(pet_int_sum, pet_int_patient)

    delta_emb = prepare_faithfulness(faith_long, faith_sum, "delta_embedding")
    stability_metric = f"stability_at_{args.primary_k}"
    stability = prepare_faithfulness(faith_long, faith_sum, stability_metric)
    top_minus_random = prepare_top_minus_random(faith_long, "delta_embedding")

    # Save data used for panels.
    save_table(hne_conc, out_dir, "panel_A_hne_similarity_concordance.csv")
    save_table(hne_comp, out_dir, "panel_B_hne_component_resemblance.csv")
    save_table(pet_int, out_dir, "panel_C_pet_intensity_plausibility.csv")
    save_table(delta_emb, out_dir, "panel_D_delta_embedding.csv")
    save_table(stability, out_dir, f"panel_E_stability_at_{args.primary_k}.csv")
    save_table(top_minus_random, out_dir, "panel_F_top_minus_random_delta_embedding.csv")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(args.title, fontsize=15, fontweight="bold", y=0.985)

    # A. Overall H&E similarity concordance.
    if not hne_conc.empty:
        horizontal_bar(
            axes[0, 0], hne_conc,
            label_col="representation",
            value_col="spearman_rho_mean",
            err_col="spearman_rho_sem" if "spearman_rho_sem" in hne_conc.columns else None,
            title="A. PET similarity vs H&E similarity",
            xlabel="Spearman rho",
            order=REP_ORDER,
            zero_line=True,
        )
    else:
        panel_missing(axes[0, 0], "A. PET similarity vs H&E similarity",
                      "Missing hne_similarity_concordance CSVs.")

    # B. Column-wise H&E component resemblance.
    plot_hne_component_grouped(
        axes[0, 1],
        hne_comp,
        "B. Column-wise H&E resemblance",
        args.hne_metric_mode,
    )

    # C. PET intensity plausibility.
    if not pet_int.empty and pet_int_metric:
        horizontal_bar(
            axes[0, 2], pet_int,
            label_col="comparison",
            value_col=f"{pet_int_metric}_mean",
            err_col=f"{pet_int_metric}_sem" if f"{pet_int_metric}_sem" in pet_int.columns else None,
            title="C. Hotspots vs original PET uptake",
            xlabel=pet_int_metric.replace("_", " "),
            order=None,
            zero_line=True,
        )
    else:
        # Fallback to original localisation file.
        fallback_metric = "intratumour_top_minus_low_pet_mean"
        fallback = mean_sem(loc_patient, ["status"], fallback_metric) if loc_patient is not None else pd.DataFrame()
        if not fallback.empty:
            horizontal_bar(
                axes[0, 2], fallback,
                label_col="status",
                value_col=f"{fallback_metric}_mean",
                err_col=f"{fallback_metric}_sem",
                title="C. Hotspots vs original PET uptake",
                xlabel="Top minus low hotspot PET uptake",
                order=None,
                zero_line=True,
            )
        else:
            panel_missing(axes[0, 2], "C. Hotspots vs original PET uptake",
                          "Missing PET-intensity CSVs.")

    # D. Embedding perturbation.
    line_panel(
        axes[1, 0], delta_emb,
        x="deletion_fraction",
        y="delta_embedding_mean",
        yerr="delta_embedding_sem",
        group="deletion_strategy",
        title="D. Hotspot embedding perturbation",
        ylabel="1 - cosine(original, deleted)",
    )

    # E. Retrieval stability.
    if not stability.empty:
        line_panel(
            axes[1, 1], stability,
            x="deletion_fraction",
            y=f"{stability_metric}_mean",
            yerr=f"{stability_metric}_sem",
            group="deletion_strategy",
            title=f"E. Retrieval stability@{args.primary_k}",
            ylabel=f"Stability@{args.primary_k}",
        )
        axes[1, 1].set_ylim(-0.02, 1.02)
    else:
        panel_missing(axes[1, 1], f"E. Retrieval stability@{args.primary_k}",
                      f"Missing {stability_metric}.")

    # F. Top-hotspot minus random perturbation.
    if not top_minus_random.empty:
        x = pd.to_numeric(top_minus_random["deletion_fraction"], errors="coerce").to_numpy(float)
        if np.nanmax(x) <= 1.0:
            x = x * 100.0
        y = pd.to_numeric(top_minus_random["top_minus_random_mean"], errors="coerce").to_numpy(float)
        e = pd.to_numeric(top_minus_random.get("top_minus_random_sem", pd.Series(np.nan, index=top_minus_random.index)),
                          errors="coerce").to_numpy(float)
        axes[1, 2].errorbar(x, y, yerr=e, marker="o", capsize=3, linewidth=1.5)
        axes[1, 2].axhline(0, color="0.35", linewidth=1)
        axes[1, 2].set_title("F. Top-hotspot minus random deletion", fontsize=11, fontweight="bold")
        axes[1, 2].set_xlabel("Deletion fraction (%)")
        axes[1, 2].set_ylabel("Δ hotspot perturbation")
        axes[1, 2].grid(True, alpha=0.25)
    else:
        panel_missing(axes[1, 2], "F. Top-hotspot minus random deletion",
                      "Missing paired top/random deletion data.")

    if args.hne_metric_mode == "negative_mae":
        hne_note = "Panel B reports -MAE between query and retrieved-neighbour H&E fractions; values closer to 0 indicate stronger resemblance."
    elif args.hne_metric_mode == "similarity":
        hne_note = "Panel B reports 1 - absolute difference between query and retrieved-neighbour H&E fractions; larger values indicate stronger resemblance."
    else:
        hne_note = "Panel B reports MAE between query and retrieved-neighbour H&E fractions; smaller values indicate stronger resemblance."

    fig.text(
        0.01, 0.01,
        hne_note + " Deletion panels test functional faithfulness. PET-intensity panel tests metabolic plausibility. "
        "All H&E analyses are patient-level and non-spatial.",
        fontsize=9,
        color="0.35"
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.955])

    png = out_dir / f"{args.fig_prefix}.png"
    pdf = out_dir / f"{args.fig_prefix}.pdf"
    fig.savefig(png, dpi=args.dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Saved: {png}")
    print(f"[OK] Saved: {pdf}")
    print(f"[OK] Saved panel summary CSVs in: {out_dir / 'panel_plot_summary_tables'}")


if __name__ == "__main__":
    main()
