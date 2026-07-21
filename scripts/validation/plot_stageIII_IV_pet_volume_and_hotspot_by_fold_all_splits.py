#!/usr/bin/env python3
"""
Plot Stage III vs Stage IV original PET tumour volume and hotspot-class
distributions using train, validation and test patients within each fold.

Figure layout:
  Panel A:
    Original PET tumour volume by fold, comparing Stage III vs Stage IV.
    By default this uses the patient-level count of active tumour locations
    from the original PET tumour grid, default column: n_active_locations.
    If a physical volume column is available (for example tumour_volume_ml),
    it can be supplied through --tumour-volume-col.

  Panels B-F:
    One panel per fold, showing Stage III vs Stage IV percentage of tumour
    volume assigned to each generated hotspot/prototype class:
      - aggressiveness
      - instability
      - suppression

Default hotspot y-axis:
  Percentage of active tumour volume assigned to class
  = 100 * n_class_locations / n_active_locations

Expected main input:
  hotspot_class_hne_pet_per_patient.csv

Expected labels CSV:
  patient_id, Clinical_Stage

Optional CV manifest:
  patient_id, fold, split
where split should contain values such as train, val and test.
By default, train, validation and test rows are retained.

Example
-------
python scripts/validation/plot_stageIII_IV_pet_volume_and_hotspot_by_fold_all_splits.py \
  --classwise-csv results/pre_b4_fair_full_cv5_seed7/hotspot_validation_b3its_hvox/hotspot_class_hne_pet_per_patient.csv \
  --labels-csv data/fair_pre_b4/pre_b4_fair_full_cv5_seed7/clinical_labels_common.csv \
  --cv-manifest-csv data/splits/cv5_seed7/cv_manifest_long.csv \
  --out-dir results/pre_b4_fair_full_cv5_seed7/hotspot_validation_b3its_hvox/figures \
  --prototype-order aggressiveness,instability,suppression \
  --stage-col Clinical_Stage \
  --stages III,IV \
  --split-values train,val,test
"""

from __future__ import annotations

import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_PROTOTYPE_ORDER = ["aggressiveness", "instability", "suppression"]


def read_csv_any(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def parse_list(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def normalise_stage(x: str) -> str:
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    s = s.replace("CLINICAL_", "").replace("STAGE", "").replace("  ", " ").strip()
    s = s.replace("STG", "").strip()
    if s.startswith("III"):
        return "III"
    if s.startswith("IV"):
        return "IV"
    if s == "3":
        return "III"
    if s == "4":
        return "IV"
    return s


def ensure_patient_id(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "patient_id" not in df.columns:
        candidates = [c for c in df.columns if c.lower() in {"patient", "patientid", "pid", "id", "case_id"}]
        if candidates:
            df = df.rename(columns={candidates[0]: "patient_id"})
        else:
            raise ValueError(f"{name} is missing a patient_id column.")
    df["patient_id"] = df["patient_id"].astype(str)
    return df


def infer_split_col(df: pd.DataFrame, split_col: str | None) -> str | None:
    if split_col and split_col in df.columns:
        return split_col
    for c in ["split", "set", "subset", "partition", "role", "cohort"]:
        if c in df.columns:
            return c
    return None


def infer_fold_col(df: pd.DataFrame, fold_col: str, required: bool = True) -> str | None:
    """Infer fold column, allowing graceful fallback when manifest lacks fold."""
    if fold_col and fold_col in df.columns:
        return fold_col

    candidates = [
        "fold", "Fold", "cv_fold", "CV_Fold", "fold_id", "Fold_ID",
        "fold_idx", "fold_index", "fold_number", "outer_fold",
        "Outer_Fold", "split_fold", "test_fold", "cv", "CV", "kfold"
    ]
    for c in candidates:
        if c in df.columns:
            return c

    if required:
        raise ValueError(
            f"Could not find fold column. Tried '{fold_col}' and common alternatives. "
            f"Available columns are: {list(df.columns)}"
        )
    return None


def filter_to_splits_using_manifest(class_df: pd.DataFrame,
                                    cv_manifest: pd.DataFrame,
                                    fold_col: str,
                                    split_col: str | None,
                                    split_values: list[str] | None) -> pd.DataFrame:
    """Keep train/val/test rows from the manifest.

    Preferred filtering is patient_id + fold + split. If the CV manifest has no
    fold column, the function falls back to patient_id + split only and preserves
    the fold column already present in the classwise output.
    """
    cv_manifest = ensure_patient_id(cv_manifest.copy(), "CV manifest")
    class_df = ensure_patient_id(class_df.copy(), "classwise CSV")

    class_fold_col = infer_fold_col(class_df, fold_col, required=True)
    class_df = class_df.rename(columns={class_fold_col: "fold"})
    class_df["fold"] = class_df["fold"].astype(str)

    cv_fold_col = infer_fold_col(cv_manifest, fold_col, required=False)
    if cv_fold_col is not None:
        cv_manifest = cv_manifest.rename(columns={cv_fold_col: "fold"})
        cv_manifest["fold"] = cv_manifest["fold"].astype(str)
        merge_cols = ["patient_id", "fold"]
    else:
        print(
            "[WARN] CV manifest has no fold column; using patient_id-only matching. "
            "Fold labels will be preserved from the classwise CSV."
        )
        merge_cols = ["patient_id"]

    sp_col = infer_split_col(cv_manifest, split_col)
    if sp_col is None:
        print(
            "[WARN] No split column found in CV manifest. No train/val/test filtering will be applied. "
            f"Available columns are: {list(cv_manifest.columns)}"
        )
        keep = cv_manifest[merge_cols].drop_duplicates()
    else:
        cv_manifest["_split_norm"] = cv_manifest[sp_col].astype(str).str.lower().str.strip()
        if split_values is None or len(split_values) == 0 or any(str(x).lower() == "all" for x in split_values):
            split_rows = cv_manifest.copy()
            print("[INFO] Retaining all split values from manifest.")
        else:
            split_values_lower = {str(x).lower().strip() for x in split_values}
            split_rows = cv_manifest[cv_manifest["_split_norm"].isin(split_values_lower)].copy()
            if split_rows.empty:
                observed = sorted(cv_manifest["_split_norm"].dropna().unique().tolist())
                raise ValueError(
                    f"No rows found using --split-values={split_values}. "
                    f"Observed values in '{sp_col}': {observed}"
                )
            print(f"[INFO] Retaining split values: {sorted(split_values_lower)}")
        keep = split_rows[merge_cols].drop_duplicates()

    before = len(class_df)
    out = class_df.merge(keep, on=merge_cols, how="inner")
    after = len(out)
    print(
        f"[INFO] Manifest filtering retained {after}/{before} patient-prototype rows "
        f"using columns {merge_cols}."
    )
    return out


def add_stage_labels(class_df: pd.DataFrame,
                     labels_df: pd.DataFrame,
                     stage_col: str) -> pd.DataFrame:
    labels_df = ensure_patient_id(labels_df.copy(), "labels CSV")
    if stage_col not in labels_df.columns:
        raise ValueError(f"Stage column '{stage_col}' not found in labels CSV.")

    stage_df = labels_df[["patient_id", stage_col]].copy()
    stage_df["Clinical_Stage_Group"] = stage_df[stage_col].map(normalise_stage)
    return class_df.merge(stage_df[["patient_id", "Clinical_Stage_Group"]], on="patient_id", how="left")


def prepare_plot_df(class_df: pd.DataFrame,
                    labels_df: pd.DataFrame,
                    stage_col: str,
                    prototype_order: list[str],
                    value_mode: str,
                    fold_col: str) -> tuple[pd.DataFrame, str]:
    class_df = ensure_patient_id(class_df, "classwise CSV").copy()

    class_fold_col = infer_fold_col(class_df, fold_col)
    if class_fold_col != "fold":
        class_df = class_df.rename(columns={class_fold_col: "fold"})

    required = [
        "patient_id", "fold", "prototype_name", "n_class_locations", "n_active_locations",
        "hard_class_hotspot_fraction", "soft_class_hotspot_fraction"
    ]
    missing = [c for c in required if c not in class_df.columns]
    if missing:
        raise ValueError(f"classwise CSV is missing required columns: {missing}")

    d = class_df.copy()
    d["prototype_name"] = d["prototype_name"].astype(str)
    d["fold"] = d["fold"].astype(str)

    d["tumour_volume_pct"] = 100.0 * pd.to_numeric(d["n_class_locations"], errors="coerce") / (
        pd.to_numeric(d["n_active_locations"], errors="coerce").replace(0, np.nan)
    )
    d["hard_hotspot_pct"] = 100.0 * pd.to_numeric(d["hard_class_hotspot_fraction"], errors="coerce")
    d["soft_hotspot_pct"] = 100.0 * pd.to_numeric(d["soft_class_hotspot_fraction"], errors="coerce")

    if value_mode == "tumour_volume_pct":
        d["plot_value"] = d["tumour_volume_pct"]
        ylab = "Tumour volume assigned to class (%)"
    elif value_mode == "hard_hotspot_pct":
        d["plot_value"] = d["hard_hotspot_pct"]
        ylab = "Hotspot-weighted fraction assigned to class (%)"
    elif value_mode == "soft_hotspot_pct":
        d["plot_value"] = d["soft_hotspot_pct"]
        ylab = "Soft hotspot-weighted fraction assigned to class (%)"
    else:
        raise ValueError(f"Unknown value mode: {value_mode}")

    out = add_stage_labels(d, labels_df, stage_col)
    out = out[out["prototype_name"].isin(prototype_order)].copy()
    out["prototype_name"] = pd.Categorical(out["prototype_name"], categories=prototype_order, ordered=True)
    return out, ylab


def p_to_star(p):
    if pd.isna(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def compute_pvalue(vals_a: np.ndarray, vals_b: np.ndarray) -> float:
    vals_a = vals_a[np.isfinite(vals_a)]
    vals_b = vals_b[np.isfinite(vals_b)]
    if len(vals_a) < 2 or len(vals_b) < 2:
        return np.nan
    try:
        from scipy.stats import ttest_ind
        return float(ttest_ind(vals_a, vals_b, equal_var=False, nan_policy="omit").pvalue)
    except Exception:
        return np.nan


def add_sig_bracket(ax, x1, x2, y, h, text, fontsize=8):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.8, color="black")
    ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=fontsize)


def fold_sort_key(x):
    try:
        return int(str(x).replace("fold", "").replace("_", ""))
    except Exception:
        return str(x)


def draw_pet_volume_panel(ax,
                          patient_df: pd.DataFrame,
                          folds: list[str],
                          stages: list[str],
                          stage_colors: list[str],
                          volume_col: str,
                          volume_label: str,
                          show_legend: bool = True):
    """Panel A: original PET tumour volume by fold and stage."""
    if volume_col not in patient_df.columns:
        raise ValueError(
            f"Tumour volume column '{volume_col}' not found. "
            f"Available columns include: {list(patient_df.columns)[:25]}"
        )

    d = patient_df.copy()
    d[volume_col] = pd.to_numeric(d[volume_col], errors="coerce")
    d = d[pd.notna(d[volume_col])].copy()

    summary = (
        d.groupby(["fold", "Clinical_Stage_Group"], dropna=False)[volume_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["count"].clip(lower=1))

    width = 0.34
    x = np.arange(len(folds))
    offsets = {stages[0]: -width / 2, stages[1]: width / 2}
    color_map = {stages[0]: stage_colors[0], stages[1]: stage_colors[1]}

    for st in stages:
        ds = summary[summary["Clinical_Stage_Group"] == st].copy()
        ds = ds.set_index("fold").reindex(folds).reset_index()
        xpos = x + offsets[st]
        ax.bar(
            xpos,
            pd.to_numeric(ds["mean"], errors="coerce").to_numpy(float),
            width=width,
            yerr=pd.to_numeric(ds["sem"], errors="coerce").to_numpy(float),
            capsize=3,
            color=color_map[st],
            edgecolor="black",
            linewidth=0.8,
            alpha=0.9,
            label=f"Stage {st}",
        )

    rng = np.random.default_rng(2027)
    point_colors = {stages[0]: "#111111", stages[1]: "#666666"}
    for i, fold in enumerate(folds):
        for st in stages:
            dp = d[(d["fold"].astype(str) == str(fold)) & (d["Clinical_Stage_Group"] == st)].copy()
            vals = pd.to_numeric(dp[volume_col], errors="coerce").dropna().to_numpy(float)
            xpos_center = i + offsets[st]
            jitter = rng.normal(0, 0.025, size=len(vals))
            ax.scatter(
                np.full(len(vals), xpos_center) + jitter,
                vals,
                s=18,
                alpha=0.78,
                color=point_colors[st],
                edgecolors="black",
                linewidths=0.3,
                zorder=3,
            )

    y_max = np.nanmax(pd.to_numeric(d[volume_col], errors="coerce").to_numpy(float))
    if not np.isfinite(y_max):
        y_max = 1.0
    y_bracket = y_max * 1.06
    h = max(0.02 * y_max, 0.5)
    for i, fold in enumerate(folds):
        dp = d[d["fold"].astype(str) == str(fold)]
        v0 = pd.to_numeric(dp[dp["Clinical_Stage_Group"] == stages[0]][volume_col], errors="coerce").to_numpy(float)
        v1 = pd.to_numeric(dp[dp["Clinical_Stage_Group"] == stages[1]][volume_col], errors="coerce").to_numpy(float)
        p = compute_pvalue(v0, v1)
        add_sig_bracket(ax, i - width / 2, i + width / 2, y_bracket, h, p_to_star(p), fontsize=8)

    ax.set_title("A. Original PET tumour volume by fold", fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}" for f in folds], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(volume_label, fontsize=10)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(frameon=False, fontsize=9, loc="upper right")


def draw_one_fold_hotspot_panel(ax,
                                df_fold: pd.DataFrame,
                                fold_label: str,
                                panel_letter: str,
                                y_label: str,
                                prototype_order: list[str],
                                stages: list[str],
                                stage_colors: list[str]):
    width = 0.34
    x = np.arange(len(prototype_order))
    offsets = {stages[0]: -width / 2, stages[1]: width / 2}
    color_map = {stages[0]: stage_colors[0], stages[1]: stage_colors[1]}

    summary = (
        df_fold.groupby(["prototype_name", "Clinical_Stage_Group"], dropna=False)["plot_value"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["count"].clip(lower=1))

    for st in stages:
        ds = summary[summary["Clinical_Stage_Group"] == st].copy()
        ds = ds.set_index("prototype_name").reindex(prototype_order).reset_index()
        xpos = x + offsets[st]
        ax.bar(
            xpos,
            pd.to_numeric(ds["mean"], errors="coerce").to_numpy(float),
            width=width,
            yerr=pd.to_numeric(ds["sem"], errors="coerce").to_numpy(float),
            capsize=3,
            alpha=0.9,
            color=color_map[st],
            edgecolor="black",
            linewidth=0.8,
            label=f"Stage {st}",
        )

    rng = np.random.default_rng(abs(hash(str(fold_label))) % (2**32))
    point_colors = {stages[0]: "#111111", stages[1]: "#666666"}
    for i, proto in enumerate(prototype_order):
        for st in stages:
            dp = df_fold[
                (df_fold["prototype_name"].astype(str) == proto)
                & (df_fold["Clinical_Stage_Group"] == st)
            ].copy()
            vals = pd.to_numeric(dp["plot_value"], errors="coerce").dropna().to_numpy(float)
            xpos_center = i + offsets[st]
            jitter = rng.normal(0, 0.025, size=len(vals))
            ax.scatter(
                np.full(len(vals), xpos_center) + jitter,
                vals,
                s=18,
                alpha=0.78,
                color=point_colors[st],
                edgecolors="black",
                linewidths=0.3,
                zorder=3,
            )

    y_max = np.nanmax(pd.to_numeric(df_fold["plot_value"], errors="coerce").to_numpy(float))
    if not np.isfinite(y_max):
        y_max = 1.0
    y_bracket = y_max * 1.08
    h = max(1.0, y_max * 0.04)
    for i, proto in enumerate(prototype_order):
        dp = df_fold[df_fold["prototype_name"].astype(str) == proto]
        v0 = pd.to_numeric(dp[dp["Clinical_Stage_Group"] == stages[0]]["plot_value"], errors="coerce").to_numpy(float)
        v1 = pd.to_numeric(dp[dp["Clinical_Stage_Group"] == stages[1]]["plot_value"], errors="coerce").to_numpy(float)
        p = compute_pvalue(v0, v1)
        add_sig_bracket(ax, i - width / 2, i + width / 2, y_bracket, h, p_to_star(p), fontsize=8)

    counts = (
        df_fold.groupby("Clinical_Stage_Group")["patient_id"]
        .nunique()
        .reindex(stages)
        .fillna(0)
        .astype(int)
        .to_dict()
    )
    ax.set_title(
        f"{panel_letter}. Fold {fold_label} hotspot classes\n"
        f"Stage {stages[0]} n={counts.get(stages[0], 0)}; Stage {stages[1]} n={counts.get(stages[1], 0)}",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([p.capitalize() for p in prototype_order], rotation=20, ha="right", fontsize=9)
    ax.set_ylabel(y_label, fontsize=10)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def make_patient_volume_df(plot_df: pd.DataFrame, volume_col: str) -> pd.DataFrame:
    """Deduplicate repeated prototype rows to one row per patient-fold for PET tumour volume."""
    needed = ["patient_id", "fold", "Clinical_Stage_Group", volume_col]
    missing = [c for c in needed if c not in plot_df.columns]
    if missing:
        raise ValueError(f"Cannot create patient-level PET volume table. Missing columns: {missing}")

    patient_df = (
        plot_df[needed]
        .drop_duplicates(subset=["patient_id", "fold"])
        .copy()
    )
    return patient_df


def draw_combined_panels(plot_df: pd.DataFrame,
                         y_label: str,
                         prototype_order: list[str],
                         stages: list[str],
                         stage_colors: list[str],
                         volume_col: str,
                         volume_label: str,
                         out_png: Path,
                         dpi: int):
    folds = sorted(plot_df["fold"].dropna().astype(str).unique().tolist(), key=fold_sort_key)
    if len(folds) == 0:
        raise ValueError("No folds available after filtering.")

    # Requested structure: first panel for PET intensity, then subsequent panels for each fold.
    n_panels = 1 + len(folds)
    ncols = 3
    nrows = int(math.ceil(n_panels / ncols))
    fig_w = 5.4 * ncols
    fig_h = 4.8 * nrows
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    flat_axes = axes.flatten()

    patient_df = make_patient_volume_df(plot_df, volume_col=volume_col)
    draw_pet_volume_panel(
        ax=flat_axes[0],
        patient_df=patient_df,
        folds=folds,
        stages=stages,
        stage_colors=stage_colors,
        volume_col=volume_col,
        volume_label=volume_label,
        show_legend=True,
    )

    letters = [chr(ord("A") + i) for i in range(n_panels)]
    for idx, fold in enumerate(folds, start=1):
        df_fold = plot_df[plot_df["fold"].astype(str) == fold].copy()
        draw_one_fold_hotspot_panel(
            ax=flat_axes[idx],
            df_fold=df_fold,
            fold_label=fold,
            panel_letter=letters[idx],
            y_label=y_label,
            prototype_order=prototype_order,
            stages=stages,
            stage_colors=stage_colors,
        )

    for idx in range(n_panels, len(flat_axes)):
        flat_axes[idx].axis("off")

    fig.suptitle(
        "PET tumour volume and ITS-HVox hotspot class distribution by fold",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Panel A shows original PET tumour volume by fold and clinical stage using retained train/val/test patients. "
        "Panels B-F show the percentage of active tumour volume assigned to each generated hotspot class. "
        "Bars show mean ± SEM; points show individual patients. Significance labels compare Stage III vs IV.",
        ha="center",
        fontsize=9,
        color="0.35",
    )
    fig.tight_layout(rect=[0.02, 0.04, 0.98, 0.95])
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Plot train/val/test patients by fold: PET tumour volume panel followed by hotspot class panels."
    )
    ap.add_argument("--classwise-csv", required=True, help="Path to hotspot_class_hne_pet_per_patient.csv")
    ap.add_argument("--labels-csv", required=True, help="Labels CSV containing patient_id and Clinical_Stage")
    ap.add_argument("--cv-manifest-csv", default="", help="Optional CV manifest used to retain train/val/test patients by fold.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fold-col", default="fold")
    ap.add_argument("--split-col", default="", help="Split column in CV manifest. If omitted, common names are auto-detected.")
    ap.add_argument("--split-values", default="train,val,test", help="Comma-separated split values to keep. Use all to keep every split. Default: train,val,test")
    ap.add_argument("--stage-col", default="Clinical_Stage")
    ap.add_argument("--stages", default="III,IV")
    ap.add_argument("--prototype-order", default=",".join(DEFAULT_PROTOTYPE_ORDER))
    ap.add_argument("--value-mode", default="tumour_volume_pct",
                    choices=["tumour_volume_pct", "hard_hotspot_pct", "soft_hotspot_pct"])
    ap.add_argument("--tumour-volume-col", default="n_active_locations",
                    help="Column containing original PET tumour volume. Default: n_active_locations. If available, you may instead pass a physical-volume column such as tumour_volume_ml.")
    ap.add_argument("--tumour-volume-label", default="Original PET tumour volume (active tumour locations)",
                    help="Y-axis label for Panel A.")
    ap.add_argument("--stage-colors", default="#4D4D4D,#B3B3B3",
                    help="Comma-separated grayscale bar colors for the two stages.")
    ap.add_argument("--fig-prefix", default="stageIII_IV_pet_volume_and_hotspot_by_fold_all_splits")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prototype_order = parse_list(args.prototype_order)
    stages = parse_list(args.stages)
    stage_colors = parse_list(args.stage_colors)
    split_values = parse_list(args.split_values)

    if len(stages) != 2:
        raise ValueError("Please provide exactly two stages, e.g. --stages III,IV")
    if len(stage_colors) != 2:
        raise ValueError("Please provide exactly two colors, e.g. --stage-colors '#4D4D4D,#B3B3B3'")

    class_df = read_csv_any(Path(args.classwise_csv))
    labels_df = read_csv_any(Path(args.labels_csv))

    class_df = ensure_patient_id(class_df, "classwise CSV")
    if args.cv_manifest_csv:
        cv_manifest = read_csv_any(Path(args.cv_manifest_csv))
        class_df = filter_to_splits_using_manifest(
            class_df=class_df,
            cv_manifest=cv_manifest,
            fold_col=args.fold_col,
            split_col=args.split_col if args.split_col else None,
            split_values=split_values,
        )
    else:
        print("[INFO] No --cv-manifest-csv supplied; using all rows present in classwise CSV.")

    plot_df, y_label = prepare_plot_df(
        class_df=class_df,
        labels_df=labels_df,
        stage_col=args.stage_col,
        prototype_order=prototype_order,
        value_mode=args.value_mode,
        fold_col=args.fold_col,
    )

    required_after_prepare = ["Clinical_Stage_Group", "plot_value", args.tumour_volume_col]
    missing_after_prepare = [c for c in required_after_prepare if c not in plot_df.columns]
    if missing_after_prepare:
        raise ValueError(
            f"Required columns are missing after preparing plot data: {missing_after_prepare}. "
            f"If your original PET tumour volume is stored under a different column, pass --tumour-volume-col."
        )

    plot_df = plot_df[plot_df["Clinical_Stage_Group"].isin(stages)].copy()
    plot_df = plot_df[pd.notna(plot_df["plot_value"])].copy()
    plot_df = plot_df[pd.notna(pd.to_numeric(plot_df[args.tumour_volume_col], errors="coerce"))].copy()

    if plot_df.empty:
        raise SystemExit("[FAIL] No rows remained after filtering to requested stages and non-missing values.")

    out_png = out_dir / f"{args.fig_prefix}.png"
    draw_combined_panels(
        plot_df=plot_df,
        y_label=y_label,
        prototype_order=prototype_order,
        stages=stages,
        stage_colors=stage_colors,
        volume_col=args.tumour_volume_col,
        volume_label=args.tumour_volume_label,
        out_png=out_png,
        dpi=args.dpi,
    )

    plotted_csv = out_dir / f"{args.fig_prefix}_plotted_values.csv"
    patient_volume_csv = out_dir / f"{args.fig_prefix}_patient_pet_volume_values.csv"
    plot_df.to_csv(plotted_csv, index=False)
    make_patient_volume_df(plot_df, args.tumour_volume_col).to_csv(patient_volume_csv, index=False)

    print(f"[OK] Saved figure: {out_png}")
    print(f"[OK] Saved figure: {out_png.with_suffix('.pdf')}")
    print(f"[OK] Saved plotted values: {plotted_csv}")
    print(f"[OK] Saved patient-level PET volume values: {patient_volume_csv}")


if __name__ == "__main__":
    main()
