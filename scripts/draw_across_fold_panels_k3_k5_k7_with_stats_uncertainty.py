#!/usr/bin/env python3
"""
Draw across-fold method-comparison panels with uncertainty and statistical significance.

Amended from draw_across_fold_panels_k3_k5_k7.py.

Adds:
  1) uncertainty quantification on the same plots: SD, SEM, or 95% CI error bars;
  2) a right-side uncertainty-width column (U);
  3) statistical significance stars against a user-defined reference method;
  4) paired fold-level sign-flip randomisation and Benjamini-Hochberg FDR correction.

Recommended input for valid significance:
  fold_metrics_with_metric_base_and_k.csv
with columns similar to:
  fold, method, label or label_col, metric_base or metric, k, mean or value

The script also accepts the older aggregate CSV:
  method, label, metric, k, mean_of_fold_means, std_across_folds
but aggregate-only input cannot support valid paired significance unless --pvalue-csv is supplied.

Example using fold-level metrics:
python draw_across_fold_panels_k3_k5_k7_with_stats_uncertainty.py \
  --csv fold_metrics_with_metric_base_and_k.csv \
  --out-dir figures_stats_uncertainty \
  --ks 3,5,7 \
  --metrics mAP,nDCG,MRR \
  --reference-method B3iTS_HVox_hotspot \
  --uncertainty ci95 \
  --n-perm 10000
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METHOD_LABEL_MAP = {
    "PET_Original_FirstOrder_Shape": "Radiomics",
    "PET_Original_Texture": "Radiomics Texture",
    "PET_Original_AllRadiomics": "All Radiomics",
    "MahbodStyle_ResNet50_PET_MIP": "ResNet50",
    "MahbodStyle_DenseNet121_PET_MIP": "DenseNet121",
    "B1_global": "B1 Global",
    "B1_hotspot": "B1 Hotspot",
    "B2_global": "B2 Global",
    "B2_hotspot": "B2 Hotspot",
    "B3_global": "B3 Global",
    "B3_hotspot": "B3 Hotspot",
    "B3iTS_HVox_global": "I-HVox Global",
    "B3iTS_HVox_hotspot": "I-HVox Hotspot",
    "B3iTS_HVox_DINO_global": "HVox-DINO Global",
    "B3iTS_HVox_DINO_hotspot": "HVox-DINO Hotspot",
    "B3iTS_HVox_DINO_CTX_global": "HVox-DINO-CTX Global",
    "B3iTS_HVox_DINO_CTX_hotspot": "HVox-DINO-CTX Hotspot",
}

TITLE_MAP = {
    "Clinical_Stage": "Clinical Stage",
    "Survival": "Survival",
    "Treatment_Group": "Treatment Group",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Aggregate CSV or fold-level CSV.")
    parser.add_argument("--fold-csv", default="", help="Optional fold-level CSV used for aggregation and paired significance.")
    parser.add_argument("--pvalue-csv", default="", help="Optional precomputed p-value CSV.")
    parser.add_argument("--out-dir", default="across_fold_panels_k3_k5_k7_stats_uncertainty")
    parser.add_argument("--ks", default="3,5,7")
    parser.add_argument("--metrics", default="mAP,nDCG,MRR", help="Comma-separated metric names. Use 'auto' for all metrics.")
    parser.add_argument("--labels", default="Clinical_Stage,Survival,Treatment_Group", help="Comma-separated endpoints. Use 'auto' for all.")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--remove-methods", default="")
    parser.add_argument("--reference-method", default="B3iTS_HVox_hotspot")
    parser.add_argument("--uncertainty", choices=["std", "sem", "ci95"], default="ci95")
    parser.add_argument("--default-n-folds", type=int, default=5, help="Used only if aggregate CSV lacks n_folds.")
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--p-adjust", choices=["bh", "none"], default="bh")
    parser.add_argument("--show-ci-width", action="store_true", default=True)
    parser.add_argument("--no-show-ci-width", dest="show_ci_width", action="store_false")
    parser.add_argument("--show-ns", action="store_true", help="Show 'ns' for non-significant comparisons.")
    parser.add_argument("--xmax", type=float, default=1.32)
    return parser.parse_args()


def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def t_critical_975(df: int) -> float:
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, df=df))
    except Exception:
        table = {
            1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
            6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
            11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
            16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        }
        return table.get(int(df), 1.96)


def normalise_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    if "label" not in df.columns and "label_col" in df.columns:
        df = df.rename(columns={"label_col": "label"})

    if "metric_base" in df.columns:
        df["metric"] = df["metric_base"].astype(str)
    elif "metric" in df.columns:
        metric_str = df["metric"].astype(str)
        has_at = metric_str.str.contains("@", regex=False)
        df["metric"] = np.where(has_at, metric_str.str.split("@").str[0], metric_str)
    else:
        raise ValueError("CSV must contain metric or metric_base.")

    if "value" not in df.columns:
        if "mean" in df.columns:
            df["value"] = df["mean"]
        elif "mean_of_fold_means" in df.columns:
            df["value"] = df["mean_of_fold_means"]

    for col in ["method", "label", "metric"]:
        if col not in df.columns:
            raise ValueError(f"CSV is missing required column: {col}")
        df[col] = df[col].astype(str).str.strip()

    if "k" not in df.columns:
        raise ValueError("CSV is missing required column: k")
    df["k"] = pd.to_numeric(df["k"], errors="coerce")
    return df


def looks_fold_level(df: pd.DataFrame) -> bool:
    return "fold" in df.columns and ("mean" in df.columns or "value" in df.columns)


def load_fold_dataframe(csv_path: Path, k_values: list[int], remove_methods: set[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = normalise_metric_columns(df)

    if "fold" not in df.columns:
        raise ValueError("Fold-level CSV must contain fold column.")

    df["fold"] = pd.to_numeric(df["fold"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[df["k"].isin(k_values)].copy()

    if remove_methods:
        df = df[~df["method"].isin(remove_methods)].copy()

    df = df.dropna(subset=["fold", "k", "value"])
    return df


def aggregate_from_folds(fold_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["label", "method", "metric", "k"]

    for key, g in fold_df.groupby(group_cols, dropna=False):
        vals = g["value"].dropna().to_numpy(dtype=float)
        n = len(vals)
        if n == 0:
            continue
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        sem = float(sd / math.sqrt(n)) if n > 0 else np.nan

        if n > 1:
            tcrit = t_critical_975(n - 1)
            ci_low = mean - tcrit * sem
            ci_high = mean + tcrit * sem
        else:
            ci_low = np.nan
            ci_high = np.nan

        ci_low = max(0.0, ci_low) if np.isfinite(ci_low) else ci_low
        ci_high = min(1.0, ci_high) if np.isfinite(ci_high) else ci_high

        row = dict(zip(group_cols, key))
        row.update(
            mean_of_fold_means=mean,
            std_across_folds=sd,
            sem_across_folds=sem,
            n_folds=n,
            ci95_low_across_folds=ci_low,
            ci95_high_across_folds=ci_high,
            ci95_width_across_folds=(ci_high - ci_low) if np.isfinite(ci_low) and np.isfinite(ci_high) else np.nan,
        )
        rows.append(row)

    return pd.DataFrame(rows)


def load_aggregate_dataframe(csv_path: Path, k_values: list[int], remove_methods: set[str], default_n_folds: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = normalise_metric_columns(df)

    if "mean_of_fold_means" not in df.columns:
        if "value" in df.columns:
            df["mean_of_fold_means"] = df["value"]
        elif "mean" in df.columns:
            df["mean_of_fold_means"] = df["mean"]

    if "std_across_folds" not in df.columns:
        if "std" in df.columns:
            df["std_across_folds"] = df["std"]
        elif "sd_across_folds" in df.columns:
            df["std_across_folds"] = df["sd_across_folds"]
        else:
            df["std_across_folds"] = np.nan

    if "n_folds" not in df.columns:
        df["n_folds"] = default_n_folds

    for col in ["mean_of_fold_means", "std_across_folds", "n_folds"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["k"].isin(k_values)].copy()
    if remove_methods:
        df = df[~df["method"].isin(remove_methods)].copy()

    df["sem_across_folds"] = df["std_across_folds"] / np.sqrt(df["n_folds"].clip(lower=1))

    if "ci95_low_across_folds" not in df.columns or "ci95_high_across_folds" not in df.columns:
        lows, highs = [], []
        for _, r in df.iterrows():
            n = int(r["n_folds"]) if np.isfinite(r["n_folds"]) else default_n_folds
            mean = float(r["mean_of_fold_means"])
            sem = float(r["sem_across_folds"]) if np.isfinite(r["sem_across_folds"]) else np.nan
            if n > 1 and np.isfinite(sem):
                tcrit = t_critical_975(n - 1)
                lo = max(0.0, mean - tcrit * sem)
                hi = min(1.0, mean + tcrit * sem)
            else:
                lo, hi = np.nan, np.nan
            lows.append(lo)
            highs.append(hi)
        df["ci95_low_across_folds"] = lows
        df["ci95_high_across_folds"] = highs

    df["ci95_width_across_folds"] = df["ci95_high_across_folds"] - df["ci95_low_across_folds"]
    return df.dropna(subset=["k", "mean_of_fold_means"])


def get_method_order(available_methods: list[str]) -> list[str]:
    preferred = [
        "PET_Original_FirstOrder_Shape",
        "PET_Original_Texture",
        "PET_Original_AllRadiomics",
        "MahbodStyle_ResNet50_PET_MIP",
        "MahbodStyle_DenseNet121_PET_MIP",
        "B1_global",
        "B1_hotspot",
        "B2_global",
        "B2_hotspot",
        "B3_global",
        "B3_hotspot",
        "B3iTS_HVox_global",
        "B3iTS_HVox_hotspot",
        "B3iTS_HVox_DINO_global",
        "B3iTS_HVox_DINO_hotspot",
        "B3iTS_HVox_DINO_CTX_global",
        "B3iTS_HVox_DINO_CTX_hotspot",
    ]
    return [m for m in preferred if m in available_methods] + [m for m in available_methods if m not in preferred]


def sign_flip_pvalue(delta: np.ndarray, n_perm: int, seed: int) -> float:
    delta = np.asarray(delta, dtype=float)
    delta = delta[np.isfinite(delta)]
    if delta.size < 2:
        return np.nan
    obs = abs(float(np.mean(delta)))

    if delta.size <= 16 and (2 ** delta.size) <= max(n_perm, 1):
        vals = []
        for signs in itertools.product([-1.0, 1.0], repeat=delta.size):
            vals.append(abs(float(np.mean(delta * np.asarray(signs)))))
        vals = np.asarray(vals, dtype=float)
        return float((np.sum(vals >= obs) + 1) / (len(vals) + 1))

    if n_perm <= 0:
        return np.nan

    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=delta.size, replace=True)
        if abs(float(np.mean(delta * signs))) >= obs:
            count += 1
    return float((count + 1) / (n_perm + 1))


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    vals = p[ok]
    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0, 1)
    q[ok] = out
    return q


def compute_pvalues_from_folds(fold_df: pd.DataFrame, reference_method: str, n_perm: int, seed: int, p_adjust: str) -> pd.DataFrame:
    rows = []
    for (label, metric, k), g in fold_df.groupby(["label", "metric", "k"], dropna=False):
        pivot = g.pivot_table(index="fold", columns="method", values="value", aggfunc="mean")
        if reference_method not in pivot.columns:
            continue
        ref = pivot[reference_method]
        raw_rows = []
        for method in pivot.columns:
            if method == reference_method:
                continue
            pair = pd.concat([pivot[method], ref], axis=1, keys=["method", "ref"]).dropna()
            if len(pair) < 2:
                p = np.nan
                delta_mean = np.nan
                n = len(pair)
            else:
                delta = pair["method"].to_numpy(float) - pair["ref"].to_numpy(float)
                p = sign_flip_pvalue(delta, n_perm=n_perm, seed=seed)
                delta_mean = float(np.mean(delta))
                n = len(delta)
            raw_rows.append({
                "label": label,
                "metric": metric,
                "k": int(k),
                "method": method,
                "reference_method": reference_method,
                "n_paired_folds": n,
                "mean_delta_vs_reference": delta_mean,
                "p_value": p,
            })
        if raw_rows:
            tmp = pd.DataFrame(raw_rows)
            tmp["q_value"] = bh_adjust(tmp["p_value"].to_numpy(float)) if p_adjust == "bh" else tmp["p_value"]
            rows.append(tmp)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_pvalue_csv(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path)
    p.columns = [c.strip() for c in p.columns]
    if "label_col" in p.columns and "label" not in p.columns:
        p = p.rename(columns={"label_col": "label"})
    if "metric_base" in p.columns and "metric" not in p.columns:
        p = p.rename(columns={"metric_base": "metric"})
    if "p_adj" in p.columns and "q_value" not in p.columns:
        p = p.rename(columns={"p_adj": "q_value"})
    if "p_value_bh_fdr" in p.columns and "q_value" not in p.columns:
        p = p.rename(columns={"p_value_bh_fdr": "q_value"})
    required = {"label", "metric", "k", "method"}
    missing = required - set(p.columns)
    if missing:
        raise ValueError(f"p-value CSV is missing required columns: {sorted(missing)}")
    if "p_value" not in p.columns:
        p["p_value"] = np.nan
    if "q_value" not in p.columns:
        p["q_value"] = p["p_value"]
    for col in ["label", "metric", "method"]:
        p[col] = p[col].astype(str).str.strip()
    p["k"] = pd.to_numeric(p["k"], errors="coerce")
    p["p_value"] = pd.to_numeric(p["p_value"], errors="coerce")
    p["q_value"] = pd.to_numeric(p["q_value"], errors="coerce")
    return p


def star(q: float, show_ns: bool = False) -> str:
    if not np.isfinite(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    if q < 0.10:
        return "†"
    return "ns" if show_ns else ""


def uncertainty_arrays(sub: pd.DataFrame, uncertainty: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    means = sub["mean_of_fold_means"].to_numpy(dtype=float)
    if uncertainty == "std":
        err = sub["std_across_folds"].fillna(0).to_numpy(dtype=float)
        err_low = err
        err_high = err
        width = 2 * err
    elif uncertainty == "sem":
        err = sub["sem_across_folds"].fillna(0).to_numpy(dtype=float)
        err_low = err
        err_high = err
        width = 2 * err
    else:
        lo = sub["ci95_low_across_folds"].to_numpy(dtype=float)
        hi = sub["ci95_high_across_folds"].to_numpy(dtype=float)
        err_low = np.maximum(0, means - lo)
        err_high = np.maximum(0, hi - means)
        width = hi - lo
    return means, np.vstack([err_low, err_high]), width


def draw_endpoint_panel(df: pd.DataFrame, pvals: pd.DataFrame, label_name: str, metrics: list[str], k_values: list[int], method_order: list[str], out_dir: Path, dpi: int, reference_method: str, uncertainty: str, show_ci_width: bool, show_ns: bool, xmax: float) -> Path:
    n_rows = len(metrics)
    n_cols = len(k_values)
    fig_h = max(22, n_rows * 3.4)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, fig_h), dpi=dpi, squeeze=False)
    fig.suptitle(f"{TITLE_MAP.get(label_name, label_name)}: retrieval performance, uncertainty and significance", fontsize=19, y=0.995)

    for i, metric_name in enumerate(metrics):
        for j, k_val in enumerate(k_values):
            ax = axes[i, j]
            sub = df[(df["label"] == label_name) & (df["metric"] == metric_name) & (df["k"] == k_val)].copy()
            sub["method"] = pd.Categorical(sub["method"], categories=method_order, ordered=True)
            sub = sub.sort_values("method")
            sub["method_clean"] = sub["method"].astype(str).map(METHOD_LABEL_MAP).fillna(sub["method"].astype(str))
            y = np.arange(len(sub))
            means, xerr, widths = uncertainty_arrays(sub, uncertainty)
            ax.errorbar(means, y, xerr=xerr, fmt="o", capsize=3, markersize=4)
            ax.set_yticks(y)
            ax.set_yticklabels(sub["method_clean"].tolist(), fontsize=8.2)
            ax.invert_yaxis()
            ax.grid(True, axis="x", alpha=0.3)
            ax.set_xlim(0, xmax)
            ax.set_title(f"{metric_name}@{k_val}", fontsize=12)
            if len(means) > 0 and np.isfinite(means).any():
                max_val = np.nanmax(means)
                for yi, val in enumerate(means):
                    if np.isclose(val, max_val, atol=1e-12):
                        ax.text(min(val + 0.025, 1.02), yi, "best", va="center", fontsize=7.2)
            sig_x = 1.10
            unc_x = 1.21
            ax.text(sig_x, -0.75, "q", fontsize=7.5, fontweight="bold")
            if show_ci_width:
                ax.text(unc_x, -0.75, "U", fontsize=7.5, fontweight="bold")
            psub = pvals[(pvals["label"] == label_name) & (pvals["metric"] == metric_name) & (pvals["k"] == k_val)].copy() if pvals is not None and not pvals.empty else pd.DataFrame()
            pmap = {}
            if not psub.empty:
                for _, r in psub.iterrows():
                    pmap[str(r["method"])] = float(r["q_value"]) if pd.notna(r.get("q_value", np.nan)) else np.nan
            for yi, (_, r) in enumerate(sub.iterrows()):
                method = str(r["method"])
                sig_txt = "ref" if method == reference_method else star(pmap.get(method, np.nan), show_ns=show_ns)
                if sig_txt:
                    ax.text(sig_x, yi, sig_txt, va="center", fontsize=7.5)
                if show_ci_width:
                    w = widths[yi] if yi < len(widths) else np.nan
                    ax.text(unc_x, yi, f"{w:.2f}" if np.isfinite(w) else "", va="center", fontsize=7.1)
            if j == 0:
                ax.set_ylabel("Method", fontsize=10)
            if i == n_rows - 1:
                ax.set_xlabel(f"Mean ± {uncertainty.upper()} across folds", fontsize=10)

    fig.text(0.5, 0.010, f"Error bars show {uncertainty.upper()} uncertainty. Stars compare each method with {METHOD_LABEL_MAP.get(reference_method, reference_method)} using paired fold-level sign-flip randomisation with FDR correction within each panel (* q<0.05, ** q<0.01, *** q<0.001, † q<0.10). U is uncertainty width.", ha="center", fontsize=9.5)
    fig.tight_layout(rect=[0.02, 0.025, 0.98, 0.985])
    out_path = out_dir / f"{label_name}_panel_k{'_'.join(map(str, k_values))}_stats_uncertainty.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    k_values = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    remove_methods = set(parse_list(args.remove_methods))

    fold_df = None
    if args.fold_csv:
        fold_df = load_fold_dataframe(Path(args.fold_csv).expanduser().resolve(), k_values, remove_methods)
        df = aggregate_from_folds(fold_df)
        input_mode = "fold_csv"
    else:
        raw = pd.read_csv(csv_path)
        raw.columns = [c.strip() for c in raw.columns]
        if looks_fold_level(raw):
            fold_df = load_fold_dataframe(csv_path, k_values, remove_methods)
            df = aggregate_from_folds(fold_df)
            input_mode = "csv_fold_level"
        else:
            df = load_aggregate_dataframe(csv_path, k_values, remove_methods, args.default_n_folds)
            input_mode = "csv_aggregate"

    if args.pvalue_csv:
        pvals = load_pvalue_csv(Path(args.pvalue_csv).expanduser().resolve())
        pval_mode = "precomputed"
    elif fold_df is not None:
        pvals = compute_pvalues_from_folds(fold_df, args.reference_method, args.n_perm, args.seed, args.p_adjust)
        pval_mode = "paired_fold_sign_flip"
    else:
        pvals = pd.DataFrame()
        pval_mode = "none_aggregate_only"

    if not pvals.empty:
        pvals.to_csv(out_dir / "pairwise_significance_vs_reference.csv", index=False)
    df.to_csv(out_dir / "aggregate_with_uncertainty.csv", index=False)

    if args.labels.lower() == "auto":
        labels = [x for x in ["Clinical_Stage", "Survival", "Treatment_Group"] if x in set(df["label"])]
        labels += [x for x in sorted(df["label"].unique()) if x not in labels]
    else:
        labels = [x for x in parse_list(args.labels) if x in set(df["label"])]

    if args.metrics.lower() == "auto":
        metrics_preferred = ["mAP", "nDCG", "MRR", "mMV", "HitRate", "Precision", "Recall"]
        metrics = [x for x in metrics_preferred if x in set(df["metric"])]
        metrics += [x for x in sorted(df["metric"].unique()) if x not in metrics]
    else:
        metrics = [x for x in parse_list(args.metrics) if x in set(df["metric"])]

    method_order = get_method_order(sorted(df["method"].unique().tolist()))
    print(f"[INFO] Input mode: {input_mode}")
    print(f"[INFO] P-value mode: {pval_mode}")
    print(f"[INFO] CSV: {csv_path}")
    print(f"[INFO] Output directory: {out_dir}")
    print(f"[INFO] Labels: {labels}")
    print(f"[INFO] Metrics: {metrics}")
    print(f"[INFO] k values: {k_values}")
    print(f"[INFO] Reference method: {args.reference_method}")
    print(f"[INFO] Uncertainty: {args.uncertainty}")
    print(f"[INFO] Methods: {method_order}")

    saved_paths = []
    for label_name in labels:
        out_path = draw_endpoint_panel(df, pvals, label_name, metrics, k_values, method_order, out_dir, args.dpi, args.reference_method, args.uncertainty, args.show_ci_width, args.show_ns, args.xmax)
        saved_paths.append(out_path)

    print("\n[OK] Generated figures:")
    for p in saved_paths:
        print(f"  {p}")
    print(f"[OK] Aggregate table: {out_dir / 'aggregate_with_uncertainty.csv'}")
    if not pvals.empty:
        print(f"[OK] Significance table: {out_dir / 'pairwise_significance_vs_reference.csv'}")
    else:
        print("[WARNING] No significance table generated. Provide --fold-csv or --pvalue-csv for valid statistical annotation.")


if __name__ == "__main__":
    main()
