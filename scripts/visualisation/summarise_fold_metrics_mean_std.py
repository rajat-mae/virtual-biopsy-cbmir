#!/usr/bin/env python3
from pathlib import Path
import argparse, re, math, statistics
import pandas as pd
import numpy as np

def split_metric(metric):
    m = re.match(r"^(.*)@(\d+)$", str(metric).strip())
    if m:
        return m.group(1), int(m.group(2))
    return str(metric).strip(), np.nan

def sample_std(x):
    x = [v for v in x if pd.notna(v)]
    if len(x) == 0:
        return np.nan
    if len(x) == 1:
        return 0.0
    return statistics.stdev(x)

def fmt_pm(m, s):
    if pd.isna(m):
        return ""
    if pd.isna(s):
        return f"{m:.3f}"
    return f"{m:.3f} ± {s:.3f}"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-csv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--primary-metric", default="mAP")
    p.add_argument("--primary-k", type=int, default=5)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)

    required = {"fold", "method", "label", "metric", "mean"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"[FAIL] Missing columns in {args.input_csv}: {missing}. Found: {list(df.columns)}")

    parsed = df["metric"].apply(split_metric)
    df["metric_base"] = [x[0] for x in parsed]
    df["k"] = [x[1] for x in parsed]
    df["k"] = pd.to_numeric(df["k"], errors="coerce")
    df["mean"] = pd.to_numeric(df["mean"], errors="coerce")

    if "n_queries" in df.columns:
        df["n_queries"] = pd.to_numeric(df["n_queries"], errors="coerce")
    else:
        df["n_queries"] = np.nan

    if "std_between_queries" in df.columns:
        df["std_between_queries"] = pd.to_numeric(df["std_between_queries"], errors="coerce")
    else:
        df["std_between_queries"] = np.nan

    df.to_csv(out_dir / "fold_metrics_with_metric_base_and_k.csv", index=False)

    # Per-fold wide table: fold/method/label/metric with columns k1/k3/k5...
    ks = sorted(df["k"].dropna().astype(int).unique())
    wide_rows = []
    for (fold, method, label, metric_base), x in df.groupby(["fold", "method", "label", "metric_base"]):
        row = {
            "fold": fold,
            "method": method,
            "label": label,
            "metric": metric_base,
        }
        for k in ks:
            y = x[x["k"].eq(k)]
            if not y.empty:
                m = float(y["mean"].iloc[0])
                s = float(y["std_between_queries"].iloc[0]) if pd.notna(y["std_between_queries"].iloc[0]) else np.nan
                row[f"k{k}_mean"] = m
                row[f"k{k}_std_between_queries"] = s
                row[f"k{k}_mean_pm_query_std"] = fmt_pm(m, s)
                row[f"k{k}_n_queries"] = y["n_queries"].iloc[0]
            else:
                row[f"k{k}_mean"] = np.nan
                row[f"k{k}_std_between_queries"] = np.nan
                row[f"k{k}_mean_pm_query_std"] = ""
                row[f"k{k}_n_queries"] = np.nan
        wide_rows.append(row)

    per_fold = pd.DataFrame(wide_rows)
    per_fold.to_csv(out_dir / "per_fold_summary_mean_std_by_k.csv", index=False)

    # Across-fold mean ± SD of fold-level means
    rows = []
    for (method, label, metric_base, k), x in df.groupby(["method", "label", "metric_base", "k"]):
        vals = x.sort_values("fold")["mean"].dropna().tolist()
        m = float(np.mean(vals)) if vals else np.nan
        s = sample_std(vals)
        n = len(vals)
        sem = s / math.sqrt(n) if n > 0 and pd.notna(s) else np.nan
        ci = 1.96 * sem if pd.notna(sem) else np.nan

        row = {
            "method": method,
            "label": label,
            "metric": metric_base,
            "k": int(k),
            "n_folds": n,
            "mean_of_fold_means": m,
            "std_across_folds": s,
            "sem_across_folds": sem,
            "ci95_low_across_folds": m - ci if pd.notna(ci) else np.nan,
            "ci95_high_across_folds": m + ci if pd.notna(ci) else np.nan,
            "mean_pm_std_across_folds": fmt_pm(m, s),
            "total_queries_across_folds": x["n_queries"].sum(skipna=True),
        }

        for _, r in x.sort_values("fold").iterrows():
            row[f"fold_{int(r['fold'])}_mean"] = r["mean"]

        rows.append(row)

    across = pd.DataFrame(rows)
    across.to_csv(out_dir / "across_fold_mean_std_by_k.csv", index=False)

    # Best method per label/metric/k
    best_rows = []
    for (label, metric_base, k), x in across.groupby(["label", "metric", "k"]):
        y = x.sort_values("mean_of_fold_means", ascending=False)
        if y.empty:
            continue
        best = y.iloc[0]
        runner = y.iloc[1] if len(y) > 1 else None
        best_rows.append({
            "label": label,
            "metric": metric_base,
            "k": int(k),
            "best_method": best["method"],
            "best_mean": best["mean_of_fold_means"],
            "best_std": best["std_across_folds"],
            "best_mean_pm_std": best["mean_pm_std_across_folds"],
            "runner_up_method": "" if runner is None else runner["method"],
            "runner_up_mean": np.nan if runner is None else runner["mean_of_fold_means"],
            "delta_best_minus_runner_up": np.nan if runner is None else best["mean_of_fold_means"] - runner["mean_of_fold_means"],
        })

    best = pd.DataFrame(best_rows)
    best.to_csv(out_dir / "best_method_by_label_metric_k.csv", index=False)

    # Primary table
    primary = across[
        across["metric"].astype(str).eq(args.primary_metric)
        & across["k"].astype(int).eq(args.primary_k)
    ].copy()
    if not primary.empty:
        primary = primary.pivot_table(
            index="method",
            columns="label",
            values="mean_pm_std_across_folds",
            aggfunc="first"
        ).reset_index()
        primary.to_csv(out_dir / f"{args.primary_metric}_k{args.primary_k}_publication_table.csv", index=False)

    print("[OK] Wrote:", out_dir)
    print("[OK] across-fold:", out_dir / "across_fold_mean_std_by_k.csv")
    print("[OK] per-fold:", out_dir / "per_fold_summary_mean_std_by_k.csv")
    print("[OK] best:", out_dir / "best_method_by_label_metric_k.csv")
    if not primary.empty:
        print("[OK] primary:", out_dir / f"{args.primary_metric}_k{args.primary_k}_publication_table.csv")

if __name__ == "__main__":
    main()
