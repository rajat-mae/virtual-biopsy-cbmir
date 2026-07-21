#!/usr/bin/env python3
from pathlib import Path
import argparse, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read_csv(p):
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            pass
        except Exception:
            return None
    return None

def first(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None

def is_metric(c):
    x = c.lower()
    bad = ["ci_low", "ci_high", "p_value", "pval", "std", "fold", "n_", "count"]
    if any(b in x for b in bad):
        return False
    return any(m in x for m in ["accuracy", "acc", "mmv", "map", "precision", "recall", "hit", "ndcg"])

def group_method(m):
    x = str(m).lower()
    if any(s in x for s in ["pet_original", "mahbod", "resnet", "densenet", "firstorder", "shape", "radiomics"]):
        return "External"
    if "global" in x:
        return "Internal/global"
    return "Internal/hotspot"

def clean_metric(m):
    return str(m).replace("_mean", "").replace("mean_", "")

def normalise(path, df):
    cols = list(df.columns)
    method_col = first(cols, ["method", "Method", "method_name", "embedding_method"])
    k_col = first(cols, ["k", "K", "top_k", "topk"])
    label_col = first(cols, ["label_col", "label", "clinical_label", "clinical_label_type", "label_type", "outcome"])

    if method_col is None or k_col is None:
        return None

    if label_col is None:
        df = df.copy()
        df["label_col"] = "Unknown"
        label_col = "label_col"

    metric_col = first(cols, ["metric", "Metric", "measure", "score_name"])
    value_col = first(cols, ["value", "mean", "score", "metric_value"])

    if metric_col is not None and value_col is not None:
        out = df[[method_col, label_col, k_col, metric_col, value_col]].copy()
        out.columns = ["method", "label", "k", "metric", "value"]
        out["source_csv"] = str(path)
        return out

    metric_cols = [c for c in df.columns if is_metric(c) and pd.api.types.is_numeric_dtype(df[c])]
    if not metric_cols:
        return None

    out = df[[method_col, label_col, k_col] + metric_cols].melt(
        id_vars=[method_col, label_col, k_col],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
    out.columns = ["method", "label", "k", "metric", "value"]
    out["source_csv"] = str(path)
    return out

def save_table(df, png, pdf, title):
    fig_h = max(3, 0.42 * (len(df) + 2))
    fig_w = max(9, 1.3 * len(df.columns))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    ax.axis("off")
    ax.set_title(title, fontweight="bold", pad=12)

    disp = df.copy()
    for c in disp.columns:
        if pd.api.types.is_numeric_dtype(disp[c]):
            disp[c] = disp[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")

    table = ax.table(
        cellText=disp.values,
        colLabels=disp.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.25)
    fig.tight_layout()
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--primary-metric", default="mAP@k")
    ap.add_argument("--primary-k", type=int, default=5)
    ap.add_argument("--labels", default="Clinical_Stage,Survival,Treatment_Group")
    args = ap.parse_args()

    bench = Path(args.benchmark_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, scan = [], []
    for p in sorted(bench.rglob("*.csv")):
        df = read_csv(p)
        if df is None or df.empty:
            scan.append({"csv": str(p), "status": "empty_or_unreadable"})
            continue
        n = normalise(p, df)
        if n is None or n.empty:
            scan.append({"csv": str(p), "status": "not_metric_table", "columns": "|".join(df.columns)})
            continue
        frames.append(n)
        scan.append({"csv": str(p), "status": "included", "n_rows": len(n), "columns": "|".join(df.columns)})

    pd.DataFrame(scan).to_csv(out_dir / "csv_scan_report.csv", index=False)

    if not frames:
        raise SystemExit(f"[FAIL] No metric CSVs found. Inspect: {out_dir/'csv_scan_report.csv'}")

    long = pd.concat(frames, ignore_index=True)
    long["method"] = long["method"].astype(str)
    long["label"] = long["label"].astype(str)
    long["metric"] = long["metric"].map(clean_metric)
    long["k"] = pd.to_numeric(long["k"], errors="coerce")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.dropna(subset=["k", "value"]).copy()
    long["k"] = long["k"].astype(int)
    long["group"] = long["method"].map(group_method)

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    if long["label"].isin(labels).any():
        long = long[long["label"].isin(labels)].copy()

    long = long.groupby(["group", "method", "label", "metric", "k"], as_index=False)["value"].mean()
    long.to_csv(out_dir / "all_metrics_long.csv", index=False)

    wide_dir = out_dir / "wide_tables"
    fig_dir = out_dir / "table_figures"
    wide_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    for (label, metric), x in long.groupby(["label", "metric"]):
        tab = x.pivot_table(index=["group", "method"], columns="k", values="value", aggfunc="mean").reset_index()
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", f"{label}_{metric}")
        tab.to_csv(wide_dir / f"{safe}.csv", index=False)
        save_table(tab, fig_dir / f"{safe}.png", fig_dir / f"{safe}.pdf", f"{label}: {metric} across k")

    rows = []
    for (label, metric, k), x in long.groupby(["label", "metric", "k"]):
        internal = x[x["group"].str.startswith("Internal")]
        external = x[x["group"].eq("External")]
        bi = internal.sort_values("value", ascending=False).iloc[0] if not internal.empty else None
        be = external.sort_values("value", ascending=False).iloc[0] if not external.empty else None
        rows.append({
            "label": label,
            "metric": metric,
            "k": int(k),
            "best_internal_method": "" if bi is None else bi["method"],
            "best_internal_value": np.nan if bi is None else bi["value"],
            "best_external_method": "" if be is None else be["method"],
            "best_external_value": np.nan if be is None else be["value"],
            "delta_internal_minus_external": np.nan if bi is None or be is None else bi["value"] - be["value"],
        })
    best = pd.DataFrame(rows)
    best.to_csv(out_dir / "best_internal_external_by_label_metric.csv", index=False)

    metric_key = args.primary_metric.lower().replace("_mean", "")
    primary = long[
        long["metric"].str.lower().str.contains(metric_key, regex=False)
        & long["k"].eq(args.primary_k)
    ].copy()

    if primary.empty:
        primary = long[long["k"].eq(args.primary_k)].copy()
        if not primary.empty:
            primary = primary[primary["metric"].eq(primary["metric"].iloc[0])].copy()

    if not primary.empty:
        mat = primary.pivot_table(index=["group", "method"], columns="label", values="value", aggfunc="mean").reset_index()
        mat.to_csv(out_dir / "publication_summary_primary_metric.csv", index=False)
        save_table(
            mat,
            out_dir / "publication_summary_primary_metric.png",
            out_dir / "publication_summary_primary_metric.pdf",
            f"Benchmark summary: {primary['metric'].iloc[0]} at k={args.primary_k}",
        )

    try:
        with pd.ExcelWriter(out_dir / "benchmark_summary_tables.xlsx", engine="openpyxl") as w:
            long.to_excel(w, sheet_name="all_metrics_long", index=False)
            best.to_excel(w, sheet_name="best_internal_external", index=False)
            if not primary.empty:
                mat.to_excel(w, sheet_name="primary_metric", index=False)
    except Exception as e:
        (out_dir / "excel_export_failed.txt").write_text(str(e))

    print("[OK] Summary tables saved to:", out_dir)
    print("[OK] Scan report:", out_dir / "csv_scan_report.csv")
    if not primary.empty:
        print("[OK] Primary figure:", out_dir / "publication_summary_primary_metric.png")

if __name__ == "__main__":
    main()
