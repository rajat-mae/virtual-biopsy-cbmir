#!/usr/bin/env python3
from __future__ import annotations

import argparse, glob, re
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ID_COLS = ["patient_id", "pid", "Patient_ID", "PatientID", "case_id"]
METHOD_COLS = ["method", "Method", "method_name"]
LABEL_COLS = [
    "prototype_hne_label", "phenotype_label", "phenotype", "hne_label",
    "inferred_label", "transferred_label", "label", "hotspot_label",
    "pseudo_label", "top_pet_tile_subtype"
]
WEIGHT_COLS = [
    "prototype_mass_fraction", "prototype_mass", "mass_fraction", "mass",
    "weight", "attention", "score", "probability"
]
SURV_COLS = [
    "Overall_Survival", "Overall survival", "Overall_Survival_months",
    "Overall survival months", "OS", "OS_months", "Survival_months",
    "survival_months", "Survival", "survival"
]


def read_csv(path):
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path)


def first_col(df, names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def numeric_key(x):
    m = re.findall(r"\d+", str(x))
    return str(int(m[-1])) if m else ""


def canon_id(x):
    k = numeric_key(x)
    return "N" + k if k else "S" + str(x).strip().lower()


def normalise_method(x):
    s = str(x).strip()
    sl = s.lower()
    if "hvox" in sl:
        return "B3iTS_HVox"
    for m in ["B1", "B2", "B3"]:
        if sl == m.lower() or sl.startswith(m.lower() + "_") or f"{m.lower()}_" in sl:
            return m
    return s


def numeric_series(s):
    x = pd.to_numeric(s, errors="coerce")
    if x.notna().sum() > 0:
        return x
    return pd.to_numeric(
        s.astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce",
    )


def add_fold_from_path(df, path):
    if "fold" in df.columns:
        return df
    m = re.search(r"fold[_\-]?(\d+)", str(path), flags=re.I)
    if m:
        df = df.copy()
        df["fold"] = int(m.group(1))
    return df


def auto_find_explicit(study_tag):
    root = Path("results") / study_tag
    patterns = [
        str(root / "**" / "*b1*b2*b3*hotspot*label*.csv"),
        str(root / "**" / "*B1*B2*B3*hotspot*label*.csv"),
        str(root / "**" / "*hotspot*labels*all*fold*.csv"),
        str(root / "**" / "*hotspot*label*.csv"),
    ]
    files = []
    for pat in patterns:
        files.extend(Path(p) for p in glob.glob(pat, recursive=True))
    keep = []
    for p in sorted(set(files)):
        name = p.name.lower()
        if any(x in name for x in ["audit", "summary", "figure", "voxel"]):
            continue
        keep.append(p)
    return keep[:8]


def auto_find_hvox(study_tag):
    root = Path("results") / study_tag
    patterns = [
        str(root / "internal_cv_b3i_ts_hvox" / "fold_*" / "hotspots" / "b3its_hvox_hotspot_assignments.csv"),
        str(root / "**" / "b3its_hvox_hotspot_assignments.csv"),
    ]
    files = []
    for pat in patterns:
        files.extend(Path(p) for p in glob.glob(pat, recursive=True))
    return sorted(set(files))


def is_aggressive(x, pattern):
    return re.search(pattern, str(x), flags=re.I) is not None


def load_explicit_props(study_tag, csv_arg, aggressive_pattern):
    files = auto_find_explicit(study_tag) if csv_arg == "auto" else [Path(x) for x in csv_arg.split(",")]
    frames, audit = [], []

    for p in files:
        if not p.exists():
            audit.append({"source": str(p), "status": "missing"})
            continue

        df = add_fold_from_path(read_csv(p), p)
        pid_col = first_col(df, ID_COLS)
        method_col = first_col(df, METHOD_COLS)
        label_col = first_col(df, LABEL_COLS)
        weight_col = first_col(df, WEIGHT_COLS)

        if pid_col is None or label_col is None:
            audit.append({
                "source": str(p),
                "status": "skipped_missing_patient_or_label",
                "columns": "|".join(df.columns),
            })
            continue

        if method_col is None:
            inferred = None
            for m in ["B1", "B2", "B3"]:
                if m.lower() in p.name.lower():
                    inferred = m
            if inferred is None:
                audit.append({
                    "source": str(p),
                    "status": "skipped_missing_method",
                    "columns": "|".join(df.columns),
                })
                continue
            df = df.copy()
            df["method"] = inferred
            method_col = "method"

        x = df.copy()
        x["patient_id"] = x[pid_col].astype(str).str.strip()
        x["method"] = x[method_col].map(normalise_method)
        x = x[x["method"].isin(["B1", "B2", "B3"])].copy()

        if x.empty:
            audit.append({"source": str(p), "status": "skipped_no_B1_B2_B3_rows"})
            continue

        x["is_aggressive"] = x[label_col].map(lambda v: is_aggressive(v, aggressive_pattern))
        if weight_col:
            x["weight"] = pd.to_numeric(x[weight_col], errors="coerce").fillna(1.0)
        else:
            x["weight"] = 1.0

        if "fold" not in x.columns:
            x["fold"] = np.nan
        if "split" not in x.columns:
            x["split"] = ""

        rows = []
        for key, g in x.groupby(["patient_id", "method", "fold", "split"], dropna=False):
            total = float(g["weight"].sum())
            aggressive = float(g.loc[g["is_aggressive"], "weight"].sum())
            rows.append({
                "patient_id": key[0],
                "method": key[1],
                "fold": key[2],
                "split": key[3],
                "aggression_prop": aggressive / max(total, 1e-8),
                "aggressive_weight": aggressive,
                "total_weight": total,
                "n_rows": int(len(g)),
                "source_type": "explicit_B1_B2_B3",
                "source_file": str(p),
            })

        frames.append(pd.DataFrame(rows))
        audit.append({
            "source": str(p),
            "status": "included",
            "rows": len(df),
            "label_col": label_col,
            "method_col": method_col,
            "weight_col": weight_col or "count",
        })

    return (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(),
        pd.DataFrame(audit),
    )


def load_hvox_props(study_tag, csv_arg, aggressive_pattern):
    files = auto_find_hvox(study_tag) if csv_arg == "auto" else [Path(x) for x in csv_arg.split(",")]
    frames, audit = [], []

    for p in files:
        if not p.exists():
            audit.append({"source": str(p), "status": "missing"})
            continue

        df = add_fold_from_path(read_csv(p), p)
        pid_col = first_col(df, ID_COLS)
        label_col = first_col(df, ["prototype_hne_label"] + LABEL_COLS)
        frac_col = first_col(df, ["prototype_mass_fraction", "mass_fraction"])
        mass_col = first_col(df, ["prototype_mass", "mass", "weight"])

        if pid_col is None or label_col is None:
            audit.append({
                "source": str(p),
                "status": "skipped_missing_patient_or_label",
                "columns": "|".join(df.columns),
            })
            continue

        x = df.copy()
        x["patient_id"] = x[pid_col].astype(str).str.strip()
        x["method"] = "B3iTS_HVox"
        x["is_aggressive"] = x[label_col].map(lambda v: is_aggressive(v, aggressive_pattern))

        if frac_col:
            x["mass"] = pd.to_numeric(x[frac_col], errors="coerce").fillna(0.0)
            is_fraction = True
        elif mass_col:
            x["mass"] = pd.to_numeric(x[mass_col], errors="coerce").fillna(0.0)
            is_fraction = False
        else:
            x["mass"] = 1.0
            is_fraction = False

        if "fold" not in x.columns:
            x["fold"] = np.nan
        if "split" not in x.columns:
            x["split"] = ""

        rows = []
        for key, g in x.groupby(["patient_id", "method", "fold", "split"], dropna=False):
            total = float(g["mass"].sum())
            aggressive = float(g.loc[g["is_aggressive"], "mass"].sum())

            if is_fraction and 0.8 <= total <= 1.2:
                prop = aggressive
            else:
                prop = aggressive / max(total, 1e-8)

            rows.append({
                "patient_id": key[0],
                "method": key[1],
                "fold": key[2],
                "split": key[3],
                "aggression_prop": prop,
                "aggressive_weight": aggressive,
                "total_weight": total,
                "n_rows": int(len(g)),
                "source_type": "B3iTS_HVox_prototype_mass",
                "source_file": str(p),
            })

        frames.append(pd.DataFrame(rows))
        audit.append({
            "source": str(p),
            "status": "included",
            "rows": len(df),
            "label_col": label_col,
            "mass_col": frac_col or mass_col or "count",
        })

    return (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(),
        pd.DataFrame(audit),
    )


def attach_split(prop, cv):
    pid_col = first_col(cv, ID_COLS)
    if prop.empty or pid_col is None or "fold" not in cv.columns or "split" not in cv.columns:
        return prop

    c = cv.copy()
    c["__canon"] = c[pid_col].map(canon_id)
    c["fold"] = pd.to_numeric(c["fold"], errors="coerce")

    x = prop.copy()
    x["__canon"] = x["patient_id"].map(canon_id)
    x["fold"] = pd.to_numeric(x["fold"], errors="coerce")
    x["split"] = x["split"].fillna("").astype(str)

    y = x.merge(
        c[["__canon", "fold", "split"]].drop_duplicates(),
        on=["__canon", "fold"],
        how="left",
        suffixes=("", "_cv"),
    )

    y["split"] = np.where(
        y["split"].str.strip().isin(["", "nan"]),
        y["split_cv"],
        y["split"],
    )
    y["split"] = y["split"].fillna("unknown").astype(str).str.lower()
    y["split"] = y["split"].replace({
        "training": "train",
        "valid": "val",
        "validation": "val",
        "heldout": "test",
        "held_out": "test",
        "held-out": "test",
    })
    return y.drop(columns=["__canon", "split_cv"], errors="ignore")


def correlation_stats(d):
    x = pd.to_numeric(d["aggression_prop"], errors="coerce")
    y = pd.to_numeric(d["overall_survival_numeric"], errors="coerce")
    ok = x.notna() & y.notna()
    x = x[ok]
    y = y[ok]

    out = {"n": int(ok.sum())}
    if ok.sum() < 3 or x.nunique() < 2 or y.nunique() < 2:
        out.update({
            "spearman_r": np.nan,
            "spearman_p": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "slope": np.nan,
            "slope_p": np.nan,
        })
        return out

    try:
        from scipy import stats
        sp = stats.spearmanr(x, y)
        pe = stats.pearsonr(x, y)
        lr = stats.linregress(x, y)
        out.update({
            "spearman_r": float(sp.statistic),
            "spearman_p": float(sp.pvalue),
            "pearson_r": float(pe.statistic),
            "pearson_p": float(pe.pvalue),
            "slope": float(lr.slope),
            "slope_p": float(lr.pvalue),
        })
    except Exception:
        out.update({
            "spearman_r": float(pd.Series(x).corr(pd.Series(y), method="spearman")),
            "spearman_p": np.nan,
            "pearson_r": float(pd.Series(x).corr(pd.Series(y), method="pearson")),
            "pearson_p": np.nan,
            "slope": float(np.polyfit(x, y, 1)[0]),
            "slope_p": np.nan,
        })

    return out


def save_plots(merged, corr, out_dir):
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for split, ds in merged.groupby("split"):
        methods = sorted(ds["method"].dropna().unique())
        if not methods:
            continue

        fig, axes = plt.subplots(
            1,
            len(methods),
            figsize=(5 * len(methods), 4.2),
            dpi=160,
            squeeze=False,
        )

        for ax, method in zip(axes[0], methods):
            d = ds[ds["method"].eq(method)].copy()
            ax.scatter(d["aggression_prop"], d["overall_survival_numeric"], alpha=0.75)

            ok = d["aggression_prop"].notna() & d["overall_survival_numeric"].notna()
            if ok.sum() >= 3 and d.loc[ok, "aggression_prop"].nunique() > 1:
                coef = np.polyfit(
                    d.loc[ok, "aggression_prop"],
                    d.loc[ok, "overall_survival_numeric"],
                    1,
                )
                xs = np.linspace(
                    d.loc[ok, "aggression_prop"].min(),
                    d.loc[ok, "aggression_prop"].max(),
                    100,
                )
                ax.plot(xs, coef[0] * xs + coef[1], linewidth=1.5)

            ax.set_title(method)
            ax.set_xlabel("Aggressiveness phenotype proportion")
            ax.set_ylabel("Overall survival")
            ax.grid(alpha=0.25)

        fig.suptitle(f"Aggressiveness proportion vs survival | {split}", fontweight="bold")
        fig.tight_layout()
        fig.savefig(plot_dir / f"aggression_vs_survival_{split}.png", dpi=300, bbox_inches="tight")
        fig.savefig(plot_dir / f"aggression_vs_survival_{split}.pdf", bbox_inches="tight")
        plt.close(fig)

    c = corr[corr["fold"].astype(str).eq("all")].copy()
    for split, d in c.groupby("split"):
        d = d.sort_values("spearman_r")
        fig, ax = plt.subplots(figsize=(7, max(3, 0.45 * len(d))), dpi=160)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.scatter(d["spearman_r"], np.arange(len(d)))
        ax.set_yticks(np.arange(len(d)))
        ax.set_yticklabels(d["method"])
        ax.set_xlabel("Spearman r: aggressiveness proportion vs overall survival")
        ax.set_title(f"Expected direction is negative | {split}", fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / f"spearman_forest_{split}.png", dpi=300, bbox_inches="tight")
        fig.savefig(plot_dir / f"spearman_forest_{split}.pdf", bbox_inches="tight")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study-tag", required=True)
    p.add_argument("--clinical-csv", required=True)
    p.add_argument("--cv-manifest-csv", required=True)
    p.add_argument("--explicit-hotspot-csv", default="auto")
    p.add_argument("--hvox-hotspot-csv", default="auto")
    p.add_argument("--survival-col", default="auto")
    p.add_argument("--aggressive-pattern", default="aggress")
    p.add_argument("--out-dir", default="")
    args = p.parse_args()

    out_dir = Path(args.out_dir or f"results/{args.study_tag}/phenotype_survival_aggression_comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    clinical = read_csv(args.clinical_csv)
    cv = read_csv(args.cv_manifest_csv)

    clin_pid = first_col(clinical, ID_COLS)
    if clin_pid is None:
        raise SystemExit("[FAIL] No patient ID column found in clinical CSV.")

    if args.survival_col.lower() == "auto":
        survival_col = first_col(clinical, SURV_COLS)
    else:
        survival_col = args.survival_col

    if survival_col is None or survival_col not in clinical.columns:
        raise SystemExit(
            f"[FAIL] Survival column not found. Use --survival-col. Available columns: {list(clinical.columns)}"
        )

    clinical = clinical.copy()
    clinical["__canon"] = clinical[clin_pid].map(canon_id)
    clinical["overall_survival_numeric"] = numeric_series(clinical[survival_col])

    if clinical["overall_survival_numeric"].notna().sum() < 3:
        raise SystemExit(
            f"[FAIL] Survival column '{survival_col}' is not numeric enough. "
            "Use an OS time/months column, for example --survival-col OS_months."
        )

    explicit, explicit_audit = load_explicit_props(
        args.study_tag,
        args.explicit_hotspot_csv,
        args.aggressive_pattern,
    )
    hvox, hvox_audit = load_hvox_props(
        args.study_tag,
        args.hvox_hotspot_csv,
        args.aggressive_pattern,
    )

    explicit_audit.to_csv(out_dir / "explicit_hotspot_source_audit.csv", index=False)
    hvox_audit.to_csv(out_dir / "hvox_hotspot_source_audit.csv", index=False)

    prop_frames = [x for x in [explicit, hvox] if not x.empty]
    if not prop_frames:
        raise SystemExit(
            "[FAIL] No aggression proportions computed. "
            "Inspect explicit_hotspot_source_audit.csv and hvox_hotspot_source_audit.csv."
        )

    prop = pd.concat(prop_frames, ignore_index=True)
    prop = attach_split(prop, cv)
    prop["split"] = prop["split"].fillna("unknown").astype(str)

    prop["__canon"] = prop["patient_id"].map(canon_id)
    merged = prop.merge(
        clinical.drop_duplicates("__canon"),
        on="__canon",
        how="left",
        suffixes=("", "_clinical"),
    )

    # Robust patient-id recovery after merge.
    # Depending on clinical CSV column names, pandas may create patient_id_clinical
    # or patient_id_x/patient_id_y. Keep the method-side patient_id as the primary ID.
    if "patient_id" not in merged.columns:
        for candidate in ["patient_id_x", "pid_x", "Patient_ID_x", "PatientID_x", "case_id_x"]:
            if candidate in merged.columns:
                merged["patient_id"] = merged[candidate]
                break

    if "patient_id" not in merged.columns:
        for candidate in ["patient_id_clinical", "patient_id_y", "pid_y", "Patient_ID_y", "PatientID_y", "case_id_y"]:
            if candidate in merged.columns:
                merged["patient_id"] = merged[candidate]
                break

    if "patient_id" not in merged.columns:
        raise SystemExit(
            "[FAIL] patient_id column disappeared after clinical merge. "
            f"Columns after merge: {list(merged.columns)}"
        )

    merged = merged[merged["overall_survival_numeric"].notna()].copy()
    merged.to_csv(out_dir / "patient_aggression_proportion_with_survival.csv", index=False)

    corr_rows = []

    for (method, split), d in merged.groupby(["method", "split"], dropna=False):
        row = {"method": method, "split": split, "fold": "all"}
        row.update(correlation_stats(d))
        row["expected_negative_direction"] = (
            pd.notna(row["spearman_r"]) and row["spearman_r"] < 0
        )
        corr_rows.append(row)

    for (method, split, fold), d in merged.groupby(["method", "split", "fold"], dropna=False):
        row = {"method": method, "split": split, "fold": fold}
        row.update(correlation_stats(d))
        row["expected_negative_direction"] = (
            pd.notna(row["spearman_r"]) and row["spearman_r"] < 0
        )
        corr_rows.append(row)

    corr = pd.DataFrame(corr_rows)
    corr.to_csv(out_dir / "aggression_survival_correlations_by_method_split.csv", index=False)

    # High-vs-low aggression survival summary within each method/fold/split.
    grouped = merged.copy()
    grouped["aggression_group"] = ""
    for key, idx in grouped.groupby(["method", "fold", "split"], dropna=False).groups.items():
        vals = grouped.loc[idx, "aggression_prop"]
        if vals.notna().sum() >= 2:
            med = vals.median()
            grouped.loc[idx, "aggression_group"] = np.where(
                vals >= med,
                "High aggression",
                "Low aggression",
            )

    high_low = (
        grouped[grouped["aggression_group"].ne("")]
        .groupby(["method", "split", "aggression_group"], as_index=False)
        .agg(
            n=("patient_id", "count"),
            mean_aggression_prop=("aggression_prop", "mean"),
            mean_survival=("overall_survival_numeric", "mean"),
            median_survival=("overall_survival_numeric", "median"),
            std_survival=("overall_survival_numeric", "std"),
        )
    )
    high_low.to_csv(out_dir / "survival_by_high_low_aggression_group.csv", index=False)

    rank = corr[corr["fold"].astype(str).eq("all")].copy()
    rank["biological_direction_score"] = -rank["spearman_r"]
    rank = rank.sort_values(
        ["split", "biological_direction_score"],
        ascending=[True, False],
    )
    rank.to_csv(out_dir / "method_rank_by_negative_survival_correlation.csv", index=False)

    save_plots(merged, corr, out_dir)

    print("[OK] Wrote:", out_dir)
    print("[OK] Patient table:", out_dir / "patient_aggression_proportion_with_survival.csv")
    print("[OK] Correlations:", out_dir / "aggression_survival_correlations_by_method_split.csv")
    print("[OK] Ranking:", out_dir / "method_rank_by_negative_survival_correlation.csv")


if __name__ == "__main__":
    main()
