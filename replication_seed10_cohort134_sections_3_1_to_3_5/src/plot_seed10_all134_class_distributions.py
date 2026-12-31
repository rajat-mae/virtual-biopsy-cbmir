#!/usr/bin/env python3
"""Plot test-fold tumour volume and HVox class composition for all 134 patients."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import kruskal

GROUPS = ["CS I/II", "III", "IV"]
COLORS = {"CS I/II": "#4daf4a", "III": "#4c78a8", "IV": "#e45756"}
CLASSES = ["Aggressiveness", "Instability", "Suppression"]
LABEL_MAP = {"Tumour Aggressiveness": "Aggressiveness",
             "Tumour Instability": "Instability", "Tumour Suppression": "Suppression"}


def sem(values) -> float:
    x = np.asarray(values, float); x = x[np.isfinite(x)]
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def omnibus(groups: list[np.ndarray]) -> float:
    valid = [x[np.isfinite(x)] for x in groups if np.isfinite(x).sum()]
    return float(kruskal(*valid).pvalue) if len(valid) >= 2 else float("nan")


def grouped_points(ax, positions, arrays, rng, width=0.22):
    offsets = np.linspace(-width, width, len(GROUPS))
    for pos, group, values, offset in zip(positions, GROUPS, arrays, offsets):
        x = np.asarray(values, float); x = x[np.isfinite(x)]
        ax.bar(pos + offset, x.mean() if len(x) else np.nan, yerr=sem(x), width=width * .9,
               color=COLORS[group], edgecolor="black", capsize=2, alpha=.85)
        ax.scatter(pos + offset + rng.uniform(-.055, .055, len(x)), x, s=17,
                   color=COLORS[group], edgecolor="black", linewidth=.25, alpha=.65, zorder=3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-run", required=True, type=Path)
    p.add_argument("--clinical-csv", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--assignment-root", type=Path, default=None,
                   help="Run containing hotspot assignments; defaults to --source-run.")
    p.add_argument("--assignment-pattern",
                   default="model_outputs/internal_cv_b3i_ts_hvox/fold_{fold}/hotspots/b3its_hvox_hotspot_assignments.csv")
    p.add_argument("--model-name", default="HVox")
    p.add_argument("--figure-stem", default="figure_all134_pet_volume_and_hotspot_class_distribution")
    a = p.parse_args(); run = a.source_run.resolve(); out = a.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    assignment_root = (a.assignment_root or run).resolve()
    clinical = pd.read_csv(a.clinical_csv, dtype=str)[["patient_id", "Clinical_Stage"]]
    folds = pd.read_csv(run / "folds/cv_manifest_long.csv", dtype=str)
    test = folds[folds.split.str.lower().eq("test")][["fold", "patient_id"]].copy()
    test["fold"] = test.fold.astype(int)
    test = test.merge(clinical, on="patient_id", validate="many_to_one")

    assignments = []
    for fold in range(1, 6):
        frame = pd.read_csv(assignment_root / a.assignment_pattern.format(fold=fold), dtype={"patient_id": str})
        frame = frame[frame.split.str.lower().eq("test")].copy(); frame["fold"] = fold
        assignments.append(frame)
    hot = pd.concat(assignments, ignore_index=True)
    hot["hotspot_class"] = hot.prototype_hne_label.map(LABEL_MAP)
    hot["class_pct"] = 100 * pd.to_numeric(hot.prototype_mass_fraction)
    hot = hot.merge(clinical, on="patient_id", validate="many_to_one")
    hot.to_csv(out / "all134_test_fold_hotspot_class_values.csv", index=False)

    volume = pd.read_csv(run / "model_inputs/b3i_volume_manifest.csv", dtype={"patient_id": str})[["patient_id", "seg_path", "tumour_voxels"]]
    def cm3(row):
        try:
            return float(row.tumour_voxels) * float(np.prod(nib.load(str(row.seg_path)).header.get_zooms()[:3])) / 1000
        except Exception:
            return np.nan
    volume["tumour_volume_cm3"] = volume.apply(cm3, axis=1)
    volume = test.merge(volume[["patient_id", "tumour_volume_cm3"]], on="patient_id", validate="one_to_one")
    volume.to_csv(out / "all134_test_fold_tumour_volume_cm3.csv", index=False)

    rows = []
    for fold in range(1, 6):
        arrays = [volume.loc[(volume.fold == fold) & (volume.Clinical_Stage == group), "tumour_volume_cm3"].to_numpy(float) for group in GROUPS]
        rows.append({"panel": "tumour_volume", "fold": fold, "hotspot_class": "",
                     "kruskal_wallis_p": omnibus(arrays), **{f"n_{g}": len(x) for g, x in zip(GROUPS, arrays)},
                     **{f"mean_{g}": float(np.nanmean(x)) if len(x) else np.nan for g, x in zip(GROUPS, arrays)}})
        for cls in CLASSES:
            arrays = [hot.loc[(hot.fold == fold) & (hot.hotspot_class == cls) & (hot.Clinical_Stage == group), "class_pct"].to_numpy(float) for group in GROUPS]
            rows.append({"panel": "hotspot_class", "fold": fold, "hotspot_class": cls,
                         "kruskal_wallis_p": omnibus(arrays), **{f"n_{g}": len(x) for g, x in zip(GROUPS, arrays)},
                         **{f"mean_{g}": float(np.nanmean(x)) if len(x) else np.nan for g, x in zip(GROUPS, arrays)}})
    stats = pd.DataFrame(rows); stats.to_csv(out / "all134_fold_class_distribution_statistics.csv", index=False)

    rng = np.random.default_rng(10); fig, axes = plt.subplots(2, 3, figsize=(19, 11)); axes = axes.flat
    ax = axes[0]
    for fold in range(1, 6):
        arrays = [volume.loc[(volume.fold == fold) & (volume.Clinical_Stage == group), "tumour_volume_cm3"].to_numpy(float) for group in GROUPS]
        grouped_points(ax, [fold - 1] * 3, arrays, rng)
        pval = stats[(stats.panel == "tumour_volume") & (stats.fold == fold)].kruskal_wallis_p.iloc[0]
        ax.text(fold - 1, max(np.nanmax(x) for x in arrays) * 1.03, f"p={pval:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(5), [f"Fold {x}" for x in range(1, 6)]); ax.set_ylabel("Tumour volume (cm³)")
    ax.set_title("A. Original PET tumour volume by test fold", fontweight="bold"); ax.grid(axis="y", alpha=.25)
    handles = [Patch(facecolor=COLORS[g], edgecolor="black", label=f"{g} (total n={int((clinical.Clinical_Stage == g).sum())})") for g in GROUPS]
    ax.legend(handles=handles, frameon=False, fontsize=9)
    for fold, ax in zip(range(1, 6), axes[1:]):
        for j, cls in enumerate(CLASSES):
            arrays = [hot.loc[(hot.fold == fold) & (hot.hotspot_class == cls) & (hot.Clinical_Stage == group), "class_pct"].to_numpy(float) for group in GROUPS]
            grouped_points(ax, [j] * 3, arrays, rng)
            pval = stats[(stats.panel == "hotspot_class") & (stats.fold == fold) & (stats.hotspot_class == cls)].kruskal_wallis_p.iloc[0]
            ax.text(j, max(np.nanmax(x) for x in arrays) + 4, f"p={pval:.3f}", ha="center", fontsize=8)
        counts = test[test.fold == fold].Clinical_Stage.value_counts()
        ax.set_xticks(range(3), CLASSES, rotation=18, ha="right"); ax.set_ylim(0, 112)
        ax.set_ylabel("Tumour mass assigned to class (%)")
        ax.set_title(f"{chr(65 + fold)}. Fold {fold} outer-test hotspot classes\n" + ", ".join(f"{g} n={counts.get(g, 0)}" for g in GROUPS), fontweight="bold")
        ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"Seed-10 all-134 PET volume and {a.model_name} hotspot distribution by locked outer-test fold", fontsize=18, fontweight="bold")
    fig.text(.5, .01, "Bars show mean ± SEM; points are patients; p values are unadjusted Kruskal–Wallis omnibus tests across CS I/II, III and IV.", ha="center")
    fig.tight_layout(rect=[0, .035, 1, .955])
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{a.figure_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[PASS]", out)


if __name__ == "__main__":
    main()
