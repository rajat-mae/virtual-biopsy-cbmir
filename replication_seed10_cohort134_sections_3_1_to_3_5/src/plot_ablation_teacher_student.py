#!/usr/bin/env python3
"""Create publication-ready figures for seed-10 ablations and teacher/student results."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


STAGE_ORDER = [
    "pet_only", "hne_alignment", "soft_assignment", "ot",
    "distillation", "reference_full_seed10",
]
STAGE_LABELS = {
    "pet_only": "PET only",
    "hne_alignment": "+ H&E alignment",
    "soft_assignment": "+ soft assignment",
    "ot": "+ Sinkhorn OT",
    "distillation": "+ distillation",
    "reference_full_seed10": "Final tuned HVox",
}
COLORS = {
    "pet_only": "#8c8c8c",
    "hne_alignment": "#6baed6",
    "soft_assignment": "#4292c6",
    "ot": "#2171b5",
    "distillation": "#084594",
    "reference_full_seed10": "#d94801",
}


def save_figure(fig, output: Path, stem: str, manifest: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = output / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300 if suffix == "png" else None, bbox_inches="tight")
        manifest.append({"figure": stem, "format": suffix, "path": str(path)})
    plt.close(fig)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    inp, out = args.input_dir, args.output_dir
    setup_style()
    manifest = []

    summary = pd.read_csv(inp / "section_3_3_ablation_summary.csv")
    fold_metrics = pd.read_csv(inp / "section_3_3_fold_metrics.csv")
    deltas = pd.read_csv(inp / "section_3_3_adjacent_stage_deltas.csv")
    teacher = pd.read_csv(inp / "section_3_4_teacher_student_performance.csv")
    teacher_folds = pd.read_csv(inp / "section_3_4_teacher_student_fold_metrics.csv")
    efficiency = pd.read_csv(inp / "section_3_4_deployment_efficiency.csv")

    # Figure 3.3A: cumulative ablation with bootstrap intervals.
    frame = summary[summary["metric"].eq("mAP@3")].set_index("stage").loc[STAGE_ORDER].reset_index()
    x = np.arange(len(frame))
    y = frame["mean"].to_numpy()
    low = y - frame["bootstrap_ci95_low"].to_numpy()
    high = frame["bootstrap_ci95_high"].to_numpy() - y
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(x[:5], y[:5], color="#4d4d4d", linewidth=1.4, zorder=1)
    for i, row in frame.iterrows():
        ax.errorbar(
            i, row["mean"],
            yerr=[[row["mean"] - row["bootstrap_ci95_low"]],
                  [row["bootstrap_ci95_high"] - row["mean"]]],
            fmt="o", markersize=7, capsize=4, linewidth=1.5,
            color=COLORS[row["stage"]], zorder=3,
        )
        ax.text(i, row["bootstrap_ci95_high"] + 0.012, f"{row['mean']:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.axvline(4.5, color="#bdbdbd", linestyle="--", linewidth=1)
    ax.set_xticks(x, [STAGE_LABELS[s] for s in frame["stage"]], rotation=20, ha="right")
    ax.set_ylabel("Held-out mAP@3")
    ax.set_title("Controlled cumulative PET-H&E representation ablation")
    ax.set_ylim(max(0, frame["bootstrap_ci95_low"].min() - 0.06),
                min(1, frame["bootstrap_ci95_high"].max() + 0.08))
    ax.text(4.52, ax.get_ylim()[0] + 0.01, "Independent final run",
            color="#737373", fontsize=8, rotation=90, va="bottom")
    fig.tight_layout()
    save_figure(fig, out, "figure_3_3_ablation_map3", manifest)

    # Figure 3.3B: fold stability.
    fold_map = fold_metrics[fold_metrics["metric"].eq("mAP@3")].copy()
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    for fold, group in fold_map.groupby("fold"):
        group = group.set_index("method").loc[STAGE_ORDER].reset_index()
        ax.plot(
            np.arange(len(group)), group["mean"], marker="o", linewidth=1.3,
            alpha=0.85, label=f"Fold {int(fold)}",
        )
    ax.axvline(4.5, color="#bdbdbd", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(STAGE_ORDER)),
                  [STAGE_LABELS[s] for s in STAGE_ORDER], rotation=20, ha="right")
    ax.set_ylabel("Fold mAP@3")
    ax.set_title("Outer-fold stability across cumulative ablations")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save_figure(fig, out, "figure_3_3_fold_stability", manifest)

    # Figure 3.3C: paired adjacent-stage effects.
    delta_map = deltas[deltas["metric"].eq("mAP@3")].copy()
    delta_map["comparison"] = [
        f"{STAGE_LABELS[b]} -> {STAGE_LABELS[a]}"
        for b, a in zip(delta_map["before"], delta_map["after"])
    ]
    delta_map = delta_map.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(delta_map))
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    ax.axvline(0, color="#636363", linewidth=1, linestyle="--")
    for i, row in delta_map.iterrows():
        color = "#238b45" if row["mean_delta"] >= 0 else "#cb181d"
        ax.errorbar(
            row["mean_delta"], i,
            xerr=[[row["mean_delta"] - row["bootstrap_ci95_low"]],
                  [row["bootstrap_ci95_high"] - row["mean_delta"]]],
            fmt="o", color=color, capsize=4, linewidth=1.5,
        )
        ax.text(row["bootstrap_ci95_high"] + 0.006, i,
                f"q={row['bh_fdr_q']:.3f}", va="center", fontsize=8)
    ax.set_yticks(y_pos, delta_map["comparison"])
    ax.set_xlabel("Paired change in held-out mAP@3")
    ax.set_title("Incremental contribution of each component")
    fig.tight_layout()
    save_figure(fig, out, "figure_3_3_adjacent_deltas", manifest)

    # Figure 3.4A: teacher versus PET-only student.
    metric_order = ["mAP@3", "MRR@3", "Precision@3", "nDCG@3", "CMC@1", "CMC@3"]
    perf = teacher[
        teacher["metric"].isin(metric_order)
        & teacher["representation"].isin(["teacher_multimodal", "student_pet"])
    ].copy()
    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    width = 0.34
    positions = np.arange(len(metric_order))
    for offset, representation, label, color in (
        (-width/2, "teacher_multimodal", "PET + H&E teacher", "#7a0177"),
        (width/2, "student_pet", "PET-only student", "#08519c"),
    ):
        sub = perf.set_index(["representation", "metric"]).loc[
            [(representation, metric) for metric in metric_order]
        ].reset_index()
        means = sub["mean"].to_numpy()
        errs = np.vstack([
            means - sub["bootstrap_ci95_low"].to_numpy(),
            sub["bootstrap_ci95_high"].to_numpy() - means,
        ])
        ax.bar(positions + offset, means, width=width, color=color, alpha=0.88, label=label)
        ax.errorbar(positions + offset, means, yerr=errs, fmt="none",
                    ecolor="#252525", capsize=3, linewidth=1)
    ax.set_xticks(positions, metric_order)
    ax.set_ylabel("Held-out retrieval performance")
    ax.set_ylim(0, 1.02)
    ax.set_title("Multimodal teacher versus deployable PET-only student")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save_figure(fig, out, "figure_3_4_teacher_student_performance", manifest)

    # Figure 3.4B: fold-wise teacher/student mAP@3.
    ts_fold = teacher_folds[teacher_folds["metric"].eq("mAP@3")].copy()
    pivot = ts_fold.pivot(index="fold", columns="representation", values="mean")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for fold, row in pivot.iterrows():
        ax.plot([0, 1], [row["teacher_multimodal"], row["student_pet"]],
                marker="o", linewidth=1.2, alpha=0.75)
        ax.text(1.03, row["student_pet"], f"F{int(fold)}", va="center", fontsize=8)
    ax.set_xticks([0, 1], ["PET + H&E teacher", "PET-only student"])
    ax.set_ylabel("Fold mAP@3")
    ax.set_title("Paired teacher-student performance by outer fold")
    fig.tight_layout()
    save_figure(fig, out, "figure_3_4_teacher_student_by_fold", manifest)

    # Figure 3.4C: deployment efficiency for the distillation stage.
    eff = efficiency[efficiency["stage"].eq("distillation")]
    if eff.empty:
        raise SystemExit("No distillation deployment-efficiency rows found")
    efficiency_panels = [
        ("Parameters", eff["teacher_parameters"].median(),
         eff["deployed_parameters"].median(), 1e6, "Millions"),
        ("Checkpoint size", eff["teacher_checkpoint_bytes"].median(),
         eff["deployed_checkpoint_bytes"].median(), 1024**2, "MiB"),
        ("Batch-1 latency", eff["teacher_multimodal_latency_ms_batch1"].median(),
         eff["deployed_pet_latency_ms_batch1"].median(), 1.0, "ms"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.0))
    for ax, (title, teacher_value, student_value, scale, unit) in zip(axes, efficiency_panels):
        values = np.asarray([teacher_value, student_value]) / scale
        bars = ax.bar(["Teacher", "Student"], values,
                      color=["#7a0177", "#08519c"], alpha=0.88)
        ax.set_title(title)
        ax.set_ylabel(unit)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Deployment efficiency of PET-only distillation", y=1.02)
    fig.tight_layout()
    save_figure(fig, out, "figure_3_4_deployment_efficiency", manifest)

    pd.DataFrame(manifest).to_csv(out / "figure_manifest.csv", index=False)
    print(f"Wrote {len(manifest)} figure files to {out}")


if __name__ == "__main__":
    main()
