#!/usr/bin/env python3
"""Render seed-10 ablation and teacher/student figures with Pillow only."""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


W, H = 2200, 1250
BG, FG, GRID = "white", "#222222", "#d9d9d9"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
STAGES = [
    "pet_only", "hne_alignment", "soft_assignment", "ot",
    "distillation", "reference_full_seed10",
]
LABEL = {
    "pet_only": "PET only",
    "hne_alignment": "+ H&E alignment",
    "soft_assignment": "+ soft assignment",
    "ot": "+ Sinkhorn OT",
    "distillation": "+ distillation",
    "reference_full_seed10": "Final tuned HVox",
}
COLOR = {
    "pet_only": "#8c8c8c", "hne_alignment": "#6baed6",
    "soft_assignment": "#4292c6", "ot": "#2171b5",
    "distillation": "#084594", "reference_full_seed10": "#d94801",
}
FOLD_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]


def font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REG
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def center(draw, xy, text, fnt, fill=FG):
    box = draw.textbbox((0, 0), str(text), font=fnt)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1] - (box[3] - box[1]) / 2),
              str(text), font=fnt, fill=fill)


def right(draw, xy, text, fnt, fill=FG):
    box = draw.textbbox((0, 0), str(text), font=fnt)
    draw.text((xy[0] - (box[2] - box[0]), xy[1]), str(text), font=fnt, fill=fill)


def canvas(title: str):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    center(draw, (W / 2, 55), title, font(42, True))
    return image, draw


def axes(draw, box, ymin, ymax, ylabel, ticks=5):
    x0, y0, x1, y1 = box
    draw.line((x0, y0, x0, y1), fill=FG, width=3)
    draw.line((x0, y1, x1, y1), fill=FG, width=3)
    values = np.linspace(ymin, ymax, ticks)
    for value in values:
        py = y1 - (value - ymin) / max(ymax - ymin, 1e-12) * (y1 - y0)
        draw.line((x0, py, x1, py), fill=GRID, width=2)
        right(draw, (x0 - 18, py - 14), f"{value:.2f}", font(24))
    label = Image.new("RGBA", (360, 70), (255, 255, 255, 0))
    ld = ImageDraw.Draw(label)
    center(ld, (180, 35), ylabel, font(28, True))
    label = label.rotate(90, expand=True)
    draw._image.paste(label, (25, int((H - label.height) / 2)), label)
    return lambda value: y1 - (value - ymin) / max(ymax - ymin, 1e-12) * (y1 - y0)


def save(image, output: Path, stem: str, manifest):
    output.mkdir(parents=True, exist_ok=True)
    png = output / f"{stem}.png"
    pdf = output / f"{stem}.pdf"
    image.save(png, dpi=(300, 300), optimize=True)
    image.save(pdf, "PDF", resolution=300.0)
    manifest.extend([
        {"figure": stem, "format": "png", "path": str(png)},
        {"figure": stem, "format": "pdf", "path": str(pdf)},
    ])


def stage_x(i, box, count):
    x0, _, x1, _ = box
    return x0 + (i + 0.5) * (x1 - x0) / count


def stage_labels(draw, box, labels):
    _, _, _, y1 = box
    for i, text in enumerate(labels):
        lines = textwrap.wrap(text, 16) or [text]
        for j, line in enumerate(lines):
            center(draw, (stage_x(i, box, len(labels)), y1 + 45 + j * 30),
                   line, font(22))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    inp, out = args.input_dir, args.output_dir
    manifest = []

    summary = pd.read_csv(inp / "section_3_3_ablation_summary.csv")
    folds = pd.read_csv(inp / "section_3_3_fold_metrics.csv")
    deltas = pd.read_csv(inp / "section_3_3_adjacent_stage_deltas.csv")
    teacher = pd.read_csv(inp / "section_3_4_teacher_student_performance.csv")
    teacher_folds = pd.read_csv(inp / "section_3_4_teacher_student_fold_metrics.csv")
    efficiency = pd.read_csv(inp / "section_3_4_deployment_efficiency.csv")

    # Figure 3.3A
    frame = summary[summary.metric.eq("mAP@3")].set_index("stage").loc[STAGES].reset_index()
    ymin = max(0.0, float(frame.bootstrap_ci95_low.min()) - 0.06)
    ymax = min(1.0, float(frame.bootstrap_ci95_high.max()) + 0.08)
    image, draw = canvas("Controlled cumulative PET-H&E representation ablation")
    box = (190, 145, 2110, 975)
    map_y = axes(draw, box, ymin, ymax, "Held-out mAP@3")
    points = []
    for i, row in frame.iterrows():
        x, y = stage_x(i, box, len(frame)), map_y(row["mean"])
        points.append((x, y))
        lo, hi = map_y(row["bootstrap_ci95_low"]), map_y(row["bootstrap_ci95_high"])
        draw.line((x, lo, x, hi), fill=COLOR[row.stage], width=6)
        draw.line((x - 14, lo, x + 14, lo), fill=COLOR[row.stage], width=5)
        draw.line((x - 14, hi, x + 14, hi), fill=COLOR[row.stage], width=5)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11),
                     fill=COLOR[row.stage], outline="white", width=2)
        center(draw, (x, hi - 32), f"{row['mean']:.3f}", font(22, True))
    draw.line(points[:5], fill="#4d4d4d", width=4)
    split_x = (points[4][0] + points[5][0]) / 2
    draw.line((split_x, box[1], split_x, box[3]), fill="#a6a6a6", width=3)
    stage_labels(draw, box, [LABEL[x] for x in frame.stage])
    save(image, out, "figure_3_3_ablation_map3", manifest)

    # Figure 3.3B
    frame = folds[folds.metric.eq("mAP@3")].copy()
    ymin = max(0.0, float(frame["mean"].min()) - 0.08)
    ymax = min(1.0, float(frame["mean"].max()) + 0.08)
    image, draw = canvas("Outer-fold stability across cumulative ablations")
    box = (190, 180, 2110, 975)
    map_y = axes(draw, box, ymin, ymax, "Fold mAP@3")
    for fold, group in frame.groupby("fold"):
        group = group.set_index("method").loc[STAGES].reset_index()
        pts = [(stage_x(i, box, len(STAGES)), map_y(value))
               for i, value in enumerate(group["mean"])]
        color = FOLD_COLORS[int(fold) - 1]
        draw.line(pts, fill=color, width=4)
        for x, y in pts:
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color)
        lx = 350 + (int(fold) - 1) * 300
        draw.line((lx, 125, lx + 45, 125), fill=color, width=5)
        draw.text((lx + 55, 108), f"Fold {int(fold)}", font=font(22), fill=FG)
    stage_labels(draw, box, [LABEL[x] for x in STAGES])
    save(image, out, "figure_3_3_fold_stability", manifest)

    # Figure 3.3C
    frame = deltas[deltas.metric.eq("mAP@3")].iloc[::-1].reset_index(drop=True)
    low = min(-0.02, float(frame.bootstrap_ci95_low.min()) - 0.02)
    high = max(0.02, float(frame.bootstrap_ci95_high.max()) + 0.08)
    image, draw = canvas("Incremental contribution of each component")
    box = (720, 170, 2070, 1020)
    xmap = lambda v: box[0] + (v - low) / (high - low) * (box[2] - box[0])
    draw.line((xmap(0), box[1], xmap(0), box[3]), fill="#737373", width=3)
    for tick in np.linspace(low, high, 6):
        x = xmap(tick)
        draw.line((x, box[3], x, box[3] + 12), fill=FG, width=2)
        center(draw, (x, box[3] + 42), f"{tick:.2f}", font(22))
    for i, row in frame.iterrows():
        y = box[1] + (i + 0.5) * (box[3] - box[1]) / len(frame)
        label = f"{LABEL[row.before]} to {LABEL[row.after]}"
        right(draw, (box[0] - 25, y - 16), label, font(22))
        color = "#238b45" if row.mean_delta >= 0 else "#cb181d"
        draw.line((xmap(row.bootstrap_ci95_low), y,
                   xmap(row.bootstrap_ci95_high), y), fill=color, width=6)
        draw.ellipse((xmap(row.mean_delta) - 10, y - 10,
                      xmap(row.mean_delta) + 10, y + 10), fill=color)
        draw.text((xmap(row.bootstrap_ci95_high) + 18, y - 15),
                  f"q={row.bh_fdr_q:.3f}", font=font(20), fill=FG)
    center(draw, ((box[0] + box[2]) / 2, box[3] + 90),
           "Paired change in held-out mAP@3", font(27, True))
    save(image, out, "figure_3_3_adjacent_deltas", manifest)

    # Figure 3.4A
    metrics = ["mAP@3", "MRR@3", "Precision@3", "nDCG@3", "CMC@1", "CMC@3"]
    image, draw = canvas("Multimodal teacher versus deployable PET-only student")
    box = (190, 170, 2110, 980)
    map_y = axes(draw, box, 0.0, 1.0, "Held-out retrieval performance")
    group_width = (box[2] - box[0]) / len(metrics)
    for i, metric in enumerate(metrics):
        for j, (rep, color) in enumerate((
            ("teacher_multimodal", "#7a0177"), ("student_pet", "#08519c")
        )):
            row = teacher[(teacher.metric.eq(metric)) & (teacher.representation.eq(rep))].iloc[0]
            cx = box[0] + (i + 0.5) * group_width + (-0.19 if j == 0 else 0.19) * group_width
            bw = group_width * 0.30
            y = map_y(row["mean"])
            draw.rectangle((cx - bw/2, y, cx + bw/2, box[3]), fill=color)
            lo, hi = map_y(row.bootstrap_ci95_low), map_y(row.bootstrap_ci95_high)
            draw.line((cx, lo, cx, hi), fill=FG, width=4)
            draw.line((cx - 10, lo, cx + 10, lo), fill=FG, width=3)
            draw.line((cx - 10, hi, cx + 10, hi), fill=FG, width=3)
        center(draw, (box[0] + (i + 0.5) * group_width, box[3] + 45),
               metric, font(22))
    draw.rectangle((540, 115, 575, 145), fill="#7a0177")
    draw.text((590, 112), "PET + H&E teacher", font=font(22), fill=FG)
    draw.rectangle((960, 115, 995, 145), fill="#08519c")
    draw.text((1010, 112), "PET-only student", font=font(22), fill=FG)
    save(image, out, "figure_3_4_teacher_student_performance", manifest)

    # Figure 3.4B
    frame = teacher_folds[teacher_folds.metric.eq("mAP@3")]
    pivot = frame.pivot(index="fold", columns="representation", values="mean")
    ymin = max(0.0, float(pivot.min().min()) - 0.08)
    ymax = min(1.0, float(pivot.max().max()) + 0.08)
    image, draw = canvas("Paired teacher-student performance by outer fold")
    box = (430, 170, 1750, 1000)
    map_y = axes(draw, box, ymin, ymax, "Fold mAP@3")
    xs = [780, 1400]
    for fold, row in pivot.iterrows():
        color = FOLD_COLORS[int(fold) - 1]
        pts = [(xs[0], map_y(row.teacher_multimodal)),
               (xs[1], map_y(row.student_pet))]
        draw.line(pts, fill=color, width=4)
        for x, y in pts:
            draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=color)
        draw.text((xs[1] + 24, pts[1][1] - 14), f"Fold {int(fold)}",
                  font=font(21), fill=color)
    center(draw, (xs[0], box[3] + 50), "PET + H&E teacher", font(25))
    center(draw, (xs[1], box[3] + 50), "PET-only student", font(25))
    save(image, out, "figure_3_4_teacher_student_by_fold", manifest)

    # Figure 3.4C
    eff = efficiency[efficiency.stage.eq("distillation")]
    panels = [
        ("Parameters", eff.teacher_parameters.median(),
         eff.deployed_parameters.median(), 1e6, "Millions"),
        ("Checkpoint size", eff.teacher_checkpoint_bytes.median(),
         eff.deployed_checkpoint_bytes.median(), 1024**2, "MiB"),
        ("Batch-1 latency", eff.teacher_multimodal_latency_ms_batch1.median(),
         eff.deployed_pet_latency_ms_batch1.median(), 1.0, "ms"),
    ]
    image, draw = canvas("Deployment efficiency of PET-only distillation")
    panel_w = 650
    for i, (title, tvalue, svalue, scale, unit) in enumerate(panels):
        x0 = 110 + i * 700
        y0, y1 = 220, 980
        values = np.asarray([tvalue, svalue], float) / scale
        vmax = values.max() * 1.18
        center(draw, (x0 + panel_w/2, 155), title, font(29, True))
        draw.line((x0, y1, x0 + panel_w, y1), fill=FG, width=3)
        for j, (name, value, color) in enumerate(zip(
            ["Teacher", "Student"], values, ["#7a0177", "#08519c"]
        )):
            cx = x0 + 190 + j * 280
            top = y1 - value / max(vmax, 1e-12) * (y1 - y0)
            draw.rectangle((cx - 85, top, cx + 85, y1), fill=color)
            center(draw, (cx, top - 28), f"{value:.2f}", font(23, True))
            center(draw, (cx, y1 + 40), name, font(22))
        center(draw, (x0 + 30, y0 - 30), unit, font(22))
    save(image, out, "figure_3_4_deployment_efficiency", manifest)

    pd.DataFrame(manifest).to_csv(out / "figure_manifest.csv", index=False)
    print(f"Wrote {len(manifest)} PNG/PDF figure files to {out}")


if __name__ == "__main__":
    main()
