#!/usr/bin/env python3
"""Draw a dependency-free publication SVG from Section 3.5 summary metrics."""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--incomplete", action="store_true")
    return p.parse_args()


def text(x, y, value, size=14, anchor="start", weight="normal", fill="#1f2937", rotate=None):
    transform = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}"{transform}>{html.escape(str(value))}</text>'


def colour(value):
    value = max(0.0, min(1.0, float(value)))
    low, high = (239,246,255), (30,64,175)
    rgb = tuple(round(a + value*(b-a)) for a,b in zip(low, high))
    return "#%02x%02x%02x" % rgb


def main():
    a = args(); frame = pd.read_csv(a.summary)
    primary = frame[frame.metric.eq("mAP@3")].copy().sort_values("mean", ascending=True)
    if primary.empty: raise SystemExit("Summary has no mAP@3 rows")
    method_order = primary.method.tolist(); display = dict(zip(primary.method, primary.display_name))
    family = dict(zip(primary.method, primary.family))
    metrics = ["mAP@3", "MRR@3", "nDCG@3", "CMC@1", "Precision@3"]
    grid = frame[frame.metric.isin(metrics)].pivot(index="method", columns="metric", values="mean").reindex(method_order)
    missing = [m for m in metrics if m not in grid.columns]
    if missing: raise SystemExit(f"Summary lacks plot metrics: {missing}")

    n = len(method_order); width = 1500; top = 145; row_h = 58; bottom = 150; height = top + n*row_h + bottom
    label_x, forest_x0, forest_x1 = 25, 385, 795
    heat_x0, cell_w = 900, 105
    colours = {"Clinical/radiomics":"#64748b", "2-D PET CNN":"#0ea5e9", "3-D supervised":"#f59e0b",
               "3-D self-supervised":"#10b981", "3-D foundation":"#8b5cf6", "Proposed":"#dc2626",
               "Proposed teacher":"#be123c"}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<style>text{font-family:Arial,Helvetica,sans-serif}.axis{stroke:#94a3b8;stroke-width:1}.grid{stroke:#e2e8f0;stroke-width:1}</style>',
           text(25, 38, "Established PET baselines versus proposed representations", 24, weight="bold"),
           text(25, 68, "Locked seed-7 folds · test-query/train-gallery retrieval · patient-bootstrap 95% CI", 15, fill="#475569"),
           text((forest_x0+forest_x1)/2, 108, "A  Primary retrieval endpoint: mAP@3", 17, anchor="middle", weight="bold"),
           text(heat_x0 + len(metrics)*cell_w/2, 108, "B  Complementary retrieval metrics", 17, anchor="middle", weight="bold")]
    if a.incomplete or bool(frame.incomplete_run.any()):
        svg += [text(width-25, 38, "INCOMPLETE — diagnostic only", 17, anchor="end", weight="bold", fill="#b91c1c")]

    for tick in [0, .2, .4, .6, .8, 1.0]:
        x = forest_x0 + tick*(forest_x1-forest_x0)
        svg += [f'<line x1="{x}" y1="{top-18}" x2="{x}" y2="{top+n*row_h-12}" class="grid"/>',
                text(x, top+n*row_h+15, f"{tick:.1f}", 12, anchor="middle", fill="#475569")]
    svg += [f'<line x1="{forest_x0}" y1="{top+n*row_h-12}" x2="{forest_x1}" y2="{top+n*row_h-12}" class="axis"/>']
    for j, metric in enumerate(metrics):
        svg += [text(heat_x0+j*cell_w+cell_w/2, top-22, metric, 13, anchor="middle", weight="bold")]

    for i, method in enumerate(method_order):
        y = top + i*row_h
        row = primary[primary.method.eq(method)].iloc[0]
        c = colours.get(family[method], "#334155")
        svg += [text(label_x, y+7, display[method], 14, weight="bold" if family[method].startswith("Proposed") else "normal"),
                text(label_x, y+26, family[method], 11, fill=c)]
        lo = forest_x0 + float(row.bootstrap_ci95_low)*(forest_x1-forest_x0)
        hi = forest_x0 + float(row.bootstrap_ci95_high)*(forest_x1-forest_x0)
        mean = forest_x0 + float(row["mean"])*(forest_x1-forest_x0)
        svg += [f'<line x1="{lo}" y1="{y}" x2="{hi}" y2="{y}" stroke="{c}" stroke-width="4" stroke-linecap="round"/>',
                f'<line x1="{lo}" y1="{y-6}" x2="{lo}" y2="{y+6}" stroke="{c}" stroke-width="2"/>',
                f'<line x1="{hi}" y1="{y-6}" x2="{hi}" y2="{y+6}" stroke="{c}" stroke-width="2"/>',
                f'<circle cx="{mean}" cy="{y}" r="7" fill="{c}" stroke="white" stroke-width="2"/>',
                text(forest_x1+12, y+5, f"{row['mean']:.3f} [{row.bootstrap_ci95_low:.3f}, {row.bootstrap_ci95_high:.3f}]", 11, fill="#334155")]
        for j, metric in enumerate(metrics):
            value = float(grid.loc[method, metric]); x = heat_x0 + j*cell_w
            svg += [f'<rect x="{x}" y="{y-22}" width="{cell_w-4}" height="44" rx="4" fill="{colour(value)}"/>',
                    text(x+(cell_w-4)/2, y+5, f"{value:.3f}", 13, anchor="middle", weight="bold", fill="white" if value >= .48 else "#172554")]

    legend_y = top+n*row_h+70; x = 25
    for fam, c in colours.items():
        if fam not in set(family.values()): continue
        svg += [f'<circle cx="{x+7}" cy="{legend_y}" r="6" fill="{c}"/>', text(x+19, legend_y+5, fam, 12)]
        x += 25 + 8*len(fam)
    svg += [text(25, height-28, "Points show pooled OOF means; bars show patient-bootstrap 95% confidence intervals. Higher is better.", 12, fill="#475569"), "</svg>"]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text("\n".join(svg), encoding="utf-8")
    print(f"[done] wrote {a.output}")


if __name__ == "__main__": main()
