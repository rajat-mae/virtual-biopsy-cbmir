#!/usr/bin/env python3
"""Attention-deletion faithfulness for fold-specific QLoRA nnFoundation-HVox."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KS = (3, 5, 7)
PCTS = (5, 10, 20, 30)
STRATEGIES = ("top_attention", "random", "low_attention")
COLORS = {"top_attention": "#1f77b4", "random": "#ff7f0e", "low_attention": "#2ca02c"}
LABELS = {"top_attention": "Top attention", "random": "Random", "low_attention": "Low attention"}


def metric_values(relevance, totals, k=3):
    rel = relevance[:, :k]; hit = np.cumsum(rel, axis=1)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.asarray([discounts[:min(int(value), k)].sum() for value in totals])
    return {"mAP@3": float(np.mean(((hit / np.arange(1, k + 1))*rel).sum(1)/np.minimum(totals,k))),
            "Precision@3": float(np.mean(hit[:, -1]/k)),
            "Recall@3": float(np.mean(hit[:, -1]/totals)),
            "nDCG@3": float(np.mean((rel*discounts).sum(1)/ideal))}


def retrieval(ids, embeddings, split, labels):
    query = np.where(split == "test")[0]; gallery = np.where(split == "train")[0]
    gallery_labels = labels[gallery]
    keep = np.asarray([i for i in query if np.any(gallery_labels == labels[i])])
    totals = np.asarray([np.sum(gallery_labels == labels[i]) for i in keep])
    similarity = embeddings[keep] @ embeddings[gallery].T
    order = np.argsort(-similarity, axis=1, kind="stable")[:, :max(KS)]
    relevance = gallery_labels[order] == labels[keep, None]
    metrics = metric_values(relevance, totals)
    neighbours = np.asarray(ids)[gallery][order]
    return metrics, neighbours


def sem(values):
    values = np.asarray(values, float)
    return values.std(ddof=1)/np.sqrt(len(values)) if len(values) > 1 else 0.0


def plot_curves(frame, value, axes, titles):
    for axis, column, title in zip(np.ravel(axes), value, titles):
        for strategy in STRATEGIES:
            # Random repetitions are averaged inside fold first; the error bar
            # then reflects five independent outer folds, not pseudo-replicates.
            fold_mean = (frame[frame.strategy.eq(strategy)]
                         .groupby(["fold", "percentage"], as_index=False)[column].mean())
            sub = fold_mean.groupby("percentage")[column].agg(["mean", sem]).reset_index()
            axis.errorbar(sub.percentage, sub["mean"], yerr=sub["sem"], marker="o",
                          color=COLORS[strategy], label=LABELS[strategy], linewidth=2)
        axis.set_title(title, fontweight="bold"); axis.set_xlabel("Percentage deletion")
        axis.grid(alpha=.25)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-run", required=True, type=Path)
    p.add_argument("--model-run", required=True, type=Path)
    p.add_argument("--token-cache", required=True, type=Path)
    p.add_argument("--clinical-csv", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--model-output-subdir",
                   default="model_outputs/nnfoundation_bbox8_qlora_habitat_v2")
    p.add_argument("--model-title", default="nnFoundation bbox+8 QLoRA-HVox")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--random-repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--folds", default="1,2,3,4,5")
    a = p.parse_args(); a.output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    device = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    clinical = pd.read_csv(a.clinical_csv, dtype=str).set_index("patient_id")
    clinical["Clinical_Stage"] = clinical.Clinical_Stage.replace({"I/II": "CS I/II"})
    rows, audit_rows = [], []

    class PETHead(nn.Module):
        def __init__(self, token_dim, hidden, projection, temperature, hotspot_temperature,
                     strict_habitat_v2=False, anchor_temperature=.15,
                     hotspot_confidence_weight=1.0):
            super().__init__(); self.temperature = temperature; self.hotspot_temperature = hotspot_temperature
            self.strict_habitat_v2 = strict_habitat_v2
            self.anchor_temperature = anchor_temperature
            self.hotspot_confidence_weight = hotspot_confidence_weight
            self.adapter = nn.Sequential(nn.Linear(token_dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
            self.local_proj = nn.Linear(hidden, projection); self.proto = nn.Linear(hidden, 3)
            self.phenotype_anchors = nn.Parameter(torch.randn(3, projection) / np.sqrt(projection))
            self.hotspot_score = nn.Sequential(nn.Linear(hidden, hidden//2), nn.GELU(), nn.Linear(hidden//2, 1))
            self.patient_proj = nn.Sequential(nn.Linear(hidden, projection), nn.LayerNorm(projection))
        def forward(self, tokens):
            f = self.adapter(tokens)
            local = F.normalize(self.local_proj(f), dim=-1)
            if self.strict_habitat_v2:
                anchors = F.normalize(self.phenotype_anchors, dim=-1)
                q = torch.softmax(local @ anchors.T / max(self.anchor_temperature, 1e-6), -1)
            else:
                q = torch.softmax(self.proto(f)/self.temperature, -1)
            confidence = q.max(-1).values.clamp_min(1e-8)
            score = (self.hotspot_score(f).squeeze(-1)
                     + self.hotspot_confidence_weight * torch.log(confidence))
            attention = torch.softmax(score/max(self.hotspot_temperature,1e-6), 0)
            hot = F.normalize(self.patient_proj((f*attention[:,None]).sum(0)), dim=0)
            glob = F.normalize(self.patient_proj(f.mean(0)), dim=0)
            mass = F.normalize(q.sum(0), p=1, dim=0)
            return hot, glob, mass, attention

    selected_folds = [int(value) for value in a.folds.split(",") if value.strip()]
    for fold in selected_folds:
        checkpoint = a.model_run / a.model_output_subdir / f"fold_{fold}/checkpoints/best_model.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = payload["args"]
        model = PETHead(payload["token_dim"], int(cfg["head_hidden_dim"]), int(cfg["projection_dim"]),
                        float(cfg["temperature"]), float(cfg["hotspot_temperature"]),
                        bool(cfg.get("strict_habitat_v2", False)),
                        float(cfg.get("anchor_temperature", .15)),
                        float(cfg.get("hotspot_confidence_weight", 1.0))).to(device)
        state = {key.removeprefix("pet."): value for key, value in payload["student_state_dict"].items() if key.startswith("pet.")}
        model.load_state_dict(state); model.eval()
        embedding_path = a.model_run / a.model_output_subdir / f"fold_{fold}/embeddings/nnfoundation_hvox_hotspot.npz"
        with np.load(embedding_path, allow_pickle=True) as data:
            ids = data["pids"].astype(str); split = data["split"].astype(str); stored = data["embeddings"].astype(np.float32)
        labels = clinical.reindex(ids).Clinical_Stage.astype(str).to_numpy()
        token_list, base_hot, base_global, base_mass, base_attention = [], [], [], [], []
        with torch.no_grad():
            for patient_id in ids:
                fold_cache = a.token_cache / f"fold_{fold}" / f"{patient_id}.npz"
                cache_path = fold_cache if fold_cache.exists() else a.token_cache / f"{patient_id}.npz"
                with np.load(cache_path) as data:
                    tokens = torch.from_numpy(data["tokens"].astype(np.float32)).to(device)
                hot, glob, mass, attention = model(tokens)
                token_list.append(tokens); base_hot.append(hot.cpu().numpy()); base_global.append(glob.cpu().numpy())
                base_mass.append(mass.cpu().numpy()); base_attention.append(attention.cpu().numpy())
        base_hot = np.asarray(base_hot); base_global = np.asarray(base_global); base_mass = np.asarray(base_mass)
        cosine = np.sum(base_hot*stored, axis=1)/(np.linalg.norm(base_hot,axis=1)*np.linalg.norm(stored,axis=1)+1e-12)
        audit_rows.append({"fold": fold, "n": len(ids), "mean_cosine_recomputed_vs_exported": float(cosine.mean()),
                           "min_cosine_recomputed_vs_exported": float(cosine.min())})
        baseline_metrics, baseline_neighbours = retrieval(ids, base_hot, split, labels)
        for strategy in STRATEGIES:
            repeats = a.random_repeats if strategy == "random" else 1
            for repeat in range(repeats):
                rng = np.random.default_rng(a.seed*10000 + fold*100 + repeat)
                for percentage in PCTS:
                    pert_hot, pert_global, pert_mass = [], [], []
                    actual, deleted_counts, total_counts = [], [], []
                    with torch.no_grad():
                        for tokens, attention in zip(token_list, base_attention):
                            count = max(1, int(np.ceil(len(tokens)*percentage/100)))
                            count = min(count, max(1, len(tokens)-1)) if len(tokens) > 1 else 0
                            if strategy == "top_attention": deleted = np.argsort(-attention)[:count]
                            elif strategy == "low_attention": deleted = np.argsort(attention)[:count]
                            else: deleted = rng.choice(len(tokens), count, replace=False) if count else np.asarray([], int)
                            keep = np.ones(len(tokens), bool); keep[deleted] = False
                            hot, glob, mass, _ = model(tokens[torch.from_numpy(keep).to(device)])
                            pert_hot.append(hot.cpu().numpy()); pert_global.append(glob.cpu().numpy()); pert_mass.append(mass.cpu().numpy())
                            actual.append(100*count/len(tokens))
                            deleted_counts.append(count); total_counts.append(len(tokens))
                    pert_hot = np.asarray(pert_hot); pert_global = np.asarray(pert_global); pert_mass = np.asarray(pert_mass)
                    metrics, neighbours = retrieval(ids, pert_hot, split, labels)
                    record = {"fold": fold, "strategy": strategy, "repeat": repeat, "percentage": percentage,
                              "actual_percentage_mean": float(np.mean(actual)),
                              "deleted_tokens_mean": float(np.mean(deleted_counts)),
                              "deleted_tokens_median": float(np.median(deleted_counts)),
                              "total_tumour_tokens_mean": float(np.mean(total_counts)),
                              "prototype_confidence_drop": float(np.mean(base_mass.max(1)-pert_mass.max(1))),
                              "hotspot_embedding_perturbation": float(np.mean(1-np.sum(base_hot*pert_hot,1))),
                              "global_embedding_perturbation": float(np.mean(1-np.sum(base_global*pert_global,1)))}
                    for metric, value in metrics.items():
                        record[metric] = value; record[f"drop_{metric}"] = baseline_metrics[metric]-value
                    for k in KS:
                        overlap = [len(set(old[:k]) & set(new[:k]))/k for old,new in zip(baseline_neighbours, neighbours)]
                        record[f"stability@{k}"] = float(np.mean(overlap))
                    rows.append(record)
    frame = pd.DataFrame(rows); frame.to_csv(a.output_dir / "nnfoundation_hvox_faithfulness_long.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(a.output_dir / "embedding_reconstruction_audit.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    columns = ["prototype_confidence_drop", "hotspot_embedding_perturbation", "global_embedding_perturbation",
               "stability@3", "stability@5", "stability@7"]
    titles = ["A. Prototype-confidence drop", "B. Hotspot embedding perturbation", "C. Global embedding perturbation",
              "D. Retrieval stability@3", "E. Retrieval stability@5", "F. Retrieval stability@7"]
    plot_curves(frame, columns, axes, titles)
    for axis in axes[0]: axis.set_ylabel("Change / cosine distance")
    for axis in axes[1]: axis.set_ylabel("Top-k neighbour overlap")
    axes[0,0].legend(frameon=False); fig.suptitle(f"{a.model_title} attention deletion and hotspot faithfulness", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=[0,0,1,.96])
    for ext in ("png","pdf"): fig.savefig(a.output_dir/f"figure_nnf_hvox_faithfulness_six_panels.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    metric_cols = ["drop_mAP@3", "drop_Precision@3", "drop_Recall@3", "drop_nDCG@3"]
    plot_curves(frame, metric_cols, axes, ["mAP@3 drop", "Precision@3 drop", "Recall@3 drop", "nDCG@3 drop"])
    for axis in axes.flat: axis.set_ylabel("Baseline minus perturbed retrieval score")
    axes[0,0].legend(frameon=False); fig.suptitle(f"Retrieval degradation after {a.model_title} token deletion", fontsize=19, fontweight="bold")
    fig.tight_layout(rect=[0,0,1,.95])
    for ext in ("png","pdf"): fig.savefig(a.output_dir/f"figure_nnf_hvox_faithfulness_four_metrics.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PASS] faithfulness outputs -> {a.output_dir}")


if __name__ == "__main__": main()
