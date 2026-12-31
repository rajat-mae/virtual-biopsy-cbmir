#!/usr/bin/env python3
"""Train spatially regularised HVox/OT on frozen nnFoundation local tokens.

Hyperparameters for this model are selected using H&E grounding, neighbourhood
coherence, phenotype utilisation and collapse diagnostics. Clinical retrieval
labels are never consumed by this trainer.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from train_b3its_hvox_nested import load_hne, read_csv, split_ids


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--token-cache", required=True, type=Path)
    p.add_argument("--cv-manifest", required=True, type=Path)
    p.add_argument("--fold", required=True, type=int)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--hne-dir", required=True, type=Path)
    p.add_argument("--condition", choices=["frozen_pool", "hne_alignment", "soft_assignment", "ot", "distillation"], default="distillation")
    p.add_argument("--labels", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--head-hidden-dim", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--teacher-epochs", type=int, default=50)
    p.add_argument("--student-epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=0.15)
    p.add_argument("--strict-habitat-v2", action="store_true",
                   help=("Use the locked Habitat-v2 shared-anchor local semantic losses. "
                         "The nnFoundation encoder remains frozen; only the HVox heads train."))
    p.add_argument("--anchor-temperature", type=float, default=0.15)
    p.add_argument("--hotspot-temperature", type=float, default=0.30)
    p.add_argument("--hotspot-confidence-weight", type=float, default=1.0)
    p.add_argument("--assignment-temperature", type=float, default=0.07)
    p.add_argument("--ot-epsilon", type=float, default=0.07)
    p.add_argument("--ot-iters", type=int, default=50)
    p.add_argument("--ot-tolerance", type=float, default=1e-4)
    p.add_argument("--marginal", choices=["uniform", "empirical_frequency", "phenotype_balanced"], default="uniform")
    p.add_argument("--teacher-label-weight", type=float, default=1.0)
    p.add_argument("--teacher-ot-weight", type=float, default=0.75)
    p.add_argument("--fusion-weight", type=float, default=0.5)
    p.add_argument("--distill-embedding-weight", type=float, default=1.0)
    p.add_argument("--distill-prototype-weight", type=float, default=0.5)
    p.add_argument("--student-label-weight", type=float, default=1.0)
    p.add_argument("--student-ot-weight", type=float, default=0.75)
    p.add_argument("--student-hne-weight", type=float, default=0.2)
    p.add_argument("--hne-patch-anchor-weight", type=float, default=0.0)
    p.add_argument("--pet-anchor-weight", type=float, default=0.0)
    p.add_argument("--cross-modal-local-weight", type=float, default=0.0)
    p.add_argument("--diversity-weight", type=float, default=0.03)
    p.add_argument("--entropy-weight", type=float, default=0.01)
    p.add_argument("--spatial-tv-weight", type=float, default=0.10,
                   help="Weight of edge-aware token-neighbour phenotype total variation.")
    p.add_argument("--spatial-edge-sigma", type=float, default=0.15,
                   help="Scale of frozen-token cosine distance used to preserve PET boundaries.")
    p.add_argument("--spatial-neighbourhood", choices=["6", "18", "26"], default="6")
    p.add_argument("--minimum-spatial-edges", type=int, default=1)
    p.add_argument("--max-hne-patches", type=int, default=256)
    p.add_argument("--max-pet-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    names = [x.strip() for x in args.labels.split(",") if x.strip()]
    if len(names) != 3:
        raise SystemExit("Exactly three non-TME/non-adaptation phenotypes are required")
    cv = read_csv(args.cv_manifest)
    tr_ids, va_ids, te_ids = split_ids(cv, args.fold)
    available = {path.stem for path in args.token_cache.glob("*.npz")}
    all_ids = sorted((tr_ids | va_ids | te_ids) & available)
    if not all_ids:
        raise SystemExit("No fold patients found in token cache")
    hne, hne_audit = load_hne(args.hne_dir, all_ids, names, args.max_hne_patches, 0.05)
    usable = available & set(hne)
    train_ids = sorted(tr_ids & usable); val_ids = sorted(va_ids & usable); test_ids = sorted(te_ids & usable)
    # Inner-CV manifests deliberately contain only train/validation patients;
    # the locked outer test set is absent.  A non-empty test split is required
    # only for the final outer-fold fit, not for nested candidate training.
    if len(train_ids) < 2 or not val_ids:
        raise SystemExit(f"insufficient split train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}")
    output = args.out_dir / f"fold_{args.fold}"
    (output / "embeddings").mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output / "hotspots").mkdir(parents=True, exist_ok=True)
    hne_audit.to_csv(output / "hne_json_patch_label_audit.csv", index=False)

    cache = {}
    for patient_id in sorted(usable):
        with np.load(args.token_cache / f"{patient_id}.npz") as item:
            cache[patient_id] = {
                "tokens": torch.from_numpy(item["tokens"].astype(np.float32)),
                "coords": item["coordinates_zyx"].astype(np.int16),
                "grid": item["token_grid"].astype(np.int16),
                "global": torch.from_numpy(item["global_embedding"].astype(np.float32)),
                "hne": torch.from_numpy(hne[patient_id]["mean"]).float(),
                "ydist": torch.from_numpy(hne[patient_id]["dist"]).float(),
                "empirical": torch.from_numpy(hne[patient_id]["empirical_dist"]).float(),
                "patches": torch.from_numpy(hne[patient_id]["patches"]).float(),
                "plabels": torch.from_numpy(hne[patient_id]["labels"]).long(),
            }
    token_dim = int(next(iter(cache.values()))["tokens"].shape[1])
    hne_dim = int(next(iter(cache.values()))["hne"].shape[0])

    class DS(Dataset):
        def __init__(self, ids): self.ids = list(ids)
        def __len__(self): return len(self.ids)
        def __getitem__(self, index):
            patient_id = self.ids[index]
            return patient_id, cache[patient_id]

    def collate(items):
        return {"pid": [x[0] for x in items],
                "tokens": [x[1]["tokens"] for x in items],
                "coords": [torch.from_numpy(x[1]["coords"].astype(np.int64)) for x in items],
                "hne": torch.stack([x[1]["hne"] for x in items]),
                "ydist": torch.stack([x[1]["ydist"] for x in items]),
                "empirical": torch.stack([x[1]["empirical"] for x in items]),
                "patches": [x[1]["patches"] for x in items],
                "plabels": [x[1]["plabels"] for x in items]}

    train_loader = DataLoader(DS(train_ids), args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(DS(val_ids), args.batch_size, shuffle=False, collate_fn=collate)
    patch_counts = np.zeros(len(names), dtype=np.float64)
    for patient_id in train_ids:
        patch_counts += np.bincount(cache[patient_id]["plabels"].numpy(), minlength=len(names))
    inverse = np.where(patch_counts > 0, patch_counts.sum() / (len(names) * patch_counts), 0.0)
    nonzero = inverse[inverse > 0]
    inverse = inverse / nonzero.mean() if len(nonzero) else np.ones_like(inverse)
    patch_class_weights = torch.as_tensor(inverse, dtype=torch.float32, device=device)
    pd.DataFrame({"phenotype": names, "train_patch_count": patch_counts.astype(int),
                  "ce_class_weight": inverse}).to_csv(output / "training_patch_class_weights.csv", index=False)

    class PETHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = nn.Sequential(nn.Linear(token_dim, args.head_hidden_dim), nn.GELU(),
                                         nn.LayerNorm(args.head_hidden_dim))
            self.local_proj = nn.Linear(args.head_hidden_dim, args.projection_dim)
            self.proto = nn.Linear(args.head_hidden_dim, len(names))
            self.phenotype_anchors = nn.Parameter(
                torch.randn(len(names), args.projection_dim) / np.sqrt(args.projection_dim))
            self.hotspot_score = nn.Sequential(nn.Linear(args.head_hidden_dim, args.head_hidden_dim // 2),
                                               nn.GELU(), nn.Linear(args.head_hidden_dim // 2, 1))
            self.patient_proj = nn.Sequential(nn.Linear(args.head_hidden_dim, args.projection_dim),
                                              nn.LayerNorm(args.projection_dim))

        def forward(self, token_list):
            hot, glob, masses, probs, locals_, weights = [], [], [], [], [], []
            for tokens in token_list:
                features = self.adapter(tokens.to(device))
                local = F.normalize(self.local_proj(features), dim=-1)
                anchors = F.normalize(self.phenotype_anchors, dim=-1)
                if args.strict_habitat_v2:
                    logits = local @ anchors.T / max(args.anchor_temperature, 1e-6)
                else:
                    logits = self.proto(features) / args.temperature
                q = torch.softmax(logits, dim=-1)
                mass = q.sum(0).clamp_min(1e-6)
                confidence = q.max(-1).values.clamp_min(1e-8)
                score = (self.hotspot_score(features).squeeze(-1)
                         + args.hotspot_confidence_weight * torch.log(confidence))
                w = torch.softmax(score / max(args.hotspot_temperature, 1e-6), dim=0)
                hot_feature = (features * w[:, None]).sum(0)
                global_feature = features.mean(0)
                hot.append(F.normalize(self.patient_proj(hot_feature), dim=-1))
                glob.append(F.normalize(self.patient_proj(global_feature), dim=-1))
                masses.append(mass); probs.append(q)
                locals_.append(local); weights.append(w)
            return {"z_hot": torch.stack(hot), "z_global": torch.stack(glob),
                    "mass": torch.stack(masses), "mass_norm": F.normalize(torch.stack(masses), p=1, dim=-1),
                    "q": probs, "local_z": locals_, "hot_w": weights,
                    "phenotype_anchors": F.normalize(self.phenotype_anchors, dim=-1)}

    class Teacher(nn.Module):
        def __init__(self):
            super().__init__(); self.pet = PETHead()
            self.hne_proj = nn.Sequential(nn.Linear(hne_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
            self.fusion = nn.Sequential(nn.Linear(2 * args.projection_dim, args.projection_dim),
                                        nn.GELU(), nn.LayerNorm(args.projection_dim))
        def forward(self, tokens, hne_mean):
            pet = self.pet(tokens); zh = F.normalize(self.hne_proj(hne_mean.to(device)), dim=-1)
            zt = F.normalize(self.fusion(torch.cat([pet["z_hot"], zh], dim=-1)), dim=-1)
            return {**pet, "z_hne": zh, "z_teacher": zt}

    class Student(nn.Module):
        def __init__(self): super().__init__(); self.pet = PETHead()
        def forward(self, tokens):
            result = self.pet(tokens); return {**result, "z_student": result["z_hot"]}

    def info_nce(a, b):
        if len(a) < 2: return torch.tensor(0.0, device=device)
        logits = a @ b.T / args.temperature; target = torch.arange(len(a), device=device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))

    def dist_kl(target, predicted):
        eps = 1e-8
        return (target * (torch.log(target + eps) - torch.log(predicted + eps))).sum(-1).mean()

    def regularize(mass):
        p = F.normalize(mass, p=1, dim=-1); mean = p.mean(0)
        diversity = ((mean - 1 / p.shape[1]) ** 2).mean()
        entropy = -(p * p.clamp_min(1e-8).log()).sum(-1).mean()
        return diversity, entropy

    def spatial_edges(coordinates):
        """Undirected token graph in the selected 6/18/26 neighbourhood."""
        coordinate_array = np.asarray(coordinates, dtype=np.int64)
        lookup = {tuple(value): index for index, value in enumerate(coordinate_array)}
        maximum_l1 = {"6": 1, "18": 2, "26": 3}[args.spatial_neighbourhood]
        offsets = []
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dz == dy == dx == 0 or abs(dz)+abs(dy)+abs(dx) > maximum_l1:
                        continue
                    # Keep one orientation of each undirected edge.
                    if (dz, dy, dx) <= (0, 0, 0):
                        continue
                    offsets.append(np.asarray([dz, dy, dx], dtype=np.int64))
        edges = [(index, lookup[tuple(coordinate + offset)])
                 for index, coordinate in enumerate(coordinate_array) for offset in offsets
                 if tuple(coordinate + offset) in lookup]
        return edges

    def spatial_loss(out, batch):
        """Edge-aware phenotype TV: smooth similar PET tokens, retain PET boundaries."""
        losses, diagnostics = [], []
        sigma = max(float(args.spatial_edge_sigma), 1e-6)
        for index, probabilities in enumerate(out["q"]):
            edges = spatial_edges(batch["coords"][index].numpy())
            if len(edges) < args.minimum_spatial_edges:
                continue
            left = torch.as_tensor([edge[0] for edge in edges], device=device)
            right = torch.as_tensor([edge[1] for edge in edges], device=device)
            raw = F.normalize(batch["tokens"][index].to(device), dim=-1)
            with torch.no_grad():
                cosine_distance = (1 - (raw[left] * raw[right]).sum(-1)).clamp(0, 2)
                edge_weight = torch.exp(-cosine_distance / sigma).clamp_min(1e-4)
            token_tv = 0.5 * torch.abs(probabilities[left] - probabilities[right]).sum(-1)
            loss = (edge_weight * token_tv).sum() / edge_weight.sum().clamp_min(1e-8)
            losses.append(loss)
            with torch.no_grad():
                labels = probabilities.argmax(-1)
                same = (labels[left] == labels[right]).float().mean()
                counts = torch.bincount(labels, minlength=len(names)).float(); n = float(len(labels))
                expected = (counts * (counts-1)).sum() / max(n*(n-1), 1.0)
                excess = (same-expected) / (1-expected).clamp_min(1e-8)
                diagnostics.append([len(edges), float(same), float(expected), float(excess),
                                    float(token_tv.mean()), float(edge_weight.mean())])
        keys = ["spatial_edges", "same_class_adjacency", "random_expected_adjacency",
                "normalised_adjacency_excess", "unweighted_probability_tv", "mean_edge_weight"]
        if diagnostics:
            values = np.asarray(diagnostics, dtype=float).mean(0)
            metrics = dict(zip(keys, values))
        else:
            metrics = {key: np.nan for key in keys}
        return (torch.stack(losses).mean() if losses else torch.tensor(0.0, device=device)), metrics

    def component_sizes(labels, edges, phenotype):
        remaining = set(np.where(labels == phenotype)[0].tolist())
        graph = {node: [] for node in remaining}
        for left, right in edges:
            if left in graph and right in graph:
                graph[left].append(right); graph[right].append(left)
        sizes = []
        while remaining:
            seed = remaining.pop(); stack = [seed]; size = 0
            while stack:
                node = stack.pop(); size += 1
                for neighbour in graph[node]:
                    if neighbour in remaining:
                        remaining.remove(neighbour); stack.append(neighbour)
            sizes.append(size)
        return sizes

    def spatial_characterisation_row(patient_id, patient_split, probabilities, coordinates,
                                     raw_tokens, target_distribution):
        eps = 1e-12
        q = np.asarray(probabilities, dtype=np.float64)
        predicted = q.sum(0); predicted /= max(predicted.sum(), eps)
        target = np.asarray(target_distribution, dtype=np.float64)
        target /= max(target.sum(), eps)
        midpoint = 0.5 * (predicted + target)
        jsd = 0.5 * np.sum(predicted * np.log((predicted+eps)/(midpoint+eps)))
        jsd += 0.5 * np.sum(target * np.log((target+eps)/(midpoint+eps)))
        labels = q.argmax(1); counts = np.bincount(labels, minlength=len(names)); n = len(labels)
        edges = spatial_edges(coordinates); same = expected = excess = tv = weighted_tv = np.nan
        if edges:
            left = np.asarray([edge[0] for edge in edges]); right = np.asarray([edge[1] for edge in edges])
            same = float(np.mean(labels[left] == labels[right]))
            expected = float((counts*(counts-1)).sum()/max(n*(n-1), 1))
            excess = (same-expected)/max(1-expected, eps)
            edge_tv = 0.5*np.abs(q[left]-q[right]).sum(1); tv = float(edge_tv.mean())
            raw = np.asarray(raw_tokens, dtype=np.float64)
            raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), eps)
            distance = np.clip(1-(raw[left]*raw[right]).sum(1), 0, 2)
            weights = np.maximum(np.exp(-distance/max(args.spatial_edge_sigma, 1e-6)), 1e-4)
            weighted_tv = float(np.sum(weights*edge_tv)/np.sum(weights))
        largest = []; component_count = []
        for phenotype in range(len(names)):
            sizes = component_sizes(labels, edges, phenotype)
            component_count.append(len(sizes))
            largest.append(max(sizes)/counts[phenotype] if sizes and counts[phenotype] else np.nan)
        present = counts > 0
        largest_mean = float(np.nanmean(np.asarray(largest)[present])) if present.any() else np.nan
        effective = float(np.exp(-np.sum(predicted*np.log(predicted+eps))))
        predicted_support = int(np.sum(predicted > .05)); target_support = int(np.sum(target > .05))
        return {"patient_id": patient_id, "split": patient_split, "n_tokens": n,
                "n_spatial_edges": len(edges), "hne_composition_jsd": float(jsd),
                "hne_composition_l1": float(np.abs(predicted-target).sum()),
                "macro_composition_mae": float(np.abs(predicted-target).mean()),
                "same_class_adjacency": same, "random_expected_adjacency": expected,
                "normalised_adjacency_excess": excess, "probability_total_variation": tv,
                "edge_weighted_probability_tv": weighted_tv,
                "mean_largest_component_fraction": largest_mean,
                "effective_phenotypes": effective, "predicted_support": predicted_support,
                "target_support": target_support, "support_absolute_error": abs(predicted_support-target_support),
                "collapse_indicator": int(target_support > 1 and (effective < 1.5 or predicted.max() > .90)),
                "strict_collapse_indicator": int(target_support > 1 and (effective < 1.5 or predicted.max() > .90)),
                "mean_assignment_confidence": float(q.max(1).mean()),
                "mean_assignment_entropy": float(np.mean(-np.sum(q*np.log(q+eps), axis=1))),
                **{f"predicted_fraction_{index}": float(predicted[index]) for index in range(len(names))},
                **{f"target_fraction_{index}": float(target[index]) for index in range(len(names))},
                **{f"tokens_class_{index}": int(counts[index]) for index in range(len(names))},
                **{f"components_class_{index}": int(component_count[index]) for index in range(len(names))},
                **{f"largest_component_fraction_class_{index}": largest[index] for index in range(len(names))}}

    def target_marginal(labels, empirical):
        if args.marginal == "uniform": return torch.full((len(labels),), 1 / len(labels), device=device)
        counts = torch.bincount(labels, minlength=len(names)).float(); present = counts > 0
        if args.marginal == "phenotype_balanced":
            class_mass = present.float() / present.sum().clamp_min(1)
        else:
            class_mass = empirical.to(device) * present
            class_mass = class_mass / class_mass.sum().clamp_min(1e-12)
        return torch.stack([class_mass[int(label)] / counts[int(label)].clamp_min(1) for label in labels])

    def sinkhorn(cost, source, target):
        eps = max(args.ot_epsilon, 1e-6); logk = -cost / eps
        logu = torch.zeros_like(source); logv = torch.zeros_like(target); residual = float("inf")
        used = args.ot_iters
        for iteration in range(args.ot_iters):
            logu = torch.log(source.clamp_min(1e-12)) - torch.logsumexp(logk + logv[None], dim=1)
            logv = torch.log(target.clamp_min(1e-12)) - torch.logsumexp(logk + logu[:, None], dim=0)
            if (iteration + 1) % 5 == 0 or iteration + 1 == args.ot_iters:
                plan = torch.exp(logu[:, None] + logk + logv[None])
                residual = max(float((plan.sum(1)-source).abs().max()), float((plan.sum(0)-target).abs().max()))
                if residual <= args.ot_tolerance:
                    used = iteration + 1; break
        return torch.exp(logu[:, None] + logk + logv[None]), residual, used

    def assignment_loss(out, batch, hne_projector, method):
        losses, diagnostics = [], []
        patch_losses, pet_anchor_losses, cross_losses = [], [], []
        anchors = out["phenotype_anchors"]
        for index, local in enumerate(out["local_z"]):
            if len(local) > args.max_pet_tokens:
                keep = torch.linspace(0, len(local)-1, args.max_pet_tokens, device=device).long()
                local = local[keep]; predicted = out["q"][index][keep]
            else: predicted = out["q"][index]
            patches = batch["patches"][index].to(device); labels = batch["plabels"][index].to(device)
            hp = F.normalize(hne_projector(patches), dim=-1)
            if args.strict_habitat_v2:
                patch_logits = hp @ anchors.T / max(args.anchor_temperature, 1e-6)
                patch_losses.append(F.cross_entropy(patch_logits, labels, weight=patch_class_weights))
                onehot = F.one_hot(labels, num_classes=len(names)).float()
                counts = onehot.sum(0); supported = counts > 0
                hne_means = F.normalize(onehot.T @ hp / counts[:, None].clamp_min(1.0), dim=-1)
                pet_mass = predicted.sum(0)
                pet_means = F.normalize(predicted.T @ local / pet_mass[:, None].clamp_min(1e-8), dim=-1)
                pet_anchor_losses.append((1 - (pet_means[supported] * anchors[supported]).sum(1)).mean())
                cross_losses.append((1 - (pet_means[supported] * hne_means[supported]).sum(1)).mean())
            with torch.no_grad():
                cost = (1 - local.detach() @ hp.T).clamp(0, 2)
                if method == "softmax":
                    plan = torch.softmax(-cost / max(args.assignment_temperature, 1e-6), dim=1)
                    residual, iterations = 0.0, 0
                else:
                    source = torch.full((len(local),), 1 / len(local), device=device)
                    target = target_marginal(labels, batch["empirical"][index])
                    plan, residual, iterations = sinkhorn(cost, source, target)
                target_prob = plan @ F.one_hot(labels, num_classes=len(names)).float()
                target_prob = F.normalize(target_prob, p=1, dim=-1)
                mean = target_prob.mean(0)
                entropy = -(target_prob * target_prob.clamp_min(1e-8).log()).sum(-1).mean()
                effective = torch.exp(-(mean * mean.clamp_min(1e-8).log()).sum())
            losses.append((target_prob * (target_prob.clamp_min(1e-8).log() - predicted.clamp_min(1e-8).log())).sum(-1).mean())
            diagnostics.append([float(entropy), float((mean > .05).sum()), float(effective),
                                float(effective < 1.5), residual, iterations, float(cost.mean())])
        zero = torch.tensor(0.0, device=device)
        semantic = {
            "hne_patch_anchor": torch.stack(patch_losses).mean() if patch_losses else zero,
            "pet_anchor": torch.stack(pet_anchor_losses).mean() if pet_anchor_losses else zero,
            "cross_modal_local": torch.stack(cross_losses).mean() if cross_losses else zero,
        }
        diagnostic = np.asarray(diagnostics).mean(0) if diagnostics else np.zeros(7)
        return torch.stack(losses).mean(), diagnostic, semantic

    if args.condition == "frozen_pool":
        teacher = student = None
    else:
        teacher = Teacher().to(device)

        def teacher_epoch(loader, optimizer=None):
            train = optimizer is not None; teacher.train(train); values = []
            with torch.set_grad_enabled(train):
                for batch in loader:
                    out = teacher(batch["tokens"], batch["hne"])
                    align = info_nce(out["z_hot"], out["z_hne"])
                    fusion = info_nce(out["z_teacher"], out["z_hne"])
                    label = dist_kl(batch["ydist"].to(device), out["mass_norm"])
                    assignment = torch.tensor(0.0, device=device); diag = np.zeros(7)
                    semantic = {key: torch.tensor(0.0, device=device) for key in ("hne_patch_anchor", "pet_anchor", "cross_modal_local")}
                    if args.condition in {"soft_assignment", "ot", "distillation"}:
                        method = "softmax" if args.condition == "soft_assignment" else "sinkhorn"
                        assignment, diag, semantic = assignment_loss(out, batch, teacher.hne_proj, method)
                    spatial, spatial_diag = spatial_loss(out, batch)
                    diversity, entropy = regularize(out["mass"])
                    loss = (align + args.fusion_weight * fusion + args.teacher_label_weight * label
                            + args.teacher_ot_weight * assignment + args.spatial_tv_weight * spatial
                            + args.hne_patch_anchor_weight * semantic["hne_patch_anchor"]
                            + args.pet_anchor_weight * semantic["pet_anchor"]
                            + args.cross_modal_local_weight * semantic["cross_modal_local"]
                            + args.diversity_weight * diversity + args.entropy_weight * entropy)
                    if train:
                        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
                    values.append([float(loss.detach()), float(label.detach()), float(assignment.detach()),
                                   float(spatial.detach()), spatial_diag["normalised_adjacency_excess"],
                                   float(semantic["hne_patch_anchor"].detach()), float(semantic["pet_anchor"].detach()),
                                   float(semantic["cross_modal_local"].detach()), *diag])
            return np.nanmean(np.asarray(values), axis=0)

        optimizer = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_state, best_value, stale = None, float("inf"), 0
        history = []
        for epoch in range(1, args.teacher_epochs + 1):
            train_value = teacher_epoch(train_loader, optimizer); val_value = teacher_epoch(val_loader)
            history.append({"phase": "teacher", "epoch": epoch, "train_loss": train_value[0],
                "val_loss": val_value[0], "val_label": val_value[1], "val_assignment": val_value[2],
                "val_spatial_tv": val_value[3], "val_normalised_adjacency_excess": val_value[4],
                "val_hne_patch_anchor": val_value[5], "val_pet_anchor": val_value[6],
                "val_cross_modal_local": val_value[7]})
            if val_value[0] < best_value:
                best_value = float(val_value[0]); stale = 0
                best_state = {key: value.detach().cpu() for key, value in teacher.state_dict().items()}
            else: stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f"[fold {args.fold}] teacher {epoch}: val={val_value[0]:.5f}", flush=True)
            if stale >= args.patience: break
        teacher.load_state_dict(best_state); teacher.eval()
        student = None
        if args.condition == "distillation":
            student = Student().to(device); student.pet.load_state_dict(teacher.pet.state_dict())

            def student_epoch(loader, optimizer=None):
                train = optimizer is not None; student.train(train); values = []
                with torch.set_grad_enabled(train):
                    for batch in loader:
                        with torch.no_grad(): target = teacher(batch["tokens"], batch["hne"])
                        out = student(batch["tokens"])
                        emb = (1 - (out["z_student"] * target["z_teacher"]).sum(-1)).mean()
                        proto = torch.stack([dist_kl(t.detach(), s) for t, s in zip(target["q"], out["q"])]).mean()
                        label = dist_kl(batch["ydist"].to(device), out["mass_norm"])
                        assignment, diag, semantic = assignment_loss(out, batch, teacher.hne_proj, "sinkhorn")
                        hne_loss = info_nce(out["z_student"], target["z_hne"].detach())
                        spatial, spatial_diag = spatial_loss(out, batch)
                        diversity, entropy = regularize(out["mass"])
                        loss = (args.distill_embedding_weight * emb + args.distill_prototype_weight * proto
                                + args.student_label_weight * label + args.student_ot_weight * assignment
                                + args.student_hne_weight * hne_loss + args.spatial_tv_weight * spatial
                                + args.hne_patch_anchor_weight * semantic["hne_patch_anchor"]
                                + args.pet_anchor_weight * semantic["pet_anchor"]
                                + args.cross_modal_local_weight * semantic["cross_modal_local"]
                                + args.diversity_weight * diversity + args.entropy_weight * entropy)
                        if train:
                            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
                        values.append([float(loss.detach()), float(label.detach()), float(assignment.detach()),
                                       float(spatial.detach()), spatial_diag["normalised_adjacency_excess"],
                                       float(semantic["hne_patch_anchor"].detach()), float(semantic["pet_anchor"].detach()),
                                       float(semantic["cross_modal_local"].detach()), *diag])
                return np.nanmean(np.asarray(values), axis=0)

            optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            best_student, best_value, stale = None, float("inf"), 0
            for epoch in range(1, args.student_epochs + 1):
                train_value = student_epoch(train_loader, optimizer); val_value = student_epoch(val_loader)
                history.append({"phase": "student", "epoch": epoch, "train_loss": train_value[0],
                                "val_loss": val_value[0], "val_label": val_value[1], "val_assignment": val_value[2],
                                "val_spatial_tv": val_value[3], "val_normalised_adjacency_excess": val_value[4],
                                "val_hne_patch_anchor": val_value[5], "val_pet_anchor": val_value[6],
                                "val_cross_modal_local": val_value[7]})
                if val_value[0] < best_value:
                    best_value = float(val_value[0]); stale = 0
                    best_student = {key: value.detach().cpu() for key, value in student.state_dict().items()}
                else: stale += 1
                if epoch == 1 or epoch % 10 == 0:
                    print(f"[fold {args.fold}] student {epoch}: val={val_value[0]:.5f}", flush=True)
                if stale >= args.patience: break
            student.load_state_dict(best_student); student.eval()
        pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
        payload = {"teacher_state_dict": best_state, "student_state_dict": best_student if student else None,
                   "args": vars(args), "token_dim": token_dim, "hne_dim": hne_dim,
                   "label_names": names, "encoder": "frozen nnFoundationViT bbox+8 local tokens"}
        torch.save(payload, output / "checkpoints/best_model.pt")

    export_ids = sorted(set(train_ids) | set(val_ids) | set(test_ids))
    split = {x: "train" for x in train_ids}; split.update({x: "val" for x in val_ids}); split.update({x: "test" for x in test_ids})
    proposed, global_z, teacher_z, hotspots, spatial_rows = [], [], [], [], []
    with torch.no_grad():
        for patient_id in export_ids:
            item = cache[patient_id]
            if args.condition == "frozen_pool":
                z_global = F.normalize(item["global"], dim=0).numpy(); z = z_global
                masses = np.full(len(names), np.nan); q = None; w = None
            else:
                to = teacher([item["tokens"]], item["hne"][None])
                so = student([item["tokens"]]) if student else None
                z = (so["z_student"] if so else to["z_hot"])[0].cpu().numpy()
                z_global = to["z_global"][0].cpu().numpy(); teacher_z.append(to["z_teacher"][0].cpu().numpy())
                # The primary spatial map must correspond to the deployed PET-only
                # student. The previous implementation accidentally exported teacher maps.
                map_output = so if so is not None else to
                masses = map_output["mass_norm"][0].cpu().numpy()
                q = map_output["q"][0].cpu().numpy(); w = map_output["hot_w"][0].cpu().numpy()
                if so is not None:
                    np.savez_compressed(output / f"hotspots/{patient_id}_teacher_token_map.npz",
                                        coordinates_zyx=item["coords"],
                                        prototype_probabilities=to["q"][0].cpu().numpy().astype(np.float32),
                                        hotspot_attention=to["hot_w"][0].cpu().numpy().astype(np.float32),
                                        token_grid=item["grid"], phenotype_names=np.asarray(names))
            proposed.append(z); global_z.append(z_global)
            if q is not None:
                coords = item["coords"]
                np.savez_compressed(output / f"hotspots/{patient_id}_token_map.npz",
                                    coordinates_zyx=coords, prototype_probabilities=q.astype(np.float32),
                                    hotspot_attention=w.astype(np.float32), token_grid=item["grid"],
                                    phenotype_names=np.asarray(names))
                spatial_rows.append(spatial_characterisation_row(
                    patient_id, split[patient_id], q, coords, item["tokens"].numpy(),
                    item["empirical"].numpy()))
                for phenotype, name in enumerate(names):
                    pw = q[:, phenotype]
                    denom = max(float(pw.sum()), 1e-8)
                    centroid = (coords * pw[:, None]).sum(0) / denom
                    hotspots.append({"patient_id": patient_id, "fold": args.fold, "split": split[patient_id],
                                     "method": "nnFoundation-HVox", "prototype_id": phenotype,
                                     "prototype_hne_label": name, "prototype_mass_fraction": float(masses[phenotype]),
                                     "centroid_z_resized": float(centroid[0]), "centroid_y_resized": float(centroid[1]),
                                     "centroid_x_resized": float(centroid[2]), "mean_attention": float((w * pw).sum())})
    arrays = {"pids": np.asarray(export_ids), "patient_ids": np.asarray(export_ids),
              "split": np.asarray([split[x] for x in export_ids]), "embeddings": np.asarray(proposed, np.float32)}
    np.savez_compressed(output / "embeddings/nnfoundation_hvox_hotspot.npz", **arrays)
    np.savez_compressed(output / "embeddings/B3iTS_HVox_hotspot.npz", **arrays)
    np.savez_compressed(output / f"embeddings/{args.condition}_hotspot.npz", **arrays)
    if args.condition == "frozen_pool":
        np.savez_compressed(output / "embeddings/pet_only_hotspot.npz", **arrays)
    if args.condition == "distillation":
        np.savez_compressed(output / "embeddings/student_pet_hotspot.npz", **arrays)
    np.savez_compressed(output / "embeddings/nnfoundation_hvox_global.npz", **{**arrays, "embeddings": np.asarray(global_z, np.float32)})
    if teacher_z:
        np.savez_compressed(output / "embeddings/teacher_multimodal_hotspot.npz",
                            **{**arrays, "embeddings": np.asarray(teacher_z, np.float32)})
    pd.DataFrame(hotspots).to_csv(output / "hotspots/nnfoundation_hvox_hotspot_assignments.csv", index=False)
    pd.DataFrame(spatial_rows).to_csv(output / "spatial_characterisation_metrics.csv", index=False)
    mechanism = {"patch_level_cost": "1-cosine(L2(PET token),L2(projected H&E patch))",
                 "source_marginal": "uniform PET tumour-overlap tokens", "target_marginal": args.marginal,
                 "entropy_regularisation": args.ot_epsilon, "sinkhorn_max_iterations": args.ot_iters,
                 "sinkhorn_tolerance": args.ot_tolerance, "transport_plan_stop_gradient": True,
                 "encoder_frozen": True, "teacher_ot_weight": args.teacher_ot_weight,
                 "student_ot_weight": args.student_ot_weight, "deployment_input": "PET only",
                 "teacher_inference_requires_hne": True,
                 "spatial_regularisation": "edge-aware phenotype-probability total variation",
                 "spatial_tv_weight": args.spatial_tv_weight,
                 "spatial_edge_sigma": args.spatial_edge_sigma,
                 "spatial_neighbourhood": args.spatial_neighbourhood,
                 "primary_map_source": "PET-only student" if args.condition == "distillation" else "teacher PET head"}
    (output / "ot_mechanism.json").write_text(json.dumps(mechanism, indent=2) + "\n")
    pd.DataFrame([{"fold": args.fold, "condition": args.condition, "n_train": len(train_ids),
                   "n_val": len(val_ids), "n_test": len(test_ids), "outer_test_used_for_tuning": False}]).to_csv(output / "data_audit.csv", index=False)
    print(f"[OK] {args.condition} fold {args.fold}: {output}")


if __name__ == "__main__":
    main()
