#!/usr/bin/env python3
"""Train B3iTS-HVox with cached DINOv2 PET features instead of the CNN PET encoder.

This keeps the same H&E-label + OT pseudo-voxel teacher-student logic as
B3iTS-HVox, but the PET representation is no longer learned from raw 3D PET by a
small CNN. Instead, PET local tokens come from a fine-tuned DINOv2 lesion-stack
checkpoint exported by export_dinov2_pet_feature_cache.py.

The DINO backbone is frozen through the cache. The trainable PET branch is:
  DINO token adapter -> positional encoding -> token-context Transformer ->
  prototype head -> PET/H&E OT + distillation losses.

This context-aware version is input-compatible with the original cached-feature
trainer, but additionally consumes token_slice/token_row/token_col/token_z_norm
metadata when present in the cache exported by export_dinov2_pet_feature_cache.py.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


LABEL_KEYS = [
    "phenotype_label", "phenotype", "label", "label_name", "class_name",
    "predicted_label", "pred_label", "cluster_label", "cluster",
    "subtype", "tile_label", "hne_label", "hotspot_label", "pseudo_label",
]
EMBED_KEYS = ["embedding", "features", "feature", "feat", "vector", "z"]


def read_csv_robust(path: str | Path) -> pd.DataFrame:
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path)


def numeric_key(value: Any) -> str:
    m = re.findall(r"\d+", str(value))
    return str(int(m[-1])) if m else ""


def normalise_label_text(x: Any) -> str:
    s = str(x).strip().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", s).lower()


def map_label(raw: Any, label_names: list[str]) -> str | None:
    if raw is None:
        return None
    try:
        if isinstance(raw, (int, np.integer)) or str(raw).strip().isdigit():
            idx = int(raw)
            if 0 <= idx < len(label_names):
                return label_names[idx]
            if 1 <= idx <= len(label_names):
                return label_names[idx - 1]
    except Exception:
        pass
    rn = normalise_label_text(raw)
    label_norm = {normalise_label_text(x): x for x in label_names}
    if rn in label_norm:
        return label_norm[rn]
    for ln, original in label_norm.items():
        if rn in ln or ln in rn:
            return original
    aliases = {
        "aggressive": "Tumour Aggressiveness",
        "aggressiveness": "Tumour Aggressiveness",
        "instability": "Tumour Instability",
        "unstable": "Tumour Instability",
        "suppression": "Tumour Suppression",
        "suppressive": "Tumour Suppression",
    }
    if rn in aliases and aliases[rn] in label_names:
        return aliases[rn]
    return None


def find_json_embedding_path(folder: Path, patient_id: str) -> Path | None:
    nk = numeric_key(patient_id)
    candidates = [folder / f"{patient_id}_tile_embeddings.json", folder / f"{patient_id}.json"]
    if nk:
        candidates += [
            folder / f"{nk}_tile_embeddings.json",
            folder / f"{int(nk):03d}_tile_embeddings.json",
            folder / f"SOG{int(nk):03d}_tile_embeddings.json",
            folder / f"SOG{nk}_tile_embeddings.json",
        ]
    for p in candidates:
        if p.exists():
            return p
    if nk:
        for p in sorted(folder.glob("*.json")):
            if numeric_key(p.name) == nk:
                return p
    return None


def json_records(obj: Any) -> list[Any]:
    if isinstance(obj, list):
        return obj
    if not isinstance(obj, dict):
        return []
    for key in ["tiles", "records", "embeddings", "data", "items", "patches"]:
        if key in obj:
            items = obj[key]
            if isinstance(items, dict):
                return list(items.values())
            if isinstance(items, list):
                return items
    vals = list(obj.values())
    if vals and all(isinstance(v, dict) for v in vals):
        return vals
    return []


def extract_embedding(rec: Any) -> np.ndarray | None:
    if isinstance(rec, dict):
        for key in EMBED_KEYS:
            if key in rec:
                try:
                    arr = np.asarray(rec[key], dtype=np.float32)
                    if arr.ndim == 1 and arr.size > 3:
                        return arr
                except Exception:
                    pass
    return None


def extract_label(rec: Any) -> Any | None:
    if not isinstance(rec, dict):
        return None
    for key in LABEL_KEYS:
        if key in rec and rec[key] is not None and str(rec[key]).strip() != "":
            return rec[key]
    for key in ["labels", "label_probs", "phenotype_probs", "class_probs", "probabilities"]:
        if key in rec and isinstance(rec[key], dict) and rec[key]:
            return max(rec[key].items(), key=lambda kv: float(kv[1]))[0]
    return None


def stratified_limit_patches(patches: np.ndarray, labels: np.ndarray, max_patches: int, k: int, seed: int = 0):
    if patches.shape[0] <= max_patches:
        return patches, labels
    rng = np.random.default_rng(seed)
    keep = []
    per_class_min = max(1, max_patches // max(k, 1))
    used = set()
    for lab in range(k):
        idx = np.where(labels == lab)[0]
        if idx.size:
            n = min(idx.size, per_class_min)
            chosen = rng.choice(idx, size=n, replace=False).tolist()
            keep.extend(chosen)
            used.update(chosen)
    remaining = [i for i in range(len(labels)) if i not in used]
    if len(keep) < max_patches and remaining:
        extra = rng.choice(remaining, size=min(max_patches - len(keep), len(remaining)), replace=False)
        keep.extend(extra.tolist())
    keep = np.asarray(keep[:max_patches], dtype=int)
    return patches[keep], labels[keep]


def load_hne_patient_data(hne_dir: Path, patient_ids: list[str], label_names: list[str], label_smoothing: float, max_hne_patches: int):
    out = {}
    audit = []
    k = len(label_names)
    for pid in patient_ids:
        p = find_json_embedding_path(hne_dir, pid)
        row = {"patient_id": pid, "json_path": str(p) if p else "", "status": ""}
        if p is None:
            row["status"] = "missing_json"
            audit.append(row)
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            vecs, labs = [], []
            n_unknown = 0
            for rec in json_records(obj):
                emb = extract_embedding(rec)
                lab = map_label(extract_label(rec), label_names)
                if emb is None:
                    continue
                if lab is None:
                    n_unknown += 1
                    continue
                vecs.append(emb)
                labs.append(label_names.index(lab))
            if not vecs:
                row["status"] = "missing_labelled_patch_embeddings"
                row["n_unknown_labels"] = n_unknown
                audit.append(row)
                continue
            dim = int(pd.Series([v.size for v in vecs]).value_counts().index[0])
            patch_mat = np.stack([v for v in vecs if v.size == dim], axis=0).astype(np.float32)
            labels_arr = np.asarray([lab for v, lab in zip(vecs, labs) if v.size == dim], dtype=np.int64)
            patch_mat, labels_arr = stratified_limit_patches(patch_mat, labels_arr, max_hne_patches, k, seed=int(numeric_key(pid) or 0))
            counts = np.bincount(labels_arr, minlength=k).astype(np.float32)
            dist = counts + float(label_smoothing)
            dist = dist / max(float(dist.sum()), 1e-8)
            out[pid] = {
                "hne_mean": patch_mat.mean(axis=0).astype(np.float32),
                "hne_patches": patch_mat.astype(np.float32),
                "hne_patch_labels": labels_arr.astype(np.int64),
                "hne_dist": dist.astype(np.float32),
            }
            row.update({"status": "ok", "n_labelled_patches_used": int(len(labels_arr)), "embedding_dim": int(dim), "n_unknown_labels": int(n_unknown)})
            for i, name in enumerate(label_names):
                row[f"label_count__{name}"] = int(counts[i])
                row[f"label_fraction__{name}"] = float(dist[i])
            audit.append(row)
        except Exception as exc:
            row["status"] = f"failed:{type(exc).__name__}:{exc}"
            audit.append(row)
    return out, pd.DataFrame(audit)


def get_fold_patients(cv: pd.DataFrame, fold: int):
    pid_col = "patient_id" if "patient_id" in cv.columns else "pid"
    cv = cv.copy()
    cv[pid_col] = cv[pid_col].astype(str).str.strip()
    if "split" in cv.columns:
        f = cv["fold"].astype(int) == int(fold)
        s = cv["split"].astype(str).str.lower()
        train = set(cv[f & s.isin(["train", "training"])][pid_col])
        val = set(cv[f & s.isin(["val", "valid", "validation"])][pid_col])
        test = set(cv[f & s.isin(["test", "heldout", "held_out", "held-out"])][pid_col])
        if not val:
            val = set(test)
        return train, val, test
    test = set(cv[cv["fold"].astype(int) == int(fold)][pid_col])
    allp = set(cv[pid_col])
    return allp - test, test, test


def set_all_seeds(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_manifest_csv", required=True)
    ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--hne_label_names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--max_hne_patches", type=int, default=256)
    ap.add_argument("--max_pet_locations_ot", type=int, default=2048)
    ap.add_argument("--max_context_tokens", type=int, default=512, help="Maximum active PET/DINO tokens passed to the context Transformer per patient; <=0 keeps all active tokens.")
    ap.add_argument("--context_token_sampling", choices=["stride", "random"], default="stride", help="How to subsample active tokens when max_context_tokens is exceeded.")
    ap.add_argument("--ot_epsilon", type=float, default=0.07)
    ap.add_argument("--ot_iters", type=int, default=40)
    ap.add_argument("--teacher_ot_weight", type=float, default=0.75)
    ap.add_argument("--student_ot_weight", type=float, default=1.0)
    ap.add_argument("--teacher_epochs", type=int, default=25)
    ap.add_argument("--student_epochs", type=int, default=35)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--projection_dim", type=int, default=128)
    ap.add_argument("--pet_hidden_dim", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--hotspot_pooling_temperature", type=float, default=0.50, help="Temperature for selective hotspot pooling; lower values make hotspot attention sharper.")
    ap.add_argument("--hotspot_confidence_weight", type=float, default=1.0, help="Weight for prototype-confidence bias in hotspot pooling.")
    ap.add_argument("--diversity_weight", type=float, default=0.03)
    # For DINO cached tokens, per-patient sparsity can encourage a single prototype to dominate.
    # Keep default at 0 and use anti-collapse batch/token balance losses instead.
    ap.add_argument("--sparsity_weight", type=float, default=0.0)
    ap.add_argument("--batch_balance_weight", type=float, default=1.0, help="KL between batch H&E phenotype prior and batch PET prototype mass; prevents cohort-level prototype collapse.")
    ap.add_argument("--token_balance_weight", type=float, default=0.5, help="KL between batch H&E phenotype prior and active token-level prototype usage; prevents all token boxes becoming one colour.")
    ap.add_argument("--min_prototype_fraction", type=float, default=0.03, help="Soft floor for batch prototype usage. Set 0 to disable.")
    ap.add_argument("--teacher_label_weight", type=float, default=1.0)
    ap.add_argument("--student_label_weight", type=float, default=1.0)
    ap.add_argument("--distill_embedding_weight", type=float, default=1.0)
    ap.add_argument("--distill_proto_weight", type=float, default=0.5)
    ap.add_argument("--student_hne_contrastive_weight", type=float, default=0.20)
    ap.add_argument("--teacher_fusion_weight", type=float, default=0.5)
    ap.add_argument("--repeat_seeds", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--print_every", type=int, default=1)
    # Experiment C: context-aware DINO token architecture. Existing inputs remain compatible.
    ap.add_argument("--context_layers", type=int, default=2, help="Number of Transformer encoder layers over cached DINO PET tokens. Set 0 to recover adapter-only behaviour.")
    ap.add_argument("--context_heads", type=int, default=4, help="Attention heads for the token-context Transformer.")
    ap.add_argument("--context_ff_dim", type=int, default=0, help="Feed-forward dimension for context Transformer. 0 uses 4 * pet_hidden_dim.")
    ap.add_argument("--context_dropout", type=float, default=0.10)
    ap.add_argument("--positional_dropout", type=float, default=0.05)
    ap.add_argument("--max_slice_positions", type=int, default=64)
    ap.add_argument("--max_row_positions", type=int, default=128)
    ap.add_argument("--max_col_positions", type=int, default=128)
    ap.add_argument("--disable_token_position", action="store_true", help="Disable learned slice/row/column/depth position encodings.")
    ap.add_argument("--grad_clip_norm", type=float, default=1.0, help="Gradient clipping norm; set 0 to disable.")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    set_all_seeds(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    label_names = [x.strip() for x in args.hne_label_names.split(",") if x.strip()]
    if len(label_names) != 3:
        raise SystemExit(f"[FAIL] Expected exactly 3 H&E labels; got {label_names}")
    K = len(label_names)

    fold_dir = Path(args.out_dir) / f"fold_{args.fold}"
    ckpt_dir = fold_dir / "checkpoints"
    emb_dir = fold_dir / "embeddings"
    hot_dir = fold_dir / "hotspots"
    for d in [ckpt_dir, emb_dir, hot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    fmap = read_csv_robust(args.feature_manifest_csv)
    fmap["patient_id"] = fmap["patient_id"].astype(str).str.strip()
    fmap = fmap[fmap["status"].astype(str).eq("ok")].drop_duplicates("patient_id", keep="first")
    cv = read_csv_robust(args.cv_manifest_csv)
    train_ids, val_ids, test_ids = get_fold_patients(cv, args.fold)
    all_ids = sorted((train_ids | val_ids | test_ids) & set(fmap["patient_id"]))

    hne_data, hne_audit = load_hne_patient_data(Path(args.hne_dir), all_ids, label_names, args.label_smoothing, args.max_hne_patches)
    hne_audit.to_csv(fold_dir / "hne_json_patch_label_audit.csv", index=False)

    usable_ids = sorted([pid for pid in all_ids if pid in hne_data])
    train_list = sorted(train_ids & set(usable_ids))
    val_list = sorted(val_ids & set(usable_ids))
    test_list = sorted(test_ids & set(usable_ids))
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad split after H&E merge: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    row_map = fmap.set_index("patient_id", drop=False)
    hne_dim = int(next(iter(hne_data.values()))["hne_mean"].shape[0])

    print(f"[CACHE] Registering cached DINO PET feature paths for fold {args.fold} (memory-safe lazy loading)", flush=True)
    sample_cache = {}
    cache_rows = []
    feature_dim = None
    for pid in usable_ids:
        try:
            r = row_map.loc[pid]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            npz_path = Path(str(r["feature_npz"]))
            z = np.load(npz_path, allow_pickle=True)
            patch_shape = tuple(z["patch_tokens"].shape)  # S,P,D
            n_tokens = int(np.prod(patch_shape[:-1]))
            if feature_dim is None:
                feature_dim = int(patch_shape[-1])
            if "active_mask" in z.files:
                active = z["active_mask"].astype(bool).reshape(-1)
                n_active = int(active.sum())
            else:
                active = None
                n_active = n_tokens
            if n_active < 1:
                n_active = n_tokens
            has_pos = bool("token_row" in z.files and "token_col" in z.files and "token_z_norm" in z.files)
            z.close() if hasattr(z, "close") else None

            hd = hne_data[pid]
            # Store only lightweight metadata and H&E arrays in RAM. PET/DINO tokens are loaded lazily
            # in Dataset.__getitem__ to avoid >50 GB RAM use on full folds.
            sample_cache[pid] = {
                "pid": pid,
                "feature_npz": str(npz_path),
                "hne": torch.from_numpy(hd["hne_mean"]).float(),
                "ydist": torch.from_numpy(hd["hne_dist"]).float(),
                "hne_patches": torch.from_numpy(hd["hne_patches"]).float(),
                "hne_patch_labels": torch.from_numpy(hd["hne_patch_labels"]).long(),
            }
            cache_rows.append({
                "patient_id": pid,
                "status": "registered_lazy",
                "split": "train" if pid in train_list else "val" if pid in val_list else "test" if pid in test_list else "unused",
                "n_tokens": n_tokens,
                "n_active_tokens": n_active,
                "active_fraction": float(n_active / max(n_tokens, 1)),
                "max_context_tokens": int(args.max_context_tokens),
                "estimated_context_tokens_used": int(min(n_active, args.max_context_tokens)) if args.max_context_tokens and args.max_context_tokens > 0 else int(n_active),
                "feature_dim": int(feature_dim),
                "has_token_position_metadata": has_pos,
                "feature_npz": str(npz_path),
            })
        except Exception as exc:
            cache_rows.append({"patient_id": pid, "status": f"failed:{type(exc).__name__}:{exc}"})

    pd.DataFrame(cache_rows).to_csv(fold_dir / "dinov2_feature_cache_audit.csv", index=False)
    cached = set(pd.DataFrame(cache_rows).query("status == 'registered_lazy'")["patient_id"]) if cache_rows else set()
    train_list = sorted(set(train_list) & cached)
    val_list = sorted(set(val_list) & cached)
    test_list = sorted(set(test_list) & cached)
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad split after DINO cache: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    pd.DataFrame([{
        "fold": args.fold,
        "model": "B3iTS_HVox_DINO",
        "feature_dim": feature_dim,
        "fixed_K": K,
        "label_names": "|".join(label_names),
        "n_train": len(train_list),
        "n_val": len(val_list),
        "n_test": len(test_list),
        "max_pet_locations_ot": args.max_pet_locations_ot,
        "max_context_tokens": args.max_context_tokens,
        "context_token_sampling": args.context_token_sampling,
        "context_layers": args.context_layers,
        "context_heads": args.context_heads,
        "context_ff_dim": args.context_ff_dim if args.context_ff_dim > 0 else 4 * args.pet_hidden_dim,
        "context_dropout": args.context_dropout,
        "positional_dropout": args.positional_dropout,
        "token_position_enabled": not args.disable_token_position,
    }]).to_csv(fold_dir / "data_audit_dinov2_hvox.csv", index=False)

    class CachedDataset(Dataset):
        def __init__(self, ids):
            self.ids = list(ids)
        def __len__(self):
            return len(self.ids)
        def __getitem__(self, idx):
            pid = self.ids[idx]
            meta = sample_cache[pid]
            npz_path = Path(meta["feature_npz"])
            z = np.load(npz_path, allow_pickle=True)
            patch = z["patch_tokens"].astype(np.float32)  # S,P,D or equivalent
            tokens = patch.reshape(-1, patch.shape[-1])
            n_tokens = int(tokens.shape[0])
            if "active_mask" in z.files:
                active_flat = z["active_mask"].astype(bool).reshape(-1)[:n_tokens]
            else:
                active_flat = np.ones(n_tokens, dtype=bool)
            active_idx = np.where(active_flat)[0]
            if active_idx.size < 1:
                active_idx = np.arange(n_tokens)

            max_ctx = int(args.max_context_tokens) if args.max_context_tokens is not None else 0
            if max_ctx > 0 and active_idx.size > max_ctx:
                if args.context_token_sampling == "random":
                    nk = numeric_key(pid)
                    pid_seed = int(nk) if nk else sum(ord(c) for c in str(pid))
                    rng = np.random.default_rng(int(args.seed) + int(args.fold) * 100000 + pid_seed)
                    active_idx = np.sort(rng.choice(active_idx, size=max_ctx, replace=False))
                else:
                    pick = np.linspace(0, active_idx.size - 1, max_ctx).round().astype(np.int64)
                    active_idx = active_idx[pick]

            tokens = tokens[active_idx]
            active = np.ones(tokens.shape[0], dtype=np.float32)

            def load_pos(name, dtype, default=0):
                if name in z.files:
                    arr = z[name].astype(dtype).reshape(-1)[:n_tokens]
                    return arr[active_idx]
                return np.full(tokens.shape[0], default, dtype=dtype)

            token_slice = load_pos("token_slice", np.int64, 0)
            token_row = load_pos("token_row", np.int64, 0)
            token_col = load_pos("token_col", np.int64, 0)
            token_z_norm = load_pos("token_z_norm", np.float32, 0.0)
            z.close() if hasattr(z, "close") else None

            return {
                "pid": pid,
                "tokens": torch.from_numpy(tokens).float(),
                "active": torch.from_numpy(active).float(),
                "token_slice": torch.from_numpy(token_slice).long(),
                "token_row": torch.from_numpy(token_row).long(),
                "token_col": torch.from_numpy(token_col).long(),
                "token_z_norm": torch.from_numpy(token_z_norm).float(),
                "hne": meta["hne"],
                "ydist": meta["ydist"],
                "hne_patches": meta["hne_patches"],
                "hne_patch_labels": meta["hne_patch_labels"],
                "feature_npz": meta["feature_npz"],
            }

    def collate(batch):
        max_n = max(b["tokens"].shape[0] for b in batch)
        d = batch[0]["tokens"].shape[-1]
        toks = torch.zeros(len(batch), max_n, d)
        active = torch.zeros(len(batch), max_n)
        token_slice = torch.zeros(len(batch), max_n, dtype=torch.long)
        token_row = torch.zeros(len(batch), max_n, dtype=torch.long)
        token_col = torch.zeros(len(batch), max_n, dtype=torch.long)
        token_z_norm = torch.zeros(len(batch), max_n)
        for i, b in enumerate(batch):
            n = b["tokens"].shape[0]
            toks[i, :n] = b["tokens"]
            active[i, :n] = b["active"]
            token_slice[i, :n] = b["token_slice"][:n]
            token_row[i, :n] = b["token_row"][:n]
            token_col[i, :n] = b["token_col"][:n]
            token_z_norm[i, :n] = b["token_z_norm"][:n]
        return {
            "pid": [b["pid"] for b in batch],
            "tokens": toks,
            "active": active,
            "pos": {
                "slice": token_slice,
                "row": token_row,
                "col": token_col,
                "z_norm": token_z_norm,
            },
            "hne": torch.stack([b["hne"] for b in batch]),
            "ydist": torch.stack([b["ydist"] for b in batch]),
            "hne_patches": [b["hne_patches"] for b in batch],
            "hne_patch_labels": [b["hne_patch_labels"] for b in batch],
        }

    train_loader = DataLoader(CachedDataset(train_list), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(CachedDataset(val_list), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)

    class TokenPositionEncoder(nn.Module):
        """Learned slice/row/column/depth encodings for cached DINO PET tokens."""
        def __init__(self, hidden_dim: int):
            super().__init__()
            self.enabled = not args.disable_token_position
            self.slice_emb = nn.Embedding(args.max_slice_positions, hidden_dim)
            self.row_emb = nn.Embedding(args.max_row_positions, hidden_dim)
            self.col_emb = nn.Embedding(args.max_col_positions, hidden_dim)
            self.z_mlp = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )
            self.drop = nn.Dropout(args.positional_dropout)

        def forward(self, pos):
            if (not self.enabled) or pos is None:
                return None
            sl = pos["slice"].clamp(0, args.max_slice_positions - 1)
            rr = pos["row"].clamp(0, args.max_row_positions - 1)
            cc = pos["col"].clamp(0, args.max_col_positions - 1)
            zz = pos["z_norm"].clamp(0.0, 1.0).unsqueeze(-1)
            pe = self.slice_emb(sl) + self.row_emb(rr) + self.col_emb(cc) + self.z_mlp(zz)
            return self.drop(pe)

    class DinoPETBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Linear(feature_dim, args.pet_hidden_dim),
                nn.GELU(),
                nn.LayerNorm(args.pet_hidden_dim),
            )
            self.pos_encoder = TokenPositionEncoder(args.pet_hidden_dim)
            ff_dim = args.context_ff_dim if args.context_ff_dim and args.context_ff_dim > 0 else 4 * args.pet_hidden_dim
            if args.context_layers > 0:
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=args.pet_hidden_dim,
                    nhead=args.context_heads,
                    dim_feedforward=ff_dim,
                    dropout=args.context_dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.context = nn.TransformerEncoder(enc_layer, num_layers=args.context_layers)
            else:
                self.context = None
            self.context_norm = nn.LayerNorm(args.pet_hidden_dim)
            self.proto = nn.Linear(args.pet_hidden_dim, K)
            self.pet_proj = nn.Sequential(nn.Linear(args.pet_hidden_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
            self.local_proj = nn.Sequential(nn.Linear(args.pet_hidden_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))

            # Learn a selective hotspot attention score over active PET/DINO tokens.
            # This is essential: recombining prototype means by prototype mass exactly
            # reconstructs global average pooling, making z_hot == z_global.
            self.hotspot_score = nn.Sequential(
                nn.Linear(args.pet_hidden_dim, max(args.pet_hidden_dim // 2, 16)),
                nn.GELU(),
                nn.LayerNorm(max(args.pet_hidden_dim // 2, 16)),
                nn.Linear(max(args.pet_hidden_dim // 2, 16), 1),
            )

        def forward(self, tokens, active, pos=None):
            f = self.adapter(tokens)  # B,N,H
            pe = self.pos_encoder(pos)
            if pe is not None:
                f = f + pe
            if self.context is not None:
                # key padding mask is True for padded/inactive tokens.
                pad_mask = active <= 0
                f = self.context(f, src_key_padding_mask=pad_mask)
                f = self.context_norm(f)
            f = f * active[..., None]
            logits = self.proto(f) / args.temperature
            q = torch.softmax(logits, dim=-1) * active[..., None]
            mass = q.sum(1).clamp_min(1e-6)
            mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
            proto_emb = torch.einsum("bnk,bnh->bkh", q, f) / mass[..., None]
            global_emb = (f * active[..., None]).sum(1) / active.sum(1, keepdim=True).clamp_min(1e-6)

            # IMPORTANT DEBUG FIX:
            # Do NOT compute hotspot as (proto_emb * mass_norm).sum(1).
            # Algebraically this equals masked global average pooling because:
            #   sum_k [mass_k / sum mass] * [sum_i q_ik f_i / mass_k]
            # = sum_i [sum_k q_ik] f_i / sum_i active_i
            # = global_emb.
            #
            # Instead, learn a selective token-level hotspot attention score and
            # bias it toward confident phenotype/prototype assignments.
            eps = 1e-8
            token_conf = (q / q.sum(-1, keepdim=True).clamp_min(eps)).max(dim=-1).values
            raw_hot = self.hotspot_score(f).squeeze(-1)
            raw_hot = raw_hot + args.hotspot_confidence_weight * torch.log(token_conf.clamp_min(eps))
            raw_hot = raw_hot.masked_fill(active <= 0, -1e4)
            hot_temp = max(float(args.hotspot_pooling_temperature), eps)
            hot_w = torch.softmax(raw_hot / hot_temp, dim=1) * active
            hot_w = hot_w / hot_w.sum(1, keepdim=True).clamp_min(eps)
            hot = (f * hot_w[..., None]).sum(1)

            z_hot = F.normalize(self.pet_proj(hot), dim=-1)
            z_global = F.normalize(self.pet_proj(global_emb), dim=-1)
            local_z = F.normalize(self.local_proj(f), dim=-1)
            return {
                "z_hot": z_hot,
                "z_global": z_global,
                "q": q,
                "mass": mass,
                "mass_norm": mass_norm,
                "active": active,
                "local_z": local_z,
                "hot_w": hot_w,
                "hot_raw": raw_hot,
            }

    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.pet = DinoPETBackbone()
            self.hne_proj = nn.Sequential(nn.Linear(hne_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
            self.fusion = nn.Sequential(nn.Linear(args.projection_dim * 2, args.projection_dim), nn.GELU(), nn.LayerNorm(args.projection_dim))
        def forward(self, tokens, active, hne, pos=None):
            po = self.pet(tokens, active, pos)
            z_hne = F.normalize(self.hne_proj(hne), dim=-1)
            z_teacher = F.normalize(self.fusion(torch.cat([po["z_hot"], z_hne], dim=-1)), dim=-1)
            return {**po, "z_hne": z_hne, "z_teacher": z_teacher}

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.pet = DinoPETBackbone()
        def forward(self, tokens, active, pos=None):
            po = self.pet(tokens, active, pos)
            return {"z_student": po["z_hot"], **po}

    def info_nce(a, b):
        if a.shape[0] < 2:
            return None
        logits = a @ b.T / args.temperature
        target = torch.arange(a.shape[0], device=a.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))

    def dist_kl(target, pred):
        eps = 1e-8
        t = target / target.sum(1, keepdim=True).clamp_min(eps)
        p = pred / pred.sum(1, keepdim=True).clamp_min(eps)
        return (t * (torch.log(t + eps) - torch.log(p + eps))).sum(1).mean()

    def proto_kl(q_teacher, q_student, active):
        eps = 1e-8
        qt = q_teacher / q_teacher.sum(-1, keepdim=True).clamp_min(eps)
        qs = q_student / q_student.sum(-1, keepdim=True).clamp_min(eps)
        kl = (qt * (torch.log(qt + eps) - torch.log(qs + eps))).sum(-1)
        return (kl * active).sum() / active.sum().clamp_min(1.0)

    def proto_regularisers(mass):
        # Legacy regularisers retained for backward compatibility.
        # div encourages cohort-level use of all prototypes, while entropy is
        # per-patient mass entropy. Minimising entropy can make each patient
        # one-prototype dominated, so default sparsity_weight is now 0.
        p = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
        uniform = torch.full_like(p.mean(0), 1.0 / p.shape[1])
        div = F.mse_loss(p.mean(0), uniform)
        entropy = -(p * p.clamp_min(1e-8).log()).sum(1).mean()
        return div, entropy

    def batch_prior_balance_loss(yd, mass_norm):
        # Match mean PET prototype mass to mean H&E phenotype prior in the batch.
        # This is better than forcing uniform use because the H&E labels can be
        # genuinely imbalanced, but it prevents the PET branch from assigning
        # nearly everything to one phenotype when the H&E batch is not collapsed.
        eps = 1e-8
        target = yd.mean(0)
        target = target / target.sum().clamp_min(eps)
        pred = mass_norm.mean(0)
        pred = pred / pred.sum().clamp_min(eps)
        kl = (target * (torch.log(target + eps) - torch.log(pred + eps))).sum()
        if args.min_prototype_fraction > 0:
            floor = F.relu(float(args.min_prototype_fraction) - pred).sum()
            kl = kl + floor
        return kl

    def token_prior_balance_loss(yd, q, active):
        # Same idea as batch_prior_balance_loss, but applied to local active
        # DINO token assignments. This directly addresses visual collapse where
        # most plotted token boxes become 'Tumour Aggressiveness'.
        eps = 1e-8
        token_p = q / q.sum(-1, keepdim=True).clamp_min(eps)
        active_w = active[..., None]
        pred = (token_p * active_w).sum((0, 1)) / active_w.sum().clamp_min(eps)
        pred = pred / pred.sum().clamp_min(eps)
        target = yd.mean(0)
        target = target / target.sum().clamp_min(eps)
        kl = (target * (torch.log(target + eps) - torch.log(pred + eps))).sum()
        if args.min_prototype_fraction > 0:
            floor = F.relu(float(args.min_prototype_fraction) - pred).sum()
            kl = kl + floor
        return kl

    def sinkhorn_plan(cost, epsilon=0.07, n_iter=40):
        n, m = cost.shape
        log_k = -cost / max(epsilon, 1e-6)
        log_k = log_k - log_k.max()
        kmat = torch.exp(log_k).clamp_min(1e-12)
        r = torch.full((n,), 1.0 / n, device=cost.device)
        c = torch.full((m,), 1.0 / m, device=cost.device)
        u = torch.ones_like(r)
        v = torch.ones_like(c)
        for _ in range(n_iter):
            u = r / (kmat @ v).clamp_min(1e-12)
            v = c / (kmat.t() @ u).clamp_min(1e-12)
        return u[:, None] * kmat * v[None, :]

    def ot_loss(out, hne_patches_list, hne_patch_labels_list, hne_projector):
        losses = []
        eps = 1e-8
        q = out["q"]
        local_z = out["local_z"]
        active = out["active"]
        for b in range(q.shape[0]):
            idx_all = torch.where(active[b] > 0)[0]
            if idx_all.numel() < 2:
                continue
            if idx_all.numel() > args.max_pet_locations_ot:
                pick = torch.linspace(0, idx_all.numel() - 1, args.max_pet_locations_ot, device=idx_all.device).long()
                idx = idx_all[pick]
            else:
                idx = idx_all
            q_sel = q[b, idx].clamp_min(eps)
            pet_sel = local_z[b, idx]
            patches = hne_patches_list[b].to(device)
            labels = hne_patch_labels_list[b].to(device)
            if patches.shape[0] < 2:
                continue
            with torch.no_grad():
                hproj = F.normalize(hne_projector(patches), dim=-1)
                cost = (1.0 - pet_sel.detach() @ hproj.t()).clamp_min(0.0)
                plan = sinkhorn_plan(cost, args.ot_epsilon, args.ot_iters)
                onehot = F.one_hot(labels, num_classes=K).float()
                target = plan @ onehot
                target = target / target.sum(1, keepdim=True).clamp_min(eps)
            losses.append((target * (target.clamp_min(eps).log() - q_sel.clamp_min(eps).log())).sum(1).mean())
        if not losses:
            return torch.tensor(0.0, device=device)
        return torch.stack(losses).mean()

    def teacher_epoch(model, loader, opt=None):
        train = opt is not None
        model.train(train)
        vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                tokens, active = b["tokens"].to(device), b["active"].to(device)
                pos = {kk: vv.to(device) for kk, vv in b["pos"].items()}
                h, yd = b["hne"].to(device), b["ydist"].to(device)
                out = model(tokens, active, h, pos)
                l_pet_hne = info_nce(out["z_hot"], out["z_hne"])
                l_fuse_hne = info_nce(out["z_teacher"], out["z_hne"])
                if l_pet_hne is None:
                    continue
                l_label = dist_kl(yd, out["mass_norm"])
                l_ot = ot_loss(out, b["hne_patches"], b["hne_patch_labels"], model.hne_proj)
                div, ent = proto_regularisers(out["mass"])
                l_batch_balance = batch_prior_balance_loss(yd, out["mass_norm"])
                l_token_balance = token_prior_balance_loss(yd, out["q"], out["active"])
                loss = (
                    l_pet_hne
                    + args.teacher_fusion_weight * l_fuse_hne
                    + args.teacher_label_weight * l_label
                    + args.teacher_ot_weight * l_ot
                    + args.diversity_weight * div
                    + args.sparsity_weight * ent
                    + args.batch_balance_weight * l_batch_balance
                    + args.token_balance_weight * l_token_balance
                )
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if args.grad_clip_norm and args.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm)
                    opt.step()
                vals.append([float(loss.detach().cpu()), float(l_label.detach().cpu()), float(l_ot.detach().cpu()), float(l_fuse_hne.detach().cpu()), float(l_batch_balance.detach().cpu()), float(l_token_balance.detach().cpu())])
        if not vals:
            return {"loss": np.nan, "label": np.nan, "ot": np.nan, "hne": np.nan, "batch_balance": np.nan, "token_balance": np.nan}
        arr = np.asarray(vals)
        return {"loss": float(arr[:,0].mean()), "label": float(arr[:,1].mean()), "ot": float(arr[:,2].mean()), "hne": float(arr[:,3].mean()), "batch_balance": float(arr[:,4].mean()), "token_balance": float(arr[:,5].mean())}

    def student_epoch(student, teacher, loader, opt=None):
        train = opt is not None
        student.train(train)
        teacher.eval()
        vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                tokens, active = b["tokens"].to(device), b["active"].to(device)
                pos = {kk: vv.to(device) for kk, vv in b["pos"].items()}
                h, yd = b["hne"].to(device), b["ydist"].to(device)
                with torch.no_grad():
                    to = teacher(tokens, active, h, pos)
                so = student(tokens, active, pos)
                emb = (1.0 - (so["z_student"] * to["z_teacher"]).sum(dim=1)).mean()
                pk = proto_kl(to["q"].detach(), so["q"], active)
                lab = dist_kl(yd, so["mass_norm"])
                ot = ot_loss(so, b["hne_patches"], b["hne_patch_labels"], teacher.hne_proj)
                hne_loss = info_nce(so["z_student"], to["z_hne"].detach())
                if hne_loss is None:
                    hne_loss = torch.tensor(0.0, device=device)
                div, ent = proto_regularisers(so["mass"])
                l_batch_balance = batch_prior_balance_loss(yd, so["mass_norm"])
                l_token_balance = token_prior_balance_loss(yd, so["q"], so["active"])
                loss = (
                    args.distill_embedding_weight * emb
                    + args.distill_proto_weight * pk
                    + args.student_label_weight * lab
                    + args.student_ot_weight * ot
                    + args.student_hne_contrastive_weight * hne_loss
                    + args.diversity_weight * div
                    + args.sparsity_weight * ent
                    + args.batch_balance_weight * l_batch_balance
                    + args.token_balance_weight * l_token_balance
                )
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if args.grad_clip_norm and args.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip_norm)
                    opt.step()
                vals.append([float(loss.detach().cpu()), float(emb.detach().cpu()), float(pk.detach().cpu()), float(lab.detach().cpu()), float(ot.detach().cpu()), float(l_batch_balance.detach().cpu()), float(l_token_balance.detach().cpu())])
        if not vals:
            return {"loss": np.nan, "emb": np.nan, "proto": np.nan, "label": np.nan, "ot": np.nan, "batch_balance": np.nan, "token_balance": np.nan}
        arr = np.asarray(vals)
        return {"loss": float(arr[:,0].mean()), "emb": float(arr[:,1].mean()), "proto": float(arr[:,2].mean()), "label": float(arr[:,3].mean()), "ot": float(arr[:,4].mean()), "batch_balance": float(arr[:,5].mean()), "token_balance": float(arr[:,6].mean())}

    best = None
    selection_rows = []
    for rep in range(args.repeat_seeds):
        set_all_seeds(args.seed + rep)
        teacher = Teacher().to(device)
        opt_t = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=1e-4)
        best_teacher_state = None
        best_teacher_metric = float("inf")
        for epoch in range(1, args.teacher_epochs + 1):
            tr = teacher_epoch(teacher, train_loader, opt_t)
            va = teacher_epoch(teacher, val_loader, None)
            metric = va["label"] + va["ot"] + va["hne"]
            if np.isfinite(metric) and metric < best_teacher_metric:
                best_teacher_metric = metric
                best_teacher_state = {k: v.detach().cpu() for k, v in teacher.state_dict().items()}
            if epoch == 1 or epoch == args.teacher_epochs or epoch % args.print_every == 0:
                print(f"[fold {args.fold} rep={rep}] TEACH {epoch}/{args.teacher_epochs} loss={tr['loss']:.4f} val_label={va['label']:.4f} val_ot={va['ot']:.4f} val_bal={va['batch_balance']:.4f}/{va['token_balance']:.4f}", flush=True)
        teacher.load_state_dict({k: v.to(device) for k, v in best_teacher_state.items()})
        teacher.eval()

        student = Student().to(device)
        inc = student.pet.load_state_dict(teacher.pet.state_dict(), strict=False)
        print(f"[INIT] DINO-HVox student PET adapter initialised from teacher PET adapter missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}", flush=True)
        opt_s = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
        best_student_state = None
        best_student_metric = float("inf")
        best_val = None
        for epoch in range(1, args.student_epochs + 1):
            tr = student_epoch(student, teacher, train_loader, opt_s)
            va = student_epoch(student, teacher, val_loader, None)
            metric = va["loss"]
            if np.isfinite(metric) and metric < best_student_metric:
                best_student_metric = metric
                best_student_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
                best_val = va
            if epoch == 1 or epoch == args.student_epochs or epoch % args.print_every == 0:
                print(f"[fold {args.fold} rep={rep}] STUD {epoch}/{args.student_epochs} loss={tr['loss']:.4f} val_total={va['loss']:.4f} val_ot={va['ot']:.4f} val_label={va['label']:.4f} val_bal={va['batch_balance']:.4f}/{va['token_balance']:.4f}", flush=True)

        torch.save({"state_dict": best_teacher_state, "k": K, "label_names": label_names, "args": vars(args), "feature_dim": feature_dim, "hne_dim": hne_dim}, ckpt_dir / f"teacher_dinov2_hvox_rep{rep}.pt")
        torch.save({"state_dict": best_student_state, "k": K, "label_names": label_names, "args": vars(args), "feature_dim": feature_dim, "hne_dim": hne_dim}, ckpt_dir / f"student_dinov2_hvox_rep{rep}.pt")
        row = {"repeat": rep, "best_teacher_metric": best_teacher_metric, "best_student_metric": best_student_metric}
        if best_val:
            row.update({f"best_val_student_{k}": v for k, v in best_val.items()})
        selection_rows.append(row)
        if best is None or best_student_metric < best["score"]:
            best = {"score": best_student_metric, "teacher_state": best_teacher_state, "student_state": best_student_state, "repeat": rep}

    pd.DataFrame(selection_rows).to_csv(fold_dir / "model_selection_dinov2_hvox.csv", index=False)
    torch.save({
        "state_dict": best["student_state"],
        "teacher_state_dict": best["teacher_state"],
        "k": K,
        "label_names": label_names,
        "prototype_label_names": label_names,
        "best_repeat": best["repeat"],
        "args": vars(args),
        "feature_dim": feature_dim,
        "hne_dim": hne_dim,
        "model_type": "B3iTS_HVox_DINO_cached_context_student",
        "dinov2_cached_pet_encoder": True,
    }, ckpt_dir / "best_model.pt")
    torch.save({
        "state_dict": best["student_state"],
        "k": K,
        "label_names": label_names,
        "prototype_label_names": label_names,
        "best_repeat": best["repeat"],
        "args": vars(args),
        "feature_dim": feature_dim,
        "hne_dim": hne_dim,
        "model_type": "B3iTS_HVox_DINO_cached_context_student",
        "dinov2_cached_pet_encoder": True,
    }, ckpt_dir / "best_student_model.pt")

    student = Student().to(device)
    student.load_state_dict({k: v.to(device) for k, v in best["student_state"].items()})
    student.eval()
    export_ids = sorted(set(train_list) | set(val_list) | set(test_list))
    split_map = {pid: "train" for pid in train_list}
    split_map.update({pid: "val" for pid in val_list})
    split_map.update({pid: "test" for pid in test_list})
    export_loader = DataLoader(CachedDataset(export_ids), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)

    pids, splits, zhot, zglob = [], [], [], []
    hotspot_rows = []
    with torch.no_grad():
        for b in export_loader:
            pid = b["pid"][0]
            pos = {kk: vv.to(device) for kk, vv in b["pos"].items()}
            so = student(b["tokens"].to(device), b["active"].to(device), pos)
            pids.append(pid)
            splits.append(split_map.get(pid, "unknown"))
            zhot.append(so["z_student"][0].cpu().numpy())
            zglob.append(so["z_global"][0].cpu().numpy())
            mass = so["mass"][0].cpu().numpy()
            mass_norm = mass / max(float(mass.sum()), 1e-8)
            ydist = sample_cache[pid]["ydist"].numpy()
            for proto_id in range(K):
                hotspot_rows.append({
                    "patient_id": pid,
                    "fold": args.fold,
                    "split": split_map.get(pid, "unknown"),
                    "method": "B3iTS_HVox_DINO_hotspot",
                    "prototype_id": proto_id,
                    "prototype_hne_label": label_names[proto_id],
                    "prototype_mass": float(mass[proto_id]),
                    "prototype_mass_fraction": float(mass_norm[proto_id]),
                    "target_hne_label_fraction": float(ydist[proto_id]),
                    "fixed_K": K,
                    "best_repeat": best["repeat"],
                    "dinov2_cached_pet_encoder": True,
                })

    pids_arr = np.asarray(pids)
    split_arr = np.asarray(splits)
    zhot_arr = np.stack(zhot).astype(np.float32)
    zglob_arr = np.stack(zglob).astype(np.float32)
    for prefix in ["B3iTS_HVox_DINO", "B3iTS_DINO_HVox"]:
        np.savez_compressed(emb_dir / f"{prefix}_hotspot.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zhot_arr, z=zhot_arr, split=split_arr)
        np.savez_compressed(emb_dir / f"{prefix}_global.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zglob_arr, z=zglob_arr, split=split_arr)

    # Technical audit: are hotspot and global embeddings numerically distinct?
    diff = zhot_arr - zglob_arr
    l2 = np.linalg.norm(diff, axis=1)
    cos = np.sum(zhot_arr * zglob_arr, axis=1) / (
        np.linalg.norm(zhot_arr, axis=1) * np.linalg.norm(zglob_arr, axis=1) + 1e-12
    )
    audit = {
        "exact_equal": bool(np.array_equal(zhot_arr, zglob_arr)),
        "allclose_atol_1e_7": bool(np.allclose(zhot_arr, zglob_arr, atol=1e-7, rtol=0.0)),
        "mean_l2_difference": float(np.mean(l2)),
        "min_l2_difference": float(np.min(l2)),
        "max_l2_difference": float(np.max(l2)),
        "mean_cosine_hotspot_vs_global": float(np.mean(cos)),
        "min_cosine_hotspot_vs_global": float(np.min(cos)),
        "max_cosine_hotspot_vs_global": float(np.max(cos)),
        "n_patients": int(len(pids_arr)),
    }
    (emb_dir / "hotspot_global_embedding_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b3its_hvox_dinov2_hotspot_assignments.csv", index=False)
    print(f"[OK] B3iTS-HVox-DINO-Context complete. Embeddings: {emb_dir}", flush=True)
    print(f"[OK] Hotspot/global audit: {emb_dir / 'hotspot_global_embedding_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
