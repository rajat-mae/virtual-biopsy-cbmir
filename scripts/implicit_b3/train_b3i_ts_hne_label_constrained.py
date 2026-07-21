#!/usr/bin/env python3
"""B3iTS with H&E-label-constrained fixed 3-prototype training.

This branch removes K search. The number of PET prototypes is fixed by the
phenotype labels found/provided in the H&E JSON files, normally:

  0 Tumour Aggressiveness
  1 Tumour Instability
  2 Tumour Suppression

Training principle:
  PET prototype k should correspond to H&E phenotype label k.

The H&E JSON is used to build, per patient:
  1. mean H&E embedding
  2. H&E phenotype distribution over the 3 labels

Teacher:
  PET + H&E -> multimodal teacher embedding and PET prototype maps.
  Teacher PET prototype mass is constrained to match the H&E phenotype distribution.

Student:
  PET only -> student embedding and prototype maps.
  Student is trained to match:
    - teacher multimodal embedding
    - teacher prototype maps
    - H&E phenotype distribution
    - optional H&E contrastive target

Inference/export:
  PET-only student only.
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
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(path)


def numeric_key(value: Any) -> str:
    m = re.findall(r"\d+", str(value))
    return str(int(m[-1])) if m else ""


def scalar(value: Any) -> Any:
    if isinstance(value, pd.Series):
        return value.iloc[0] if not value.empty else ""
    if isinstance(value, (list, tuple, np.ndarray)):
        return value[0] if len(value) else ""
    return value


def normalise_label_text(x: Any) -> str:
    s = str(x).strip()
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    return s.lower()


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
    # Some files are a dict of tile-id -> record.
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
    elif isinstance(rec, (list, tuple)):
        try:
            arr = np.asarray(rec, dtype=np.float32)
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
    # Handle probability dictionaries, e.g. {"labels": {"Tumour Aggressiveness": 0.7, ...}}
    for key in ["labels", "label_probs", "phenotype_probs", "class_probs", "probabilities"]:
        if key in rec and isinstance(rec[key], dict) and rec[key]:
            return max(rec[key].items(), key=lambda kv: float(kv[1]))[0]
    return None


def map_label(raw: Any, label_names: list[str]) -> str | None:
    if raw is None:
        return None
    label_norm = {normalise_label_text(x): x for x in label_names}

    # Integer labels: map 0..K-1 and 1..K.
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
    if rn in label_norm:
        return label_norm[rn]

    # relaxed substring matching
    for ln, original in label_norm.items():
        if rn in ln or ln in rn:
            return original

    # common compact aliases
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


def infer_label_names(hne_dir: Path, patient_ids: list[str], max_files: int = 50) -> list[str]:
    counts: dict[str, int] = {}
    used = 0
    for pid in patient_ids:
        p = find_json_embedding_path(hne_dir, pid)
        if p is None:
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            for rec in json_records(obj):
                lab = extract_label(rec)
                if lab is not None:
                    s = str(lab).strip()
                    counts[s] = counts.get(s, 0) + 1
            used += 1
            if used >= max_files:
                break
        except Exception:
            continue
    if not counts:
        raise SystemExit("[FAIL] Could not infer labels from H&E JSON. Provide --hne_label_names and ensure label fields exist.")
    return [x for x, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:3]]


def load_hne_embedding_and_label_dist(
    hne_dir: Path,
    patient_ids: list[str],
    label_names: list[str],
    label_smoothing: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], pd.DataFrame]:
    emb_out: dict[str, np.ndarray] = {}
    dist_out: dict[str, np.ndarray] = {}
    audit = []

    for pid in patient_ids:
        p = find_json_embedding_path(hne_dir, pid)
        row = {"patient_id": pid, "json_path": str(p) if p else "", "status": ""}
        if p is None:
            row["status"] = "missing_json"
            audit.append(row)
            continue

        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            recs = json_records(obj)
            vecs = []
            labels = []
            unknown = 0

            for rec in recs:
                emb = extract_embedding(rec)
                if emb is not None:
                    vecs.append(emb)
                lab = map_label(extract_label(rec), label_names)
                if lab is None:
                    unknown += 1
                else:
                    labels.append(lab)

            if not vecs:
                row["status"] = "missing_embeddings"
                audit.append(row)
                continue
            if not labels:
                row["status"] = "missing_labels"
                row["n_records"] = len(recs)
                row["n_embeddings"] = len(vecs)
                row["n_unknown_labels"] = unknown
                audit.append(row)
                continue

            dim = int(pd.Series([v.size for v in vecs]).value_counts().index[0])
            mat = np.stack([v for v in vecs if v.size == dim], axis=0)
            emb_out[pid] = mat.mean(axis=0).astype(np.float32)

            counts = np.zeros(len(label_names), dtype=np.float32)
            for lab in labels:
                counts[label_names.index(lab)] += 1.0
            dist = counts + float(label_smoothing)
            dist = dist / max(float(dist.sum()), 1e-8)
            dist_out[pid] = dist.astype(np.float32)

            row.update({
                "status": "ok",
                "n_records": len(recs),
                "n_embeddings": len(vecs),
                "n_labels": len(labels),
                "n_unknown_labels": unknown,
            })
            for i, name in enumerate(label_names):
                row[f"label_count__{name}"] = int(counts[i])
                row[f"label_fraction__{name}"] = float(dist[i])
            audit.append(row)
        except Exception as exc:
            row["status"] = f"failed:{type(exc).__name__}:{exc}"
            audit.append(row)

    return emb_out, dist_out, pd.DataFrame(audit)


def load_nifti(path: Path) -> np.ndarray:
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def zyx_to_array_slices(z0, z1, y0, y1, x0, x1, axis_order: str):
    if axis_order == "zyx":
        return np.s_[z0:z1, y0:y1, x0:x1]
    return np.s_[x0:x1, y0:y1, z0:z1]


def standardize_pet(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = x[mask > 0]
    if vals.size == 0:
        vals = x[np.isfinite(x)]
    if vals.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    med = float(np.nanmedian(vals))
    q1, q3 = np.nanpercentile(vals, [25, 75])
    scale = max(float(q3 - q1), 1e-6)
    return np.clip((x - med) / scale, -5, 8).astype(np.float32)


def get_fold_patients(cv: pd.DataFrame, fold: int) -> tuple[set[str], set[str], set[str]]:
    pid_col = "patient_id" if "patient_id" in cv.columns else "pid"
    cv = cv.copy()
    cv[pid_col] = cv[pid_col].astype(str).str.strip()
    if "fold" not in cv.columns:
        raise SystemExit("[FAIL] cv_manifest_csv must contain fold")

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


def set_all_seeds(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--volume_manifest_csv", required=True)
    ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--hne_label_names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--fixed_shape", default="48,48,48")
    ap.add_argument("--bbox_margin", type=int, default=4)
    ap.add_argument("--mask_axis_order", choices=["zyx", "xyz"], default="zyx")
    ap.add_argument("--tumour_label", type=int, default=1)
    ap.add_argument("--teacher_epochs", type=int, default=25)
    ap.add_argument("--student_epochs", type=int, default=35)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=8)
    ap.add_argument("--projection_dim", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--diversity_weight", type=float, default=0.03)
    ap.add_argument("--sparsity_weight", type=float, default=0.01)
    ap.add_argument("--teacher_label_weight", type=float, default=1.0)
    ap.add_argument("--student_label_weight", type=float, default=1.0)
    ap.add_argument("--distill_embedding_weight", type=float, default=1.0)
    ap.add_argument("--distill_proto_weight", type=float, default=0.5)
    ap.add_argument("--student_hne_contrastive_weight", type=float, default=0.20)
    ap.add_argument("--teacher_fusion_weight", type=float, default=0.5)
    ap.add_argument("--selection_metric", choices=["val_student_total", "val_student_label", "val_distill_embedding"], default="val_student_total")
    ap.add_argument("--repeat_seeds", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--print_every", type=int, default=1)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    set_all_seeds(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    fixed_shape = tuple(int(x) for x in args.fixed_shape.split(","))

    manifest = read_csv_robust(args.volume_manifest_csv)
    manifest = manifest.loc[:, ~manifest.columns.duplicated()].copy()
    manifest["patient_id"] = manifest["patient_id"].astype(str).str.strip()
    manifest = manifest[manifest["status"].astype(str).eq("ok")].drop_duplicates("patient_id", keep="first").reset_index(drop=True)

    cv = read_csv_robust(args.cv_manifest_csv)
    train_ids, val_ids, test_ids = get_fold_patients(cv, args.fold)
    all_ids = sorted((train_ids | val_ids | test_ids) & set(manifest["patient_id"]))

    if args.hne_label_names.strip().lower() in {"auto", "infer"}:
        label_names = infer_label_names(Path(args.hne_dir), all_ids)
    else:
        label_names = [x.strip() for x in args.hne_label_names.split(",") if x.strip()]
    if len(label_names) != 3:
        raise SystemExit(f"[FAIL] Expected exactly 3 H&E labels for this branch; got {len(label_names)}: {label_names}")

    K = len(label_names)
    fold_dir = Path(args.out_dir) / f"fold_{args.fold}"
    ckpt_dir = fold_dir / "checkpoints"
    emb_dir = fold_dir / "embeddings"
    hot_dir = fold_dir / "hotspots"
    for d in [ckpt_dir, emb_dir, hot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    hne_emb, hne_dist, hne_audit = load_hne_embedding_and_label_dist(
        Path(args.hne_dir),
        all_ids,
        label_names,
        label_smoothing=args.label_smoothing,
    )
    hne_audit.to_csv(fold_dir / "hne_json_label_audit.csv", index=False)

    usable_ids = sorted([pid for pid in all_ids if pid in hne_emb and pid in hne_dist])
    train_list = sorted(train_ids & set(usable_ids))
    val_list = sorted(val_ids & set(usable_ids))
    test_list = sorted(test_ids & set(usable_ids))
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad split after H&E label merge: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    hne_dim = int(next(iter(hne_emb.values())).shape[0])
    row_map = manifest.set_index("patient_id", drop=False)

    print(f"[CACHE] Loading PET/SEG once into RAM for fold {args.fold}; fixed K={K} labels={label_names}", flush=True)
    sample_cache: dict[str, dict[str, Any]] = {}
    cache_rows = []

    for n, pid in enumerate(usable_ids, start=1):
        try:
            r = row_map.loc[pid]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            pet_path = Path(str(scalar(r["pet_path"])))
            seg_path = Path(str(scalar(r["seg_path"])))
            pet = load_nifti(pet_path)
            seg = load_nifti(seg_path)

            z0 = max(0, int(scalar(r["z_min"])) - args.bbox_margin)
            z1 = int(scalar(r["z_max"])) + args.bbox_margin
            y0 = max(0, int(scalar(r["y_min"])) - args.bbox_margin)
            y1 = int(scalar(r["y_max"])) + args.bbox_margin
            x0 = max(0, int(scalar(r["x_min"])) - args.bbox_margin)
            x1 = int(scalar(r["x_max"])) + args.bbox_margin

            sl = zyx_to_array_slices(z0, z1, y0, y1, x0, x1, args.mask_axis_order)
            pet_c = pet[sl]
            mask_c = (seg[sl] == args.tumour_label).astype(np.float32)
            pet_c = standardize_pet(pet_c, mask_c)

            if args.mask_axis_order == "xyz":
                pet_c = np.transpose(pet_c, (2, 1, 0))
                mask_c = np.transpose(mask_c, (2, 1, 0))

            x = torch.from_numpy(pet_c[None, None]).float()
            m = torch.from_numpy(mask_c[None, None]).float()
            x = F.interpolate(x, size=fixed_shape, mode="trilinear", align_corners=False)[0].contiguous()
            m = F.interpolate(m, size=fixed_shape, mode="nearest")[0].contiguous()
            h = torch.from_numpy(hne_emb[pid].astype(np.float32)).contiguous()
            yd = torch.from_numpy(hne_dist[pid].astype(np.float32)).contiguous()
            bbox = torch.tensor([z0, z1, y0, y1, x0, x1], dtype=torch.int32)

            sample_cache[pid] = {"pid": pid, "x": x, "mask": m, "hne": h, "ydist": yd, "bbox": bbox}
            row = {
                "patient_id": pid,
                "status": "cached",
                "split": "train" if pid in train_list else "val" if pid in val_list else "test" if pid in test_list else "unused",
                "mask_voxels_resized": int(m.sum().item()),
                "pet_path": str(pet_path),
                "seg_path": str(seg_path),
            }
            for i, name in enumerate(label_names):
                row[f"target_dist__{name}"] = float(yd[i].item())
            cache_rows.append(row)
        except Exception as exc:
            cache_rows.append({"patient_id": pid, "status": f"failed:{type(exc).__name__}:{exc}"})

        if n % 25 == 0:
            print(f"[CACHE] {n}/{len(usable_ids)} patients processed", flush=True)

    cache_df = pd.DataFrame(cache_rows)
    cache_df.to_csv(fold_dir / "ram_cache_audit.csv", index=False)
    cached = set(cache_df[cache_df["status"].astype(str).eq("cached")]["patient_id"])
    train_list = sorted(set(train_list) & cached)
    val_list = sorted(set(val_list) & cached)
    test_list = sorted(set(test_list) & cached)
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad split after RAM cache: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    approx_gb = sum((d["x"].numel() + d["mask"].numel() + d["hne"].numel() + d["ydist"].numel()) * 4 for d in sample_cache.values()) / 1e9
    pd.DataFrame([{
        "fold": args.fold,
        "fixed_K_from_hne_labels": K,
        "label_names": "|".join(label_names),
        "n_cached": len(cached),
        "n_train": len(train_list),
        "n_val": len(val_list),
        "n_test": len(test_list),
        "fixed_shape": ",".join(map(str, fixed_shape)),
        "estimated_ram_cache_gb": round(float(approx_gb), 3),
        "teacher_epochs": args.teacher_epochs,
        "student_epochs": args.student_epochs,
        "repeat_seeds": args.repeat_seeds,
        "device": str(device),
    }]).to_csv(fold_dir / "data_audit_hne_label_constrained.csv", index=False)

    class CachedDataset(Dataset):
        def __init__(self, ids):
            self.ids = list(ids)
        def __len__(self):
            return len(self.ids)
        def __getitem__(self, idx):
            return sample_cache[self.ids[idx]]

    def collate(batch):
        return {
            "pid": [b["pid"] for b in batch],
            "x": torch.stack([b["x"] for b in batch]),
            "mask": torch.stack([b["mask"] for b in batch]),
            "hne": torch.stack([b["hne"] for b in batch]),
            "ydist": torch.stack([b["ydist"] for b in batch]),
            "bbox": torch.stack([b["bbox"] for b in batch]),
        }

    train_loader = DataLoader(CachedDataset(train_list), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(CachedDataset(val_list), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)

    class ProtoPETBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            c = args.base_channels
            dim = c * 4
            self.body = nn.Sequential(
                nn.Conv3d(1, c, 3, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c, 3, stride=2, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c * 2, 3, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
                nn.Conv3d(c * 2, c * 2, 3, stride=2, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
                nn.Conv3d(c * 2, c * 4, 3, padding=1), nn.InstanceNorm3d(c * 4), nn.GELU(),
            )
            self.proto = nn.Conv3d(dim, K, 1)
            self.pet_proj = nn.Sequential(nn.Linear(dim, args.projection_dim), nn.LayerNorm(args.projection_dim))

        def forward(self, x, mask):
            f = self.body(x)
            md = F.interpolate(mask, size=f.shape[-3:], mode="nearest")
            q = torch.softmax(self.proto(f) / args.temperature, dim=1) * md
            mass = q.flatten(2).sum(-1).clamp_min(1e-6)
            mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)

            f_flat = f.flatten(2)
            q_flat = q.flatten(2)
            proto_emb = torch.einsum("bkn,bcn->bkc", q_flat, f_flat) / mass[..., None]
            global_emb = (f * md).flatten(2).sum(-1) / md.flatten(2).sum(-1).clamp_min(1e-6)
            hot = (proto_emb * mass_norm[..., None]).sum(1)
            z_hot = F.normalize(self.pet_proj(hot), dim=-1)
            z_global = F.normalize(self.pet_proj(global_emb), dim=-1)
            return {"z_hot": z_hot, "z_global": z_global, "q": q, "mass": mass, "mass_norm": mass_norm, "mask_down": md}

    class Teacher(nn.Module):
        def __init__(self):
            super().__init__()
            self.pet = ProtoPETBackbone()
            self.hne_proj = nn.Sequential(nn.Linear(hne_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
            self.fusion = nn.Sequential(
                nn.Linear(args.projection_dim * 2, args.projection_dim),
                nn.GELU(),
                nn.LayerNorm(args.projection_dim),
            )

        def forward(self, x, mask, hne):
            po = self.pet(x, mask)
            z_hne = F.normalize(self.hne_proj(hne), dim=-1)
            z_teacher = F.normalize(self.fusion(torch.cat([po["z_hot"], z_hne], dim=-1)), dim=-1)
            return {**po, "z_hne": z_hne, "z_teacher": z_teacher}

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.pet = ProtoPETBackbone()
        def forward(self, x, mask):
            po = self.pet(x, mask)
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

    def proto_kl(q_teacher, q_student, mask_down):
        eps = 1e-8
        qt = q_teacher / q_teacher.sum(1, keepdim=True).clamp_min(eps)
        qs = q_student / q_student.sum(1, keepdim=True).clamp_min(eps)
        active = (mask_down > 0).float()
        kl = (qt * (torch.log(qt + eps) - torch.log(qs + eps))).sum(1, keepdim=True)
        return (kl * active).sum() / active.sum().clamp_min(1.0)

    def proto_regularisers(mass):
        p = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
        uniform = torch.full_like(p, 1.0 / p.shape[1])
        div = F.mse_loss(p.mean(0), uniform.mean(0))
        entropy = -(p * p.clamp_min(1e-8).log()).sum(1).mean()
        return div, entropy

    def teacher_epoch(model, loader, opt=None):
        train = opt is not None
        model.train(train)
        vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                x, m, h, yd = b["x"].to(device), b["mask"].to(device), b["hne"].to(device), b["ydist"].to(device)
                out = model(x, m, h)
                l_pet_hne = info_nce(out["z_hot"], out["z_hne"])
                l_fuse_hne = info_nce(out["z_teacher"], out["z_hne"])
                if l_pet_hne is None:
                    continue
                l_label = dist_kl(yd, out["mass_norm"])
                div, ent = proto_regularisers(out["mass"])
                loss = (
                    l_pet_hne
                    + args.teacher_fusion_weight * l_fuse_hne
                    + args.teacher_label_weight * l_label
                    + args.diversity_weight * div
                    + args.sparsity_weight * ent
                )
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                vals.append([float(loss.detach().cpu()), float(l_pet_hne.detach().cpu()), float(l_fuse_hne.detach().cpu()), float(l_label.detach().cpu())])
        if not vals:
            return {"loss": np.nan, "pet_hne": np.nan, "teacher_hne": np.nan, "label": np.nan}
        arr = np.asarray(vals)
        return {"loss": float(arr[:,0].mean()), "pet_hne": float(arr[:,1].mean()), "teacher_hne": float(arr[:,2].mean()), "label": float(arr[:,3].mean())}

    def student_epoch(student, teacher, loader, opt=None):
        train = opt is not None
        student.train(train)
        teacher.eval()
        vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                x, m, h, yd = b["x"].to(device), b["mask"].to(device), b["hne"].to(device), b["ydist"].to(device)
                with torch.no_grad():
                    to = teacher(x, m, h)
                so = student(x, m)
                emb_loss = (1.0 - (so["z_student"] * to["z_teacher"]).sum(dim=1)).mean()
                pk_loss = proto_kl(to["q"].detach(), so["q"], so["mask_down"])
                label_loss = dist_kl(yd, so["mass_norm"])
                hne_loss = info_nce(so["z_student"], to["z_hne"].detach())
                if hne_loss is None:
                    hne_loss = torch.tensor(0.0, device=device)
                div, ent = proto_regularisers(so["mass"])
                loss = (
                    args.distill_embedding_weight * emb_loss
                    + args.distill_proto_weight * pk_loss
                    + args.student_label_weight * label_loss
                    + args.student_hne_contrastive_weight * hne_loss
                    + args.diversity_weight * div
                    + args.sparsity_weight * ent
                )
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                vals.append([
                    float(loss.detach().cpu()), float(emb_loss.detach().cpu()),
                    float(pk_loss.detach().cpu()), float(label_loss.detach().cpu()),
                    float(hne_loss.detach().cpu())
                ])
        if not vals:
            return {"loss": np.nan, "emb": np.nan, "proto": np.nan, "label": np.nan, "hne": np.nan}
        arr = np.asarray(vals)
        return {"loss": float(arr[:,0].mean()), "emb": float(arr[:,1].mean()), "proto": float(arr[:,2].mean()), "label": float(arr[:,3].mean()), "hne": float(arr[:,4].mean())}

    best = None
    selection_rows = []

    for rep in range(args.repeat_seeds):
        rep_seed = args.seed + rep
        set_all_seeds(rep_seed)

        teacher = Teacher().to(device)
        opt_t = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=1e-4)
        best_teacher_state = None
        best_teacher_metric = float("inf")

        for epoch in range(1, args.teacher_epochs + 1):
            tr = teacher_epoch(teacher, train_loader, opt_t)
            va = teacher_epoch(teacher, val_loader, None)
            metric = float(va["label"] + va["teacher_hne"])
            if np.isfinite(metric) and metric < best_teacher_metric:
                best_teacher_metric = metric
                best_teacher_state = {kk: vv.detach().cpu() for kk, vv in teacher.state_dict().items()}
            if epoch == 1 or epoch == args.teacher_epochs or epoch % args.print_every == 0:
                print(f"[fold {args.fold} rep={rep}] TEACH epoch {epoch}/{args.teacher_epochs} loss={tr['loss']:.4f} val_label={va['label']:.4f} val_hne={va['teacher_hne']:.4f}", flush=True)

        teacher.load_state_dict({kk: vv.to(device) for kk, vv in best_teacher_state.items()})
        teacher.eval()

        student = Student().to(device)

        # v1.5.1 improvement:
        # Initialise the PET-only student PET branch from the trained teacher PET branch
        # before student distillation. This prevents the student from starting from a
        # random 3D encoder and makes distillation a fine-tuning process around the
        # already H&E-constrained PET representation learned by the teacher.
        try:
            incompatible = student.pet.load_state_dict(teacher.pet.state_dict(), strict=False)
            missing_keys = list(getattr(incompatible, "missing_keys", []))
            unexpected_keys = list(getattr(incompatible, "unexpected_keys", []))
            init_status = "ok" if not missing_keys and not unexpected_keys else "partial"
            print(
                f"[INIT] Student PET branch initialised from teacher PET branch "
                f"(rep={rep}, status={init_status}, missing={len(missing_keys)}, "
                f"unexpected={len(unexpected_keys)})",
                flush=True,
            )
            pd.DataFrame([{
                "repeat": rep,
                "student_init_from_teacher_pet": True,
                "init_status": init_status,
                "n_missing_keys": len(missing_keys),
                "n_unexpected_keys": len(unexpected_keys),
                "missing_keys": "|".join(missing_keys),
                "unexpected_keys": "|".join(unexpected_keys),
            }]).to_csv(fold_dir / f"student_init_from_teacher_pet_rep{rep}.csv", index=False)
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialise student.pet from teacher.pet. "
                "The teacher and student PET backbones must have identical architecture."
            ) from exc

        opt_s = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
        best_student_state = None
        best_student_metric = float("inf")
        best_val = None

        for epoch in range(1, args.student_epochs + 1):
            tr = student_epoch(student, teacher, train_loader, opt_s)
            va = student_epoch(student, teacher, val_loader, None)

            if args.selection_metric == "val_student_label":
                metric = float(va["label"])
            elif args.selection_metric == "val_distill_embedding":
                metric = float(va["emb"])
            else:
                metric = float(va["loss"])

            if np.isfinite(metric) and metric < best_student_metric:
                best_student_metric = metric
                best_student_state = {kk: vv.detach().cpu() for kk, vv in student.state_dict().items()}
                best_val = va
            if epoch == 1 or epoch == args.student_epochs or epoch % args.print_every == 0:
                print(f"[fold {args.fold} rep={rep}] STUD epoch {epoch}/{args.student_epochs} loss={tr['loss']:.4f} val_total={va['loss']:.4f} val_label={va['label']:.4f} val_emb={va['emb']:.4f} val_proto={va['proto']:.4f}", flush=True)

        torch.save({"state_dict": best_teacher_state, "k": K, "label_names": label_names, "repeat": rep, "args": vars(args), "hne_dim": hne_dim}, ckpt_dir / f"teacher_fixedK3_rep{rep}.pt")
        torch.save({"state_dict": best_student_state, "k": K, "label_names": label_names, "repeat": rep, "args": vars(args), "hne_dim": hne_dim}, ckpt_dir / f"student_fixedK3_rep{rep}.pt")

        row = {
            "repeat": rep,
            "fixed_K": K,
            "label_names": "|".join(label_names),
            "selection_metric": args.selection_metric,
            "best_teacher_metric": best_teacher_metric,
            "best_student_metric": best_student_metric,
        }
        if best_val:
            row.update({f"best_val_student_{k}": v for k, v in best_val.items()})
        selection_rows.append(row)

        if best is None or best_student_metric < best["score"]:
            best = {
                "score": best_student_metric,
                "teacher_state": best_teacher_state,
                "student_state": best_student_state,
                "repeat": rep,
                "best_val": best_val,
            }

    if best is None:
        raise SystemExit("[FAIL] No valid fixed-K3 label-constrained model trained.")

    pd.DataFrame(selection_rows).to_csv(fold_dir / "model_selection_fixed_hne_labels.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(fold_dir / "model_selection.csv", index=False)

    torch.save(
        {
            "state_dict": best["student_state"],
            "teacher_state_dict": best["teacher_state"],
            "k": K,
            "label_names": label_names,
            "prototype_label_names": label_names,
            "best_repeat": best["repeat"],
            "selection_metric": args.selection_metric,
            "args": vars(args),
            "hne_dim": hne_dim,
            "model_type": "B3iTS_fixed_HNE_label_constrained_student",
            "student_init_from_teacher_pet": True,
        },
        ckpt_dir / "best_model.pt",
    )
    torch.save(
        {
            "state_dict": best["student_state"],
            "k": K,
            "label_names": label_names,
            "prototype_label_names": label_names,
            "best_repeat": best["repeat"],
            "selection_metric": args.selection_metric,
            "args": vars(args),
            "hne_dim": hne_dim,
            "model_type": "B3iTS_fixed_HNE_label_constrained_student",
            "student_init_from_teacher_pet": True,
        },
        ckpt_dir / "best_student_model.pt",
    )

    student = Student().to(device)
    student.load_state_dict({kk: vv.to(device) for kk, vv in best["student_state"].items()})
    student.eval()

    split_map = {pid: "train" for pid in train_list}
    split_map.update({pid: "val" for pid in val_list})
    split_map.update({pid: "test" for pid in test_list})
    export_ids = sorted(set(train_list) | set(val_list) | set(test_list))
    export_loader = DataLoader(CachedDataset(export_ids), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)

    pids, splits, zhot, zglob = [], [], [], []
    hotspot_rows = []
    with torch.no_grad():
        for b in export_loader:
            pid = b["pid"][0]
            so = student(b["x"].to(device), b["mask"].to(device))
            pids.append(pid)
            splits.append(split_map.get(pid, "unknown"))
            zhot.append(so["z_student"][0].cpu().numpy())
            zglob.append(so["z_global"][0].cpu().numpy())

            q = so["q"][0].cpu().numpy()
            mass = so["mass"][0].cpu().numpy()
            mass_norm = mass / max(float(mass.sum()), 1e-8)
            ydist = sample_cache[pid]["ydist"].numpy()
            for proto_id in range(q.shape[0]):
                w = q[proto_id]
                if w.sum() <= 0:
                    continue
                zz, yy, xx = np.indices(w.shape)
                hotspot_rows.append({
                    "patient_id": pid,
                    "fold": args.fold,
                    "split": split_map.get(pid, "unknown"),
                    "method": "B3iTS_HNElabel_hotspot",
                    "prototype_id": proto_id,
                    "prototype_hne_label": label_names[proto_id],
                    "prototype_mass": float(mass[proto_id]),
                    "prototype_mass_fraction": float(mass_norm[proto_id]),
                    "target_hne_label_fraction": float(ydist[proto_id]),
                    "centroid_z_resized": round(float((zz * w).sum() / w.sum()), 3),
                    "centroid_y_resized": round(float((yy * w).sum() / w.sum()), 3),
                    "centroid_x_resized": round(float((xx * w).sum() / w.sum()), 3),
                    "fixed_K": K,
                    "best_repeat": best["repeat"],
                })

    pids_arr = np.asarray(pids)
    split_arr = np.asarray(splits)
    zhot_arr = np.stack(zhot).astype(np.float32)
    zglob_arr = np.stack(zglob).astype(np.float32)

    for prefix in ["B3iTS_HNElabel", "B3iTS3", "B3iTS", "B3i"]:
        np.savez_compressed(emb_dir / f"{prefix}_hotspot.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zhot_arr, z=zhot_arr, split=split_arr)
        np.savez_compressed(emb_dir / f"{prefix}_global.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zglob_arr, z=zglob_arr, split=split_arr)

    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b3its_hne_label_hotspot_assignments.csv", index=False)
    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b3its_hotspot_assignments.csv", index=False)
    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b3i_hotspot_assignments.csv", index=False)

    print(f"[OK] Fixed H&E-label-constrained B3iTS complete. K={K}, labels={label_names}", flush=True)
    print(f"[OK] Embeddings written: {emb_dir}", flush=True)
    print(f"[OK] Hotspots written: {hot_dir / 'b3its_hne_label_hotspot_assignments.csv'}", flush=True)


if __name__ == "__main__":
    main()
