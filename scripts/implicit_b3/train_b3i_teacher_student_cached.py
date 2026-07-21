#!/usr/bin/env python3
"""B3i teacher-student distillation with one-time RAM caching.

This amends B3i into a true teacher-student setup:

Stage 1: multimodal teacher
  PET tumour crop + tumour mask + H&E patient embedding
  -> PET prototype encoder + H&E projection + fusion head
  -> z_teacher_multimodal and Q_teacher prototype maps

Stage 2: PET-only student
  PET tumour crop + tumour mask only
  -> z_student_PET and Q_student prototype maps

Student loss:
  L = w_emb * [1 - cos(z_student, z_teacher)]
    + w_proto * KL(Q_teacher || Q_student)
    + w_hne * InfoNCE(z_student, z_H&E)
    + prototype regularisation

Inference/export:
  Only the PET-only student is saved/exported as:
    B3iTS_hotspot.npz
    B3iTS_global.npz
    b3its_hotspot_assignments.csv

The teacher is used only during training.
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


def adjusted_rand_score_np(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Dependency-free Adjusted Rand Index for optional K stability selection."""
    a = np.asarray(labels_true).astype(np.int64)
    b = np.asarray(labels_pred).astype(np.int64)
    if a.size != b.size or a.size == 0:
        return np.nan
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    n = a.size
    tab = np.zeros((a_inv.max() + 1, b_inv.max() + 1), dtype=np.int64)
    np.add.at(tab, (a_inv, b_inv), 1)

    def comb2(x):
        x = np.asarray(x, dtype=np.float64)
        return x * (x - 1.0) / 2.0

    sum_c = comb2(tab).sum()
    sum_a = comb2(tab.sum(axis=1)).sum()
    sum_b = comb2(tab.sum(axis=0)).sum()
    total = comb2(n)
    if total == 0:
        return 1.0
    expected = sum_a * sum_b / total
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if denom == 0:
        return 1.0 if sum_c == max_idx else 0.0
    return float((sum_c - expected) / denom)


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


def extract_vectors_from_json(obj: Any) -> list[np.ndarray]:
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        items = obj.get("tiles", obj.get("records", obj.get("embeddings", [])))
        if isinstance(items, dict):
            items = list(items.values())
    else:
        items = []
    vectors = []
    for rec in items:
        if isinstance(rec, dict):
            for key in ["embedding", "features", "feature", "feat", "vector", "z"]:
                if key in rec:
                    try:
                        arr = np.asarray(rec[key], dtype=np.float32)
                        if arr.ndim == 1 and arr.size > 0:
                            vectors.append(arr)
                            break
                    except Exception:
                        pass
        elif isinstance(rec, (list, tuple)):
            arr = np.asarray(rec, dtype=np.float32)
            if arr.ndim == 1 and arr.size > 3:
                vectors.append(arr)
    return vectors


def load_hne_targets_from_json(hne_dir: Path, patient_ids: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for pid in patient_ids:
        p = find_json_embedding_path(hne_dir, pid)
        if p is None:
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            vecs = extract_vectors_from_json(obj)
            if vecs:
                dims = pd.Series([v.size for v in vecs]).value_counts()
                dim = int(dims.index[0])
                mat = np.stack([v for v in vecs if v.size == dim], axis=0)
                out[pid] = mat.mean(axis=0).astype(np.float32)
        except Exception:
            continue
    return out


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
    ap.add_argument("--prototype_counts", default="2,3,4")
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
    ap.add_argument("--diversity_weight", type=float, default=0.05)
    ap.add_argument("--sparsity_weight", type=float, default=0.02)
    ap.add_argument("--distill_embedding_weight", type=float, default=1.0)
    ap.add_argument("--distill_proto_weight", type=float, default=0.5)
    ap.add_argument("--student_hne_contrastive_weight", type=float, default=0.25)
    ap.add_argument("--teacher_fusion_weight", type=float, default=0.5)
    ap.add_argument("--selection_mode", choices=["distill", "hybrid", "ari"], default="hybrid")
    ap.add_argument("--stability_repeats", type=int, default=2)
    ap.add_argument("--ari_k_penalty", type=float, default=0.01)
    ap.add_argument("--alignment_weight", type=float, default=0.10)
    ap.add_argument("--distill_weight_for_selection", type=float, default=0.25)
    ap.add_argument("--min_active_prototype_fraction", type=float, default=0.50)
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
    proto_counts = [int(x) for x in args.prototype_counts.split(",") if x.strip()]

    fold_dir = Path(args.out_dir) / f"fold_{args.fold}"
    ckpt_dir = fold_dir / "checkpoints"
    emb_dir = fold_dir / "embeddings"
    hot_dir = fold_dir / "hotspots"
    for d in [ckpt_dir, emb_dir, hot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    manifest = read_csv_robust(args.volume_manifest_csv)
    manifest = manifest.loc[:, ~manifest.columns.duplicated()].copy()
    manifest["patient_id"] = manifest["patient_id"].astype(str).str.strip()
    manifest = manifest[manifest["status"].astype(str).eq("ok")].copy()
    manifest = manifest.drop_duplicates("patient_id", keep="first").reset_index(drop=True)

    cv = read_csv_robust(args.cv_manifest_csv)
    train_ids, val_ids, test_ids = get_fold_patients(cv, args.fold)
    all_ids = sorted((train_ids | val_ids | test_ids) & set(manifest["patient_id"]))

    hne = load_hne_targets_from_json(Path(args.hne_dir), all_ids)
    usable_ids = sorted([pid for pid in all_ids if pid in hne])
    train_list = sorted(train_ids & set(usable_ids))
    val_list = sorted(val_ids & set(usable_ids))
    test_list = sorted(test_ids & set(usable_ids))
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad split after H&E merge: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    hne_dim = int(next(iter(hne.values())).shape[0])
    row_map = manifest.set_index("patient_id", drop=False)

    print(f"[CACHE] Loading PET/SEG once into RAM for fold {args.fold}...", flush=True)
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
            h = torch.from_numpy(hne[pid].astype(np.float32)).contiguous()
            bbox = torch.tensor([z0, z1, y0, y1, x0, x1], dtype=torch.int32)

            sample_cache[pid] = {"pid": pid, "x": x, "mask": m, "hne": h, "bbox": bbox}
            cache_rows.append({
                "patient_id": pid,
                "status": "cached",
                "split": "train" if pid in train_list else "val" if pid in val_list else "test" if pid in test_list else "unused",
                "mask_voxels_resized": int(m.sum().item()),
                "pet_path": str(pet_path),
                "seg_path": str(seg_path),
            })
        except Exception as exc:
            cache_rows.append({"patient_id": pid, "status": f"failed:{type(exc).__name__}:{exc}"})

        if n % 25 == 0:
            print(f"[CACHE] {n}/{len(usable_ids)} patients processed", flush=True)

    cache_audit = pd.DataFrame(cache_rows)
    cache_audit.to_csv(fold_dir / "ram_cache_audit.csv", index=False)
    cached = set(cache_audit[cache_audit["status"].astype(str).eq("cached")]["patient_id"])
    train_list = sorted(set(train_list) & cached)
    val_list = sorted(set(val_list) & cached)
    test_list = sorted(set(test_list) & cached)
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad split after RAM cache: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    approx_gb = sum((d["x"].numel() + d["mask"].numel() + d["hne"].numel()) * 4 for d in sample_cache.values()) / 1e9
    pd.DataFrame([{
        "fold": args.fold,
        "n_manifest_ok": len(manifest),
        "n_hne_targets": len(hne),
        "n_usable_ids_before_cache": len(usable_ids),
        "n_cached": len(cached),
        "n_train": len(train_list),
        "n_val": len(val_list),
        "n_test": len(test_list),
        "fixed_shape": ",".join(map(str, fixed_shape)),
        "estimated_ram_cache_gb": round(float(approx_gb), 3),
        "teacher_epochs": args.teacher_epochs,
        "student_epochs": args.student_epochs,
        "prototype_counts": args.prototype_counts,
        "selection_mode": args.selection_mode,
        "stability_repeats": args.stability_repeats,
        "device": str(device),
    }]).to_csv(fold_dir / "data_audit_teacher_student.csv", index=False)
    print(f"[CACHE] Done. Cached={len(cached)} patients, approx RAM={approx_gb:.2f} GB", flush=True)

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
            "bbox": torch.stack([b["bbox"] for b in batch]),
        }

    train_loader = DataLoader(CachedDataset(train_list), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(CachedDataset(val_list), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    stability_loader = DataLoader(CachedDataset(val_list), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)

    class ProtoPETBackbone(nn.Module):
        def __init__(self, k: int):
            super().__init__()
            c = args.base_channels
            dim = c * 4
            self.k = k
            self.body = nn.Sequential(
                nn.Conv3d(1, c, 3, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c, 3, stride=2, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c * 2, 3, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
                nn.Conv3d(c * 2, c * 2, 3, stride=2, padding=1), nn.InstanceNorm3d(c * 2), nn.GELU(),
                nn.Conv3d(c * 2, c * 4, 3, padding=1), nn.InstanceNorm3d(c * 4), nn.GELU(),
            )
            self.proto = nn.Conv3d(dim, k, 1)
            self.pet_proj = nn.Sequential(nn.Linear(dim, args.projection_dim), nn.LayerNorm(args.projection_dim))

        def forward(self, x, mask):
            f = self.body(x)
            md = F.interpolate(mask, size=f.shape[-3:], mode="nearest")
            q = torch.softmax(self.proto(f) / args.temperature, dim=1) * md
            mass = q.flatten(2).sum(-1).clamp_min(1e-6)
            f_flat = f.flatten(2)
            q_flat = q.flatten(2)
            proto_emb = torch.einsum("bkn,bcn->bkc", q_flat, f_flat) / mass[..., None]
            global_emb = (f * md).flatten(2).sum(-1) / md.flatten(2).sum(-1).clamp_min(1e-6)
            mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
            hot = (proto_emb * mass_norm[..., None]).sum(1)
            z_hot = F.normalize(self.pet_proj(hot), dim=-1)
            z_global = F.normalize(self.pet_proj(global_emb), dim=-1)
            return {"z_hot": z_hot, "z_global": z_global, "q": q, "mass": mass, "mask_down": md}

    class Teacher(nn.Module):
        def __init__(self, k: int):
            super().__init__()
            self.pet = ProtoPETBackbone(k)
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
        def __init__(self, k: int):
            super().__init__()
            self.pet = ProtoPETBackbone(k)

        def forward(self, x, mask):
            po = self.pet(x, mask)
            return {"z_student": po["z_hot"], "z_global": po["z_global"], "q": po["q"], "mass": po["mass"], "mask_down": po["mask_down"]}

    def info_nce(a, b):
        if a.shape[0] < 2:
            return None
        logits = a @ b.T / args.temperature
        target = torch.arange(a.shape[0], device=a.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))

    def proto_regularisers(mass):
        p = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
        uniform = torch.full_like(p, 1.0 / p.shape[1])
        div = F.mse_loss(p.mean(0), uniform.mean(0))
        entropy = -(p * p.clamp_min(1e-8).log()).sum(1).mean()
        return div, entropy

    def proto_kl(q_teacher, q_student, mask_down):
        eps = 1e-8
        qt = q_teacher / q_teacher.sum(1, keepdim=True).clamp_min(eps)
        qs_log = torch.log(q_student / q_student.sum(1, keepdim=True).clamp_min(eps) + eps)
        # average over active tumour feature-grid positions
        active = (mask_down > 0).float()
        kl = (qt * (torch.log(qt + eps) - qs_log)).sum(1, keepdim=True)
        return (kl * active).sum() / active.sum().clamp_min(1.0)

    def teacher_epoch(model, loader, opt=None):
        train = opt is not None
        model.train(train)
        vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                x, m, h = b["x"].to(device), b["mask"].to(device), b["hne"].to(device)
                out = model(x, m, h)
                loss_ph = info_nce(out["z_hot"], out["z_hne"])
                loss_fh = info_nce(out["z_teacher"], out["z_hne"])
                if loss_ph is None:
                    continue
                div, ent = proto_regularisers(out["mass"])
                loss = loss_ph + args.teacher_fusion_weight * loss_fh + args.diversity_weight * div + args.sparsity_weight * ent
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                vals.append([float(loss.detach().cpu()), float(loss_ph.detach().cpu()), float(loss_fh.detach().cpu()), float(div.detach().cpu()), float(ent.detach().cpu())])
        if not vals:
            return {"loss": np.nan, "pet_hne": np.nan, "teacher_hne": np.nan, "div": np.nan, "entropy": np.nan}
        arr = np.asarray(vals)
        return {"loss": float(arr[:,0].mean()), "pet_hne": float(arr[:,1].mean()), "teacher_hne": float(arr[:,2].mean()), "div": float(arr[:,3].mean()), "entropy": float(arr[:,4].mean())}

    def student_epoch(student, teacher, loader, opt=None):
        train = opt is not None
        student.train(train)
        teacher.eval()
        vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                x, m, h = b["x"].to(device), b["mask"].to(device), b["hne"].to(device)
                with torch.no_grad():
                    to = teacher(x, m, h)
                so = student(x, m)
                emb_loss = (1.0 - (so["z_student"] * to["z_teacher"]).sum(dim=1)).mean()
                pk_loss = proto_kl(to["q"].detach(), so["q"], so["mask_down"])
                hne_loss = info_nce(so["z_student"], to["z_hne"].detach())
                if hne_loss is None:
                    hne_loss = torch.tensor(0.0, device=device)
                div, ent = proto_regularisers(so["mass"])
                loss = (
                    args.distill_embedding_weight * emb_loss
                    + args.distill_proto_weight * pk_loss
                    + args.student_hne_contrastive_weight * hne_loss
                    + args.diversity_weight * div
                    + args.sparsity_weight * ent
                )
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                vals.append([float(loss.detach().cpu()), float(emb_loss.detach().cpu()), float(pk_loss.detach().cpu()), float(hne_loss.detach().cpu()), float(div.detach().cpu()), float(ent.detach().cpu())])
        if not vals:
            return {"loss": np.nan, "emb": np.nan, "proto": np.nan, "hne": np.nan, "div": np.nan, "entropy": np.nan}
        arr = np.asarray(vals)
        return {"loss": float(arr[:,0].mean()), "emb": float(arr[:,1].mean()), "proto": float(arr[:,2].mean()), "hne": float(arr[:,3].mean()), "div": float(arr[:,4].mean()), "entropy": float(arr[:,5].mean())}

    def collect_student_assignments(student, loader, k):
        student.eval()
        assignments = {}
        active_fracs = []
        with torch.no_grad():
            for b in loader:
                pid = b["pid"][0]
                so = student(b["x"].to(device), b["mask"].to(device))
                q = so["q"][0].detach().cpu().numpy()
                active = q.sum(axis=0) > 1e-6
                if not np.any(active):
                    continue
                labels = q.argmax(axis=0)[active].astype(np.int16)
                assignments[pid] = labels
                active_fracs.append(np.unique(labels).size / float(k))
        return assignments, float(np.mean(active_fracs)) if active_fracs else np.nan

    selection_rows = []
    stability_rows = []
    best_by_k: dict[int, dict[str, Any]] = {}

    for K in proto_counts:
        repeat_student_states = []
        repeat_teacher_states = []
        repeat_assignments = []
        repeat_active_fracs = []
        repeat_val_distill = []
        repeat_teacher_align = []

        for rep in range(args.stability_repeats):
            rep_seed = args.seed + 1000 * K + rep
            set_all_seeds(rep_seed)

            teacher = Teacher(K).to(device)
            opt_t = torch.optim.AdamW(teacher.parameters(), lr=args.lr, weight_decay=1e-4)
            best_teacher_state = None
            best_teacher_align = float("inf")

            for epoch in range(1, args.teacher_epochs + 1):
                tr = teacher_epoch(teacher, train_loader, opt_t)
                va = teacher_epoch(teacher, val_loader, None)
                align = float(va["teacher_hne"])
                if np.isfinite(align) and align < best_teacher_align:
                    best_teacher_align = align
                    best_teacher_state = {kk: vv.detach().cpu() for kk, vv in teacher.state_dict().items()}
                if epoch == 1 or epoch == args.teacher_epochs or epoch % args.print_every == 0:
                    print(f"[fold {args.fold} | K={K} rep={rep+1}] TEACH epoch {epoch}/{args.teacher_epochs} loss={tr['loss']:.4f} val_teacher_hne={va['teacher_hne']:.4f}", flush=True)

            if best_teacher_state is None:
                continue
            teacher.load_state_dict({kk: vv.to(device) for kk, vv in best_teacher_state.items()})
            teacher.eval()

            student = Student(K).to(device)
            opt_s = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
            best_student_state = None
            best_distill = float("inf")

            for epoch in range(1, args.student_epochs + 1):
                tr = student_epoch(student, teacher, train_loader, opt_s)
                va = student_epoch(student, teacher, val_loader, None)
                distill_val = float(va["loss"])
                if np.isfinite(distill_val) and distill_val < best_distill:
                    best_distill = distill_val
                    best_student_state = {kk: vv.detach().cpu() for kk, vv in student.state_dict().items()}
                if epoch == 1 or epoch == args.student_epochs or epoch % args.print_every == 0:
                    print(f"[fold {args.fold} | K={K} rep={rep+1}] STUD epoch {epoch}/{args.student_epochs} loss={tr['loss']:.4f} val_distill={va['loss']:.4f} emb={va['emb']:.4f} proto={va['proto']:.4f}", flush=True)

            if best_student_state is None:
                continue
            student.load_state_dict({kk: vv.to(device) for kk, vv in best_student_state.items()})
            assn, active_frac = collect_student_assignments(student, stability_loader, K)

            repeat_teacher_states.append(best_teacher_state)
            repeat_student_states.append(best_student_state)
            repeat_assignments.append(assn)
            repeat_active_fracs.append(active_frac)
            repeat_val_distill.append(best_distill)
            repeat_teacher_align.append(best_teacher_align)

            torch.save({"state_dict": best_teacher_state, "k": K, "repeat": rep, "seed": rep_seed, "args": vars(args), "hne_dim": hne_dim}, ckpt_dir / f"teacher_K{K}_rep{rep}.pt")
            torch.save({"state_dict": best_student_state, "k": K, "repeat": rep, "seed": rep_seed, "args": vars(args), "hne_dim": hne_dim}, ckpt_dir / f"student_K{K}_rep{rep}.pt")

        pair_aris = []
        for a in range(len(repeat_assignments)):
            for b in range(a + 1, len(repeat_assignments)):
                common = sorted(set(repeat_assignments[a]) & set(repeat_assignments[b]))
                for pid in common:
                    ari = adjusted_rand_score_np(repeat_assignments[a][pid], repeat_assignments[b][pid])
                    pair_aris.append(ari)
                    stability_rows.append({"k": K, "repeat_a": a, "repeat_b": b, "patient_id": pid, "ari": ari})

        mean_ari = float(np.nanmean(pair_aris)) if pair_aris else np.nan
        std_ari = float(np.nanstd(pair_aris, ddof=1)) if len(pair_aris) > 1 else 0.0 if pair_aris else np.nan
        mean_active = float(np.nanmean(repeat_active_fracs)) if repeat_active_fracs else np.nan
        mean_distill = float(np.nanmean(repeat_val_distill)) if repeat_val_distill else np.nan
        mean_teacher_align = float(np.nanmean(repeat_teacher_align)) if repeat_teacher_align else np.nan

        collapse_penalty = 0.0
        if np.isfinite(mean_active) and mean_active < args.min_active_prototype_fraction:
            collapse_penalty = args.min_active_prototype_fraction - mean_active

        if args.selection_mode == "ari":
            selection_score = mean_ari * mean_active - args.ari_k_penalty * K - collapse_penalty
        elif args.selection_mode == "distill":
            selection_score = -mean_distill - args.ari_k_penalty * K - collapse_penalty
        else:
            selection_score = (
                mean_ari * mean_active
                - args.alignment_weight * mean_teacher_align
                - args.distill_weight_for_selection * mean_distill
                - args.ari_k_penalty * K
                - collapse_penalty
            )

        best_rep = int(np.nanargmin(repeat_val_distill)) if repeat_val_distill else -1
        best_by_k[K] = {
            "student_state": repeat_student_states[best_rep] if best_rep >= 0 else None,
            "teacher_state": repeat_teacher_states[best_rep] if best_rep >= 0 else None,
            "best_repeat": best_rep,
            "selection_score": selection_score,
        }

        selection_rows.append({
            "k": K,
            "selection_mode": args.selection_mode,
            "stability_repeats": args.stability_repeats,
            "mean_student_pairwise_ari": mean_ari,
            "std_student_pairwise_ari": std_ari,
            "n_pairwise_patient_ari": int(len(pair_aris)),
            "mean_active_prototype_fraction": mean_active,
            "mean_student_validation_distill_loss": mean_distill,
            "mean_teacher_validation_alignment_loss": mean_teacher_align,
            "collapse_penalty": collapse_penalty,
            "ari_k_penalty": args.ari_k_penalty,
            "alignment_weight": args.alignment_weight,
            "distill_weight_for_selection": args.distill_weight_for_selection,
            "selection_score_higher_is_better": selection_score,
            "best_repeat": best_rep,
        })
        print(f"[K={K}] ARI={mean_ari:.4f} active={mean_active:.3f} distill={mean_distill:.4f} teacher_align={mean_teacher_align:.4f} score={selection_score:.4f}", flush=True)

    selection_df = pd.DataFrame(selection_rows)
    stability_df = pd.DataFrame(stability_rows)
    selection_df.to_csv(fold_dir / "model_selection_teacher_student.csv", index=False)
    selection_df.to_csv(fold_dir / "model_selection.csv", index=False)
    stability_df.to_csv(fold_dir / "student_ari_stability_details.csv", index=False)

    if selection_df.empty:
        raise SystemExit("[FAIL] No teacher-student model selection rows.")

    selected = selection_df.sort_values("selection_score_higher_is_better", ascending=False).iloc[0]
    selected_k = int(selected["k"])
    selected_student_state = best_by_k[selected_k]["student_state"]
    selected_teacher_state = best_by_k[selected_k]["teacher_state"]
    if selected_student_state is None:
        raise SystemExit("[FAIL] Selected K has no student state.")

    torch.save(
        {
            "state_dict": selected_student_state,
            "teacher_state_dict": selected_teacher_state,
            "k": selected_k,
            "selection_row": selected.to_dict(),
            "args": vars(args),
            "hne_dim": hne_dim,
            "model_type": "B3i_teacher_student_pet_only_student",
        },
        ckpt_dir / "best_model.pt",
    )
    torch.save(
        {
            "state_dict": selected_student_state,
            "k": selected_k,
            "selection_row": selected.to_dict(),
            "args": vars(args),
            "hne_dim": hne_dim,
            "model_type": "B3i_teacher_student_pet_only_student",
        },
        ckpt_dir / "best_student_model.pt",
    )
    print(f"[OK] selected K={selected_k} for teacher-student B3i fold {args.fold}", flush=True)

    # Export PET-only student embeddings and painted hotspot assignment summaries.
    student = Student(selected_k).to(device)
    student.load_state_dict({k: v.to(device) for k, v in selected_student_state.items()})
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
            for proto_id in range(q.shape[0]):
                w = q[proto_id]
                if w.sum() <= 0:
                    continue
                zz, yy, xx = np.indices(w.shape)
                hotspot_rows.append({
                    "patient_id": pid,
                    "fold": args.fold,
                    "split": split_map.get(pid, "unknown"),
                    "method": "B3iTS_hotspot",
                    "prototype_id": proto_id,
                    "prototype_mass": float(mass[proto_id]),
                    "centroid_z_resized": round(float((zz * w).sum() / w.sum()), 3),
                    "centroid_y_resized": round(float((yy * w).sum() / w.sum()), 3),
                    "centroid_x_resized": round(float((xx * w).sum() / w.sum()), 3),
                    "selected_K": selected_k,
                    "selected_by": args.selection_mode,
                    "selected_K_student_mean_ari": float(selected["mean_student_pairwise_ari"]),
                    "selected_K_active_fraction": float(selected["mean_active_prototype_fraction"]),
                })

    pids_arr = np.asarray(pids)
    split_arr = np.asarray(splits)
    zhot_arr = np.stack(zhot).astype(np.float32)
    zglob_arr = np.stack(zglob).astype(np.float32)

    # Names for benchmark compatibility.
    np.savez_compressed(emb_dir / "B3iTS_hotspot.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zhot_arr, z=zhot_arr, split=split_arr)
    np.savez_compressed(emb_dir / "B3iTS_global.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zglob_arr, z=zglob_arr, split=split_arr)

    # Aliases so existing B3i commands can be re-used if desired.
    np.savez_compressed(emb_dir / "B3i_hotspot.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zhot_arr, z=zhot_arr, split=split_arr)
    np.savez_compressed(emb_dir / "B3i_global.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zglob_arr, z=zglob_arr, split=split_arr)

    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b3its_hotspot_assignments.csv", index=False)
    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b3i_hotspot_assignments.csv", index=False)

    print(f"[OK] PET-only student embeddings written: {emb_dir}", flush=True)
    print(f"[OK] PET-only student hotspots written: {hot_dir / 'b3its_hotspot_assignments.csv'}", flush=True)


if __name__ == "__main__":
    main()
