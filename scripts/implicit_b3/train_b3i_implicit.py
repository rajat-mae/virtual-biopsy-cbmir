#!/usr/bin/env python3
"""Train B3-Implicit with robust manifest row handling.

Patch v1.3.1 fixes:
  TypeError: expected str, bytes or os.PathLike object, not Series

Cause:
  The dataset row lookup was returning a DataFrame/Series-like multirow object
  for a patient instead of a single scalar row. This can happen when a patient
  appears more than once in the volume manifest or when boolean lookup is used
  without .iloc[0]. The patched dataset deduplicates patient IDs, stores one row
  per patient, and extracts scalar pet_path/seg_path safely.

Outputs:
  <out_dir>/fold_<fold>/checkpoints/best_model.pt
  <out_dir>/fold_<fold>/embeddings/B3i_hotspot.npz
  <out_dir>/fold_<fold>/embeddings/B3i_global.npz
  <out_dir>/fold_<fold>/hotspots/b3i_hotspot_assignments.csv
  <out_dir>/fold_<fold>/data_audit.csv
  <out_dir>/fold_<fold>/model_selection.csv
"""
from __future__ import annotations

import argparse, json, random, re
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
    raise last if last else RuntimeError(f"Could not read {path}")


def numeric_key(value: Any) -> str:
    m = re.findall(r"\d+", str(value))
    if not m:
        return ""
    return str(int(m[-1])) if m[-1].strip("0") else "0"


def scalar(value: Any) -> Any:
    """Return a scalar even if pandas gives a Series/list/ndarray."""
    if isinstance(value, pd.Series):
        if value.empty:
            return ""
        return value.iloc[0]
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            return ""
        return value[0]
    return value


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
    y = (x - med) / scale
    return np.clip(y, -5, 8).astype(np.float32)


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
        s = cv["split"].astype(str).str.lower()
        f = cv["fold"].astype(int) == int(fold)
        train = set(cv[f & s.isin(["train", "training"])][pid_col])
        val = set(cv[f & s.isin(["val", "valid", "validation"])][pid_col])
        test = set(cv[f & s.isin(["test", "heldout", "held_out", "held-out"])][pid_col])
        if not val:
            val = set(test)
        return train, val, test
    test = set(cv[cv["fold"].astype(int) == int(fold)][pid_col])
    allp = set(cv[pid_col])
    return allp - test, test, test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--volume_manifest_csv", required=True)
    ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--prototype_counts", default="2,3,4,5,6")
    ap.add_argument("--fixed_shape", default="64,64,64")
    ap.add_argument("--bbox_margin", type=int, default=4)
    ap.add_argument("--mask_axis_order", choices=["zyx", "xyz"], default="zyx")
    ap.add_argument("--tumour_label", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=16)
    ap.add_argument("--projection_dim", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--diversity_weight", type=float, default=0.05)
    ap.add_argument("--sparsity_weight", type=float, default=0.02)
    ap.add_argument("--model_selection_penalty", type=float, default=0.015)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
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

    # Critical fix: one usable row per patient. Keep first, audit the rest.
    dup_rows = manifest[manifest["patient_id"].duplicated(keep=False)].copy()
    manifest = manifest.drop_duplicates("patient_id", keep="first").reset_index(drop=True)

    cv = read_csv_robust(args.cv_manifest_csv)
    train_ids, val_ids, test_ids = get_fold_patients(cv, args.fold)
    all_ids = sorted((train_ids | val_ids | test_ids) & set(manifest["patient_id"]))

    hne = load_hne_targets_from_json(Path(args.hne_dir), all_ids)
    usable = sorted([pid for pid in all_ids if pid in hne])
    if len(usable) < 4:
        raise SystemExit(f"[FAIL] Too few patients with H&E targets after merge: {len(usable)}")

    train_list = sorted(train_ids & set(usable))
    val_list = sorted(val_ids & set(usable))
    test_list = sorted(test_ids & set(usable))
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad fold split after H&E merge: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    hne_dim = int(next(iter(hne.values())).shape[0])

    audit = {
        "n_manifest_status_ok_after_dedup": len(manifest),
        "n_duplicate_manifest_rows_removed": int(len(dup_rows) - dup_rows["patient_id"].nunique()) if not dup_rows.empty else 0,
        "n_cv_ids": len(all_ids),
        "n_hne_targets": len(hne),
        "n_usable_ids": len(usable),
        "n_train": len(train_list),
        "n_val": len(val_list),
        "n_test": len(test_list),
    }
    pd.DataFrame([audit]).to_csv(fold_dir / "data_audit.csv", index=False)
    if not dup_rows.empty:
        dup_rows.to_csv(fold_dir / "duplicate_volume_manifest_rows_removed.csv", index=False)

    row_map = manifest.set_index("patient_id", drop=False)

    class VolumeDataset(Dataset):
        def __init__(self, ids):
            self.ids = [str(x).strip() for x in ids if str(x).strip() in row_map.index]
        def __len__(self): return len(self.ids)
        def __getitem__(self, idx):
            pid = self.ids[idx]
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
            msk_c = (seg[sl] == args.tumour_label).astype(np.float32)
            pet_c = standardize_pet(pet_c, msk_c)

            if args.mask_axis_order == "xyz":
                pet_c = np.transpose(pet_c, (2, 1, 0))
                msk_c = np.transpose(msk_c, (2, 1, 0))

            x = torch.from_numpy(pet_c[None, None]).float()
            m = torch.from_numpy(msk_c[None, None]).float()
            x = F.interpolate(x, size=fixed_shape, mode="trilinear", align_corners=False)[0]
            m = F.interpolate(m, size=fixed_shape, mode="nearest")[0]
            h = torch.from_numpy(hne[pid].astype(np.float32))
            return {"pid": pid, "x": x, "mask": m, "hne": h, "bbox": torch.tensor([z0, z1, y0, y1, x0, x1])}

    def collate(batch):
        return {
            "pid": [b["pid"] for b in batch],
            "x": torch.stack([b["x"] for b in batch]),
            "mask": torch.stack([b["mask"] for b in batch]),
            "hne": torch.stack([b["hne"] for b in batch]),
            "bbox": torch.stack([b["bbox"] for b in batch]),
        }

    train_loader = DataLoader(VolumeDataset(train_list), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(VolumeDataset(val_list), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)

    class Encoder(nn.Module):
        def __init__(self, k: int):
            super().__init__()
            c = args.base_channels
            self.body = nn.Sequential(
                nn.Conv3d(1, c, 3, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c, 3, stride=2, padding=1), nn.InstanceNorm3d(c), nn.GELU(),
                nn.Conv3d(c, c*2, 3, padding=1), nn.InstanceNorm3d(c*2), nn.GELU(),
                nn.Conv3d(c*2, c*2, 3, stride=2, padding=1), nn.InstanceNorm3d(c*2), nn.GELU(),
                nn.Conv3d(c*2, c*4, 3, padding=1), nn.InstanceNorm3d(c*4), nn.GELU(),
            )
            dim = c * 4
            self.proto = nn.Conv3d(dim, k, 1)
            self.pet_proj = nn.Sequential(nn.Linear(dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
            self.hne_proj = nn.Sequential(nn.Linear(hne_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
        def forward(self, x, mask, hne=None):
            f = self.body(x)
            md = F.interpolate(mask, size=f.shape[-3:], mode="nearest")
            logits = self.proto(f)
            q = torch.softmax(logits / args.temperature, dim=1) * md
            mass = q.flatten(2).sum(-1).clamp_min(1e-6)
            f_flat = f.flatten(2)
            q_flat = q.flatten(2)
            proto_emb = torch.einsum("bkn,bcn->bkc", q_flat, f_flat) / mass[..., None]
            global_emb = (f * md).flatten(2).sum(-1) / md.flatten(2).sum(-1).clamp_min(1e-6)
            mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
            hot = (proto_emb * mass_norm[..., None]).sum(1)
            z_pet = F.normalize(self.pet_proj(hot), dim=-1)
            z_global = F.normalize(self.pet_proj(global_emb), dim=-1)
            z_hne = F.normalize(self.hne_proj(hne), dim=-1) if hne is not None else None
            return {"z_pet": z_pet, "z_global": z_global, "z_hne": z_hne, "q": q, "mass": mass}

    def info_nce(a, b):
        logits = a @ b.T / args.temperature
        target = torch.arange(a.shape[0], device=a.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))

    def regularisers(out):
        mass = out["mass"]
        p = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
        uniform = torch.full_like(p, 1.0 / p.shape[1])
        div = F.mse_loss(p.mean(0), uniform.mean(0))
        entropy = -(p * p.clamp_min(1e-8).log()).sum(1).mean()
        return div, entropy

    def run_epoch(model, loader, opt=None):
        train = opt is not None
        model.train(train)
        vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                x = b["x"].to(device); m = b["mask"].to(device); h = b["hne"].to(device)
                out = model(x, m, h)
                loss_align = info_nce(out["z_pet"], out["z_hne"])
                div, ent = regularisers(out)
                loss = loss_align + args.diversity_weight * div + args.sparsity_weight * ent
                if train:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                vals.append([float(loss.detach().cpu()), float(loss_align.detach().cpu()), float(div.detach().cpu()), float(ent.detach().cpu())])
        arr = np.asarray(vals, dtype=float)
        return {"loss": float(arr[:, 0].mean()), "align": float(arr[:, 1].mean()), "div": float(arr[:, 2].mean()), "entropy": float(arr[:, 3].mean())}

    selection_rows = []
    best = None
    for k in proto_counts:
        model = Encoder(k).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        best_val = float("inf")
        best_state = None
        for epoch in range(1, args.epochs + 1):
            tr = run_epoch(model, train_loader, opt)
            va = run_epoch(model, val_loader, None)
            score = float(va["align"]) + args.model_selection_penalty * k
            if score < best_val:
                best_val = score
                best_state = {kk: vv.detach().cpu() for kk, vv in model.state_dict().items()}
            if epoch == 1 or epoch == args.epochs or epoch % max(1, args.epochs // 5) == 0:
                print(f"[K={k}] epoch {epoch}/{args.epochs} train={tr['loss']:.4f} val_align={va['align']:.4f} score={score:.4f}")
        selection_rows.append({"k": k, "best_selection_score": best_val})
        torch.save({"state_dict": best_state, "k": k, "args": vars(args), "hne_dim": hne_dim}, ckpt_dir / f"model_K{k}.pt")
        if best is None or best_val < best["score"]:
            best = {"k": k, "score": best_val, "state": best_state}

    pd.DataFrame(selection_rows).to_csv(fold_dir / "model_selection.csv", index=False)
    torch.save({"state_dict": best["state"], "k": best["k"], "args": vars(args), "hne_dim": hne_dim}, ckpt_dir / "best_model.pt")
    print(f"[OK] selected K={best['k']} for fold {args.fold}")

    model = Encoder(int(best["k"])).to(device)
    model.load_state_dict({k: v.to(device) for k, v in best["state"].items()})
    model.eval()

    split_map = {pid: "train" for pid in train_list}
    split_map.update({pid: "val" for pid in val_list})
    split_map.update({pid: "test" for pid in test_list})
    all_export_ids = sorted(set(train_list) | set(val_list) | set(test_list))
    export_loader = DataLoader(VolumeDataset(all_export_ids), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)

    pids, zhot, zglob, splits = [], [], [], []
    hotspot_rows = []
    with torch.no_grad():
        for b in export_loader:
            pid = b["pid"][0]
            x = b["x"].to(device); m = b["mask"].to(device); h = b["hne"].to(device)
            out = model(x, m, h)
            pids.append(pid)
            zhot.append(out["z_pet"][0].cpu().numpy())
            zglob.append(out["z_global"][0].cpu().numpy())
            splits.append(split_map.get(pid, "unknown"))
            q = out["q"][0].cpu().numpy()
            mass = out["mass"][0].cpu().numpy()
            for proto_id in range(q.shape[0]):
                weights = q[proto_id]
                if weights.sum() <= 0:
                    continue
                zz, yy, xx = np.indices(weights.shape)
                hotspot_rows.append({
                    "patient_id": pid,
                    "fold": args.fold,
                    "split": split_map.get(pid, "unknown"),
                    "method": "B3i_hotspot",
                    "prototype_id": proto_id,
                    "prototype_mass": float(mass[proto_id]),
                    "centroid_z_resized": round(float((zz * weights).sum() / weights.sum()), 3),
                    "centroid_y_resized": round(float((yy * weights).sum() / weights.sum()), 3),
                    "centroid_x_resized": round(float((xx * weights).sum() / weights.sum()), 3),
                    "selected_K": int(best["k"]),
                })

    pids_arr = np.asarray(pids)
    zhot_arr = np.stack(zhot).astype(np.float32)
    zglob_arr = np.stack(zglob).astype(np.float32)
    split_arr = np.asarray(splits)

    np.savez_compressed(emb_dir / "B3i_hotspot.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zhot_arr, z=zhot_arr, split=split_arr)
    np.savez_compressed(emb_dir / "B3i_global.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zglob_arr, z=zglob_arr, split=split_arr)
    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b3i_hotspot_assignments.csv", index=False)

    print(f"[OK] embeddings written: {emb_dir}")
    print(f"[OK] hotspots written: {hot_dir / 'b3i_hotspot_assignments.csv'}")


if __name__ == "__main__":
    main()
