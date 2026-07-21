#!/usr/bin/env python3
"""B2-style unsupervised DINO PET hotspot training.

This branch uses cached DINOv2 PET token features and H&E patch embeddings, but
does not use H&E phenotype labels or OT pseudo-voxel labels.

Training objective:
  PET token prototypes -> PET hotspot embedding
  H&E patch mean       -> H&E patient embedding
  optimise PET-H&E InfoNCE + prototype balance/sharpness/decorrelation.

Outputs:
  results/<study>/internal_cv_b2_dino_unsup/fold_*/embeddings/B2_DINO_UNSUP_hotspot.npz
  results/<study>/internal_cv_b2_dino_unsup/fold_*/embeddings/B2_DINO_UNSUP_global.npz
  results/<study>/internal_cv_b2_dino_unsup/fold_*/hotspots/b2_dino_unsup_hotspot_assignments.csv
"""

from __future__ import annotations
import argparse, json, random, re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ID_COLS = ["patient_id", "pid", "Patient_ID", "PatientID", "case_id"]
EMBED_KEYS = ["embedding", "features", "feature", "feat", "vector", "z"]

def read_csv_robust(path: str | Path) -> pd.DataFrame:
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path)

def numeric_key(x: Any) -> str:
    m = re.findall(r"\d+", str(x))
    return str(int(m[-1])) if m else ""

def canon_id(x: Any) -> str:
    k = numeric_key(x)
    return "N" + k if k else "S" + str(x).strip().lower()

def first_col(df: pd.DataFrame, names: list[str]) -> str | None:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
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
            v = obj[key]
            if isinstance(v, dict):
                return list(v.values())
            if isinstance(v, list):
                return v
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

def load_hne_unsupervised(hne_dir: Path, patient_ids: list[str], max_hne_patches: int):
    out, audit = {}, []
    rng = np.random.default_rng(0)
    for pid in patient_ids:
        p = find_json_embedding_path(hne_dir, pid)
        row = {"patient_id": pid, "json_path": str(p) if p else "", "status": ""}
        if p is None:
            row["status"] = "missing_json"; audit.append(row); continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            vecs = [v for rec in json_records(obj) if (v := extract_embedding(rec)) is not None]
            if not vecs:
                row["status"] = "missing_patch_embeddings"; audit.append(row); continue
            dim = int(pd.Series([v.size for v in vecs]).value_counts().index[0])
            mat = np.stack([v for v in vecs if v.size == dim], axis=0).astype(np.float32)
            if mat.shape[0] > max_hne_patches:
                idx = rng.choice(np.arange(mat.shape[0]), size=max_hne_patches, replace=False)
                mat = mat[idx]
            out[pid] = {"hne_mean": mat.mean(axis=0).astype(np.float32), "hne_patches": mat.astype(np.float32)}
            row.update({"status": "ok", "n_patches_used": int(mat.shape[0]), "embedding_dim": dim})
            audit.append(row)
        except Exception as exc:
            row["status"] = f"failed:{type(exc).__name__}:{exc}"; audit.append(row)
    return out, pd.DataFrame(audit)

def get_fold_patients(cv: pd.DataFrame, fold: int):
    pid_col = first_col(cv, ID_COLS)
    if pid_col is None:
        raise SystemExit(f"[FAIL] No patient ID column in CV manifest: {list(cv.columns)}")
    cv = cv.copy()
    cv[pid_col] = cv[pid_col].astype(str).str.strip()
    cv["fold"] = pd.to_numeric(cv["fold"], errors="coerce").astype(int)
    f = cv["fold"].eq(int(fold))
    if "split" in cv.columns:
        s = cv["split"].astype(str).str.lower()
        train = set(cv[f & s.isin(["train", "training"])][pid_col])
        val = set(cv[f & s.isin(["val", "valid", "validation"])][pid_col])
        test = set(cv[f & s.isin(["test", "heldout", "held_out", "held-out"])][pid_col])
        if not val:
            val = set(test)
        return train, val, test
    test = set(cv[f][pid_col]); all_ids = set(cv[pid_col])
    return all_ids - test, test, test

def set_all_seeds(seed: int):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature_manifest_csv", required=True)
    ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--n_prototypes", type=int, default=3)
    ap.add_argument("--max_hne_patches", type=int, default=128)
    ap.add_argument("--max_pet_tokens", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--projection_dim", type=int, default=128)
    ap.add_argument("--pet_hidden_dim", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--xmodal_weight", type=float, default=1.0)
    ap.add_argument("--balance_weight", type=float, default=1.0)
    ap.add_argument("--sharpness_weight", type=float, default=0.05)
    ap.add_argument("--decorrelation_weight", type=float, default=0.05)
    ap.add_argument("--prototype_separation_weight", type=float, default=0.05)
    ap.add_argument("--active_token_dropout", type=float, default=0.10)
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
    K = int(args.n_prototypes)

    fold_dir = Path(args.out_dir) / f"fold_{args.fold}"
    ckpt_dir = fold_dir / "checkpoints"; emb_dir = fold_dir / "embeddings"; hot_dir = fold_dir / "hotspots"
    for d in [ckpt_dir, emb_dir, hot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    fmap = read_csv_robust(args.feature_manifest_csv)
    fmap["patient_id"] = fmap["patient_id"].astype(str).str.strip()
    fmap = fmap[fmap["status"].astype(str).eq("ok")].drop_duplicates("patient_id", keep="first")
    fmap["__canon"] = fmap["patient_id"].map(canon_id)

    cv = read_csv_robust(args.cv_manifest_csv)
    train_ids, val_ids, test_ids = get_fold_patients(cv, args.fold)

    cv_all = sorted(train_ids | val_ids | test_ids)
    cv_canon_to_pid = {canon_id(pid): pid for pid in cv_all}
    fmap_canon_to_pid = dict(zip(fmap["__canon"], fmap["patient_id"]))
    common_canons = sorted(set(cv_canon_to_pid) & set(fmap_canon_to_pid))
    all_ids = [cv_canon_to_pid[c] for c in common_canons]
    cvpid_to_featurepid = {cv_canon_to_pid[c]: fmap_canon_to_pid[c] for c in common_canons}

    hne_data, hne_audit = load_hne_unsupervised(Path(args.hne_dir), all_ids, args.max_hne_patches)
    hne_audit.to_csv(fold_dir / "hne_json_unsupervised_audit.csv", index=False)

    usable_ids = sorted([pid for pid in all_ids if pid in hne_data])
    train_list = sorted(set(train_ids) & set(usable_ids))
    val_list = sorted(set(val_ids) & set(usable_ids))
    test_list = sorted(set(test_ids) & set(usable_ids))
    row_map = fmap.set_index("patient_id", drop=False)

    print(f"[CACHE] Loading cached DINO PET features for B2-DINO unsupervised fold {args.fold}", flush=True)
    sample_cache, cache_rows, feature_dim = {}, [], None
    rng = np.random.default_rng(args.seed)
    for pid in usable_ids:
        try:
            feature_pid = cvpid_to_featurepid.get(pid, pid)
            r = row_map.loc[feature_pid]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            npz_path = Path(str(r["feature_npz"]))
            z = np.load(npz_path, allow_pickle=True)
            patch = z["patch_tokens"].astype(np.float32)
            active = z["active_mask"].astype(bool) if "active_mask" in z.files else np.ones(patch.shape[:2], dtype=bool)
            tokens = patch.reshape(-1, patch.shape[-1])
            active_flat = active.reshape(-1).astype(np.float32)
            if active_flat.sum() < 1:
                active_flat[:] = 1.0
            active_idx = np.where(active_flat > 0)[0]
            if active_idx.size > args.max_pet_tokens:
                keep = np.sort(rng.choice(active_idx, size=args.max_pet_tokens, replace=False))
                tokens = tokens[keep]; active_flat = active_flat[keep]
            if feature_dim is None:
                feature_dim = int(tokens.shape[-1])
            hd = hne_data[pid]
            sample_cache[pid] = {
                "pid": pid,
                "tokens": torch.from_numpy(tokens).float(),
                "active": torch.from_numpy(active_flat).float(),
                "hne": torch.from_numpy(hd["hne_mean"]).float(),
                "hne_patches": torch.from_numpy(hd["hne_patches"]).float(),
                "feature_npz": str(npz_path),
            }
            cache_rows.append({
                "patient_id": pid, "feature_patient_id": feature_pid, "status": "cached",
                "split": "train" if pid in train_list else "val" if pid in val_list else "test" if pid in test_list else "unused",
                "n_tokens": int(tokens.shape[0]), "n_active_tokens": int(active_flat.sum()),
                "feature_dim": int(tokens.shape[-1]), "feature_npz": str(npz_path),
            })
        except Exception as exc:
            cache_rows.append({"patient_id": pid, "status": f"failed:{type(exc).__name__}:{exc}"})

    cache_df = pd.DataFrame(cache_rows)
    cache_df.to_csv(fold_dir / "dinov2_unsup_feature_cache_audit.csv", index=False)
    cached = set(cache_df[cache_df["status"].eq("cached")]["patient_id"]) if not cache_df.empty else set()
    train_list = sorted(set(train_list) & cached); val_list = sorted(set(val_list) & cached); test_list = sorted(set(test_list) & cached)
    if len(train_list) < 2 or len(val_list) < 1:
        raise SystemExit(f"[FAIL] Bad split after DINO/H&E cache: train={len(train_list)}, val={len(val_list)}, test={len(test_list)}")

    hne_dim = int(next(iter(hne_data.values()))["hne_mean"].shape[0])
    pd.DataFrame([{
        "fold": args.fold, "model": "B2_DINO_UNSUP", "feature_dim": feature_dim,
        "hne_dim": hne_dim, "n_prototypes": K, "n_train": len(train_list),
        "n_val": len(val_list), "n_test": len(test_list),
        "supervision": "unsupervised_cross_modal_no_hne_labels",
    }]).to_csv(fold_dir / "data_audit_b2_dino_unsup.csv", index=False)

    class CachedDataset(Dataset):
        def __init__(self, ids): self.ids = list(ids)
        def __len__(self): return len(self.ids)
        def __getitem__(self, idx): return sample_cache[self.ids[idx]]

    def collate(batch):
        max_n = max(b["tokens"].shape[0] for b in batch); d = batch[0]["tokens"].shape[-1]
        toks = torch.zeros(len(batch), max_n, d); active = torch.zeros(len(batch), max_n)
        for i, b in enumerate(batch):
            n = b["tokens"].shape[0]; toks[i, :n] = b["tokens"]; active[i, :n] = b["active"]
        return {
            "pid": [b["pid"] for b in batch], "tokens": toks, "active": active,
            "hne": torch.stack([b["hne"] for b in batch]),
            "hne_patches": [b["hne_patches"] for b in batch],
        }

    train_loader = DataLoader(CachedDataset(train_list), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(CachedDataset(val_list), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)

    class B2DinoUnsupervised(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, args.pet_hidden_dim), nn.GELU(), nn.LayerNorm(args.pet_hidden_dim))
            self.proto = nn.Linear(args.pet_hidden_dim, K)
            self.pet_proj = nn.Sequential(nn.Linear(args.pet_hidden_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
            self.hne_proj = nn.Sequential(nn.Linear(hne_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
            self.local_proj = nn.Sequential(nn.Linear(args.pet_hidden_dim, args.projection_dim), nn.LayerNorm(args.projection_dim))
        def forward(self, tokens, active, hne=None, token_dropout=0.0):
            f = self.adapter(tokens)
            active_eff = active
            if self.training and token_dropout > 0:
                keep = (torch.rand_like(active_eff) > token_dropout).float()
                active_eff = active_eff * keep
                empty = active_eff.sum(1) < 1
                if empty.any():
                    active_eff[empty] = active[empty]
            q_raw = torch.softmax(self.proto(f) / args.temperature, dim=-1)
            q = q_raw * active_eff[..., None]
            mass = q.sum(1).clamp_min(1e-6)
            mass_norm = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
            proto_emb = torch.einsum("bnk,bnh->bkh", q, f) / mass[..., None]
            global_emb = (f * active_eff[..., None]).sum(1) / active_eff.sum(1, keepdim=True).clamp_min(1e-6)
            hot = (proto_emb * mass_norm[..., None]).sum(1)
            out = {
                "q": q, "q_raw": q_raw, "mass": mass, "mass_norm": mass_norm,
                "proto_emb": proto_emb, "z_hot": F.normalize(self.pet_proj(hot), dim=-1),
                "z_global": F.normalize(self.pet_proj(global_emb), dim=-1),
                "local_z": F.normalize(self.local_proj(f), dim=-1), "active": active_eff,
            }
            if hne is not None:
                out["z_hne"] = F.normalize(self.hne_proj(hne), dim=-1)
            return out

    def info_nce(a, b):
        if a.shape[0] < 2: return torch.tensor(0.0, device=a.device)
        logits = a @ b.T / args.temperature
        target = torch.arange(a.shape[0], device=a.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
    def balance_loss(mass_norm):
        mean = mass_norm.mean(0); target = torch.full_like(mean, 1.0 / mean.numel())
        return F.mse_loss(mean, target)
    def token_entropy_loss(q, active):
        eps = 1e-8
        qn = q / q.sum(-1, keepdim=True).clamp_min(eps)
        ent = -(qn * (qn + eps).log()).sum(-1)
        return (ent * active).sum() / active.sum().clamp_min(1.0)
    def prototype_decorrelation(proto_emb):
        p = F.normalize(proto_emb, dim=-1)
        sim = torch.einsum("bkh,blh->bkl", p, p)
        eye = torch.eye(sim.shape[-1], device=sim.device)[None]
        off = sim * (1 - eye)
        return (off ** 2).sum() / max(float(sim.shape[0] * sim.shape[1] * (sim.shape[1] - 1)), 1.0)
    def prototype_separation_loss(model):
        w = F.normalize(model.proto.weight, dim=-1)
        sim = w @ w.T
        eye = torch.eye(sim.shape[0], device=sim.device)
        return ((sim * (1 - eye)) ** 2).sum() / max(float(K * (K - 1)), 1.0)

    def run_epoch(model, loader, opt=None):
        train = opt is not None; model.train(train); vals = []
        with torch.set_grad_enabled(train):
            for b in loader:
                tokens, active, hne = b["tokens"].to(device), b["active"].to(device), b["hne"].to(device)
                out = model(tokens, active, hne, token_dropout=args.active_token_dropout if train else 0.0)
                l_xm = info_nce(out["z_hot"], out["z_hne"])
                l_bal = balance_loss(out["mass_norm"])
                l_ent = token_entropy_loss(out["q"], out["active"])
                l_dec = prototype_decorrelation(out["proto_emb"])
                l_sep = prototype_separation_loss(model)
                loss = args.xmodal_weight*l_xm + args.balance_weight*l_bal + args.sharpness_weight*l_ent + args.decorrelation_weight*l_dec + args.prototype_separation_weight*l_sep
                if train:
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach().cpu()), float(l_xm.detach().cpu()), float(l_bal.detach().cpu()), float(l_ent.detach().cpu()), float(l_dec.detach().cpu()), float(l_sep.detach().cpu())])
        if not vals:
            return {"loss": np.nan, "xmodal": np.nan, "balance": np.nan, "entropy": np.nan, "decorrelation": np.nan, "separation": np.nan}
        a = np.asarray(vals)
        return {"loss": float(a[:,0].mean()), "xmodal": float(a[:,1].mean()), "balance": float(a[:,2].mean()), "entropy": float(a[:,3].mean()), "decorrelation": float(a[:,4].mean()), "separation": float(a[:,5].mean())}

    best, rows = None, []
    for rep in range(args.repeat_seeds):
        set_all_seeds(args.seed + rep)
        model = B2DinoUnsupervised().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        best_state, best_score, best_val = None, float("inf"), None
        for epoch in range(1, args.epochs + 1):
            tr = run_epoch(model, train_loader, opt); va = run_epoch(model, val_loader, None)
            score = va["loss"]
            if np.isfinite(score) and score < best_score:
                best_score = score; best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}; best_val = va
            if epoch == 1 or epoch == args.epochs or epoch % args.print_every == 0:
                print(f"[fold {args.fold} rep={rep}] UNSUP {epoch}/{args.epochs} loss={tr['loss']:.4f} val={va['loss']:.4f} xm={va['xmodal']:.4f} bal={va['balance']:.4f} ent={va['entropy']:.4f}", flush=True)
        row = {"repeat": rep, "best_val_loss": best_score}
        if best_val: row.update({f"best_val_{k}": v for k, v in best_val.items()})
        rows.append(row)
        torch.save({"state_dict": best_state, "args": vars(args), "k": K, "feature_dim": feature_dim, "hne_dim": hne_dim, "prototype_label_names": [f"Unsupervised PET hotspot {i}" for i in range(K)], "model_type": "B2_DINO_UNSUP_cached"}, ckpt_dir / f"model_rep{rep}.pt")
        if best is None or best_score < best["score"]:
            best = {"score": best_score, "state": best_state, "repeat": rep}

    pd.DataFrame(rows).to_csv(fold_dir / "model_selection_b2_dino_unsup.csv", index=False)
    ckpt_payload = {"state_dict": best["state"], "args": vars(args), "k": K, "feature_dim": feature_dim, "hne_dim": hne_dim, "prototype_label_names": [f"Unsupervised PET hotspot {i}" for i in range(K)], "label_names": [f"Unsupervised PET hotspot {i}" for i in range(K)], "best_repeat": best["repeat"], "model_type": "B2_DINO_UNSUP_cached", "supervision": "unsupervised_cross_modal_no_hne_labels"}
    torch.save(ckpt_payload, ckpt_dir / "best_model.pt")
    torch.save(ckpt_payload, ckpt_dir / "best_student_model.pt")

    model = B2DinoUnsupervised().to(device)
    model.load_state_dict({k: v.to(device) for k, v in best["state"].items()})
    model.eval()
    export_ids = sorted(set(train_list) | set(val_list) | set(test_list))
    split_map = {pid: "train" for pid in train_list}; split_map.update({pid: "val" for pid in val_list}); split_map.update({pid: "test" for pid in test_list})
    export_loader = DataLoader(CachedDataset(export_ids), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)

    pids, splits, zhot, zglob, hotspot_rows = [], [], [], [], []
    with torch.no_grad():
        for b in export_loader:
            pid = b["pid"][0]
            out = model(b["tokens"].to(device), b["active"].to(device), b["hne"].to(device))
            pids.append(pid); splits.append(split_map.get(pid, "unknown"))
            zhot.append(out["z_hot"][0].cpu().numpy()); zglob.append(out["z_global"][0].cpu().numpy())
            mass = out["mass"][0].cpu().numpy(); mass_norm = mass / max(float(mass.sum()), 1e-8)
            for kidx in range(K):
                hotspot_rows.append({"patient_id": pid, "fold": args.fold, "split": split_map.get(pid, "unknown"), "method": "B2_DINO_UNSUP_hotspot", "prototype_id": kidx, "prototype_hne_label": f"Unsupervised PET hotspot {kidx}", "prototype_mass": float(mass[kidx]), "prototype_mass_fraction": float(mass_norm[kidx]), "fixed_K": K, "best_repeat": best["repeat"], "supervision": "unsupervised_cross_modal_no_hne_labels"})

    pids_arr = np.asarray(pids); split_arr = np.asarray(splits)
    zhot_arr = np.stack(zhot).astype(np.float32); zglob_arr = np.stack(zglob).astype(np.float32)
    for prefix in ["B2_DINO_UNSUP", "B3iTS_HVox_DINO_UNSUP"]:
        np.savez_compressed(emb_dir / f"{prefix}_hotspot.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zhot_arr, z=zhot_arr, split=split_arr)
        np.savez_compressed(emb_dir / f"{prefix}_global.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zglob_arr, z=zglob_arr, split=split_arr)
    pd.DataFrame(hotspot_rows).to_csv(hot_dir / "b2_dino_unsup_hotspot_assignments.csv", index=False)
    print(f"[OK] B2-DINO unsupervised complete. Embeddings: {emb_dir}", flush=True)

if __name__ == "__main__":
    main()
