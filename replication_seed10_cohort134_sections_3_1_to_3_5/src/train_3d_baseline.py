#!/usr/bin/env python3
"""Train fold-locked supervised or PET-only self-supervised 3-D CNN baselines."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    p.add_argument("--mode", required=True, choices=["supervised", "ssl"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--output-root", type=Path, default=None,
                   help="Optional override, useful for smoke tests without touching final exports")
    return p.parse_args()


def seed_all(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_volume(path, shape):
    import nibabel as nib
    import torch
    import torch.nn.functional as F

    image = nib.load(str(path))
    if len(image.shape) != 3:
        raise ValueError(f"Expected 3-D lesion NIfTI, found {image.shape}: {path}")
    # Nibabel returns xyz; use zyx consistently with the nnFoundation lesion extractor.
    crop = np.transpose(np.asarray(image.dataobj, dtype=np.float32), (2, 1, 0))
    finite = np.isfinite(crop)
    if not finite.any():
        raise ValueError(f"No finite PET voxels: {path}")
    mean = float(crop[finite].mean(dtype=np.float64))
    std = float(crop[finite].std(dtype=np.float64))
    if not np.isfinite(std) or std <= 1e-8:
        raise ValueError(f"PET standard deviation is too small ({std}): {path}")
    normalized = np.zeros_like(crop, dtype=np.float32)
    normalized[finite] = (crop[finite] - mean) / std
    crop = normalized
    x = torch.from_numpy(crop)[None, None]
    x = F.interpolate(x, size=tuple(shape), mode="trilinear", align_corners=False)[0]
    return x.contiguous()


def main() -> int:
    args = parse_args()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    study, tc = cfg["study"], cfg["training_3d"]
    root = Path(study["project_root"])
    seed = int(cfg["analysis"]["seed"])
    seed_all(seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    cv = pd.read_csv(root / study["fold_dir"] / f"fold_{args.fold}.csv", dtype=str)
    cv["patient_id"] = cv["patient_id"].astype(str).str.strip()
    clinical = pd.read_csv(root / study["clinical_csv"], dtype=str)
    label_map = clinical.set_index("patient_id")[study["label_column"]].astype(str).to_dict()
    ids = cv["patient_id"].tolist()
    lesion_dir = Path(tc["lesion_dir"])
    if tc.get("input_mode") != "pre_extracted_all_tumour_slices":
        raise SystemExit("training_3d.input_mode must be pre_extracted_all_tumour_slices")
    lesion_paths = {}
    duplicate = []
    for pid in ids:
        candidates = [lesion_dir / f"pet_lesion_{pid}.nii", lesion_dir / f"pet_lesion_{pid}.nii.gz"]
        existing = [path for path in candidates if path.is_file()]
        if len(existing) == 1: lesion_paths[pid] = existing[0]
        elif len(existing) > 1: duplicate.append((pid, existing))
    if duplicate:
        raise SystemExit(f"Duplicate lesion NIfTIs: {duplicate}")
    absent = [pid for pid in ids if pid not in lesion_paths]
    if absent:
        raise SystemExit(f"Lesion directory missing patients: {absent}")

    print(f"[cache] fold={args.fold} mode={args.mode} patients={len(ids)}", flush=True)
    cache = {}
    failures = []
    for i, pid in enumerate(ids, 1):
        try:
            cache[pid] = load_volume(lesion_paths[pid], tc["fixed_shape"])
        except Exception as exc:
            failures.append({"patient_id": pid, "error": f"{type(exc).__name__}: {exc}"})
        if i % 20 == 0:
            print(f"[cache] {i}/{len(ids)}", flush=True)
    if failures:
        raise SystemExit(f"Volume loading failed: {failures}")

    split_ids = {s: cv.loc[cv["split"].str.lower().eq(s), "patient_id"].tolist() for s in ["train", "val", "test"]}
    class_names = [str(value) for value in study["included_labels"]]
    included = set(class_names)
    class_to_index = {label: index for index, label in enumerate(class_names)}
    if args.mode == "supervised":
        train_ids = [p for p in split_ids["train"] if label_map.get(p) in included]
        val_ids = [p for p in split_ids["val"] if label_map.get(p) in included]
    else:
        train_ids, val_ids = split_ids["train"], split_ids["val"]
    if len(train_ids) < 4 or len(val_ids) < 2:
        raise SystemExit(f"Insufficient data train={len(train_ids)} val={len(val_ids)}")

    class VolumeDataset(Dataset):
        def __init__(self, patient_ids): self.ids = list(patient_ids)
        def __len__(self): return len(self.ids)
        def __getitem__(self, i):
            pid = self.ids[i]
            label = label_map.get(pid)
            if label not in class_to_index:
                raise ValueError(f"Patient {pid} has excluded supervised label {label!r}")
            y = class_to_index[label]
            return cache[pid], y, pid

    train_loader = DataLoader(VolumeDataset(train_ids), batch_size=int(tc["batch_size"]), shuffle=True,
                              num_workers=int(tc["num_workers"]), drop_last=args.mode == "ssl")
    val_loader = DataLoader(VolumeDataset(val_ids), batch_size=int(tc["batch_size"]), shuffle=False,
                            num_workers=int(tc["num_workers"]), drop_last=False)

    class Encoder3D(nn.Module):
        def __init__(self):
            super().__init__()
            b, d = int(tc["base_channels"]), int(tc["embedding_dim"])
            layers = []
            for cin, cout, stride in [(1,b,1),(b,b*2,2),(b*2,b*4,2),(b*4,b*8,2)]:
                layers += [nn.Conv3d(cin, cout, 3, stride=stride, padding=1, bias=False),
                           nn.InstanceNorm3d(cout, affine=True), nn.GELU(),
                           nn.Conv3d(cout, cout, 3, padding=1, bias=False),
                           nn.InstanceNorm3d(cout, affine=True), nn.GELU()]
            self.body = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool3d(1)
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(b*8, d), nn.LayerNorm(d))
        def forward(self, x): return self.fc(self.pool(self.body(x)))

    encoder = Encoder3D().to(device)
    head = nn.Linear(int(tc["embedding_dim"]), len(class_names)).to(device)
    projector = nn.Sequential(nn.Linear(int(tc["embedding_dim"]), int(tc["embedding_dim"])), nn.GELU(),
                              nn.Linear(int(tc["embedding_dim"]), 128)).to(device)
    params = list(encoder.parameters()) + (list(head.parameters()) if args.mode == "supervised" else list(projector.parameters()))
    optimizer = torch.optim.AdamW(params, lr=float(tc["learning_rate"]), weight_decay=float(tc["weight_decay"]))

    def augment(x, stochastic=True):
        out = x.clone()
        if stochastic:
            for axis in (2, 3, 4):
                mask = torch.rand(out.shape[0], device=out.device) < 0.5
                out[mask] = torch.flip(out[mask], dims=[axis])
            scale = 0.85 + 0.30 * torch.rand((out.shape[0],1,1,1,1), device=out.device)
            shift = 0.10 * torch.randn((out.shape[0],1,1,1,1), device=out.device)
            out = out * scale + shift + 0.05 * torch.randn_like(out)
        else:
            out = torch.flip(out, dims=[4])
        return out

    def ntxent(z1, z2):
        z = F.normalize(torch.cat([z1, z2], 0), dim=1)
        n = z1.shape[0]
        sim = z @ z.T / float(tc["temperature"])
        sim.fill_diagonal_(-1e9)
        targets = torch.cat([torch.arange(n, 2*n, device=z.device), torch.arange(n, device=z.device)])
        return F.cross_entropy(sim, targets)

    def epoch(loader, train: bool):
        encoder.train(train); head.train(train); projector.train(train)
        total, count = 0.0, 0
        context = torch.enable_grad() if train else torch.no_grad()
        with context:
            for x, y, _ in loader:
                x, y = x.to(device), y.to(device)
                if args.mode == "supervised":
                    loss = F.cross_entropy(head(encoder(augment(x, train))), y)
                else:
                    a = augment(x, train)
                    b = augment(x, train) if train else augment(x, False)
                    loss = ntxent(projector(encoder(a)), projector(encoder(b)))
                if train:
                    optimizer.zero_grad(set_to_none=True); loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 5.0); optimizer.step()
                total += float(loss) * len(x); count += len(x)
        return total / max(count, 1)

    method = "supervised_3d_cnn" if args.mode == "supervised" else "pet_ssl_3d"
    output_root = args.output_root if args.output_root is not None else root / tc["output_root"]
    out = output_root / method / f"fold_{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    epochs = int(args.epochs or tc["epochs"]); patience = int(tc["patience"])
    best, bad, history = float("inf"), 0, []
    for ep in range(1, epochs + 1):
        train_loss, val_loss = epoch(train_loader, True), epoch(val_loader, False)
        history.append({"epoch": ep, "train_loss": train_loss, "val_loss": val_loss})
        print(f"[{method} fold={args.fold}] epoch={ep:03d} train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best - 1e-6:
            best, bad = val_loss, 0
            torch.save({"encoder": encoder.state_dict(), "head": head.state_dict(),
                        "projector": projector.state_dict(), "epoch": ep, "val_loss": val_loss,
                        "seed": seed, "fold": args.fold, "mode": args.mode}, out / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                break

    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=True)
    encoder.load_state_dict(checkpoint["encoder"]); encoder.eval()
    vectors = []
    with torch.no_grad():
        for start in range(0, len(ids), int(tc["batch_size"])):
            x = torch.stack([cache[p] for p in ids[start:start+int(tc["batch_size"])]]).to(device)
            vectors.append(encoder(x).float().cpu().numpy())
    embeddings = np.concatenate(vectors).astype(np.float32)
    np.savez_compressed(out / "embeddings.npz", pids=np.asarray(ids), embeddings=embeddings)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    (out / "protocol.json").write_text(json.dumps({
        "study": study["id"], "seed": seed, "fold": args.fold, "mode": args.mode,
        "fit_patients": train_ids, "selection_patients": val_ids,
        "test_patients_not_used_for_fit": split_ids["test"], "best_epoch": checkpoint["epoch"],
        "best_val_loss": checkpoint["val_loss"], "fixed_shape": tc["fixed_shape"],
        "input_mode": tc["input_mode"], "lesion_dir": str(lesion_dir),
        "input_preprocessing": "complete pre-extracted PET slices containing tumour; whole NIfTI Z-score; xyz-to-zyx; trilinear resize 64^3; no additional crop or mask",
        "segmentation_loaded_during_training": False,
        "embedding_dim": embeddings.shape[1], "stage_labels_used": args.mode == "supervised",
        "supervised_class_to_index": class_to_index if args.mode == "supervised" else {},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {out / 'embeddings.npz'} shape={embeddings.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
