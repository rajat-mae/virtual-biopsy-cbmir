#!/usr/bin/env python3
"""Audit tumour-slice full-token nnFoundation CSV and export fold-ordered NPZs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    args = p.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    study, spec = cfg["study"], cfg["nnfoundation"]
    root = Path(study["project_root"])
    lesion_dir, source_csv = Path(spec["lesion_dir"]), Path(spec["precomputed_csv"])
    if not lesion_dir.is_dir(): raise SystemExit(f"Lesion directory not found: {lesion_dir}")
    if not source_csv.is_file(): raise SystemExit(f"nnFoundation CSV not found: {source_csv}")
    if spec.get("input_mode") != "all_tumour_slices_full_tokens":
        raise SystemExit("nnFoundation input_mode must be all_tumour_slices_full_tokens")

    frame = pd.read_csv(source_csv)
    if frame["patient_id"].astype(str).duplicated().any():
        raise SystemExit("Duplicate patient IDs in nnFoundation CSV")
    expected_dim = int(spec["expected_embedding_dim"])
    emb_cols = [f"embedding_{i:04d}" for i in range(expected_dim)]
    missing_cols = [c for c in emb_cols if c not in frame.columns]
    if missing_cols: raise SystemExit(f"Missing embedding columns: {missing_cols[:5]}")
    if not np.allclose(pd.to_numeric(frame["mask_ratio"]), float(spec["expected_mask_ratio"])):
        raise SystemExit("Source is not the required no-mask/full-token export")
    if not np.all(pd.to_numeric(frame["views"]) == int(spec["expected_views"])):
        raise SystemExit("Unexpected number of nnFoundation views")
    if set(frame["model_id"].astype(str)) != {"MIC-DKFZ/nnFoundationViT"}:
        raise SystemExit("Unexpected foundation model ID")

    frame["patient_id"] = frame["patient_id"].astype(str).str.strip()
    frame = frame.set_index("patient_id", drop=False)
    output_root = root / spec["output_root"]; output_root.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    source_hash = sha256(source_csv); checkpoint = Path(spec["checkpoint"])
    checkpoint_hash = sha256(checkpoint) if checkpoint.is_file() else "MISSING"
    for fold in range(1, int(study["expected_folds"]) + 1):
        manifest = pd.read_csv(root / study["fold_dir"] / f"fold_{fold}.csv", dtype=str)
        ids = manifest["patient_id"].astype(str).str.strip().tolist()
        missing = [pid for pid in ids if pid not in frame.index]
        if missing: raise SystemExit(f"Fold {fold} missing nnFoundation patients: {missing}")
        vectors = []
        for pid in ids:
            row = frame.loc[pid]
            if isinstance(row, pd.DataFrame): raise SystemExit(f"Duplicate CSV row: {pid}")
            candidates = [lesion_dir / f"pet_lesion_{pid}.nii", lesion_dir / f"pet_lesion_{pid}.nii.gz"]
            existing = [path for path in candidates if path.is_file()]
            if len(existing) != 1: raise SystemExit(f"Expected one lesion NIfTI for {pid}, found {existing}")
            if str(row["source_file"]) != existing[0].name:
                raise SystemExit(f"Source-file mismatch for {pid}: {row['source_file']} != {existing[0].name}")
            vector = row[emb_cols].to_numpy(dtype=np.float32)
            if not np.isfinite(vector).all() or np.linalg.norm(vector) <= 1e-12:
                raise SystemExit(f"Invalid embedding for {pid}")
            vectors.append(vector)
            audit_rows.append({"fold": fold, "patient_id": pid, "lesion_nifti": str(existing[0]),
                               "source_file_recorded": str(row["source_file"]), "status": "PASS"})
        embeddings = np.stack(vectors)
        out = output_root / f"fold_{fold}"; out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "embeddings.npz", pids=np.asarray(ids), embeddings=embeddings)
        (out / "protocol.json").write_text(json.dumps({
            "study": study["id"], "fold": fold, "seed_for_folds": cfg["analysis"]["seed"],
            "model": "MIC-DKFZ/nnFoundationViT", "architecture": "PrimusX",
            "input_mode": "all_tumour_slices_full_tokens", "lesion_dir": str(lesion_dir),
            "source_csv": str(source_csv), "source_csv_sha256": source_hash,
            "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
            "pretrained": True, "frozen": True, "mask_ratio": 0.0, "views": 1,
            "preprocessing": "complete PET slices containing tumour; whole NIfTI Z-score; xyz-to-zyx; center crop/pad 192^3; no resampling; no additional crop or mask",
            "pooling": "mean over valid patch tokens", "embedding_dim": expected_dim,
            "fit_patients": [], "test_patients_used_for_fit": False,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"[fold {fold}] wrote {embeddings.shape} -> {out / 'embeddings.npz'}")
    pd.DataFrame(audit_rows).to_csv(output_root / "lesion_input_audit.csv", index=False)
    print(f"[done] lesion input audit: {len(audit_rows)} fold-patient rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
