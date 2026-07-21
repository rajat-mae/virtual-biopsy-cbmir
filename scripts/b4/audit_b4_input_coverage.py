#!/usr/bin/env python3
"""Audit B4 frozen-CONCH inputs and optional B4b coordinate compatibility."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vb_agent.io_utils import read_csv_robust
from vb_agent.b4_conch import read_pet_conch_json
from vb_agent.hotspot_validation import read_pet_tile_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--pet_conch_json_folder", required=True)
    ap.add_argument("--hne_conch_json_folder", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--student_pet_json_folder", default=None)
    ap.add_argument("--d_conch_in", type=int, default=512)
    ap.add_argument("--d_student_in", type=int, default=512)
    args = ap.parse_args()

    cv = read_csv_robust(args.cv_manifest_csv)
    pids = cv["patient_id"].astype(str).drop_duplicates().tolist()
    pet_meta = Path(args.pet_conch_json_folder) / "conch_embedding_extraction_metadata.json"
    hne_meta = Path(args.hne_conch_json_folder) / "conch_embedding_extraction_metadata.json"
    if not pet_meta.exists() or not hne_meta.exists():
        raise SystemExit("Missing CONCH extraction metadata for PET or H&E.")
    pet_mode = json.loads(pet_meta.read_text(encoding="utf-8"))
    hne_mode = json.loads(hne_meta.read_text(encoding="utf-8"))
    for key in ["encoder", "proj_contrast", "normalize", "embedding_dimension"]:
        if pet_mode.get(key) != hne_mode.get(key):
            raise SystemExit(f"PET/H&E CONCH extraction mismatch for {key}: {pet_mode.get(key)} versus {hne_mode.get(key)}.")

    rows = []
    for pid in pids:
        record = {"patient_id": pid, "pet_conch_ok": False, "hne_conch_ok": False,
                  "n_pet_conch_tiles": 0, "n_hne_conch_tiles": 0,
                  "b4b_exact_coordinate_match": np.nan, "status": ""}
        try:
            pet, coords = read_pet_conch_json(args.pet_conch_json_folder, pid, args.d_conch_in)
            record["n_pet_conch_tiles"] = int(len(pet))
            record["pet_conch_ok"] = bool(len(pet))
        except Exception as exc:
            record["pet_error"] = repr(exc)
            coords = np.zeros((0, 3), dtype=int)
        try:
            hne_path = Path(args.hne_conch_json_folder) / f"{pid}_tile_embeddings.json"
            hne_records = json.loads(hne_path.read_text(encoding="utf-8")) if hne_path.exists() else []
            record["n_hne_conch_tiles"] = int(len(hne_records))
            record["hne_conch_ok"] = bool(len(hne_records))
        except Exception as exc:
            record["hne_error"] = repr(exc)
        if args.student_pet_json_folder:
            try:
                _, student_coords = read_pet_tile_json(args.student_pet_json_folder, pid, args.d_student_in)
                record["b4b_exact_coordinate_match"] = (
                    {tuple(map(int, c)) for c in coords}
                    == {tuple(map(int, c)) for c in student_coords}
                )
            except Exception as exc:
                record["student_error"] = repr(exc)
                record["b4b_exact_coordinate_match"] = False
        record["status"] = "complete" if record["pet_conch_ok"] and record["hne_conch_ok"] else "incomplete"
        rows.append(record)

    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    if not (out["status"] == "complete").all():
        raise SystemExit(f"B4 frozen input coverage is incomplete. Audit: {args.out_csv}")
    if args.student_pet_json_folder and not out["b4b_exact_coordinate_match"].astype(bool).all():
        raise SystemExit(
            f"B4b cannot run: compact student embeddings are not on the exact B4 mask-aligned grid. Audit: {args.out_csv}"
        )
    print(f"[OK] B4 frozen PET/H&E CONCH input audit passed for {len(out)} patients.")
    if args.student_pet_json_folder:
        print("[OK] B4b compact PET coordinate grid exactly matches B4a PET-CONCH grid.")


if __name__ == "__main__":
    main()
