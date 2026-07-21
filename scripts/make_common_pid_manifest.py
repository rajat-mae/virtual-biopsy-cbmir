#!/usr/bin/env python3
"""
make_common_pid_manifest.py

Filter to COMMON patient IDs across:
  (1) module1 tiles CSV
  (2) PET JSON embeddings folder
  (3) H&E JSON embeddings folder

Outputs:
  - common_pids.csv : list of pids that exist in all required sources
  - module1_tiles_common.csv : filtered module1 csv (same columns/format)
  - missing_report.csv : per-pid availability diagnostics

Usage example:
  python scripts/make_common_pid_manifest.py \
    --pet_json_folder method_3/tile_embeddings_json/PET \
    --hne_json_folder method_3/tile_embeddings_json/hne \
    --module1_tiles_csv method_3/module1_tiles_3_input.csv \
    --out_dir outputs/common_manifest \
    --pid_col patient_id

Notes:
- PID matching uses a normalization function. By default it keeps original strings
  but strips whitespace. If you need digits-only canonicalization, enable --digits_only.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import pandas as pd
from vb_agent.io_utils import read_csv_robust


def canon_pid(pid: str, digits_only: bool = False, pad: int = 0) -> str:
    s = str(pid).strip()
    if not digits_only:
        return s
    nums = re.findall(r"\d+", s)
    if not nums:
        return s
    d = nums[-1]
    return d.zfill(pad) if pad > 0 else d


def index_json_pids(folder: str, digits_only: bool, pad: int) -> dict[str, Path]:
    """
    Return map canon_pid -> file path
    Accepts filenames:
      PID_tile_embeddings.json
      PID.json
      anything containing PID in stem (fallback)
    """
    folder_p = Path(folder)
    if not folder_p.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    # primary: parse likely PID from filename prefix
    mapping: dict[str, Path] = {}

    for fp in sorted(folder_p.glob("*.json")):
        stem = fp.stem

        # strip common suffix
        if stem.endswith("_tile_embeddings"):
            raw = stem.replace("_tile_embeddings", "")
        else:
            raw = stem

        cpid = canon_pid(raw, digits_only=digits_only, pad=pad)
        # keep first seen (stable)
        mapping.setdefault(cpid, fp)

    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pet_json_folder", required=True)
    ap.add_argument("--hne_json_folder", required=True)
    ap.add_argument("--module1_tiles_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pid_col", default="patient_id")
    ap.add_argument("--digits_only", action="store_true",
                    help="Canonicalize PIDs by extracting digits from strings (e.g., SOG039->39)")
    ap.add_argument("--pad", type=int, default=0,
                    help="If digits_only, zero-pad to this width (e.g., pad=3 gives 039)")
    ap.add_argument("--write_filtered_module1", action="store_true",
                    help="Also write a filtered module1 csv (same schema) containing only common pids.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- read module1
    df = read_csv_robust(args.module1_tiles_csv)
    if args.pid_col not in df.columns:
        raise ValueError(f"module1 csv missing pid_col={args.pid_col}. Found cols={list(df.columns)}")

    df = df.copy()
    df["_pid"] = df[args.pid_col].apply(lambda x: canon_pid(x, args.digits_only, args.pad))
    module1_pids = sorted(set(df["_pid"].tolist()))

    # --- index json folders
    pet_map = index_json_pids(args.pet_json_folder, args.digits_only, args.pad)
    hne_map = index_json_pids(args.hne_json_folder, args.digits_only, args.pad)

    pet_pids = set(pet_map.keys())
    hne_pids = set(hne_map.keys())
    module1_set = set(module1_pids)

    common = sorted(module1_set & pet_pids & hne_pids)
    missing_pet = sorted(module1_set - pet_pids)
    missing_hne = sorted(module1_set - hne_pids)
    missing_both = sorted(module1_set - (pet_pids & hne_pids))

    print(f"[manifest] module1 patients: {len(module1_set)}")
    print(f"[manifest] PET json patients: {len(pet_pids)}")
    print(f"[manifest] H&E json patients: {len(hne_pids)}")
    print(f"[manifest] COMMON patients (module1 ∩ PET ∩ H&E): {len(common)}")
    if missing_pet:
        print(f"[manifest] missing PET for {len(missing_pet)} module1 patients (example: {missing_pet[:5]})")
    if missing_hne:
        print(f"[manifest] missing H&E for {len(missing_hne)} module1 patients (example: {missing_hne[:5]})")

    # --- write common_pids.csv
    common_df = pd.DataFrame({
        "patient_id": common,
        "pet_json": [str(pet_map[c]) for c in common],
        "hne_json": [str(hne_map[c]) for c in common],
    })
    common_df.to_csv(out_dir / "common_pids.csv", index=False)
    print(f"[OK] wrote: {out_dir/'common_pids.csv'}")

    # --- write missing_report.csv
    # include all module1 pids for audit
    rows = []
    for pid in module1_pids:
        rows.append({
            "patient_id": pid,
            "in_module1": True,
            "has_pet_json": pid in pet_pids,
            "has_hne_json": pid in hne_pids,
            "pet_json": str(pet_map[pid]) if pid in pet_pids else "",
            "hne_json": str(hne_map[pid]) if pid in hne_pids else "",
        })
    pd.DataFrame(rows).to_csv(out_dir / "missing_report.csv", index=False)
    print(f"[OK] wrote: {out_dir/'missing_report.csv'}")

    # --- optionally filter module1 csv to common ids
    if args.write_filtered_module1:
        df_common = df[df["_pid"].isin(common)].copy()
        # restore original pid column to canonical pid (so downstream uses consistent IDs)
        df_common[args.pid_col] = df_common["_pid"]
        df_common.drop(columns=["_pid"], inplace=True)
        df_common.to_csv(out_dir / "module1_tiles_common.csv", index=False)
        print(f"[OK] wrote: {out_dir/'module1_tiles_common.csv'}")


if __name__ == "__main__":
    main()
