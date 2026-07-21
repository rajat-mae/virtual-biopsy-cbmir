#!/usr/bin/env python3
"""Convert Windows/legacy encoded CSV input files to canonical UTF-8."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vb_agent.io_utils import convert_csv_to_utf8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--output_csv", default=None, help="Default: <input_stem>_utf8.csv")
    parser.add_argument("--in_place", action="store_true", help="Back up original as .encoding_backup before replacing it.")
    args = parser.parse_args()
    src = Path(args.input_csv)
    if args.in_place:
        backup = src.with_suffix(src.suffix + ".encoding_backup")
        shutil.copy2(src, backup)
        tmp = src.with_suffix(src.suffix + ".utf8_tmp")
        convert_csv_to_utf8(src, tmp)
        tmp.replace(src)
        print(f"[OK] converted {src} to UTF-8; backup={backup}")
    else:
        out = Path(args.output_csv) if args.output_csv else src.with_name(src.stem + "_utf8" + src.suffix)
        convert_csv_to_utf8(src, out)
        print(f"[OK] converted {src} -> {out}")

if __name__ == "__main__":
    main()
