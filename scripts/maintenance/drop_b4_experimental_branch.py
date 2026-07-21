#!/usr/bin/env python3
"""Archive and remove the experimental B4/CONCH branch from the working repo.

By default this script only prints the planned actions. Pass --apply to archive
and remove B4 source/configuration/documentation paths. It does not delete B1,
B2, B3 outputs, benchmark outputs, or shared input data.

Generated B4 data/results are preserved by default; remove them only with the
explicit --remove_generated_b4_outputs option.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path


EXPERIMENTAL_CODE_PATHS = [
    "scripts/b4",
    "configs/b4",
    "configs/b4_cv",
]

B4_DOC_PATTERNS = [
    "docs/*B4*.md",
    "docs/runbooks/*B4*.txt",
    "docs/*b4*.md",
    "docs/runbooks/*b4*.txt",
]

GENERATED_B4_PATTERNS = [
    "data/b4",
    "results/*_b4a_*",
    "results/*_b4b_*",
    "results/*b4a_maskgrid*",
    "results/*b4b*",
]


def collect_paths(repo_root: Path, include_generated: bool) -> list[Path]:
    found: set[Path] = set()
    for relative in EXPERIMENTAL_CODE_PATHS:
        path = repo_root / relative
        if path.exists():
            found.add(path)
    for pattern in B4_DOC_PATTERNS:
        found.update(path for path in repo_root.glob(pattern) if path.exists())
    if include_generated:
        for pattern in GENERATED_B4_PATTERNS:
            found.update(path for path in repo_root.glob(pattern) if path.exists())
    return sorted(found, key=lambda x: str(x))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--archive_dir", default=None)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--remove_generated_b4_outputs", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if not repo_root.exists():
        raise SystemExit(f"Repository root is absent: {repo_root}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive_dir = (
        Path(args.archive_dir).resolve()
        if args.archive_dir
        else repo_root / "archive" / f"dropped_b4_experimental_branch_{stamp}"
    )
    paths = collect_paths(repo_root, args.remove_generated_b4_outputs)
    if not paths:
        print("[OK] No B4 experimental code/configuration/documentation paths found.")
        return

    print("[INFO] B4 paths selected for archival and removal:")
    for path in paths:
        print(" -", path.relative_to(repo_root))
    if not args.apply:
        print("\n[PLAN ONLY] No files changed. Re-run with --apply to archive and remove these paths.")
        if not args.remove_generated_b4_outputs:
            print("[INFO] B4 generated data/results are preserved unless --remove_generated_b4_outputs is explicitly passed.")
        return

    archive_dir.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    for source in paths:
        relative = source.relative_to(repo_root)
        destination = archive_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
            shutil.rmtree(source)
            kind = "directory"
        else:
            shutil.copy2(source, destination)
            source.unlink()
            kind = "file"
        audit_rows.append({
            "relative_path": str(relative),
            "type": kind,
            "action": "archived_then_removed_from_active_repo",
            "archive_destination": str(destination),
        })

    with (archive_dir / "b4_branch_removal_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)
    (archive_dir / "b4_branch_removal_protocol.json").write_text(
        json.dumps({
            "decision": "B4 dropped from active study; primary model family restricted to B1/B2/B3.",
            "generated_b4_outputs_removed": bool(args.remove_generated_b4_outputs),
            "safety_boundary": (
                "B1/B2/B3 source, data, checkpoints, benchmarks and pre-B4 result "
                "folders were not targeted by this maintenance script."
            ),
            "archived_paths": [row["relative_path"] for row in audit_rows],
        }, indent=2), encoding="utf-8"
    )
    print(f"[OK] Archived and removed {len(paths)} B4 path(s) from active repo.")
    print(f"[OK] Archive retained at: {archive_dir}")


if __name__ == "__main__":
    main()
