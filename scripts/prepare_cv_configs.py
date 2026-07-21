#!/usr/bin/env python3
"""Materialise fold-specific B1/B2/B3 YAML files without running private-data training."""
from __future__ import annotations
import argparse
import json
from copy import deepcopy
from pathlib import Path
import yaml


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cv_dir", required=True, help="Directory containing fold_1.csv, ..., produced by make_cv_manifest.py.")
    p.add_argument("--b1_config", default="configs/distillation_b1.yaml")
    p.add_argument("--b2_config", default="configs/distillation_b2.yaml")
    p.add_argument("--b3_config", default="configs/distillation_b3_aligned.yaml")
    p.add_argument("--out_dir", default="configs/cv")
    p.add_argument("--results_root", default="results/cv")
    p.add_argument("--seed_mode", choices=["fixed", "offset"], default="fixed", help="fixed isolates fold-composition effects; offset is a supplementary seed-sensitivity analysis.")
    args = p.parse_args()
    cv_dir = Path(args.cv_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_files = sorted(
        [p for p in cv_dir.glob("fold_*.csv") if p.stem.removeprefix("fold_").isdigit()],
        key=lambda x: int(x.stem.removeprefix("fold_")),
    )
    if not fold_files:
        raise SystemExit(f"No numbered fold_<integer>.csv manifests found under {cv_dir}")
    written = []
    for source, method in ((Path(args.b1_config), "B1"), (Path(args.b2_config), "B2"), (Path(args.b3_config), "B3")):
        base = yaml.safe_load(source.read_text(encoding="utf-8"))
        base_seed = int(base["training"]["seed"])
        for fold_file in fold_files:
            fold = int(fold_file.stem.split("_")[-1])
            cfg = deepcopy(base)
            cfg["experiment_name"] = f"{base['experiment_name']}_cv_fold_{fold}"
            cfg["paths"]["split_manifest"] = str(fold_file)
            cfg["paths"]["out_dir"] = str(Path(args.results_root) / f"fold_{fold}" / method)
            cfg["training"]["seed"] = base_seed if args.seed_mode == "fixed" else base_seed + fold
            target = out_dir / f"{method.lower()}_fold_{fold}.yaml"
            target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            written.append(str(target))
    audit = {"cv_dir": str(cv_dir), "seed_mode": args.seed_mode, "generated_configs": written, "instruction": "Run scripts/run_distillation_config.py once per generated YAML; do not tune on the held-out test split.", "B3_guardrail": "B3 fits its PET--H&E projection heads on the training patients named in each fold manifest only and freezes them before pseudo-label generation or held-out evaluation."}
    (out_dir / "cv_config_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[OK] wrote {len(written)} fold-specific configuration files to {out_dir}")

if __name__ == "__main__":
    main()
