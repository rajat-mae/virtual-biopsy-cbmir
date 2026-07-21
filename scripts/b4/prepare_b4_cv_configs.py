#!/usr/bin/env python3
"""Create fold-specific B4a/B4b YAML files from explicit base configurations."""
from __future__ import annotations
import argparse, json
from copy import deepcopy
from pathlib import Path
import yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cv_dir', required=True)
    ap.add_argument('--b4a_config', default='configs/b4/distillation_b4a_conch_anchor.yaml')
    ap.add_argument('--b4b_config', default='configs/b4/distillation_b4b_conch_distilled.yaml')
    ap.add_argument('--out_dir', default='configs/cv')
    ap.add_argument('--results_root', default='results/cv')
    args = ap.parse_args()
    folds = sorted(
        [p for p in Path(args.cv_dir).glob('fold_*.csv') if p.stem.removeprefix('fold_').isdigit()],
        key=lambda p: int(p.stem.removeprefix('fold_')),
    )
    if not folds: raise SystemExit('No numbered fold_<integer>.csv files found.')
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    written = []
    for src, method in [(Path(args.b4a_config), 'B4a'), (Path(args.b4b_config), 'B4b')]:
        base = yaml.safe_load(src.read_text(encoding='utf-8'))
        for fold_file in folds:
            fold = int(fold_file.stem.split('_')[-1])
            cfg = deepcopy(base)
            cfg['experiment_name'] = f"{base['experiment_name']}_cv_fold_{fold}"
            cfg['paths']['split_manifest'] = str(fold_file)
            cfg['paths']['out_dir'] = str(Path(args.results_root) / f'fold_{fold}' / method)
            if method == 'B4b':
                cfg['paths']['b4a_checkpoint'] = str(Path(args.results_root) / f'fold_{fold}' / 'B4a' / 'b4a_pet_conch_adapter.pt')
            target = out / f'{method.lower()}_fold_{fold}.yaml'; target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
            written.append(str(target))
    (out / 'b4_cv_config_audit.json').write_text(json.dumps({'generated_configs': written, 'guardrail': 'B4a and B4b are fitted independently using training-patient partitions only; B4b requires the matching fold B4a checkpoint.'}, indent=2), encoding='utf-8')
    print(f'[OK] wrote {len(written)} B4 fold configurations')
if __name__ == '__main__': main()
