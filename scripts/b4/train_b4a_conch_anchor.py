#!/usr/bin/env python3
"""Train B4a on one split: CONCH-anchored PET adapter with PET-only inference."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust
import torch
import yaml
from vb_agent.b4_conch import B4AConfig, infer_b4a, save_b4a_artifacts, train_b4a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    p, m, tr = cfg['paths'], cfg['model'], cfg['training']
    manifest = read_csv_robust(p['split_manifest'])
    if not {'patient_id','split'}.issubset(manifest.columns):
        raise SystemExit('split_manifest must contain patient_id and split columns.')
    train_pids = manifest.loc[manifest['split'].astype(str) == 'train', 'patient_id'].astype(str).tolist()
    all_pids = manifest['patient_id'].astype(str).drop_duplicates().tolist()
    # Guard against comparing PET and H&E embeddings extracted with different CONCH modes.
    pet_meta = Path(p['pet_conch_json_folder']) / 'conch_embedding_extraction_metadata.json'
    hne_meta = Path(p['hne_conch_json_folder']) / 'conch_embedding_extraction_metadata.json'
    if pet_meta.exists() and hne_meta.exists():
        pet_mode = json.loads(pet_meta.read_text(encoding='utf-8'))
        hne_mode = json.loads(hne_meta.read_text(encoding='utf-8'))
        for key in ('proj_contrast', 'normalize'):
            if pet_mode.get(key) != hne_mode.get(key):
                raise SystemExit(f'PET/H&E CONCH extraction modes disagree for {key}; regenerate embeddings consistently.')
    bcfg = B4AConfig(d_conch_in=int(m['d_conch_in']), d_latent=int(m['d_latent']),
                     hidden_dim=int(m['hidden_dim']), dropout=float(m.get('dropout', 0.10)),
                     epochs=int(tr['epochs']), lr=float(tr['lr']), weight_decay=float(tr['weight_decay']),
                     temperature=float(tr['temperature']), anchor_mse_weight=float(tr.get('anchor_mse_weight', 0.10)),
                     seed=int(tr['seed']))
    model, history, used_pids = train_b4a(train_pids=train_pids, pet_json_folder=p['pet_conch_json_folder'],
        hne_json_folder=p['hne_conch_json_folder'], config=bcfg, device=str(tr['device']))
    out = Path(p['out_dir']); out.mkdir(parents=True, exist_ok=True)
    save_b4a_artifacts(model, bcfg, history, used_pids, out, p['split_manifest'])
    z_hot, z_global, attention = infer_b4a(model, p['pet_conch_json_folder'], all_pids, str(tr['device']))
    embed_dir = out / 'embeddings'; embed_dir.mkdir(exist_ok=True)
    np.savez_compressed(embed_dir / 'B4a_hotspot.npz', pids=np.asarray(all_pids, dtype=object), embeddings=z_hot)
    np.savez_compressed(embed_dir / 'B4a_global.npz', pids=np.asarray(all_pids, dtype=object), embeddings=z_global)
    attention.to_csv(out / 'b4a_tile_attention_all_patients.csv', index=False)
    print(f'[OK] B4a trained on {len(used_pids)} training patients and exported embeddings to {embed_dir}')

if __name__ == '__main__':
    main()
