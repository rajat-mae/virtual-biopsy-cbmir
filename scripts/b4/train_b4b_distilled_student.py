#!/usr/bin/env python3
"""Train B4b: distil a B4a CONCH-anchored PET adapter into a compact PET-only student."""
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
import torch.nn.functional as F
import yaml
from vb_agent.b4_conch import load_b4a_checkpoint, read_pet_conch_json, align_by_coordinates
from vb_agent.hotspot_validation import read_pet_tile_json
from vb_agent.model import VBPETStudent


def build_student(m: dict, device: torch.device) -> VBPETStudent:
    return VBPETStudent(d_model=int(m['d_model']), d_pet_in=int(m['d_pet_in']), k_pet=int(m['k_pet']),
        n_heads=int(m['n_heads']), d_ff=int(m['d_ff']), n_layers=int(m['n_layers']), pet_input='emb').to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--config', required=True); args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    p, m, tr, lw = cfg['paths'], cfg['model'], cfg['training'], cfg['loss_weights']
    dev = torch.device(str(tr['device']))
    b4a, _ = load_b4a_checkpoint(p['b4a_checkpoint'], str(tr['device']))
    manifest = read_csv_robust(p['split_manifest'])
    train_pids = manifest.loc[manifest['split'].astype(str) == 'train', 'patient_id'].astype(str).tolist()
    all_pids = manifest['patient_id'].astype(str).drop_duplicates().tolist()
    student = build_student(m, dev)
    torch.manual_seed(int(tr['seed'])); np.random.seed(int(tr['seed']))
    optimiser = torch.optim.AdamW(student.parameters(), lr=float(tr['lr']), weight_decay=float(tr['weight_decay']))
    pet_inputs, coords_inputs, target_hot, target_z_hot, target_z_global = [], [], [], [], []
    for pid in train_pids:
        conch_emb, conch_coords = read_pet_conch_json(p['pet_conch_json_folder'], pid, b4a.d_conch_in)
        original_emb, original_coords = read_pet_tile_json(p['student_pet_json_folder'], pid, d_pet=int(m['d_pet_in']))
        if not len(original_emb): raise ValueError(f'{pid} has no compact student PET embeddings.')
        conch_set = {tuple(map(int, c)) for c in conch_coords}
        student_set = {tuple(map(int, c)) for c in original_coords}
        if conch_set != student_set:
            missing_student = sorted(conch_set - student_set)[:10]
            extra_student = sorted(student_set - conch_set)[:10]
            raise ValueError(
                f'{pid}: B4b requires exact B4 mask-grid coordinate equality between PET-CONCH '
                f'and compact student inputs. Missing in student={missing_student}; '
                f'extra in student={extra_student}. Do not distil from legacy imported-coordinate JSONs.'
            )
        with torch.no_grad():
            teacher = b4a.forward_patient(torch.from_numpy(conch_emb).to(dev))
        heat = align_by_coordinates(conch_coords, teacher['heat'].detach().cpu().numpy()[:, None], original_coords).reshape(-1)
        heat = heat / np.clip(heat.sum(), 1e-12, None)
        pet_inputs.append(original_emb); coords_inputs.append(original_coords); target_hot.append(heat)
        target_z_hot.append(teacher['z_hot'].detach()); target_z_global.append(teacher['z_global'].detach())
    target_z_hot_t = torch.stack(target_z_hot); target_z_global_t = torch.stack(target_z_global)
    history = []
    for epoch in range(1, int(tr['epochs']) + 1):
        student.train(); out = student({'pet_emb': pet_inputs, 'pet_coords': coords_inputs})
        max_n = out['heat_tiles'].shape[1]
        heat_target = torch.zeros((len(target_hot), max_n), device=dev); mask = torch.zeros_like(heat_target, dtype=torch.bool)
        for i, arr in enumerate(target_hot):
            n = len(arr); heat_target[i, :n] = torch.from_numpy(arr).to(dev); mask[i, :n] = True
        loss_heat = F.mse_loss(out['heat_tiles'][mask], heat_target[mask])
        loss_hot = F.mse_loss(out['z_hot'], target_z_hot_t)
        loss_global = F.mse_loss(out['z_global'], target_z_global_t)
        loss = float(lw['heat']) * loss_heat + float(lw['hotspot_embedding']) * loss_hot + float(lw['global_embedding']) * loss_global
        optimiser.zero_grad(set_to_none=True); loss.backward(); optimiser.step()
        history.append({'epoch': epoch, 'loss_total': float(loss.item()), 'loss_heat': float(loss_heat.item()),
                        'loss_hotspot_embedding': float(loss_hot.item()), 'loss_global_embedding': float(loss_global.item())})
    out_dir = Path(p['out_dir']); out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': student.state_dict(), 'config': cfg}, out_dir / 'student_pet_only.pt')
    pd.DataFrame(history).to_csv(out_dir / 'b4b_student_training_history.csv', index=False)
    pd.DataFrame({'patient_id': train_pids, 'split': 'train'}).to_csv(out_dir / 'b4b_training_patients.csv', index=False)
    # Export retrieval vectors for comparison.
    student.eval(); zhot, zglobal = [], []
    for pid in all_pids:
        emb, coords = read_pet_tile_json(p['student_pet_json_folder'], pid, d_pet=int(m['d_pet_in']))
        with torch.no_grad(): out = student({'pet_emb': [emb], 'pet_coords': [coords]})
        zhot.append(out['z_hot'][0].cpu().numpy()); zglobal.append(out['z_global'][0].cpu().numpy())
    embed_dir = out_dir / 'embeddings'; embed_dir.mkdir(exist_ok=True)
    np.savez_compressed(embed_dir / 'B4b_hotspot.npz', pids=np.asarray(all_pids, dtype=object), embeddings=np.asarray(zhot, dtype=np.float32))
    np.savez_compressed(embed_dir / 'B4b_global.npz', pids=np.asarray(all_pids, dtype=object), embeddings=np.asarray(zglobal, dtype=np.float32))
    metadata = {'strategy': 'B4b_distilled_PET_student', 'teacher': 'B4a_CONCH_anchored_PET_adapter',
                'training_partition_only': True, 'coordinate_grid': 'mask_aligned_b4_exact_match_required', 'spatial_pet_hne_correspondence_claimed': False,
                'b4a_checkpoint': p['b4a_checkpoint'], 'split_manifest': p['split_manifest']}
    (out_dir / 'b4b_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'[OK] B4b student trained on {len(train_pids)} training patients and exported embeddings to {embed_dir}')
if __name__ == '__main__': main()
