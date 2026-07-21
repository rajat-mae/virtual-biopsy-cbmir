#!/usr/bin/env python3
"""Run B3iTS-HVox OT pseudo-voxel pipeline."""
from __future__ import annotations
import argparse, subprocess
from pathlib import Path

def run(cmd, dry=False):
    print('\n[RUN]', ' '.join(map(str, cmd)), flush=True)
    if not dry: subprocess.check_call(list(map(str, cmd)))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--study-tag', required=True); p.add_argument('--source-manifest-csv', required=True); p.add_argument('--cv-manifest-csv', required=True); p.add_argument('--hne-dir', required=True)
    p.add_argument('--hne-label-names', default='Tumour Aggressiveness,Tumour Instability,Tumour Suppression')
    p.add_argument('--out-root', default='results'); p.add_argument('--data-root', default='data')
    p.add_argument('--tumour-label', type=int, default=1); p.add_argument('--mask-axis-order', choices=['zyx','xyz'], default='zyx'); p.add_argument('--folds', default='1')
    p.add_argument('--teacher-epochs', type=int, default=25); p.add_argument('--student-epochs', type=int, default=35); p.add_argument('--fixed-shape', default='48,48,48')
    p.add_argument('--batch-size', type=int, default=4); p.add_argument('--base-channels', type=int, default=8)
    p.add_argument('--max-hne-patches', type=int, default=256); p.add_argument('--max-pet-locations-ot', type=int, default=1024)
    p.add_argument('--ot-epsilon', type=float, default=0.07); p.add_argument('--ot-iters', type=int, default=40); p.add_argument('--teacher-ot-weight', type=float, default=0.75); p.add_argument('--student-ot-weight', type=float, default=1.0)
    p.add_argument('--teacher-label-weight', type=float, default=1.0); p.add_argument('--student-label-weight', type=float, default=1.0); p.add_argument('--distill-embedding-weight', type=float, default=1.0); p.add_argument('--distill-proto-weight', type=float, default=0.5); p.add_argument('--student-hne-contrastive-weight', type=float, default=0.20)
    p.add_argument('--repeat-seeds', type=int, default=1); p.add_argument('--device', default='cuda'); p.add_argument('--windows-drive-map', action='append', default=[]); p.add_argument('--dry-run', action='store_true')
    a=p.parse_args()
    study_data=Path(a.data_root)/a.study_tag/'b3i'; out=Path(a.out_root)/a.study_tag/'internal_cv_b3i_ts_hvox'; study_data.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    vol=study_data/'b3i_volume_manifest.csv'
    cmd=['python','scripts/implicit_b3/build_b3i_volume_manifest.py','--source_manifest_csv',a.source_manifest_csv,'--out_csv',vol,'--tumour_label',a.tumour_label,'--mask_axis_order',a.mask_axis_order]
    for wm in a.windows_drive_map: cmd += ['--windows_drive_map', wm]
    run(cmd, a.dry_run)
    for fold in [int(x) for x in a.folds.split(',') if x.strip()]:
        cmd=['python','scripts/implicit_b3/train_b3i_ts_hvox_ot_pseudovoxel.py','--volume_manifest_csv',vol,'--cv_manifest_csv',a.cv_manifest_csv,'--fold',fold,'--out_dir',out,'--hne_dir',a.hne_dir,'--hne_label_names',a.hne_label_names,'--teacher_epochs',a.teacher_epochs,'--student_epochs',a.student_epochs,'--fixed_shape',a.fixed_shape,'--batch_size',a.batch_size,'--base_channels',a.base_channels,'--max_hne_patches',a.max_hne_patches,'--max_pet_locations_ot',a.max_pet_locations_ot,'--ot_epsilon',a.ot_epsilon,'--ot_iters',a.ot_iters,'--teacher_ot_weight',a.teacher_ot_weight,'--student_ot_weight',a.student_ot_weight,'--teacher_label_weight',a.teacher_label_weight,'--student_label_weight',a.student_label_weight,'--distill_embedding_weight',a.distill_embedding_weight,'--distill_proto_weight',a.distill_proto_weight,'--student_hne_contrastive_weight',a.student_hne_contrastive_weight,'--repeat_seeds',a.repeat_seeds,'--device',a.device,'--mask_axis_order',a.mask_axis_order,'--tumour_label',a.tumour_label,'--print_every',1]
        run(cmd, a.dry_run)
    print('\n[OK] B3iTS-HVox OT pseudo-voxel pipeline complete.')
    print(f"[INFO] Outputs: {out}")
    print(f"[NEXT] --method 'B3iTS_HVox_hotspot={out}/fold_{{fold}}/embeddings/B3iTS_HVox_hotspot.npz'")
    print(f"[NEXT] --method 'B3iTS_HVox_global={out}/fold_{{fold}}/embeddings/B3iTS_HVox_global.npz'")

if __name__ == '__main__': main()
