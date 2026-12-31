#!/usr/bin/env python3
"""Solid original-PET voxels for locked CNN-V2 and completed QLoRA-HVox.

Plotting only: no fitting, adapter updates, inference, smoothing, mask filling,
or voxel sampling. Select patients from each locked outer-test partition.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
import torch

from plot_nnfoundation_hvox_hotspots_aligned import bbox_geometry, map_tumour_to_tokens

PACKAGE = Path(__file__).resolve().parents[1]
RUN_ROOT = Path('/mnt/d/data/cohort_2_OAC/seed10_replication_cohort134/runs')
NAMES = ['Tumour Aggressiveness', 'Tumour Instability', 'Tumour Suppression']
COLORS = np.array([[1., .45, .05, 1.], [.03, .42, .78, 1.], [.12, .76, .25, 1.]])


def reorder_probabilities(q, names, axis):
    names = [str(x).lower() for x in names]
    channels = []
    for term in ('aggress', 'instabil', 'suppress'):
        matches = [i for i, name in enumerate(names) if term in name]
        if len(matches) != 1:
            raise ValueError(f'Invalid phenotype names: {names}')
        channels.append(matches[0])
    return np.take(q, channels, axis=axis)


def cnn_probabilities(run, fold, patient_id, indices, image_shape):
    path = run / f'model_outputs/cnn_hvox_habitat_v2/fold_{fold}/hotspots/{patient_id}_dense_map.npz'
    with np.load(path, allow_pickle=False) as data:
        if str(data['patient_id'].item()) != patient_id or int(data['fold']) != fold:
            raise ValueError(f'Map patient/fold mismatch: {path}')
        if tuple(data['original_shape_zyx']) != tuple(image_shape):
            raise ValueError(f'Original image shape mismatch: {path}')
        q = reorder_probabilities(data['prototype_probabilities'], data['phenotype_names'], 0)
        bbox = data['bbox_zyx'].astype(int)
    start, stop = bbox[::2], bbox[1::2]
    if np.any(start < 0) or np.any(stop > image_shape) or np.any(stop <= start):
        raise ValueError(f'Invalid crop bounds: {bbox}')
    if not np.all((indices >= start) & (indices < stop)):
        raise ValueError('CNN crop does not cover all original tumour voxels')
    crop = torch.nn.functional.interpolate(
        torch.from_numpy(q.astype(np.float32))[None], size=tuple(stop-start),
        mode='trilinear', align_corners=False)[0].numpy()
    local = indices-start
    probabilities = crop[:, local[:, 0], local[:, 1], local[:, 2]].T
    return probabilities, path, {'mapping': 'trilinear probabilities to stored crop; original mask only'}


def qlora_probabilities(run, fold, patient_id, indices, image_shape, row, args):
    path = run / f'model_outputs/nnfoundation_bbox8_qlora_habitat_v2/fold_{fold}/hotspots/{patient_id}_token_map.npz'
    cache_root = args.token_cache or run/'token_cache'
    cache_path = cache_root/f'fold_{fold}'/f'{patient_id}.npz'
    # QLoRA adapters are fold-specific. Require the matching fold cache.
    with np.load(path, allow_pickle=False) as data:
        coords = data['coordinates_zyx'].astype(np.int64)
        q = reorder_probabilities(data['prototype_probabilities'], data['phenotype_names'], 1)
    with np.load(cache_path, allow_pickle=False) as data:
        patch = data['patch_size'].astype(np.int64)
        if str(data['patient_id'].item()) != patient_id:
            raise ValueError(f'Cache patient mismatch: {cache_path}')
        if not np.array_equal(coords, data['coordinates_zyx']):
            raise ValueError(f'Map/cache token coordinates differ: {patient_id}, fold {fold}')
    if len(set(map(tuple, coords))) != len(coords) or q.shape != (len(coords), 3):
        raise ValueError('Invalid token map dimensions or duplicate coordinates')
    origin, stop, source_start, target_start, _ = bbox_geometry(
        row, np.asarray(image_shape), args.bbox_margin, args.target_shape)
    mapped, _ = map_tumour_to_tokens(indices, origin, stop, source_start, target_start,
                                     args.target_shape, patch, coords)
    if np.any(mapped < 0):
        raise ValueError(f'{np.sum(mapped < 0)} tumour voxels lack a matching token')
    return q[mapped], path, {'mapping': 'fold-specific token assignment expanded to original mask',
                            'token_cache': str(cache_path), 'patch_size': patch.tolist()}


def voxel_geometry(indices, values, probabilities, affine, order, coordinate_system):
    start = indices.min(0)
    shape = indices.max(0)-start+1
    local = indices-start
    occupancy = np.zeros(tuple(shape), dtype=bool)
    intensity = np.zeros(tuple(shape), dtype=np.float32)
    labels = np.zeros(tuple(shape), dtype=np.int8)
    positions = tuple(local.T)
    occupancy[positions] = True
    intensity[positions] = values
    labels[positions] = np.where(probabilities.sum(1) > 0, probabilities.argmax(1), 3)
    if coordinate_system == 'voxel' and order == 'zyx':
        occupancy = occupancy.transpose(2, 1, 0)
        intensity = intensity.transpose(2, 1, 0)
        labels = labels.transpose(2, 1, 0)
        start = start[::-1]
    corners = np.indices(np.array(occupancy.shape)+1, dtype=float)
    corners += (start-.5)[:, None, None, None]
    if coordinate_system == 'physical':
        corners = nib.affines.apply_affine(affine, np.moveaxis(corners, 0, -1))
        corners = np.moveaxis(corners, -1, 0)
    return occupancy, intensity, labels, corners


def render(args, patient_id, fold, model, indices, values, q, affine, order, output):
    occupied, pet, labels, corners = voxel_geometry(
        indices, values, q, affine, order, args.coordinate_system)
    low, high = float(values.min()), float(values.max())
    if high <= low:
        high = low+1.
    norm = Normalize(low, high)
    plt.rcParams.update({'font.size': 13, 'axes.titlesize': 15, 'axes.labelsize': 13,
                         'xtick.labelsize': 11, 'ytick.labelsize': 11})
    fig = plt.figure(figsize=(15, 7))
    left = fig.add_subplot(121, projection='3d')
    right = fig.add_subplot(122, projection='3d')
    left.voxels(*corners, occupied, facecolors=plt.get_cmap('hot')(norm(pet)),
                edgecolors='none', linewidth=0, shade=False, antialiased=False)
    palette = np.vstack([COLORS, [.70, .70, .70, 1.]])
    right.voxels(*corners, occupied, facecolors=palette[labels],
                 edgecolors='none', linewidth=0, shade=False, antialiased=False)
    # Both panels have identical voxel faces, extent, aspect and viewing angle.
    lengths = []
    for dim in range(3):
        a, b = float(corners[dim].min()), float(corners[dim].max())
        padding = max(.7, .07*(b-a))
        lengths.append(b-a+2*padding)
        for ax in (left, right):
            (ax.set_xlim, ax.set_ylim, ax.set_zlim)[dim](a-padding, b+padding)
    axis_names = ('X', 'Y', 'Z') if args.coordinate_system == 'voxel' else ('X (mm)', 'Y (mm)', 'Z (mm)')
    for ax in (left, right):
        ax.set_xlabel(axis_names[0], labelpad=9)
        ax.set_ylabel(axis_names[1], labelpad=9)
        ax.set_zlabel(axis_names[2], labelpad=9)
        ax.set_box_aspect(lengths)
        ax.view_init(elev=args.elevation, azim=args.azimuth)
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap='hot'), ax=left,
                      location='left', fraction=.035, pad=.05, shrink=.82)
    cb.set_label('PET intensity')
    if not args.minimal:
        left.set_title('Original PET tumour values', pad=16)
        right.set_title('Phenotypes painted on original PET voxels', pad=16)
        title = 'Locked CNN-HVox Habitat-V2' if model == 'cnn-v2' else 'QLoRA-HVox (fixed CNN-V2 head settings)'
        fig.suptitle(f'{patient_id} | {title} | outer-test fold {fold}', fontsize=17)
        legend = [Patch(facecolor=COLORS[i], label=name) for i, name in enumerate(NAMES)]
        if np.any(q.sum(1) <= 0):
            legend.append(Patch(facecolor=palette[3], label='Unassigned: no saved map support'))
        fig.legend(handles=legend,
                   loc='lower center', ncol=3, frameon=False, fontsize=12)
    fig.subplots_adjust(left=.06, right=.97, bottom=.11 if not args.minimal else .04,
                        top=.88 if not args.minimal else .98, wspace=.06)
    stem = output/f'{patient_id}_{model.replace("-", "_")}_spatial_painted_hotspots_3d'
    for fmt in args.formats:
        fig.savefig(stem.with_suffix('.'+fmt), dpi=args.dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return str(stem.with_suffix('.'+args.formats[0]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['both', 'cnn-v2', 'qlora'], default='both')
    p.add_argument('--source-run', type=Path, default=PACKAGE/'runs/seed10_nested')
    p.add_argument('--cnn-run', type=Path, default=RUN_ROOT/'seed10_cnn_hvox_habitat_v2_all134')
    p.add_argument('--qlora-run', type=Path, default=RUN_ROOT/'seed10_nnfoundation_bbox8_qlora_habitat_v2_all134')
    p.add_argument('--token-cache', type=Path)
    p.add_argument('--output-root', type=Path, help='Optional root with cnn-v2/ and qlora/ subfolders')
    p.add_argument('--folds', default='1,2,3,4,5')
    p.add_argument('--patient-ids', default='')
    p.add_argument('--max-patients-per-fold', type=int, default=0, help='0 renders every outer-test patient')
    p.add_argument('--bbox-margin', type=int, default=8)
    p.add_argument('--target-shape', default='192,192,192', help='Must match the QLoRA token-cache preprocessing')
    p.add_argument('--coordinate-system', choices=['voxel', 'physical'], default='voxel')
    p.add_argument('--elevation', type=float, default=22)
    p.add_argument('--azimuth', type=float, default=-58)
    p.add_argument('--dpi', type=int, default=250)
    p.add_argument('--formats', default='png,pdf')
    p.add_argument('--minimal', action='store_true', help='Image-style layout without titles or phenotype legend')
    p.add_argument('--save-painted-npz', action='store_true')
    args = p.parse_args()
    args.target_shape = np.asarray([int(x) for x in args.target_shape.split(',')])
    args.formats = args.formats.split(',')
    if args.target_shape.shape != (3,) or np.any(args.target_shape <= 0):
        p.error('--target-shape must have three positive dimensions')
    if not set(args.formats).issubset({'png', 'pdf', 'svg'}):
        p.error('--formats supports png,pdf,svg')
    folds = [int(x) for x in args.folds.split(',')]
    if len(set(folds)) != len(folds) or not set(folds).issubset(set(range(1, 6))):
        p.error('--folds must contain unique outer folds from 1 through 5')
    manifest = pd.read_csv(args.source_run/'model_inputs/b3i_volume_manifest.csv', dtype=str).set_index('patient_id')
    if not manifest.index.is_unique:
        raise ValueError('Duplicate patient IDs in volume manifest')
    cv = pd.read_csv(args.source_run/'folds/cv_manifest_long.csv', dtype=str)
    test = cv[cv.split.str.lower().eq('test') & cv.fold.astype(int).isin(folds)]
    if test.patient_id.duplicated().any():
        raise ValueError('A patient appears in multiple selected outer-test folds')
    requested = {x.strip() for x in args.patient_ids.split(',') if x.strip()}
    if requested.difference(test.patient_id):
        raise ValueError(f'Patients outside selected test folds: {sorted(requested.difference(test.patient_id))}')
    models = ['cnn-v2', 'qlora'] if args.model == 'both' else [args.model]
    runs = {'cnn-v2': args.cnn_run, 'qlora': args.qlora_run}
    audits = {model: [] for model in models}
    destinations = {model: (args.output_root/model if args.output_root else runs[model]/'analysis/section_3_7_spatial_painted_hotspots_3d_solid') for model in models}
    for dest in destinations.values():
        dest.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        ids = test[test.fold.astype(int).eq(fold)].patient_id.tolist()
        if requested:
            ids = [pid for pid in ids if pid in requested]
        if args.max_patients_per_fold > 0:
            ids = ids[:args.max_patients_per_fold]
        for pid in ids:
            try:
                row = manifest.loc[pid]
                pet_img, seg_img = nib.load(row.pet_path), nib.load(row.seg_path)
                if pet_img.shape != seg_img.shape or not np.allclose(pet_img.affine, seg_img.affine, atol=1e-4, rtol=0):
                    raise ValueError('PET/segmentation geometry mismatch; aligned originals required')
                indices = np.argwhere(np.asarray(seg_img.dataobj) == int(float(row.tumour_label)))
                if len(indices) == 0:
                    raise ValueError('Empty tumour mask')
                values = np.asarray(pet_img.dataobj)[tuple(indices.T)].astype(float)
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite tumour PET intensities')
                order = str(row.mask_axis_order).lower()
                if order not in ('zyx', 'xyz'):
                    raise ValueError(f'Unknown voxel axis convention: {order}')
            except Exception as error:
                for model in models:
                    audits[model].append({'fold': fold, 'patient_id': pid, 'status': 'failed', 'error': str(error)})
                continue
            for model in models:
                try:
                    if model == 'cnn-v2':
                        q, path, info = cnn_probabilities(runs[model], fold, pid, indices, pet_img.shape)
                    else:
                        q, path, info = qlora_probabilities(runs[model], fold, pid, indices, pet_img.shape, row, args)
                    if q.shape != (len(indices), 3) or not np.isfinite(q).all() or np.any(q < 0):
                        raise ValueError('Invalid voxel phenotype probabilities')
                    valid = q.sum(1) > 0
                    if not valid.any():
                        raise ValueError('No supported phenotype probabilities in the tumour')
                    q = q/np.maximum(q.sum(1, keepdims=True), 1e-12)
                    out = destinations[model]/f'fold_{fold}'
                    out.mkdir(exist_ok=True)
                    figure = render(args, pid, fold, model, indices, values, q, pet_img.affine, order, out)
                    if args.save_painted_npz:
                        np.savez_compressed(out/f'{pid}_painted_tumour_grid.npz',
                            original_array_indices=indices.astype(np.int32), pet_affine=pet_img.affine,
                            mask_axis_order=order, pet_intensity=values.astype(np.float32),
                            phenotype_probability=q.astype(np.float32), phenotype_id=np.where(valid, q.argmax(1), -1).astype(np.int8),
                            phenotype_names=np.asarray(NAMES), fold=fold, split='test', model=model)
                    counts = np.bincount(q[valid].argmax(1), minlength=3)
                    audits[model].append({'fold': fold, 'patient_id': pid, 'split': 'test', 'status': 'plotted',
                        'tumour_voxels': len(indices), 'rendered_voxels': len(indices), 'mapping_coverage': float(valid.mean()),
                        'unassigned_voxels': int((~valid).sum()),
                        'aggressiveness_voxels': int(counts[0]), 'instability_voxels': int(counts[1]),
                        'suppression_voxels': int(counts[2]), 'coordinate_system': args.coordinate_system,
                        'map_path': str(path), 'figure': figure, **info})
                    print(f'[OK] {model} fold {fold} {pid}: {len(indices)} solid voxels', flush=True)
                except Exception as error:
                    audits[model].append({'fold': fold, 'patient_id': pid, 'status': 'failed', 'error': str(error)})
                    print(f'[FAIL] {model} fold {fold} {pid}: {error}', flush=True)
    failed = False
    for model in models:
        audit = pd.DataFrame(audits[model])
        audit.to_csv(destinations[model]/'solid_voxel_coordinate_audit.csv', index=False)
        (destinations[model]/'render_settings.json').write_text(json.dumps({
            k: str(v) if isinstance(v, Path) else v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(args).items()}, indent=2)+'\n')
        if audit.empty or not audit.status.eq('plotted').all():
            failed = True
        print(f'[SAVED] {model}: {destinations[model]}', flush=True)
    if failed:
        raise SystemExit('Rendering incomplete; see solid_voxel_coordinate_audit.csv in each output folder')


if __name__ == '__main__':
    main()
