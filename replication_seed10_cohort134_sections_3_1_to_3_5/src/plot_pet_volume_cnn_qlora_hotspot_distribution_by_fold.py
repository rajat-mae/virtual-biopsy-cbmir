#!/usr/bin/env python3
"""Original PET volume and both models' native hotspot mass fractions by test fold."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd

from plot_hne_cnn_qlora_class_distribution_by_fold import (
    PACKAGE, RUN_ROOT, STAGES, HATCHES, CLASSES, MODEL_COLORS, MODEL_LABELS,
    canonical_class, sem,
)
from plot_seed10_all134_class_distributions import omnibus


def load_values(args):
    cv = pd.read_csv(args.source_run/'folds/cv_manifest_long.csv', dtype=str)
    test = cv[cv.split.str.lower().eq('test')][['patient_id', 'fold']].copy()
    test['fold'] = test.fold.astype(int)
    clinical = pd.read_csv(args.clinical_csv, dtype=str)[['patient_id', 'Clinical_Stage']]
    test = test.merge(clinical, on='patient_id', how='left', validate='one_to_one')
    if len(test) != 134 or test.patient_id.nunique() != 134 or set(test.fold) != set(range(1, 6)) or not test.Clinical_Stage.isin(STAGES).all():
        raise ValueError('Expected the same 134 held-out patients, five folds and clinical stage labels')
    manifest = pd.read_csv(args.source_run/'model_inputs/b3i_volume_manifest.csv', dtype={'patient_id': str})
    volume = test.merge(manifest[['patient_id', 'seg_path', 'tumour_voxels']], on='patient_id', how='left', validate='one_to_one')
    volume['voxel_volume_mm3'] = [float(np.prod(nib.load(str(path)).header.get_zooms()[:3])) for path in volume.seg_path]
    volume['tumour_volume_cm3'] = pd.to_numeric(volume.tumour_voxels)*volume.voxel_volume_mm3/1000.
    if not np.isfinite(volume.tumour_volume_cm3).all() or not volume.tumour_volume_cm3.gt(0).all():
        raise ValueError('Invalid original tumour volume')
    patterns = {
        'cnn_v2': (args.cnn_run, 'model_outputs/cnn_hvox_habitat_v2/fold_{fold}/hotspots/b3its_hvox_hotspot_assignments.csv'),
        'qlora': (args.qlora_run, 'model_outputs/nnfoundation_bbox8_qlora_habitat_v2/fold_{fold}/hotspots/nnfoundation_hvox_hotspot_assignments.csv'),
    }
    blocks = []
    for model, (root, pattern) in patterns.items():
        for fold in range(1, 6):
            path = root/pattern.format(fold=fold)
            block = pd.read_csv(path, dtype={'patient_id': str})
            block = block[block.split.str.lower().eq('test')].copy()
            block['fold'], block['model'], block['assignment_path'] = fold, model, str(path)
            block['phenotype'] = block.prototype_hne_label.map(canonical_class)
            block['class_pct'] = 100.*pd.to_numeric(block.prototype_mass_fraction)
            expected = set(test.loc[test.fold.eq(fold), 'patient_id'])
            if set(block.patient_id) != expected or len(block) != 3*len(expected) or block.duplicated(['patient_id', 'phenotype']).any():
                raise ValueError(f'Incorrect fold-specific phenotype coverage: {path}')
            if not np.isfinite(block.class_pct).all() or not block.class_pct.between(0., 100.+1e-4).all() or not np.allclose(block.groupby('patient_id').class_pct.sum(), 100., atol=1e-3, rtol=0):
                raise ValueError(f'Invalid native prototype mass fractions: {path}')
            blocks.append(block[['patient_id', 'fold', 'model', 'phenotype', 'class_pct', 'assignment_path']])
    hot = pd.concat(blocks, ignore_index=True).merge(test, on=['patient_id', 'fold'], validate='many_to_one')
    return test, volume, hot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, default=PACKAGE/'runs/seed10_nested')
    p.add_argument('--cnn-run', type=Path, default=RUN_ROOT/'seed10_cnn_hvox_habitat_v2_all134')
    p.add_argument('--qlora-run', type=Path, default=RUN_ROOT/'seed10_nnfoundation_bbox8_qlora_habitat_v2_all134')
    p.add_argument('--clinical-csv', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--hide-points', action='store_true')
    args = p.parse_args()
    args.clinical_csv = args.clinical_csv or args.cnn_run/'inputs/clinical_labels_134_cs_i_ii_combined.csv'
    args.output_dir = args.output_dir or args.cnn_run/'analysis/pet_volume_cnn_qlora_hotspot_distribution_by_fold'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    test, volume, hot = load_values(args)
    plt.rcParams.update({'font.size': 13, 'axes.titlesize': 16, 'axes.labelsize': 13,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12, 'hatch.linewidth': .65})
    fig, axes = plt.subplots(2, 3, figsize=(23, 13))
    axes = axes.ravel()
    rng = np.random.default_rng(10)
    offsets = [-.25, 0., .25]
    statistics = []
    ax = axes[0]
    for fold in range(1, 6):
        arrays = []
        for stage, offset in zip(STAGES, offsets):
            vals = volume.loc[volume.fold.eq(fold) & volume.Clinical_Stage.eq(stage), 'tumour_volume_cm3'].to_numpy(float)
            arrays.append(vals)
            ax.bar(fold+offset, vals.mean(), .21, yerr=sem(vals), capsize=2.5,
                   facecolor='#C7C7C7', edgecolor='black', linewidth=.65, hatch=HATCHES[stage])
            if not args.hide_points:
                ax.scatter(fold+offset+rng.uniform(-.055, .055, len(vals)), vals, s=17,
                           c='#777777', edgecolors='black', linewidths=.2, alpha=.55, zorder=3)
            ax.text(fold+offset, -.035, stage.replace('CS ', ''), transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=9)
        pv = omnibus(arrays)
        statistics.append({'panel': 'volume', 'fold': fold, 'model': 'shared_pet_input', 'phenotype': '', 'kruskal_wallis_p_raw': pv})
        ax.text(fold, max(np.max(x) for x in arrays)*1.03, f'p={pv:.3f}', ha='center', fontsize=10)
    ax.set_xticks(range(1, 6), [f'Fold {f}' for f in range(1, 6)])
    ax.tick_params(axis='x', pad=25)
    ax.set(xlabel='Locked outer-test fold', ylabel='Original PET tumour volume (cm³)')
    ax.set_title('A. Original PET tumour volume by test fold', fontweight='bold', pad=15)
    ax.set_ylim(0., volume.tumour_volume_cm3.max()*1.15)
    ax.text(.98, .96, 'Shared input for CNN and QLoRA', transform=ax.transAxes, ha='right', va='top', fontsize=10)
    for fold, ax in zip(range(1, 6), axes[1:]):
        for i, cls in enumerate(CLASSES):
            for stage, offset in zip(STAGES, offsets):
                center = i+offset
                for model, dx in [('cnn_v2', -.059), ('qlora', .059)]:
                    vals = hot.loc[hot.fold.eq(fold) & hot.phenotype.eq(cls) & hot.Clinical_Stage.eq(stage) & hot.model.eq(model), 'class_pct'].to_numpy(float)
                    ax.bar(center+dx, vals.mean(), .108, yerr=sem(vals), capsize=2.5,
                           color=MODEL_COLORS[model], edgecolor='black', linewidth=.65, hatch=HATCHES[stage])
                    if not args.hide_points:
                        ax.scatter(center+dx+rng.uniform(-.025, .025, len(vals)), vals, s=12,
                                   c=MODEL_COLORS[model], edgecolors='black', linewidths=.2, alpha=.50, zorder=3)
                ax.text(center, -.035, stage.replace('CS ', ''), transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=9)
            ymax = hot.loc[hot.fold.eq(fold) & hot.phenotype.eq(cls), 'class_pct'].max()
            for model, dy in [('cnn_v2', 8.), ('qlora', 3.)]:
                arrays = [hot.loc[hot.fold.eq(fold) & hot.phenotype.eq(cls) & hot.Clinical_Stage.eq(stage) & hot.model.eq(model), 'class_pct'].to_numpy(float) for stage in STAGES]
                pv = omnibus(arrays)
                statistics.append({'panel': 'hotspot', 'fold': fold, 'model': model, 'phenotype': cls, 'kruskal_wallis_p_raw': pv})
                short = 'CNN' if model == 'cnn_v2' else 'QLoRA'
                ax.text(i, ymax+dy, f'{short} p={pv:.3f}', ha='center', fontsize=10, color=MODEL_COLORS[model])
        counts = test.loc[test.fold.eq(fold), 'Clinical_Stage'].value_counts()
        ax.set_title(f'{chr(65+fold)}. Fold {fold}: CNN and QLoRA\n'+', '.join(f'{s} n={counts.get(s, 0)}' for s in STAGES), fontweight='bold', fontsize=15, pad=14)
        ax.set_xticks(range(3), CLASSES)
        ax.tick_params(axis='x', pad=25)
        ax.set(xlim=(-.47, 2.47), ylim=(0., 112.), ylabel='Tumour prototype mass assigned to class (%)')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    model_handles = [Patch(facecolor=MODEL_COLORS[m], edgecolor='black', label=MODEL_LABELS[m]) for m in MODEL_COLORS]
    stage_handles = [Patch(facecolor='white', edgecolor='black', hatch=HATCHES[s], label=f'CS {s.replace("CS ", "")}') for s in STAGES]
    fig.legend(handles=model_handles, loc='lower center', bbox_to_anchor=(.5, .078), ncol=2, frameon=False, fontsize=13)
    fig.legend(handles=stage_handles, loc='lower center', bbox_to_anchor=(.5, .045), ncol=3, frameon=False, fontsize=12)
    fig.text(.5, .009, 'Bars: patient mean ± SEM; points: held-out patients. Gray: CNN-V2; purple: QLoRA; hatching: clinical stage.\nPET volume uses the original tumour mask. Hotspot fractions use each model’s saved prototype_mass_fraction, with no relabelling.\np values: unadjusted Kruskal–Wallis tests across the three clinical stages, calculated separately for each model; not CNN-versus-QLoRA tests.', ha='center', fontsize=10.5)
    fig.subplots_adjust(left=.065, right=.985, top=.925, bottom=.18, hspace=.43, wspace=.27)
    stem = 'figure_seed10_pet_volume_and_cnn_qlora_hotspot_class_distribution_by_fold'
    paths = []
    for suffix, dpi in [('.png', args.dpi), ('.pdf', args.dpi), ('_preview.png', 100)]:
        path = args.output_dir/(stem+suffix)
        fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
        paths.append(path)
    plt.close(fig)
    volume.to_csv(args.output_dir/'all134_test_fold_tumour_volume_cm3.csv', index=False)
    hot.to_csv(args.output_dir/'all134_cnn_qlora_test_fold_hotspot_class_values.csv', index=False)
    summary = hot.groupby(['model', 'fold', 'Clinical_Stage', 'phenotype']).class_pct.agg(n_patients='size', mean_pct='mean', sd_pct='std', sem_pct=sem).reset_index()
    summary.to_csv(args.output_dir/'cnn_qlora_fold_stage_phenotype_mean_sem.csv', index=False)
    pd.DataFrame(statistics).to_csv(args.output_dir/'stage_distribution_omnibus_tests.csv', index=False)
    (args.output_dir/'figure_definitions.json').write_text(json.dumps({
        'patients': 134, 'folds': 5, 'cnn_run': str(args.cnn_run), 'qlora_run': str(args.qlora_run),
        'panel_a': 'original tumour voxel count × header voxel volume / 1000, cm³; shared input',
        'panels_b_to_f': 'native saved prototype_mass_fraction × 100 from each model’s test-fold assignment files',
        'model_colours': MODEL_COLORS, 'stage_hatches': HATCHES,
        'aggregation': 'patient mean ± SEM within each fold/stage',
        'tests': 'unadjusted Kruskal–Wallis across stages, separate per model; descriptive exploratory annotations',
        'new_training_or_inference': False}, indent=2)+'\n')
    mirror = args.qlora_run/'analysis/pet_volume_cnn_qlora_hotspot_distribution_by_fold'
    if mirror.resolve() != args.output_dir.resolve():
        mirror.mkdir(parents=True, exist_ok=True)
        for path in paths + list(args.output_dir.glob('*.csv')) + [args.output_dir/'figure_definitions.json']:
            shutil.copy2(path, mirror/path.name)
    print('[PASS] Original PET volume; 134 unique test patients; 402 native phenotype rows per model; same five folds')
    print(f'[SAVED] {args.output_dir}')
    print(f'[SAVED QLoRA COPY] {mirror}')


if __name__ == '__main__':
    main()
