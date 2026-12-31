#!/usr/bin/env python3
"""A: H&E phenotype-labelled patch fractions by fold/stage. B-F: CNN/QLoRA class mass.

Uses the original volume_and_hotspot_class_distribution_by_fold definition:
saved prototype_mass_fraction, averaged over held-out patients within stage.
No coordinates, spatial metrics, retraining or new prediction inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from compare_oof_painted_voxels_hne import labelled_hne
from plot_fold_specific_spatial_painted_hotspots_3d import PACKAGE, RUN_ROOT, NAMES

STAGES = ['CS I/II', 'III', 'IV']
HATCHES = {'CS I/II': '', 'III': '///', 'IV': '...'}
CLASSES = ['Aggressiveness', 'Instability', 'Suppression']
KEYS = ['aggressiveness', 'instability', 'suppression']
CLASS_COLORS = ['#FF7F0E', '#0869C9', '#1EC53F']
MODEL_COLORS = {'cnn_v2': '#626262', 'qlora': '#79517F'}
MODEL_LABELS = {'hne': 'H&E reference', 'cnn_v2': 'CNN', 'qlora': 'QLoRA-NN'}


def sem(values):
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.


def canonical_class(value):
    text = str(value).lower()
    matches = [i for i, term in enumerate(('aggress', 'instabil', 'suppress')) if term in text]
    if len(matches) != 1:
        raise ValueError(f'Unsupported phenotype label: {value}')
    return CLASSES[matches[0]]


def read_inputs(args):
    cv = pd.read_csv(args.source_run/'folds/cv_manifest_long.csv', dtype=str)
    test = cv[cv.split.str.lower().eq('test')][['patient_id', 'fold']].copy()
    test['fold'] = test.fold.astype(int)
    if len(test) != 134 or test.patient_id.nunique() != 134 or set(test.fold) != set(range(1, 6)):
        raise ValueError('Expected 134 unique held-out patients in five locked outer folds')
    clinical = pd.read_csv(args.clinical_csv, dtype=str)[['patient_id', 'Clinical_Stage']]
    test = test.merge(clinical, on='patient_id', how='left', validate='one_to_one')
    if not test.Clinical_Stage.isin(STAGES).all():
        raise ValueError('Missing clinical stage or stage outside CS I/II, III, IV')

    reference = []
    for fold in range(1, 6):
        folder = args.cnn_run/f'model_outputs/cnn_hvox_habitat_v2/fold_{fold}'
        audit = pd.read_csv(folder/'hne_json_patch_label_audit.csv', dtype=str).set_index('patient_id')
        for pid in test.loc[test.fold.eq(fold), 'patient_id']:
            row = audit.loc[pid]
            if row.status != 'ok':
                raise ValueError(f'H&E source audit is not valid: {pid}')
            fractions, counts, total, excluded = labelled_hne(Path(row.json_path))
            for i, cls in enumerate(CLASSES):
                reference.append({'patient_id': pid, 'fold': fold, 'phenotype': cls, 'model': 'hne',
                    'class_pct': 100.*fractions[i], 'labelled_patch_count': int(counts[i]),
                    'included_three_label_patches': int(counts.sum()), 'excluded_other_records': excluded,
                    'hne_json_path': row.json_path})
    reference = pd.DataFrame(reference).merge(test, on=['patient_id', 'fold'], validate='many_to_one')

    methods = {'cnn_v2': (args.cnn_run, 'model_outputs/cnn_hvox_habitat_v2/fold_{fold}/hotspots/b3its_hvox_hotspot_assignments.csv'),
               'qlora': (args.qlora_run, 'model_outputs/nnfoundation_bbox8_qlora_habitat_v2/fold_{fold}/hotspots/nnfoundation_hvox_hotspot_assignments.csv')}
    assignments = []
    for model, (root, pattern) in methods.items():
        for fold in range(1, 6):
            path = root/pattern.format(fold=fold)
            block = pd.read_csv(path, dtype={'patient_id': str})
            block = block[block.split.str.lower().eq('test')].copy()
            block['fold'] = fold
            block['phenotype'] = block.prototype_hne_label.map(canonical_class)
            block['class_pct'] = 100.*pd.to_numeric(block.prototype_mass_fraction, errors='raise')
            if block.duplicated(['patient_id', 'phenotype']).any():
                raise ValueError(f'Duplicate test phenotype rows in {path}')
            expected = set(test.loc[test.fold.eq(fold), 'patient_id'])
            if set(block.patient_id) != expected or len(block) != 3*len(expected):
                raise ValueError(f'Wrong test-patient coverage in {path}')
            if not np.isfinite(block.class_pct).all() or not block.class_pct.between(0., 100.+1e-4).all():
                raise ValueError(f'Invalid class mass percentages in {path}')
            if not np.allclose(block.groupby('patient_id').class_pct.sum(), 100., atol=1e-3, rtol=0):
                raise ValueError(f'Three class mass fractions do not sum to 100%: {path}')
            block['model'], block['assignment_path'] = model, str(path)
            assignments.append(block[['patient_id', 'fold', 'phenotype', 'model', 'class_pct', 'assignment_path']])
    predictions = pd.concat(assignments, ignore_index=True).merge(test, on=['patient_id', 'fold'], validate='many_to_one')
    values = pd.concat([reference[['patient_id', 'fold', 'Clinical_Stage', 'phenotype', 'model', 'class_pct']],
                        predictions[['patient_id', 'fold', 'Clinical_Stage', 'phenotype', 'model', 'class_pct']]], ignore_index=True)
    summary = values.groupby(['model', 'fold', 'Clinical_Stage', 'phenotype']).class_pct.agg(
        n_patients='size', mean_pct='mean', sd_pct='std', sem_pct=sem).reset_index()
    return test, reference, predictions, summary


def exact_paired_signflip(differences):
    """Two-sided exact sign-flip test of mean patient-paired differences.

    Null assumption: within-patient differences are sign-exchangeable/symmetric.
    Equal zero differences do not affect the permutation distribution.
    """
    differences = np.asarray(differences, dtype=float)
    if len(differences) < 2 or not np.isfinite(differences).all():
        return np.nan, 0
    nonzero = differences[differences != 0.]
    if len(nonzero) > 22:
        raise ValueError('Exact enumeration exceeds 22 nonzero pairs; review the test design')
    sums = np.array([0.])
    for value in nonzero:
        sums = np.concatenate((sums+value, sums-value))
    observed = abs(differences.sum())
    tolerance = 1e-12*max(1., observed)
    return float(np.mean(np.abs(sums) >= observed-tolerance)), len(sums)


def paired_hne_tests(reference, predictions):
    keys = ['patient_id', 'fold', 'Clinical_Stage', 'phenotype']
    pairs = predictions.merge(reference[keys+['class_pct']].rename(columns={'class_pct': 'hne_pct'}),
                              on=keys, how='left', validate='many_to_one')
    if pairs.hne_pct.isna().any():
        raise ValueError('Missing patient-matched H&E reference')
    pairs['difference_pp'] = pairs.class_pct-pairs.hne_pct
    results = []
    for (fold, stage, phenotype, model), block in pairs.groupby(['fold', 'Clinical_Stage', 'phenotype', 'model']):
        p, permutations = exact_paired_signflip(block.difference_pp)
        results.append({'fold': fold, 'Clinical_Stage': stage, 'phenotype': phenotype, 'model': model,
                        'n_pairs': len(block), 'mean_model_pct': block.class_pct.mean(),
                        'mean_hne_pct': block.hne_pct.mean(), 'mean_difference_pp': block.difference_pp.mean(),
                        'p_raw': p, 'exact_sign_patterns': permutations})
    results = pd.DataFrame(results)
    if len(results) != 90 or not np.isfinite(results.p_raw).all():
        raise ValueError('Expected 90 valid paired comparisons (5 folds × 3 stages × 3 phenotypes × 2 models)')
    raw = results.p_raw.to_numpy()
    order = np.argsort(raw, kind='stable')
    adjusted = np.empty(len(raw))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(raw[order]*(len(raw)-np.arange(len(raw)))))
    results['p_holm'] = adjusted
    results['significant_holm_005'] = adjusted < .05
    results['star'] = np.where(results.significant_holm_005, '*', '')
    return pairs, results


def render(test, reference, predictions, summary, args, significance=None):
    plt.rcParams.update({'font.size': 13, 'axes.titlesize': 16, 'axes.labelsize': 13,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12, 'hatch.linewidth': .65})
    fig, axes = plt.subplots(2, 3, figsize=(23, 13))
    axes = axes.ravel()
    ax = axes[0]
    stage_offsets = [-.25, 0., .25]
    for fold in range(1, 6):
        for stage, offset in zip(STAGES, stage_offsets):
            bottom = 0.
            for i, cls in enumerate(CLASSES):
                vals = reference.loc[reference.fold.eq(fold) & reference.Clinical_Stage.eq(stage) & reference.phenotype.eq(cls), 'class_pct'].to_numpy(float)
                mean = float(vals.mean()) if len(vals) else np.nan
                ax.bar(fold+offset, mean, .21, bottom=bottom, color=CLASS_COLORS[i],
                       edgecolor='black', linewidth=.5, hatch=HATCHES[stage])
                bottom += mean
            ax.text(fold+offset, -.035, stage.replace('CS ', ''), transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=9)
    ax.set_xticks(range(1, 6), [f'Fold {f}' for f in range(1, 6)])
    ax.tick_params(axis='x', pad=25)
    ax.set_xlabel('Locked outer-test fold')
    ax.set_title('A. H&E phenotype fractions by clinical stage', pad=40, fontweight='bold')
    ax.set_ylabel('H&E phenotype-labelled patch fraction (%)')
    ax.set_ylim(0., 102.)
    ax.legend(handles=[Patch(facecolor=color, edgecolor='black', label=cls) for cls, color in zip(CLASSES, CLASS_COLORS)],
              ncol=3, loc='lower center', bbox_to_anchor=(.5, 1.015), fontsize=10, frameon=False,
              handlelength=1.3, columnspacing=.8)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    rng = np.random.default_rng(10)
    sig_lookup = {} if significance is None else significance.set_index(['fold', 'Clinical_Stage', 'phenotype', 'model']).significant_holm_005.to_dict()
    for fold, ax in zip(range(1, 6), axes[1:]):
        for i, cls in enumerate(CLASSES):
            for stage, offset in zip(STAGES, stage_offsets):
                center = i+offset
                for model, dx in [('cnn_v2', -.059), ('qlora', .059)]:
                    rows = predictions[predictions.fold.eq(fold) & predictions.Clinical_Stage.eq(stage) & predictions.phenotype.eq(cls) & predictions.model.eq(model)]
                    vals = rows.class_pct.to_numpy(float)
                    if not len(vals):
                        continue
                    ax.bar(center+dx, vals.mean(), .108, yerr=sem(vals), capsize=2.5,
                           color=MODEL_COLORS[model], edgecolor='black', linewidth=.65, hatch=HATCHES[stage])
                    if sig_lookup.get((fold, stage, cls, model), False):
                        ax.text(center+dx, vals.mean()+sem(vals)+2., '*', ha='center', va='bottom',
                                fontsize=17, fontweight='bold', zorder=8)
                    if args.show_points:
                        ax.scatter(center+dx+rng.uniform(-.025, .025, len(vals)), vals,
                                   s=10, c=MODEL_COLORS[model], edgecolors='black', linewidths=.2, alpha=.35, zorder=3)
                if not args.hide_hne_reference:
                    vals = reference.loc[reference.fold.eq(fold) & reference.Clinical_Stage.eq(stage) & reference.phenotype.eq(cls), 'class_pct'].to_numpy(float)
                    if len(vals):
                        ax.errorbar(center, vals.mean(), yerr=sem(vals), marker='D', markersize=5,
                                    markerfacecolor='white', markeredgecolor='black', color='black',
                                    linestyle='none', capsize=2, linewidth=1.1, zorder=5)
                ax.text(center, -.035, stage.replace('CS ', ''), transform=ax.get_xaxis_transform(),
                        ha='center', va='top', fontsize=9)
        counts = test.loc[test.fold.eq(fold), 'Clinical_Stage'].value_counts()
        ax.set_title(f'{chr(65+fold)}. Fold {fold}: CNN and QLoRA\n'+', '.join(f'{s} n={counts.get(s, 0)}' for s in STAGES),
                     fontweight='bold', fontsize=15, pad=14)
        ax.set_xticks(range(3), CLASSES)
        ax.tick_params(axis='x', pad=25)
        ax.set_xlim(-.47, 2.47)
        ax.set_ylim(0., 105.)
        ax.set_ylabel('Phenotype fraction (%)')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    method_handles = [Patch(facecolor=MODEL_COLORS[m], edgecolor='black', label=MODEL_LABELS[m]) for m in MODEL_COLORS]
    if not args.hide_hne_reference:
        method_handles.append(plt.Line2D([0], [0], marker='D', markerfacecolor='white', markeredgecolor='black',
                                       color='black', linestyle='none', label='Stage-matched H&E patch fraction (mean ± SEM)'))
    stage_handles = [Patch(facecolor='white', edgecolor='black', hatch=HATCHES[s], label=f'CS {s.replace("CS ", "")}') for s in STAGES]
    fig.legend(handles=method_handles, loc='lower center', bbox_to_anchor=(.5, .072), ncol=3, frameon=False, fontsize=13)
    fig.legend(handles=stage_handles, loc='lower center', bbox_to_anchor=(.5, .037), ncol=3, frameon=False, fontsize=12)
    significance_note = '' if significance is None else '\n* Difference from patient-matched H&E: two-sided exact paired sign-flip test, Holm-adjusted p < 0.05 across all 90 comparisons; not evidence of better agreement.'
    fig.text(.5, .008, 'H&E: phenotype-labelled patches / all three-label patches per patient; patient fractions averaged within each clinical stage and test fold.'+'\nA: stacked H&E fractions. B-F: PET bars = saved prototype mass fractions; H&E diamonds = patch fractions, mean ± SEM. Same 134 held-out patients.'+significance_note,
             ha='center', fontsize=11)
    fig.subplots_adjust(left=.065, right=.985, top=.925, bottom=.165, hspace=.43, wspace=.27)
    stem = 'figure_hne_phenotype_fractions_and_cnn_qlora_hotspot_class_distribution_by_fold'
    if significance is not None:
        stem += '_significance'
    fig.savefig(args.output_dir/(stem+'.png'), dpi=args.dpi, bbox_inches='tight', facecolor='white')
    fig.savefig(args.output_dir/(stem+'.pdf'), bbox_inches='tight', facecolor='white')
    fig.savefig(args.output_dir/(stem+'_preview.png'), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, default=PACKAGE/'runs/seed10_nested')
    p.add_argument('--cnn-run', type=Path, default=RUN_ROOT/'seed10_cnn_hvox_habitat_v2_all134')
    p.add_argument('--qlora-run', type=Path, default=RUN_ROOT/'seed10_nnfoundation_bbox8_qlora_habitat_v2_all134')
    p.add_argument('--clinical-csv', type=Path)
    p.add_argument('--output-dir', type=Path, default=RUN_ROOT/'seed10_cnn_hvox_habitat_v2_all134/analysis/hne_cnn_qlora_class_distribution_by_fold')
    p.add_argument('--show-points', action='store_true')
    p.add_argument('--hide-hne-reference', action='store_true', help='Remove H&E marker overlays from B-F')
    p.add_argument('--mark-significance', action='store_true', help='Star paired differences from H&E after Holm correction across all 90 fold/stage/phenotype/model tests')
    p.add_argument('--dpi', type=int, default=300)
    args = p.parse_args()
    args.clinical_csv = args.clinical_csv or args.cnn_run/'inputs/clinical_labels_134_cs_i_ii_combined.csv'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    test, reference, predictions, summary = read_inputs(args)
    for name, frame in [('held_out_patients_and_stages.csv', test), ('hne_phenotype_patch_fractions_by_patient.csv', reference),
                        ('cnn_qlora_original_assignment_fractions.csv', predictions), ('fold_stage_phenotype_mean_sem.csv', summary)]:
        frame.to_csv(args.output_dir/name, index=False)
    significance = None
    if args.mark_significance:
        pairs, significance = paired_hne_tests(reference, predictions)
        pairs.to_csv(args.output_dir/'matched_hne_patient_pairs_for_significance.csv', index=False)
        significance.to_csv(args.output_dir/'matched_hne_paired_significance_tests.csv', index=False)
        (args.output_dir/'matched_hne_significance_definitions.json').write_text(json.dumps({
            'unit': 'patient, paired within clinical stage and outer-test fold',
            'test': 'two-sided exact sign-flip permutation test of mean paired differences',
            'null_assumption': 'patient-paired differences are sign-exchangeable/symmetric under the null',
            'correction': 'Holm across all 90 comparisons: 5 folds × 3 clinical stages × 3 phenotypes × 2 models',
            'star': 'adjusted p < 0.05 indicates difference from H&E, not superiority or equivalence',
            'small_groups': 'low power and discrete attainable p values; no star does not establish agreement'}, indent=2)+'\n')
        print(f'[STARS] {significance.significant_holm_005.sum()} / {len(significance)} comparisons have Holm-adjusted p < 0.05')
    render(test, reference, predictions, summary, args, significance)
    (args.output_dir/'figure_definitions.json').write_text(json.dumps({
        'patients': len(test), 'folds': 5, 'stages': STAGES, 'hne_labels': NAMES,
        'panel_a': 'mean patient phenotype-labelled patch fractions within each clinical stage and test fold',
        'hne_diamonds': 'same per-patient H&E patch fractions as panel A, mean and SEM within each clinical stage and test fold',
        'hne_reference': 'phenotype-labelled patch count divided by total patches carrying any of the three labels; no smoothing, subsampling or balancing',
        'stage_aggregation': 'unweighted mean of patient fractions, not pooled patch counts',
        'panels_b_to_f': 'prototype_mass_fraction from original fold-specific assignment CSVs, as in plot_seed10_all134_class_distributions.py',
        'error_bars': 'patient SEM within stage/fold', 'colours': MODEL_COLORS, 'stage_hatches': HATCHES,
        'spatial_coordinates_used': False, 'trained_or_updated_models': False}, indent=2)+'\n')
    print(f'[PASS] {len(test)} held-out patients; original assignment fractions; three H&E labels only')
    print('[NOTE] H&E values are phenotype-labelled patch fractions within clinical stage/fold; no area conversion or equal-patch-area assumption is used.')
    print(f'[SAVED] {args.output_dir}')


if __name__ == '__main__':
    main()
