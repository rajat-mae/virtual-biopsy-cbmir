#!/usr/bin/env python3
"""One hard-label comparison figure: five fold-specific scatter rows plus error panels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from compare_oof_painted_voxels_hne import (
    CLASSES, MODELS, NAMES, DISPLAY, COLORS, METRICS, LABELS, RUN_ROOT,
    fold_bars, save_figure,
)

METHOD_NAMES = {'cnn_v2': 'CNN', 'qlora': 'QLoRA-NN'}


def audit_retrieval_sources(args, frame):
    settings = json.loads((args.analysis_dir/'collection_settings.json').read_text())
    mapping = pd.read_csv(args.analysis_dir/'original_voxel_mapping_audit.csv', dtype={'patient_id': str})
    expected_keys = set(frame[['patient_id', 'fold', 'model']].itertuples(index=False, name=None))
    actual_keys = list(mapping[['patient_id', 'fold', 'model']].itertuples(index=False, name=None))
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        raise ValueError('Painted-map audit does not match the plotted test patients')
    audit = []
    for model in MODELS:
        run = Path(settings['cnn_run' if model == 'cnn_v2' else 'qlora_run'])
        config = run/('configs/clinical_endpoints.yaml' if model == 'cnn_v2' else 'configs/external/clinical_endpoints.yaml')
        spec = yaml.safe_load(config.read_text())['methods']['proposed_hvox']
        for fold in range(1, 6):
            embedding = Path(spec['path'].format(fold=fold))
            with np.load(embedding, allow_pickle=True) as saved:
                ids = set(saved['pids' if 'pids' in saved.files else 'patient_ids'].astype(str))
            expected_dir = embedding.parent.parent/'hotspots'
            for row in mapping[mapping.model.eq(model) & mapping.fold.eq(fold)].itertuples(index=False):
                path = Path(row.map_path)
                if path.parent.resolve() != expected_dir.resolve() or row.patient_id not in ids:
                    raise ValueError(f'Painted map and retrieval source differ: {model}/{fold}/{row.patient_id}')
                if path.stat().st_mtime > (args.analysis_dir/'oof_patient_distributions_and_errors.csv').stat().st_mtime:
                    raise ValueError(f'Painted map updated after cached fractions; recollect results: {path}')
                with np.load(path, allow_pickle=False) as saved:
                    names = [str(x) for x in saved['phenotype_names']]
                    indices = []
                    for term in ('aggress', 'instabil', 'suppress'):
                        matches = [i for i, name in enumerate(names) if term in name.lower()]
                        if len(matches) != 1:
                            raise ValueError(f'Invalid saved phenotype identities: {path}')
                        indices.append(matches[0])
                    if len(names) != 3:
                        raise ValueError(f'Expected exactly three phenotype channels: {path}')
                audit.append({'patient_id': row.patient_id, 'fold': fold, 'model': model,
                              'map_path': str(path), 'retrieval_embedding_path': str(embedding),
                              'retrieval_config': str(config), 'saved_phenotype_names': json.dumps(names),
                              'aggressiveness_channel': indices[0], 'instability_channel': indices[1],
                              'suppression_channel': indices[2], 'compared_voxels': row.compared_voxels,
                              'mapping_coverage': row.mapping_coverage,
                              'source_matches_retrieval_run': True})
    return pd.DataFrame(audit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis-dir', type=Path, default=RUN_ROOT/'seed10_cnn_hvox_habitat_v2_all134/analysis/oof_three_label_hne_cnn_vs_qlora')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--bootstrap', type=int, default=5000)
    p.add_argument('--seed', type=int, default=10)
    p.add_argument('--dpi', type=int, default=250)
    args = p.parse_args()
    if args.bootstrap < 100:
        p.error('Use at least 100 bootstrap draws')
    args.output_dir = args.output_dir or args.analysis_dir/'fold_specific_hard'
    data = pd.read_csv(args.analysis_dir/'oof_patient_distributions_and_errors.csv', dtype={'patient_id': str})
    frame = data[data.representation.eq('hard')].copy()
    ref = pd.read_csv(args.analysis_dir/'hne_three_label_reference.csv', dtype={'patient_id': str})
    if len(ref) != 134 or ref.patient_id.nunique() != 134 or set(ref.fold) != set(range(1, 6)):
        raise ValueError('Expected the same 134 held-out patients in five outer-test folds')
    for model in MODELS:
        block = frame[frame.model.eq(model)].set_index('patient_id').sort_index()
        expected = ref.set_index('patient_id').sort_index()
        if block.index.has_duplicates or not block.fold.equals(expected.fold):
            raise ValueError(f'Mismatched patient/fold coverage: {model}')
        for prefix in ('hne_', 'pred_'):
            vals = block[[prefix+c for c in CLASSES]].to_numpy(float)
            if not np.isfinite(vals).all() or np.any(vals < 0) or np.any(vals > 1) or not np.allclose(vals.sum(1), 1., atol=1e-6):
                raise ValueError(f'Invalid fractions: {model}/{prefix}')
        if not np.allclose(block[['hne_'+c for c in CLASSES]], expected[['hne_fraction_'+c for c in CLASSES]], atol=1e-12):
            raise ValueError(f'H&E reference mismatch: {model}')
    source_audit = audit_retrieval_sources(args, frame)
    chance = pd.read_csv(args.analysis_dir/'patient_shuffle_chance_by_fold.csv')
    paired = pd.read_csv(args.analysis_dir/'paired_model_comparisons.csv')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_audit.to_csv(args.output_dir/'painted_label_retrieval_source_audit.csv', index=False)
    plt.rcParams.update({'font.size': 16, 'axes.titlesize': 18, 'axes.labelsize': 16,
                         'xtick.labelsize': 14, 'ytick.labelsize': 14})
    fig, grid = plt.subplots(7, 3, figsize=(21, 23), gridspec_kw={'height_ratios': [1, 1, 1, 1, 1, .08, 1]})
    for spacer in grid[5]:
        spacer.remove()
    axes = np.vstack((grid[:5], grid[6:]))
    correlations = []
    for row, fold in enumerate(range(1, 6)):
        subset = frame[frame.fold.eq(fold)]
        n = subset.patient_id.nunique()
        for col, cls in enumerate(CLASSES):
            ax = axes[row, col]
            lines = []
            for model in MODELS:
                block = subset[subset.model.eq(model)]
                x, y = block['hne_'+cls].to_numpy(), block['pred_'+cls].to_numpy()
                ax.scatter(x, y, s=47, alpha=.75, color=COLORS[model], edgecolors='white', linewidths=.3)
                defined = np.unique(x).size > 1 and np.unique(y).size > 1
                rho, pvalue = spearmanr(x, y) if defined else (np.nan, np.nan)
                correlations.append({'fold': fold, 'model': model, 'phenotype': cls, 'n_patients': n,
                                     'spearman_rho': rho, 'spearman_p_raw': pvalue,
                                     'rho_defined': defined})
                lines.append(f'{METHOD_NAMES[model]}: '+(f'ρ = {rho:.2f}' if defined else 'ρ undefined (constant fraction)'))
            ax.plot([0, 1], [0, 1], '--', color='#999999', linewidth=1.1)
            ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025),
                   xlabel='H&E labelled-patch fraction' if row == 4 else '',
                   ylabel='Phenotype voxel fraction' if col == 0 else '')
            ax.tick_params(axis='x', labelbottom=(row == 4))
            ax.set_title(f'Fold {fold}: {NAMES[col].replace("Tumour ", "")}', pad=7)
            ax.text(.025, .975, '\n'.join(lines), transform=ax.transAxes, va='top', fontsize=15,
                    bbox={'facecolor': 'white', 'alpha': .88, 'edgecolor': 'none'})
            ax.grid(alpha=.15)
    for col, metric in enumerate(METRICS[:3]):
        ax = axes[5, col]
        fold_bars(ax, frame, metric, args, seed=args.seed)
        for model in MODELS:
            block = chance[chance.representation.eq('hard') & chance.model.eq(model) & chance.metric.eq(metric)].sort_values('fold')
            if block.fold.tolist() != list(range(1, 6)):
                raise ValueError(f'Missing saved permutation controls: {model}/{metric}')
            ax.plot(block.fold, block.shuffled_mean, '--o', markersize=4, markerfacecolor='white',
                    linewidth=1.3, color=COLORS[model])
        result = paired[paired.representation.eq('hard') & paired.metric.eq(metric)].iloc[0]
        ax.set_title(LABELS[metric], fontsize=17, pad=8)
        ax.set_ylabel('Error / divergence')
        ax.text(.5, .98, f'Paired folds: p = {result.paired_fold_t_p_raw:.3g}\nHolm p = {result.paired_fold_t_p_holm:.3g}',
                transform=ax.transAxes, ha='center', va='top', fontsize=14,
                bbox={'facecolor': 'white', 'alpha': .88, 'edgecolor': 'none'})
        ax.margins(y=.34)
    fig.suptitle('Fold-specific H&E agreement | Hard labels on original painted PET voxels', fontsize=24, y=.987)
    handles = [Patch(facecolor=COLORS[m], label=METHOD_NAMES[m]) for m in MODELS]
    handles.append(plt.Line2D([0], [0], color='black', linestyle='--', marker='o', markerfacecolor='white',
                             label='Within-fold patient-shuffled H&E mean (bottom row)'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .033), ncol=3, frameon=False, fontsize=16)
    fig.text(.5, .008, 'Scatter rows: held-out patients in each fold; dashed diagonal: equal fractions.\nBottom: fold means with 95% patient-bootstrap CIs and within-fold permutation controls. H&E uses the three phenotype labels.',
             ha='center', fontsize=13)
    fig.subplots_adjust(left=.065, right=.985, top=.957, bottom=.086, hspace=.20, wspace=.18)
    save_figure(fig, 'figure_oof_three_label_hne_composition_hard_fold_specific', args)
    pd.DataFrame(correlations).to_csv(args.output_dir/'hard_fold_specific_phenotype_correlations.csv', index=False)
    frame.to_csv(args.output_dir/'hard_fold_specific_patient_fractions_and_errors.csv', index=False)
    (args.output_dir/'figure_settings.json').write_text(json.dumps({
        'analysis_dir': str(args.analysis_dir), 'representation': 'hard', 'patients': 134,
        'folds': 5, 'scatter_grouping': 'separate row per outer-test fold',
        'correlations': 'within-fold Spearman rho; raw p values in CSV are descriptive and unadjusted',
        'bottom_tests': 'existing paired five-fold model comparisons, not within-fold significance tests',
        'bootstrap': args.bootstrap, 'seed': args.seed, 'new_inference_or_training': False,
        'display_names': METHOD_NAMES, 'figure_inches': [21, 23],
        'labels': 'existing argmax labels of saved, name-matched phenotype probabilities, mapped to original tumour voxels',
        'label_sources': 'same fold-specific model output folders as the prior external retrieval hotspot embeddings',
        'source_audit': 'painted_label_retrieval_source_audit.csv',
        'retrieval_representation': 'hotspot embedding; hard labels are used only for this composition analysis'}, indent=2)+'\n')
    print('[PASS] 134 unique held-out patients; five separate scatter rows; hard labels only')
    print('[PASS] All 268 patient/model map sources and phenotype identities match their retrieval model-output folders')
    print(f'[SAVED] {args.output_dir}')


if __name__ == '__main__':
    main()
