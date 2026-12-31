#!/usr/bin/env python3
"""Compare locked test-fold CNN-V2/QLoRA painted voxels with three H&E labels.

No fitting or prediction updates. The H&E reference uses only Aggressiveness,
Instability and Suppression labels, without balancing, smoothing or subsampling.
Patient-shuffled H&E is a composition control, not voxel localisation truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

from plot_fold_specific_spatial_painted_hotspots_3d import (
    PACKAGE, RUN_ROOT, NAMES, cnn_probabilities, qlora_probabilities)
from train_cnn_hvox_habitat_v2 import json_records, get_label, map_label

MODELS = ['cnn_v2', 'qlora']
DISPLAY = {'cnn_v2': 'CNN', 'qlora': 'QLoRA-NN'}
COLORS = {'cnn_v2': '#555555', 'qlora': '#79517F'}
CLASSES = ['aggressiveness', 'instability', 'suppression']
METRICS = ['jsd', 'composition_mae', 'entropy_abs_error', 'simpson_abs_error']
LABELS = {'jsd': 'Jensen-Shannon divergence (base 2)',
          'composition_mae': 'Mean absolute composition error',
          'entropy_abs_error': 'Absolute normalised-entropy error',
          'simpson_abs_error': 'Absolute Simpson-diversity error'}


def normalise(x):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x.sum(-1) <= 0):
        raise ValueError('Invalid phenotype distribution')
    return x/x.sum(-1, keepdims=True)


def entropy(x):
    return -np.sum(x*np.log(np.maximum(x, 1e-300)), axis=-1)/np.log(3.)


def simpson(x):
    return 1.-np.square(x).sum(-1)


def divergence(a, b):
    mid = .5*(a+b)
    return .5*np.sum(a*np.log2(np.maximum(a, 1e-300)/np.maximum(mid, 1e-300)) +
                       b*np.log2(np.maximum(b, 1e-300)/np.maximum(mid, 1e-300)), axis=-1)


def errors(pred, ref):
    return {'jsd': divergence(pred, ref),
            'composition_mae': np.abs(pred-ref).mean(-1),
            'entropy_abs_error': np.abs(entropy(pred)-entropy(ref)),
            'simpson_abs_error': np.abs(simpson(pred)-simpson(ref))}


def holm(values):
    values = np.asarray(values, dtype=float)
    result = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid])]
    if len(order):
        result[order] = np.minimum(1., np.maximum.accumulate(values[order]*np.arange(len(order), 0, -1)))
    return result


def bootstrap_fold_mean(arr, fold_ids, rng, n):
    """Patient resampling within folds; estimand is the equal-fold mean."""
    samples = np.zeros(n)
    for fold in np.unique(fold_ids):
        values = np.asarray(arr)[fold_ids == fold]
        values = values[np.isfinite(values)]
        if not len(values):
            return np.full(n, np.nan)
        samples += values[rng.integers(0, len(values), size=(n, len(values)))].mean(1)
    return samples/len(np.unique(fold_ids))


def labelled_hne(path):
    records = json_records(json.loads(path.read_text(encoding='utf-8')))
    counts = np.zeros(3, dtype=int)
    excluded = 0
    for record in records:
        label = map_label(get_label(record), NAMES)
        if label not in NAMES:
            excluded += 1
        else:
            counts[NAMES.index(label)] += 1
    if counts.sum() == 0:
        raise ValueError(f'No patches bearing one of the three H&E labels: {path}')
    # Embeddings are not required for this label-only reference.
    return counts/counts.sum(), counts, len(records), excluded


def neighbour_agreement(indices, labels):
    start = indices.min(0)
    shape = indices.max(0)-start+1
    local = indices-start
    grid = np.full(tuple(shape), -1, dtype=np.int8)
    grid[tuple(local.T)] = labels
    matches, edges = 0, 0
    for axis in range(3):
        a = [slice(None)]*3
        b = [slice(None)]*3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        left, right = grid[tuple(a)], grid[tuple(b)]
        valid = (left >= 0) & (right >= 0)
        edges += int(valid.sum())
        matches += int(((left == right) & valid).sum())
    n = len(labels)
    counts = np.bincount(labels, minlength=3)
    expected = float(np.sum(counts*(counts-1))/(n*(n-1))) if n > 1 else np.nan
    observed = matches/edges if edges else np.nan
    excess = (observed-expected)/(1.-expected) if edges and expected < 1.-1e-12 else np.nan
    return {'spatial_edges': edges, 'same_label_adjacency': observed,
            'label_shuffle_expected_adjacency': expected, 'adjacency_excess': excess}


def collect(args):
    cv = pd.read_csv(args.source_run/'folds/cv_manifest_long.csv', dtype=str)
    test = cv[cv.split.str.lower().eq('test')].copy()
    test['fold'] = test.fold.astype(int)
    test = test.sort_values(['fold', 'patient_id']).reset_index(drop=True)
    if len(test) != 134 or test.patient_id.nunique() != 134 or set(test.fold) != set(range(1, 6)):
        raise ValueError('Expected 134 unique outer-test patients across the five locked folds')
    manifest = pd.read_csv(args.source_run/'model_inputs/b3i_volume_manifest.csv', dtype=str).set_index('patient_id')
    if not manifest.index.is_unique:
        raise ValueError('Duplicate patient IDs in volume manifest')
    roots = {'cnn_v2': (args.cnn_run, 'cnn_hvox_habitat_v2'),
             'qlora': (args.qlora_run, 'nnfoundation_bbox8_qlora_habitat_v2')}
    hne_audits = {}
    for model, (root, subdir) in roots.items():
        for fold in range(1, 6):
            folder = root/f'model_outputs/{subdir}/fold_{fold}'
            saved = pd.read_csv(folder/'spatial_characterisation_metrics.csv', dtype={'patient_id': str})
            saved = saved[saved.split.str.lower().eq('test')]
            expected = set(test[test.fold.eq(fold)].patient_id)
            if saved.patient_id.duplicated().any() or set(saved.patient_id) != expected:
                raise ValueError(f'Saved predictions differ from locked test fold: {model}, {fold}')
            audit = pd.read_csv(folder/'hne_json_patch_label_audit.csv', dtype=str).set_index('patient_id')
            if not audit.index.is_unique:
                raise ValueError('Duplicate H&E audit IDs')
            hne_audits[model, fold] = audit
    distributions, hne_rows, spatial_rows, mapping_rows = [], [], [], []
    mapping_args = SimpleNamespace(token_cache=args.token_cache, bbox_margin=args.bbox_margin,
                                   target_shape=args.target_shape)
    for record in test.itertuples(index=False):
        fold, pid = record.fold, record.patient_id
        row = manifest.loc[pid]
        image, mask = nib.load(row.pet_path), nib.load(row.seg_path)
        if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, atol=1e-4, rtol=0):
            raise ValueError(f'PET/segmentation geometry mismatch: {pid}')
        indices = np.argwhere(np.asarray(mask.dataobj) == int(float(row.tumour_label)))
        if not len(indices):
            raise ValueError(f'Empty tumour mask: {pid}')
        # Read PET-only maps before reading this patient's H&E reference.
        predictions, raw_predictions, paths = {}, {}, {}
        for model in MODELS:
            if model == 'cnn_v2':
                q, path, _ = cnn_probabilities(args.cnn_run, fold, pid, indices, image.shape)
            else:
                q, path, _ = qlora_probabilities(args.qlora_run, fold, pid, indices, image.shape, row, mapping_args)
            if q.shape != (len(indices), 3):
                raise ValueError(f'Unexpected original-voxel probability dimensions: {pid}, {model}')
            if not np.isfinite(q).all() or np.any(q < 0):
                raise ValueError(f'Invalid map values: {pid}, {model}')
            raw_predictions[model], paths[model] = q, path
        common_valid = np.logical_and.reduce([raw_predictions[m].sum(1) > 0 for m in MODELS])
        if not common_valid.any():
            raise ValueError(f'No common valid painted voxels for {pid}')
        compared_indices = indices[common_valid]
        for model in MODELS:
            q = normalise(raw_predictions[model][common_valid])
            hard = q.argmax(1)
            predictions[model] = {'hard': np.bincount(hard, minlength=3)/len(hard), 'soft': q.mean(0)}
            spatial_rows.append({'patient_id': pid, 'fold': fold, 'model': model,
                                 **neighbour_agreement(compared_indices, hard)})
            mapping_rows.append({'patient_id': pid, 'fold': fold, 'model': model, 'split': 'test',
                                 'map_path': str(paths[model]), 'tumour_voxels': len(indices),
                                 'native_valid_voxels': int(np.sum(raw_predictions[model].sum(1) > 0)),
                                 'compared_voxels': int(common_valid.sum()),
                                 'excluded_zero_probability_voxels': int((~common_valid).sum()),
                                 'mapping_coverage': float(common_valid.mean())})
        ref = None
        for model in MODELS:
            audited = hne_audits[model, fold].loc[pid]
            if audited.status != 'ok':
                raise ValueError(f'H&E audit failed: {pid}, {model}')
            path = Path(audited.json_path)
            distribution, counts, total, excluded = labelled_hne(path)
            if ref is not None and not np.array_equal(counts, ref_counts):
                raise ValueError(f'The two experiments do not share the same H&E label counts: {pid}')
            ref, ref_counts = distribution, counts
        hne_rows.append({'patient_id': pid, 'fold': fold, 'hne_json': str(path),
                         'total_hne_records': total, 'included_three_label_patches': int(counts.sum()),
                         'excluded_other_or_unknown_records': excluded,
                         **{f'hne_count_{c}': int(counts[i]) for i, c in enumerate(CLASSES)},
                         **{f'hne_fraction_{c}': float(ref[i]) for i, c in enumerate(CLASSES)}})
        for model in MODELS:
            for representation, pred in predictions[model].items():
                distributions.append({'patient_id': pid, 'fold': fold, 'model': model,
                    'representation': representation,
                    **{f'pred_{c}': float(pred[i]) for i, c in enumerate(CLASSES)},
                    **{f'hne_{c}': float(ref[i]) for i, c in enumerate(CLASSES)},
                    **{k: float(v) for k, v in errors(pred, ref).items()},
                    'pred_entropy': float(entropy(pred)), 'hne_entropy': float(entropy(ref)),
                    'entropy_bias': float(entropy(pred)-entropy(ref)),
                    'pred_effective_phenotypes': float(3.**entropy(pred)),
                    'hne_effective_phenotypes': float(3.**entropy(ref)),
                    'supported_missing_rate': float(np.sum((ref >= args.support_threshold) & (pred == 0.))/max(np.sum(ref >= args.support_threshold), 1))})
        print(f'[OK] held-out fold {fold} {pid}: {common_valid.sum()}/{len(indices)} common PET voxels; {counts.sum()} three-label H&E patches', flush=True)
    return pd.DataFrame(distributions), pd.DataFrame(hne_rows), pd.DataFrame(spatial_rows), pd.DataFrame(mapping_rows)


def analyse(data, args):
    rng = np.random.default_rng(args.seed)
    summaries, paired, chance, fold_chance, correlations, null_frames = [], [], [], [], [], []
    for representation in ('hard', 'soft'):
        frames = {model: data[(data.representation == representation) & (data.model == model)].sort_values(['fold', 'patient_id']) for model in MODELS}
        a, b = frames['cnn_v2'], frames['qlora']
        if list(zip(a.fold, a.patient_id)) != list(zip(b.fold, b.patient_id)):
            raise ValueError('Unpaired model results')
        fold_ids = a.fold.to_numpy()
        ref = a[[f'hne_{c}' for c in CLASSES]].to_numpy()
        preds = {model: frames[model][[f'pred_{c}' for c in CLASSES]].to_numpy() for model in MODELS}
        null = {model: {metric: np.zeros((args.permutations, 5)) for metric in METRICS} for model in MODELS}
        for fold in range(1, 6):
            idx = np.flatnonzero(fold_ids == fold)
            # The same fold-restricted label permutation is applied to both models.
            perms = np.array([rng.permutation(len(idx)) for _ in range(args.permutations)])
            shuffled_ref = ref[idx][perms]
            for model in MODELS:
                for metric, values in errors(preds[model][idx][None], shuffled_ref).items():
                    null[model][metric][:, fold-1] = values.mean(1)
        for model, frame in frames.items():
            for metric in METRICS:
                fold_means = frame.groupby('fold')[metric].mean().to_numpy()
                observed = float(fold_means.mean())
                boot = bootstrap_fold_mean(frame[metric].to_numpy(), fold_ids, rng, args.bootstrap)
                lo, hi = np.quantile(boot, [.025, .975])
                summaries.append({'representation': representation, 'model': model, 'metric': metric,
                                  'n_patients': len(frame), 'n_folds': 5, 'mean': observed,
                                  'fold_sd': float(fold_means.std(ddof=1)), 'ci95_low': lo, 'ci95_high': hi})
                null_mean = null[model][metric].mean(1)
                null_average = float(null_mean.mean())
                chance.append({'representation': representation, 'model': model, 'metric': metric,
                               'observed_equal_fold_mean': observed, 'shuffled_hne_mean': null_average,
                               'improvement_vs_shuffle': null_average-observed,
                               'permutation_p_lower': float((1+np.sum(null_mean <= observed+1e-12))/(args.permutations+1)),
                               'permutations': args.permutations})
                for fold in range(1, 6):
                    observed_fold = float(frame.loc[frame.fold.eq(fold), metric].mean())
                    shuffled_values = null[model][metric][:, fold-1]
                    fold_chance.append({'representation': representation, 'model': model, 'metric': metric,
                        'fold': fold, 'observed_mean': observed_fold, 'shuffled_mean': shuffled_values.mean(),
                        'shuffled_p025': np.quantile(shuffled_values, .025),
                        'shuffled_p975': np.quantile(shuffled_values, .975),
                        'improvement_vs_shuffle': shuffled_values.mean()-observed_fold,
                        'permutation_p_lower': (1+np.sum(shuffled_values <= observed_fold+1e-12))/(args.permutations+1)})
                null_frames.append(pd.DataFrame({'representation': representation, 'model': model,
                    'metric': metric, 'permutation': np.arange(1, args.permutations+1), 'null_equal_fold_mean': null_mean}))
            for target in (*CLASSES, 'entropy'):
                x = frame.hne_entropy.to_numpy() if target == 'entropy' else frame[f'hne_{target}'].to_numpy()
                y = frame.pred_entropy.to_numpy() if target == 'entropy' else frame[f'pred_{target}'].to_numpy()
                result = stats.spearmanr(x, y) if np.ptp(x) > 0 and np.ptp(y) > 0 else (np.nan, np.nan)
                correlations.append({'representation': representation, 'model': model, 'target': target,
                                     'spearman_rho': float(result[0]), 'p_raw_descriptive': float(result[1])})
        for metric in METRICS:
            delta = a[metric].to_numpy()-b[metric].to_numpy()
            fold_delta = np.array([delta[fold_ids == f].mean() for f in range(1, 6)])
            if np.std(fold_delta, ddof=1) < 1e-15:
                p = 1. if np.allclose(fold_delta, 0.) else 0.
            else:
                p = float(stats.ttest_1samp(fold_delta, 0.).pvalue)
            lo, hi = np.quantile(bootstrap_fold_mean(delta, fold_ids, rng, args.bootstrap), [.025, .975])
            paired.append({'representation': representation, 'metric': metric,
                'comparison': 'CNN-V2 minus QLoRA; negative favours CNN-V2', 'n_folds': 5, 'n_patients': len(a),
                'equal_fold_mean_difference': fold_delta.mean(), 'ci95_low': lo, 'ci95_high': hi,
                'paired_fold_t_p_raw': p,
                'cohens_dz_fold': float(fold_delta.mean()/fold_delta.std(ddof=1)) if fold_delta.std(ddof=1) > 1e-15 else np.nan})
    summary, paired, chance = pd.DataFrame(summaries), pd.DataFrame(paired), pd.DataFrame(chance)
    # Families: all 8 primary model comparisons; all 16 composition-chance tests.
    paired['paired_fold_t_p_holm'] = holm(paired.paired_fold_t_p_raw)
    chance['permutation_p_holm'] = holm(chance.permutation_p_lower)
    return summary, paired, chance, pd.DataFrame(fold_chance), pd.DataFrame(correlations), pd.concat(null_frames, ignore_index=True)


def save_figure(fig, stem, args):
    fig.savefig(args.output_dir/(stem+'.png'), dpi=args.dpi, bbox_inches='tight', facecolor='white')
    fig.savefig(args.output_dir/(stem+'.pdf'), bbox_inches='tight', facecolor='white')
    fig.savefig(args.output_dir/(stem+'_preview.png'), dpi=100, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def fold_bars(ax, frame, metric, args, seed=10):
    rng = np.random.default_rng(seed)
    x = np.arange(1, 6)
    for model, offset in zip(MODELS, [-.18, .18]):
        block = frame[frame.model.eq(model)]
        means, low, high = [], [], []
        for fold in x:
            vals = block.loc[block.fold.eq(fold), metric].to_numpy(float)
            vals = vals[np.isfinite(vals)]
            mean = float(vals.mean()) if len(vals) else np.nan
            if len(vals):
                boots = vals[rng.integers(0, len(vals), size=(args.bootstrap, len(vals)))].mean(1)
                a, b = np.quantile(boots, [.025, .975])
            else:
                a, b = np.nan, np.nan
            means.append(mean)
            low.append(max(0., mean-a))
            high.append(max(0., b-mean))
        ax.bar(x+offset, means, .32, color=COLORS[model], edgecolor='black', linewidth=.6,
               yerr=[low, high], capsize=3, label=DISPLAY[model], alpha=.90)
    ax.set_xticks(x)
    ax.set_xlabel('Locked outer-test fold')
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)


def plot_composition(data, paired, fold_chance, correlations, representation, args):
    frame = data[data.representation.eq(representation)]
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    for i, cls in enumerate(CLASSES):
        ax = axes[0, i]
        for model in MODELS:
            block = frame[frame.model.eq(model)]
            ax.scatter(block[f'hne_{cls}'], block[f'pred_{cls}'], s=26, alpha=.55,
                       color=COLORS[model], edgecolors='none')
        ax.plot([0, 1], [0, 1], '--', color='#999999', linewidth=1.2)
        ax.set(xlim=(-.025, 1.025), ylim=(-.025, 1.025),
               xlabel='H&E labelled-patch fraction', ylabel='Painted-voxel fraction' if representation == 'hard' else 'Mean voxel probability')
        ax.set_title(f'{chr(65+i)}. {NAMES[i].replace("Tumour ", "")}')
        lines = []
        for model in MODELS:
            c = correlations[(correlations.representation == representation) & (correlations.model == model) & (correlations.target == cls)].iloc[0]
            lines.append(f'{DISPLAY[model]}: Spearman rho = {c.spearman_rho:.2f}')
        ax.text(.03, .97, '\n'.join(lines), transform=ax.transAxes, va='top', fontsize=11,
                bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none'})
        ax.grid(alpha=.15)
    for i, metric in enumerate(METRICS[:3]):
        ax = axes[1, i]
        fold_bars(ax, frame, metric, args)
        for model in MODELS:
            block = fold_chance[(fold_chance.representation == representation) & (fold_chance.model == model) & (fold_chance.metric == metric)].sort_values('fold')
            ax.plot(block.fold, block.shuffled_mean, '--o', markersize=4,
                    markerfacecolor='white', linewidth=1.3, color=COLORS[model])
        p = paired[(paired.representation == representation) & (paired.metric == metric)].iloc[0]
        ax.set_title(f'{chr(68+i)}. {LABELS[metric]}\nLower is closer to H&E', fontsize=14)
        ax.set_ylabel('Error / divergence')
        ax.text(.5, .98, f'CNN vs QLoRA: paired fold p={p.paired_fold_t_p_raw:.3g}; Holm p={p.paired_fold_t_p_holm:.3g}',
                transform=ax.transAxes, ha='center', va='top', fontsize=10,
                bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none'})
        ax.margins(y=.22)
    kind = 'Hard labels on original painted PET voxels' if representation == 'hard' else 'Soft probabilities on original PET tumour voxels'
    fig.suptitle(f'Three-label H&E agreement | {kind} | 134 held-out patients', fontsize=19, y=.985)
    handles = [Patch(facecolor=COLORS[m], label=DISPLAY[m]) for m in MODELS]
    handles.append(plt.Line2D([0], [0], color='black', linestyle='--', marker='o', markerfacecolor='white', label='Patient-shuffled H&E mean (within fold)'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .047), ncol=3, frameon=False, fontsize=12)
    fig.text(.5, .014, 'Bars: fold means with 95% patient-bootstrap CIs. Dashed curves: reference-patient permutation control.\nH&E uses only Aggressiveness, Instability and Suppression; no smoothing or class balancing.',
             ha='center', fontsize=11)
    fig.subplots_adjust(left=.06, right=.98, bottom=.15, top=.92, hspace=.36, wspace=.30)
    save_figure(fig, f'figure_oof_three_label_hne_composition_{representation}', args)


def plot_heterogeneity(data, spatial, chance, null, args):
    frame = data[data.representation.eq('hard')]
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    for i, (xname, yname, title, limits) in enumerate([
        ('hne_entropy', 'pred_entropy', 'A. Phenotype diversity: normalised entropy', (0, 1)),
        ('hne_effective_phenotypes', 'pred_effective_phenotypes', 'B. Effective number of phenotypes', (1, 3))]):
        ax = axes[0, i]
        for model in MODELS:
            block = frame[frame.model.eq(model)]
            ax.scatter(block[xname], block[yname], color=COLORS[model], s=27, alpha=.55, edgecolors='none')
        ax.plot(limits, limits, '--', color='#999999')
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('Three-label H&E reference')
        ax.set_ylabel('Hard painted-voxel distribution')
        ax.grid(alpha=.15)
    fold_bars(axes[0, 2], frame, 'entropy_bias', args)
    axes[0, 2].axhline(0., color='black', linewidth=.8)
    axes[0, 2].set_title('C. Diversity bias by fold', fontsize=14)
    axes[0, 2].set_ylabel('PET entropy minus H&E entropy')
    ax = axes[1, 0]
    lines = []
    for model in MODELS:
        block = null[(null.representation == 'hard') & (null.model == model) & (null.metric == 'jsd')]
        result = chance[(chance.representation == 'hard') & (chance.model == model) & (chance.metric == 'jsd')].iloc[0]
        ax.hist(block.null_equal_fold_mean, bins=35, histtype='step', linewidth=1.8, color=COLORS[model])
        ax.axvline(result.observed_equal_fold_mean, color=COLORS[model], linewidth=2.2)
        lines.append(f'{DISPLAY[model]}: permutation p={result.permutation_p_lower:.3g}')
    ax.set_title('D. Agreement versus patient-shuffled H&E', fontsize=14)
    ax.set_xlabel('Mean composition JSD (lower is better)')
    ax.set_ylabel('Permutation count')
    ax.text(.03, .97, '\n'.join(lines)+'\nSolid lines: observed; outlines: shuffled null',
            transform=ax.transAxes, va='top', fontsize=10,
            bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none'})
    fold_bars(axes[1, 1], spatial, 'adjacency_excess', args)
    axes[1, 1].axhline(0., color='black', linestyle='--', linewidth=1)
    axes[1, 1].set_title('E. Spatial coherence\nversus label-shuffled expectation', fontsize=13)
    axes[1, 1].set_ylabel('Normalised same-label adjacency excess')
    fold_bars(axes[1, 2], frame, 'supported_missing_rate', args)
    axes[1, 2].set_title('F. H&E-supported phenotypes\nabsent from painted map', fontsize=13)
    axes[1, 2].set_ylabel(f'Missing-class fraction (H&E support >= {args.support_threshold:.0%})')
    fig.suptitle('Heterogeneity of the painted maps | three-label H&E reference | locked test folds', fontsize=18, y=.985)
    fig.legend(handles=[Patch(facecolor=COLORS[m], label=DISPLAY[m]) for m in MODELS],
               loc='lower center', bbox_to_anchor=(.5, .055), ncol=2, frameon=False, fontsize=12)
    fig.text(.5, .016, 'Error bars: 95% patient-bootstrap CIs within each fold. A-D and F assess patient-level composition/diversity agreement.\nE assesses coherence against random placement with the same class counts; it does not validate spatial biological localisation.', ha='center', fontsize=11)
    fig.subplots_adjust(left=.06, right=.98, bottom=.16, top=.92, hspace=.42, wspace=.31)
    save_figure(fig, 'figure_oof_three_label_hne_heterogeneity_and_chance', args)


def plot_heatmap(data, args, representation='hard'):
    if representation not in ('hard', 'soft'):
        raise ValueError('Heatmap representation must be hard or soft')
    frame = data[data.representation.eq(representation)]
    order = frame[frame.model.eq('cnn_v2')].sort_values(['fold', 'hne_entropy', 'patient_id'])
    ids = order.patient_id.tolist()
    folds = order.fold.to_numpy()
    if len(ids) != 134 or len(set(ids)) != 134 or set(folds) != set(range(1, 6)):
        raise ValueError('Heatmap must include all 134 unique held-out patients in five folds')
    fig, axes = plt.subplots(3, 1, figsize=(22, 8), sharex=True)
    for i, cls in enumerate(CLASSES):
        values = [order[f'hne_{cls}'].to_numpy()]
        for model in MODELS:
            block = frame[frame.model.eq(model)].set_index('patient_id').loc[ids]
            values.append(block[f'pred_{cls}'].to_numpy())
        im = axes[i].imshow(np.vstack(values), cmap='magma', vmin=0., vmax=1., aspect='auto', interpolation='nearest')
        axes[i].set_yticks([0, 1, 2], ['H&E labels', 'CNN', 'QLoRA-NN'])
        axes[i].set_title(NAMES[i], fontsize=15)
        for fold in range(1, 6):
            ix = np.flatnonzero(folds == fold)
            axes[i].axvline(ix[0]-.5, color='white', linewidth=1.3)
            if i == 0:
                axes[i].text(ix.mean(), 1.30, f'Outer-test fold {fold}', ha='center', fontsize=11,
                             transform=axes[i].get_xaxis_transform())
    axes[-1].set_xticks([])
    axes[-1].set_xlabel('Each column = one held-out patient; all 134 patients shown, sorted by H&E diversity within each fold', labelpad=12)
    fig.subplots_adjust(left=.10, right=.91, top=.88, bottom=.12, hspace=.48)
    cb = fig.colorbar(im, cax=fig.add_axes([.93, .20, .012, .62]))
    cb.set_label('Phenotype fraction' if representation == 'hard' else 'H&E fraction / mean PET phenotype probability')
    title = 'Patient-matched H&E and painted-voxel phenotype composition' if representation == 'hard' else 'Patient-matched H&E and soft PET phenotype composition'
    fig.suptitle(title, fontsize=18, y=.98)
    if representation == 'soft':
        fig.text(.5, .015, 'PET rows: mean phenotype probability over valid original tumour voxels; H&E row: three-label patch fraction. No argmax or attention weighting.', ha='center', fontsize=11)
    stem = 'figure_oof_three_label_hne_patient_composition' + ('_soft' if representation == 'soft' else '')
    save_figure(fig, stem, args)


def write_report(summary, paired, chance, hne, args):
    lines = ['# Three-label H&E versus painted PET habitats', '',
        '134 unique held-out patients; five locked outer-test folds. No retraining or test-set parameter selection.', '',
        'Only the H&E labels Tumour Aggressiveness, Tumour Instability and Tumour Suppression are included. '
        'Every record carrying one of these labels contributes equally; embeddings are not required. '
        'Other/unknown records are excluded. Reference fractions are unsmoothed, unbalanced and unsampled.', '',
        f'Included H&E patches: {int(hne.included_three_label_patches.sum())}; '
        f'excluded other/unknown records: {int(hne.excluded_other_or_unknown_records.sum())}.', '',
        'Hard fractions count the original PET tumour voxels with valid probabilities in both models. Soft fractions average their three probabilities. '
        'Zero-probability voxels are excluded from BOTH models using a common mask and are not assigned an arbitrary phenotype; '
        'the mapping audit records every exclusion and coverage. '
        'Entropy is normalised by log(3); effective phenotype count is exp(Shannon entropy); Simpson diversity is 1-sum(p^2). '
        'JSD uses base-2 logarithms and ranges from 0 to 1. Lower error is better.', '']
    for rep in ('hard', 'soft'):
        lines += [f'## {rep.capitalize()} distribution comparison', '',
                  '| Metric | CNN-V2 mean [95% CI] | QLoRA mean [95% CI] | CNN minus QLoRA | Paired fold p | Holm p |',
                  '|---|---|---|---|---|---|']
        for metric in METRICS:
            blocks = [summary[(summary.representation == rep) & (summary.model == m) & (summary.metric == metric)].iloc[0] for m in MODELS]
            pair = paired[(paired.representation == rep) & (paired.metric == metric)].iloc[0]
            formatted = [f'{x["mean"]:.4f} [{x.ci95_low:.4f}, {x.ci95_high:.4f}]' for x in blocks]
            lines.append(f'| {metric} | {formatted[0]} | {formatted[1]} | {pair.equal_fold_mean_difference:.4f} | {pair.paired_fold_t_p_raw:.4g} | {pair.paired_fold_t_p_holm:.4g} |')
        lines += ['', 'Negative CNN-minus-QLoRA differences favour CNN-V2. Tests compare five paired fold means; '
                  'CIs resample patients within fold and average the five fold means equally. '
                  'Holm adjustment covers all eight model comparisons (four metrics, two representations).', '']
        for model in MODELS:
            result = chance[(chance.representation == rep) & (chance.model == model) & (chance.metric == 'jsd')].iloc[0]
            lines.append(f'- {DISPLAY[model]}: observed JSD {result.observed_equal_fold_mean:.4f}; '
                         f'within-fold patient-shuffled H&E JSD {result.shuffled_hne_mean:.4f}; '
                         f'one-sided permutation p={result.permutation_p_lower:.4g}; Holm p={result.permutation_p_holm:.4g}.')
        lines.append('')
    lines += ['## Interpretation limits', '',
        'Closer composition/diversity estimates indicate closer agreement with the available three-label H&E reference, '
        'not independently established whole-tumour biological ground truth. A small patient-permutation p-value supports '
        'patient-specific association beyond random H&E pairing; it does not prove individual voxel localisation.', '',
        'Randomly moving labels within the same tumour preserves its class fractions and diversity exactly. '
        'Therefore composition tests cannot rule out random placement. The spatial-coherence panel instead compares '
        'six-neighbour agreement with the exact expected agreement after random placement of the same label counts. '
        'A positive excess shows spatial organisation, which may also reflect spatial regularisation or token size. '
        'Single-class maps have undefined normalised excess and are excluded from that panel only; their counts are saved. '
        'Registered PET/H&E locations or independent local pathology are needed to validate anatomical habitat localisation.', '',
        'The reference samples H&E patches; PET fractions sample 3-D tumour voxels. Biopsy sampling and differing sampling '
        'domains can produce genuine disagreement. All conclusions are conditional on the quality of the existing H&E labels.']
    (args.output_dir/'comparison_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, default=PACKAGE/'runs/seed10_nested')
    p.add_argument('--cnn-run', type=Path, default=RUN_ROOT/'seed10_cnn_hvox_habitat_v2_all134')
    p.add_argument('--qlora-run', type=Path, default=RUN_ROOT/'seed10_nnfoundation_bbox8_qlora_habitat_v2_all134')
    p.add_argument('--token-cache', type=Path)
    p.add_argument('--output-dir', type=Path, default=RUN_ROOT/'seed10_cnn_hvox_habitat_v2_all134/analysis/oof_three_label_hne_cnn_vs_qlora')
    p.add_argument('--permutations', type=int, default=5000)
    p.add_argument('--bootstrap', type=int, default=5000)
    p.add_argument('--seed', type=int, default=10)
    p.add_argument('--bbox-margin', type=int, default=8)
    p.add_argument('--target-shape', default='192,192,192')
    p.add_argument('--support-threshold', type=float, default=.05)
    p.add_argument('--dpi', type=int, default=250)
    p.add_argument('--cpu-threads', type=int, default=1, help='CPU threads for small-grid trilinear interpolation')
    p.add_argument('--reuse-collected', action='store_true', help='Reuse this output folder\'s previously checked per-patient distributions; do not reread maps')
    args = p.parse_args()
    args.target_shape = np.array([int(x) for x in args.target_shape.split(',')])
    if args.target_shape.shape != (3,) or np.any(args.target_shape <= 0) or not 0 < args.support_threshold < 1:
        p.error('Invalid target shape or support threshold')
    if min(args.bootstrap, args.permutations) < 100:
        p.error('Use at least 100 bootstrap and permutation draws')
    if args.cpu_threads < 1:
        p.error('--cpu-threads must be positive')
    import torch
    torch.set_num_threads(args.cpu_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = {'source_run': str(args.source_run.resolve()), 'cnn_run': str(args.cnn_run.resolve()),
              'qlora_run': str(args.qlora_run.resolve()), 'token_cache': str(args.token_cache.resolve()) if args.token_cache else None,
              'bbox_margin': args.bbox_margin, 'target_shape': args.target_shape.tolist(),
              'support_threshold': args.support_threshold, 'reference': 'three-label H&E records only, unsmoothed, all labelled patches'}
    settings_path = args.output_dir/'collection_settings.json'
    names = ['oof_patient_distributions_and_errors.csv', 'hne_three_label_reference.csv',
             'oof_spatial_coherence.csv', 'original_voxel_mapping_audit.csv']
    if args.reuse_collected:
        if json.loads(settings_path.read_text()) != inputs:
            raise ValueError('Collection settings differ; rerun without --reuse-collected')
        data, hne, spatial, mapping = [pd.read_csv(args.output_dir/name, dtype={'patient_id': str}) for name in names]
        if len(data) != 536 or len(hne) != 134 or hne.patient_id.nunique() != 134 or len(mapping) != 268 or not mapping.mapping_coverage.gt(0.).all():
            raise ValueError('Incomplete collected results; rerun without --reuse-collected')
    else:
        data, hne, spatial, mapping = collect(args)
        for name, frame in zip(names, [data, hne, spatial, mapping]):
            frame.to_csv(args.output_dir/name, index=False)
        settings_path.write_text(json.dumps(inputs, indent=2)+'\n')
    summary, paired, chance, fold_chance, correlations, null = analyse(data, args)
    for name, frame in [('summary_equal_fold_means_bootstrap.csv', summary),
                        ('paired_model_comparisons.csv', paired), ('patient_shuffle_chance_tests.csv', chance),
                        ('patient_shuffle_chance_by_fold.csv', fold_chance),
                        ('phenotype_and_diversity_correlations.csv', correlations), ('permutation_null_distributions.csv', null)]:
        frame.to_csv(args.output_dir/name, index=False)
    data.groupby(['representation', 'model', 'fold'])[METRICS].mean().reset_index().to_csv(args.output_dir/'fold_means.csv', index=False)
    spatial.groupby(['model', 'fold']).agg(n_patients=('patient_id', 'size'),
        n_defined_excess=('adjacency_excess', 'count'), mean_adjacency_excess=('adjacency_excess', 'mean')).reset_index().to_csv(args.output_dir/'spatial_coherence_fold_summary.csv', index=False)
    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 15, 'axes.labelsize': 12})
    for representation in ('hard', 'soft'):
        plot_composition(data, paired, fold_chance, correlations, representation, args)
    plot_heterogeneity(data, spatial, chance, null, args)
    for representation in ('hard', 'soft'):
        plot_heatmap(data, args, representation)
    write_report(summary, paired, chance, hne, args)
    (args.output_dir/'analysis_settings.json').write_text(json.dumps({
        'bootstrap': args.bootstrap, 'permutations': args.permutations, 'seed': args.seed,
        'patient_shuffle': 'within each held-out fold; same permutations for both models',
        'model_test': 'two-sided paired t-test of five fold-mean differences',
        'interval': 'patient bootstrap within fold; equal fold weighting',
        'correction': 'Holm, separately across 8 model tests and 16 chance tests',
        'labels': NAMES, 'spatial_control': 'exact finite-count expected 6-neighbour categorical agreement'}, indent=2)+'\n')
    print(f'[PASS] 134 unique held-out patients; minimum common original-voxel coverage {mapping.mapping_coverage.min():.4%}')
    print(paired[['representation', 'metric', 'equal_fold_mean_difference', 'paired_fold_t_p_raw', 'paired_fold_t_p_holm']].to_string(index=False))
    print(f'[SAVED] {args.output_dir}')


if __name__ == '__main__':
    main()
