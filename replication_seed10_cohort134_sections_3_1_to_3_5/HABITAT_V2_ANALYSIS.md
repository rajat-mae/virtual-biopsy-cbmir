# Seed-10 CNN-HVox habitat-v2 analysis

This is a separate analysis. It does not overwrite the completed class-balanced spatial CNN-HVox run.

## Scientific objective

The primary endpoint is H&E-informed spatial characterisation of the PET tumour. Retrieval is a locked post-selection test, not a hyperparameter objective. Because PET and H&E are paired by patient but are not spatially registered, the output is described as a weakly supervised, H&E-informed PET habitat map rather than a histologically verified voxel map.

## Corrections relative to the first spatial CNN-HVox model

1. **Trainable local semantic space.** PET grid features and labelled H&E patches are projected into a shared space containing three learned phenotype anchors. H&E patches are trained with class-weighted anchor cross-entropy; q-weighted PET phenotype means are aligned to the same anchors and to H&E phenotype means.
2. **Stop-gradient only for the assignment.** Sinkhorn is computed from detached cosine costs, but the resulting pseudo-label loss and the anchor losses back-propagate into the PET local encoder and phenotype anchors.
3. **Empirical H&E marginals.** Sinkhorn target mass follows the patient's smoothed empirical H&E phenotype frequency. It is not forced to one-third per phenotype.
4. **No per-patient uniformity pressure.** Diversity, forced class-presence and class-balance losses are zero for primary candidates. H&E patch imbalance is handled by training-fold class weights.
5. **Quantitative PET preservation.** The network receives robust-normalised PET and `log1p(max(PET,0))`, with the latter standardised using training-patient tumour voxels only. The fold-specific statistics are saved.
6. **Conservative tumour mask downsampling.** Adaptive 3-D max pooling retains small active tumour regions on the feature grid.
7. **Map-stability selection.** Every inner-fold candidate is repeated with three seeds. Hyperparameter ranking includes patient-level map cosine, winner agreement and map JSD across repeats.
8. **Negative controls.** Final locked tests include no-spatial and within-split shuffled-H&E controls.
9. **Phenotype-specific outputs.** Separate aggressiveness, instability and suppression embeddings and quantitative phenotype descriptors are exported.

## Leakage controls

- The five seed-10 outer test folds are unchanged.
- Candidate ranking uses only the corresponding three inner validation folds.
- Quantitative PET normalisation, H&E class weights and all learned parameters are computed from the training partition.
- Retrieval, clinical stage, treatment and survival are not read during tuning or checkpoint selection.
- The shuffled-H&E control permutes donors separately within train, validation and test partitions.

## Selection domains

The selector combines percentile scores with a harmonic mean so that one strong domain cannot hide failure elsewhere:

- H&E composition JSD and macro-MAE;
- cross-patient predicted-versus-H&E phenotype correlation;
- retention of H&E phenotype variance rather than regression to a cohort centroid;
- H&E patch-anchor, PET-anchor and local cross-modal losses;
- PET-boundary-aware spatial coherence;
- three-seed map stability;
- non-collapse metrics.

## Run

```bash
cd ~/projects/vb_b4
RUNNER=replication_seed10_cohort134_sections_3_1_to_3_5/run_cnn_hvox_habitat_v2_seed10_wsl.sh

bash "$RUNNER" preflight
bash "$RUNNER" tune
bash "$RUNNER" select
bash "$RUNNER" train
bash "$RUNNER" control
bash "$RUNNER" spatial-audit
bash "$RUNNER" evaluate
bash "$RUNNER" distributions
bash "$RUNNER" hotspots
bash "$RUNNER" phenotype-retrieval
bash "$RUNNER" faithfulness
```

Or run/resume the complete sequence:

```bash
bash "$RUNNER" all
```

Set `SEED10_GPUS=0,1` to choose GPUs. Existing completed jobs are reused; add `--force` only when deliberate recomputation is required.

## Output root

`/mnt/d/data/cohort_2_OAC/seed10_replication_cohort134/runs/seed10_cnn_hvox_habitat_v2_all134`

Important subdirectories are:

- `analysis/habitat_v2_hyperparameter_selection`
- `model_outputs/cnn_hvox_habitat_v2`
- `model_outputs/cnn_hvox_no_spatial_control`
- `model_outputs/cnn_hvox_shuffled_hne_control`
- `analysis/spatial_oof_audit`
- `analysis/endpoint_external_internal_all134`
- `analysis/pet_volume_and_hotspot_class_distribution_by_fold`
- `analysis/section_3_7_cnn_spatial_painted_hotspots_3d`
- `analysis/phenotype_specific_retrieval`
- `analysis/section_3_7_hotspot_faithfulness`

The evaluation stage repeats external literature comparisons and internal ablations at k=1,3,5,7 with patient-level bootstrap intervals, paired patient tests and paired cross-fold t-tests. The faithfulness stage regenerates panels A-C and retrieval stability panels D-F at k=3,5,7.
