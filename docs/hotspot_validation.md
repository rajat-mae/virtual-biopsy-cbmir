# Held-out validation of PET hotspot relevance

## Purpose and claim boundary

This protocol responds to the concern that retrieval improvement does not, by itself, establish that attention maps represent clinically or biologically meaningful regions. Three complementary validation analyses are implemented:

1. **Retrieval faithfulness:** removing high-attention PET tiles should cause a larger retrieval-performance decline than removing matched random or low-attention tiles.
2. **Anatomical localisation:** attention should be enriched in clinician-defined tumour tissue compared with patient-matched normal oesophagus, with ambiguous tumour-boundary tissue excluded from the clean-normal comparator.
3. **Non-spatial histopathology concordance:** because PET and H&E are not spatially co-registered, similarity induced by attention-selected PET regions is compared with independent patient-level H&E phenotype similarity rather than claiming PET-to-microscopy spatial correspondence.

These analyses support the terminology **histopathology-informed PET hotspots** when positive. They do not establish a histologically proven biopsy target; that would require spatial PET–H&E registration or prospectively sampled hotspot-guided biopsies.

## Independence requirements

| Data item | Permitted use in this protocol | Restriction |
|---|---|---|
| Fold-specific B1/B2/B3 checkpoint | Generate PET-only attention and embeddings | Must be trained without the outer test patients. |
| Tumour mask | Label held-out attention tiles for localisation | Must not define model attention inputs in the primary `input_scope=all` analysis. |
| Normal oesophagus mask | Define clean normal comparator | Boundary area adjacent to tumour is excluded. |
| PET SUV volume | Optional secondary high-SUV control and intratumour plausibility measures | State uptake units and preprocessing explicitly. |
| Independent H&E phenotype CSV | Evaluate patient-level concordance after PET inference | Do not reuse the same heuristic pseudo-labels used in B2 or B3 training as confirmatory targets. |

The primary localisation run evaluates attention produced over all available PET tiles in the prepared evaluation crop. A sensitivity analysis may use `input_scope=oesophagus`, but it must be reported as annotation-defined ROI evaluation because it uses the union of tumour and normal masks to select inputs.

## Required input files

### Mask manifest

Create a CSV following `examples/data/hotspot_mask_manifest_template.csv`:

| Column | Required | Description |
|---|---:|---|
| `patient_id` | Yes | Matches PET JSON/CV-manifest patient identifier. |
| `tumour_mask_path` | Yes | 3-D binary tumour mask. |
| `normal_mask_path` | Yes | Patient-matched 3-D binary normal oesophagus mask. Must not overlap tumour. |
| `pet_volume_path` | No | PET volume aligned to masks; enables SUV/heterogeneity and high-SUV deletion controls. |

`.npy` masks are assumed to use `Z,Y,X`, matching PET JSON coordinates. **The PET tile-embedding JSON used for this validation must include tiles from both tumour and normal oesophagus (or a broader oesophageal crop); if the current JSON contains lesion/Module-1-retained tiles only, regenerate the PET tile embeddings over the expanded evaluation field of view before running localisation.** NIfTI masks may be used after installing the optional medical-image dependencies; explicitly set the axis order when converting the NIfTI array to PET-coordinate order.

### Independent H&E phenotype table

Create a CSV following `examples/data/hne_validation_phenotypes_template.csv`. The preferred continuous targets are quantitative H&E measurements not used in B2 or B3 training, for example tumour-cell fraction, stromal fraction, lymphocyte density, necrosis fraction, nuclear morphology measurements or predeclared pathway measurements. Pathologist-reviewed grade or independently constructed morphology clusters can be added as secondary categorical endpoints in later analyses.

Do not treat the weak nearest-H&E subtype pseudo-labels used in B2 or B3 as independent biological ground truth.

## Step 1: prepare held-out anatomical tile labels

The first command maps every PET tile coordinate in the JSON files to tumour, clean-normal, boundary/mixed or other tissue. It does not compute model attention.

```bash
python scripts/validation/prepare_hotspot_roi_manifest.py \
  --mask_manifest_csv data/hotspot_validation/mask_manifest.csv \
  --pet_json_folder data/pet_tile_embeddings \
  --out_csv data/hotspot_validation/tile_region_assignments.csv \
  --tile_size 5,5,5 --coord_mode center \
  --min_overlap 0.50 --boundary_dilation_voxels 2 \
  --mask_axis_order zyx
```

Tile rules are:

- `tumour`: at least 50% of the tile overlaps the tumour mask.
- `normal_clean`: at least 50% overlaps the normal oesophagus mask after removal of a dilated tumour boundary.
- `boundary_or_mixed`: overlaps tumour/normal/boundary but does not meet a clean-label rule.
- `other`: does not overlap either annotated tissue class.

For every tile, the table stores overlap fractions and, when a PET volume is supplied, `suvmean`, `suvmax`, local PET variance and local coefficient of variation.

## Step 2: export fold-specific PET representations and counterfactuals

This step loads the student checkpoint separately for every fold and each internal method. It generates unmodified attention maps, deletion counterfactual embeddings and top/low/random-subset representations. Use only fold-specific B1/B2/B3 checkpoints regenerated using the corrected persistent AdamW implementation.

```bash
python scripts/validation/export_hotspot_validation_cv.py \
  --model 'B1=configs/cv/b1_fold_{fold}.yaml::results/cv/fold_{fold}/B1/student_pet_only.pt' \
  --model 'B2=configs/cv/b2_fold_{fold}.yaml::results/cv/fold_{fold}/B2/student_pet_only.pt' \
  --model 'B3=configs/cv/b3_fold_{fold}.yaml::results/cv/fold_{fold}/B3/student_pet_only.pt' \
  --cv_manifest_csv data/splits/cv5_seed0/cv_manifest_long.csv \
  --tile_region_csv data/hotspot_validation/tile_region_assignments.csv \
  --pet_json_folder data/pet_tile_embeddings \
  --fractions 0.05,0.10,0.20,0.30 --random_repeats 100 \
  --input_scope all --candidate_scope all --device cpu --seed 0 \
  --out_dir results/hotspot_validation/representations
```

For each fold and method, the exporter writes:

| Output | Purpose |
|---|---|
| `tile_attention_test.csv` | Tile-level attention values and held-out anatomical labels for test patients. |
| `hotspot_validation_embeddings.npz` / `z_hot_full`, `z_global_full` | Unmodified representations for all fold patients. |
| `z_delete_high_*`, `z_delete_low_*`, `z_delete_random_*` | Test-query embeddings after deletion of high-, low- or random-attention tiles. |
| `z_delete_high_suv_*` | Optional high-SUV deletion comparator, present only if aligned PET volumes are supplied. |
| `z_top_subset_*`, `z_low_subset_*`, `z_random_subset_*` | Region-selected embeddings for non-spatial H&E concordance. |

## Validation 1: retrieval faithfulness by deletion

For each test query, gallery embeddings remain unmodified and are obtained from the training split. The query is rerun after removing identical numbers of tiles under the following conditions: highest attention, lowest attention, random selection and optional highest SUV. Random deletion is repeated 100 times.

The primary endpoint is the paired difference in retrieval loss at 10% deletion:

\[
\Delta_{\mathrm{faith}} =
\left(M_{\mathrm{original}} - M_{\mathrm{delete\ high}}\right)
-
\left(M_{\mathrm{original}} - M_{\mathrm{delete\ random}}\right),
\]

where the primary metric is `mAP@5`. A positive value indicates that attention-selected tiles are more functionally important for retrieval than equally sized random deletions. Secondary metrics are `nDCG@5`, `mMV@5`, `MRR@5`, `Precision@5` and `Recall@5`.

Interpretation must remain specific: this analysis validates model reliance on hotspots, not biological identity of those hotspots.

## Validation 2: tumour versus normal-oesophagus localisation

Only test-patient tiles labelled `tumour` or `normal_clean` are included. Per patient, the evaluator calculates:

| Metric | Interpretation |
|---|---|
| Log tumour-to-normal mean-attention enrichment | Whether tumour tiles receive higher average attention than clean normal oesophagus. |
| Prevalence-adjusted attention mass | Whether tumour attention exceeds that expected from tumour tile prevalence. |
| Attention AUROC and AUPRC | Whether tile-level attention discriminates tumour from clean normal tissue. |
| Precision and lift among the top 10% attention tiles | Whether the strongest hotspots are enriched for tumour tissue. |

When `pet_volume_path` is provided, an additional within-tumour analysis compares the top 10% and bottom 10% tumour-attention tiles for SUVmean, SUVmax, local variance and local coefficient of variation. This identifies metabolic plausibility or intratumour heterogeneity, but is not direct histopathological validation.

## Validation 3: held-out H&E concordance without spatial registration

The analysis is performed at the patient-similarity level. For each fold, independent H&E features are standardised using gallery/training patients only. For each held-out query, H&E phenotype similarity to gallery cases is compared with PET similarity to the same gallery cases.

The representations evaluated are:

| Representation | Meaning |
|---|---|
| `z_top_subset` | Student representation generated only from top-attention PET tiles. |
| `z_low_subset` | Matched-number lowest-attention PET tiles. |
| `z_random_subset` | Matched-number random PET tiles, averaged over random repeats. |
| `z_hot_full` | Standard hotspot-conditioned patient representation using the full PET tile set. |
| `z_global_full` | Existing global PET representation. |

The primary endpoint is the per-query difference in Spearman similarity agreement:

\[
\Delta \rho = \rho(z_{\mathrm{top\ subset}}, h_{\mathrm{H\&E}}) -
\rho(z_{\mathrm{random\ subset}}, h_{\mathrm{H\&E}}).
\]

A positive held-out difference supports the statement that attention-selected PET evidence encodes patient-level relationships associated with independent H&E phenotype measurements. It must not be presented as spatial matching between a PET voxel and a histology region.

## Step 3: run all three held-out evaluations

```bash
python scripts/validation/evaluate_hotspot_validation_cv.py \
  --methods B1,B2,B3 \
  --representations_dir results/hotspot_validation/representations \
  --labels_csv data/clinical_labels.csv \
  --cv_manifest_csv data/splits/cv5_seed0/cv_manifest_long.csv \
  --label_cols Clinical_Stage,Survival \
  --hne_phenotypes_csv data/hotspot_validation/hne_validation_phenotypes.csv \
  --hne_continuous_cols tumour_cell_fraction,stromal_fraction,lymphocyte_density,necrosis_fraction \
  --fractions 0.05,0.10,0.20,0.30 --primary_subset_fraction 0.10 \
  --ks 1,3,5,7,10 --reference_method B3 --min_region_tiles 2 \
  --n_boot 2000 --n_perm 10000 --seed 0 \
  --out_dir results/hotspot_validation/evaluation
```

## Output files

| Output file | Analysis |
|---|---|
| `faithfulness/faithfulness_metrics_per_query.csv` | Retrieval metric values before/after each deletion condition. |
| `faithfulness/faithfulness_metric_drops_per_query.csv` | Patient-level retrieval reductions used in paired comparisons. |
| `faithfulness/faithfulness_drop_summary.csv` | Mean effects and bootstrap 95% confidence intervals. |
| `faithfulness/faithfulness_paired_tests.csv` | High-attention versus random/low-attention deletion tests with FDR adjustment. |
| `localisation/localisation_per_patient.csv` | Patient-level tumour-versus-normal localisation metrics. |
| `localisation/localisation_summary.csv` | Pooled localisation estimates with bootstrap confidence intervals. |
| `localisation/localisation_method_comparison.csv` | B3-versus-B1/B2 comparisons, with B3 as the preferred method. |
| `localisation/localisation_against_chance.csv` | Each method versus patient-specific chance expectations for tumour localisation. |
| `localisation/intratumour_pet_plausibility_summary.csv` | Hotspot versus non-hotspot tumour PET feature differences when PET volumes are supplied. |
| `hne_concordance/hne_similarity_concordance_per_query.csv` | Query-level PET–H&E patient-similarity agreement. |
| `hne_concordance/hne_similarity_concordance_summary.csv` | Pooled concordance values with confidence intervals. |
| `hne_concordance/hne_similarity_concordance_tests.csv` | `z_top_subset` versus control representations with FDR adjustment. |
| `hotspot_validation_protocol.json` | Protocol and interpretation boundary audit. |

## Recommended manuscript wording

The study should state that the new analyses assess retrieval faithfulness, anatomical localisation against tumour and patient-matched normal oesophagus, and held-out patient-level pathology association. Because spatial PET–H&E registration is unavailable, any positive concordance result should be interpreted as evidence that hotspot-conditioned PET representations are associated with independent histopathology phenotypes, not that the method has directly localised a microscopic biopsy target.


## B3 interpretation in hotspot validation

For the primary revised analysis, run these three validations with B3 as the reference method. B3 reduces the methodological concern that raw PET/H&E embeddings were compared directly; however, its H&E-derived supervision remains non-spatial and weak. Independent H&E phenotype endpoints used here must not reproduce the weak label categories used to train either B2 or B3.
