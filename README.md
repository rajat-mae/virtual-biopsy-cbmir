# Virtual Biopsy CBMIR

**Pathology-informed, attention-guided PET retrieval with PET-only inference**

Virtual Biopsy CBMIR is a research framework for learning clinically meaningful patient representations from positron emission tomography (PET) using multimodal PET–histopathology supervision. During training, PET representations are informed by haematoxylin and eosin (H&E) phenotype structure; at inference, the deployed model requires PET data only.

The repository supports explicit PET tile modelling, implicit 3-D feature-grid modelling, teacher–student distillation, attention-guided retrieval, held-out hotspot validation, and reproducible patient-level cross-validation against PET-adapted retrieval baselines.

> [!TIP]
> **Seed-10 manuscript reproduction.** The self-contained code and step-by-step
> instructions for the 134-patient Seed-10 folds, nested tuning, external PET
> baselines, internal ablations, fold-paired statistics, and hotspot deletion
> analysis are in
> [`replication_seed10_cohort134_sections_3_1_to_3_5/`](replication_seed10_cohort134_sections_3_1_to_3_5/README.md).

> [!IMPORTANT]
> **Research use only.** This software is not a medical device and is not intended for diagnosis, treatment selection, biopsy guidance, or direct clinical decision-making.
>
> **Interpretation boundary.** The framework learns non-spatial, patient-level PET–H&E associations. It does not perform PET-to-slide registration and does not establish microscopic localisation or pathology-confirmed biopsy targets.

---

## Contents

- [Overview](#overview)
- [Method families](#method-families)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Required local data](#required-local-data)
- [Quick start](#quick-start)
- [Detailed workflows](#detailed-workflows)
- [Evaluation and outputs](#evaluation-and-outputs)
- [Reproducibility](#reproducibility)
- [Data governance](#data-governance)
- [Limitations](#limitations)
- [Citation](#citation)
- [References](#references)
- [Licence](#licence)

---

## Overview

The project addresses a practical virtual-biopsy setting in which pathology can supervise representation learning during model development but is unavailable for many future PET queries.

### Core capabilities

- Multimodal PET–H&E teacher training with PET-only student deployment.
- Explicit PET tile modelling through B1, B2, and B3 ablations.
- Implicit 3-D PET modelling through B3iTS-HVox derived pseudo-voxels.
- Train-fold-only PET–H&E alignment to reduce cross-fold information leakage.
- Entropic optimal-transport association between PET-derived locations and H&E phenotype prototypes.
- Hotspot-conditioned and global patient embeddings for content-based medical image retrieval (CBMIR).
- Attention-deletion, PET-intensity, H&E-component, and histomic resemblance analyses.
- Patient-level cross-validation, subgroup analysis, bootstrap uncertainty, and paired randomisation testing.
- Common-cohort comparison with PET radiomics and PET-MIP feature-extractor baselines.

### End-to-end research workflow

```text
PET volumes / PET tiles              H&E embeddings or phenotype descriptors
          │                                         │
          ├──────────── multimodal teacher training ┤
          │                                         │
          └──────────── PET-only distillation ──────┘
                                │
                     hotspot and global embeddings
                                │
            retrieval benchmark + held-out validation
```

---

## Method families

### Explicit tiling: B1, B2, and B3

The explicit pipeline operates on precomputed PET and H&E tile embeddings.

| Method | Description | Role |
|---|---|---|
| **B1** | Multimodal teacher with PET-only student distillation, without H&E nearest-tile pseudo-label supervision. | PET-only distillation baseline. |
| **B2** | Adds exploratory raw-space nearest-H&E pseudo-label supervision. | Ablation only. |
| **B3** | Learns PET and H&E projection heads using training-fold patients, freezes the aligned space, and generates H&E-informed teacher supervision. | Preferred explicit cross-modal variant. |

### Implicit tiling: B3iTS-HVox

B3iTS-HVox receives a 3-D PET tumour crop and learns a spatial feature grid. Active feature-grid locations are treated as **derived pseudo-voxels**, removing the need for an independently generated PET tile list.

A local projection head maps each derived location into a shared representation space, while a prototype prediction head estimates its association with H&E-derived phenotype prototypes. Entropic optimal transport provides a soft many-to-many association between PET-derived locations and pathology phenotype prototypes.

The default prototype labels are:

- tumour aggressiveness;
- tumour instability;
- tumour suppression.

The distilled student exports both:

- **hotspot embeddings**, weighted toward high-evidence PET locations; and
- **global embeddings**, summarising the full active PET representation.

---

## Repository structure

```text
vb_b4/
├── configs/                         # Experiment and fold configurations
├── data/                            # Governed local inputs; ignored by Git
├── docs/                            # Method, schema, and validation documentation
├── examples/                        # Public templates and example interfaces
├── external/                        # Local third-party repositories; ignored by Git
├── scripts/
│   ├── analysis/                    # Phenotype and outcome analyses
│   ├── benchmark/                   # Common-cohort retrieval benchmarking
│   ├── implicit_b3/                 # B3iTS-HVox training pipeline
│   ├── validation/                  # Faithfulness and H&E/PET validation
│   └── visualisation/               # Retrieval and hotspot figures
├── src/                             # Reusable package code
├── tests/                           # Unit and interface tests
└── results/                         # Generated outputs; ignored by Git
```

---

## Installation

The commands below assume Linux or Windows Subsystem for Linux (WSL).

### 1. Enter the repository

After cloning or downloading the project, run the remaining commands from the repository root:

```bash
cd vb_b4
```

### 2. Activate the project environment

```bash
conda activate vb_b4
```

### 3. Verify the runtime

```bash
python scripts/diagnose_runtime_environment.py
pytest -q
```

### Optional PyRadiomics environment

The radiomics comparator may use a separate environment:

```bash
export RADIOMICS_PYTHON="$HOME/anaconda3/envs/vb_radiomics/bin/python"
```

### Hardware note

The explicit workflow can run on CPU. B3iTS-HVox is configured for CUDA in the supplied commands. When GPU memory is limited, reduce `--batch-size`, `--max-hne-patches`, or `--max-pet-locations-ot`.

---

## Required local data

Private clinical data, medical images, embeddings, masks, checkpoints, and experiment outputs are not distributed with this repository.

| Input | Example path | Purpose |
|---|---|---|
| Clinical labels | `data/clinical_labels_all.csv` | Retrieval labels, outcomes, and subgroup variables. |
| Module-1 PET tiles | `data/module1_tiles_all.csv` | Explicit PET tile coordinates and filtering scores. |
| Lesion PET embeddings | `data/tile_embeddings_json/PET/` | Explicit lesion-level PET inputs. |
| Normal PET embeddings | `data/tile_embeddings_json/PET_normal/` | Normal-oesophagus comparison inputs. |
| H&E embeddings | `data/tile_embeddings_json/hne/` | Teacher inputs and phenotype anchors. |
| PET/mask source manifest | `data/source_manifests/pet_manifest_multilabel_resolved.csv` | Governed PET volumes, masks, and resolved local paths. |
| H&E phenotype tables | `data/hotspot_validation/` | Independent component fractions or histomic descriptors. |
| Cross-validation manifest | `data/splits/<study>_cv5/cv_manifest_long.csv` | Patient-level train, validation, and test membership. |

### Minimum governance requirements

- De-identify or pseudonymise all patient-level data before use.
- Keep re-identification keys outside the research repository.
- Confirm that image headers, DICOM private tags, filenames, and free-text fields do not contain protected health information.
- Do not commit governed manifests, derived patient embeddings, model checkpoints, or results generated from private cohorts.

---

## Quick start

### Explicit B1–B3 workflow

```bash
conda activate vb_b4
cd "$HOME/projects/vb_b4"
export RADIOMICS_PYTHON="$HOME/anaconda3/envs/vb_radiomics/bin/python"

python scripts/run_fair_pre_b4.py \
  --study-tag pre_b4_fair_full_cv5_seed8 \
  --clinical-csv data/clinical_labels_all.csv \
  --module1-csv data/module1_tiles_all.csv \
  --pet-dir data/tile_embeddings_json/PET \
  --hne-dir data/tile_embeddings_json/hne \
  --pet-normal-dir data/tile_embeddings_json/PET_normal \
  --source-manifest-csv data/source_manifests/pet_manifest_multilabel_resolved.csv \
  --hne-phenotypes-csv data/hotspot_validation/hne_validation_phenotypes.csv \
  --hne-continuous-cols necrosis_fraction \
  --tumour-label 1 \
  --normal-label 2 \
  --windows-drive-map D=/mnt/d \
  --device cpu \
  --n-splits 5 \
  --seed 8 \
  --stratify-cols Clinical_Stage \
  --audit-cols Clinical_Stage,Survival,Sex \
  --label-cols Clinical_Stage,Survival \
  --subgroup-cols Sex,Clinical_Stage \
  --final-epochs 100 \
  --alignment-epochs 250 \
  --top-k 10 \
  --lesion-threshold 0.00 \
  --min-region-tiles 2 \
  --radiomics-python "$RADIOMICS_PYTHON" \
  --external-methods PET_Original_FirstOrder_Shape,MahbodStyle_ResNet50_PET_MIP,MahbodStyle_DenseNet121_PET_MIP \
  --n-boot 2000 \
  --n-perm 10000
```

> [!CAUTION]
> Add `--reset --confirm-reset DELETE_FAIR_PRE_B4_RESULTS` only when the existing output directory for the selected study tag is intended to be deleted.

### Implicit B3iTS-HVox workflow

Define the study paths once:

```bash
export STUDY_TAG="pre_b4_fair_full_cv5_seed7"
export SOURCE_MANIFEST="data/source_manifests/pet_manifest_multilabel_resolved.csv"
export CV_MANIFEST="data/splits/${STUDY_TAG}_cv5/cv_manifest_long.csv"
export HNE_DIR="data/fair_pre_b4/${STUDY_TAG}/tile_embeddings_json/hne"
export LABELS_CSV="data/fair_pre_b4/${STUDY_TAG}/clinical_labels_common.csv"
export RESULT_ROOT="results/${STUDY_TAG}"
```

Train the model:

```bash
python scripts/implicit_b3/run_b3i_ts_hvox_pipeline.py \
  --study-tag "$STUDY_TAG" \
  --source-manifest-csv "$SOURCE_MANIFEST" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --hne-dir "$HNE_DIR" \
  --hne-label-names "Tumour Aggressiveness,Tumour Instability,Tumour Suppression" \
  --tumour-label 1 \
  --mask-axis-order zyx \
  --folds 1,2,3,4,5 \
  --teacher-epochs 100 \
  --student-epochs 100 \
  --fixed-shape 64,64,64 \
  --batch-size 4 \
  --base-channels 8 \
  --max-hne-patches 256 \
  --max-pet-locations-ot 5000 \
  --ot-epsilon 0.07 \
  --ot-iters 40 \
  --teacher-ot-weight 0.75 \
  --student-ot-weight 1.0 \
  --teacher-label-weight 1.0 \
  --student-label-weight 1.0 \
  --distill-embedding-weight 1.0 \
  --distill-proto-weight 0.5 \
  --student-hne-contrastive-weight 0.20 \
  --repeat-seeds 1 \
  --device cuda \
  --windows-drive-map D=/mnt/d
```

Expected fold outputs:

```text
results/<study-tag>/internal_cv_b3i_ts_hvox/fold_<n>/
├── checkpoints/
├── embeddings/
├── resolved configuration files
└── training histories
```

---

## Detailed workflows

<details>
<summary><strong>Attention faithfulness by pseudo-voxel deletion</strong></summary>

This analysis removes top-attention, random, or low-attention feature-grid locations and measures the resulting change in retrieval performance.

```bash
python scripts/validation/run_attention_pseudovoxel_deletion_b3its_hvox.py \
  --study-tag "$STUDY_TAG" \
  --source-manifest-csv "$SOURCE_MANIFEST" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --windows-drive-map D=/mnt/d \
  --folds 1,2,3,4,5 \
  --fractions 0.05,0.10,0.20,0.30 \
  --deletion-strategies top_attention,random,low_attention \
  --random-repeats 25 \
  --ks 3,5,7,10 \
  --attention-source hot_w \
  --device cuda
```

Generate the combined deletion figure after both pseudo-voxel and explicit-tile summaries are available:

```bash
python scripts/visualisation/draw_attention_deletion_figures.py \
  --pseudovoxel-summary "$RESULT_ROOT/attention_pseudovoxel_deletion_b3its_hvox/attention_pseudovoxel_deletion_summary.csv" \
  --tile-summary "$RESULT_ROOT/attention_faithfulness_tile_deletion/attention_tile_deletion_summary.csv" \
  --out-dir "$RESULT_ROOT/visualisations/attention_deletion_analysis_figures"
```

A larger performance reduction after top-attention deletion than after matched random or low-attention deletion supports model faithfulness. It does not establish histological specificity.

</details>

<details>
<summary><strong>H&E component resemblance and PET plausibility</strong></summary>

These analyses assess non-spatial, patient-level association between PET hotspot representations and independent H&E component fractions.

```bash
python scripts/validation/run_hotspot_validation_b3its_hvox_with_hne_component_resemblance.py \
  --study-tag "$STUDY_TAG" \
  --source-manifest-csv "$SOURCE_MANIFEST" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --labels-csv "$LABELS_CSV" \
  --label-cols Clinical_Stage,Survival,Treatment_Group \
  --hne-phenotypes-csv data/hotspot_validation/hne_validation_phenotypes_its.csv \
  --hne-continuous-cols frac_neoplastic,frac_Inflammatory,frac_Connective \
  --windows-drive-map D=/mnt/d \
  --folds 1,2,3,4,5 \
  --fractions 0.05,0.10,0.20,0.30 \
  --ks 3,5,7 \
  --attention-source hot_w \
  --device cuda

python scripts/validation/plot_hotspot_hne_columnwise_petintensity_panels_v2.py \
  --in-dir "$RESULT_ROOT/hotspot_validation_b3its_hvox" \
  --out-dir "$RESULT_ROOT/hotspot_validation_b3its_hvox/figures" \
  --primary-k 5 \
  --hne-cols frac_neoplastic,frac_Inflammatory,frac_Connective
```

</details>

<details>
<summary><strong>Prototype-wise H&E component analysis</strong></summary>

```bash
python scripts/validation/run_hotspot_validation_b3its_hvox_classwise_hne_pet.py \
  --study-tag "$STUDY_TAG" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --hne-phenotypes-csv data/hotspot_validation/hne_validation_phenotypes_its.csv \
  --hne-continuous-cols frac_neoplastic,frac_Inflammatory,frac_Connective \
  --prototype-names aggressiveness,instability,suppression \
  --folds 1,2,3,4,5 \
  --top-fraction 0.20 \
  --attention-source hot_w
```

</details>

<details>
<summary><strong>Prototype-wise histomic analysis</strong></summary>

```bash
export HISTOMIC_COLS="nuclei_density_per_1e5_px__mean,Size.Area__mean__mean,Shape.Eccentricity__mean__mean,Shape.Solidity__mean__mean,Nucleus.Haralick.Entropy.Mean__mean__mean"

python scripts/validation/run_hotspot_validation_b3its_hvox_classwise_hne_pet.py \
  --study-tag "$STUDY_TAG" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --hne-phenotypes-csv data/hotspot_validation/hne_validation_phenotypes_its_b.csv \
  --hne-continuous-cols "$HISTOMIC_COLS" \
  --prototype-names aggressiveness,instability,suppression \
  --folds 1,2,3,4,5 \
  --top-fraction 0.20 \
  --attention-source hot_w

python scripts/validation/plot_hotspot_classwise_histomics_pet_two_panel.py \
  --in-dir "$RESULT_ROOT/hotspot_validation_b3its_hvox" \
  --out-dir "$RESULT_ROOT/hotspot_validation_b3its_hvox/figures" \
  --prototype-names aggressiveness,instability,suppression \
  --hne-cols "$HISTOMIC_COLS"
```

</details>

<details>
<summary><strong>All-split tumour-volume and PET-intensity analysis</strong></summary>

This is a descriptive train/validation/test analysis and should remain separate from held-out retrieval reporting.

```bash
export ALL_SPLITS_OUT="$RESULT_ROOT/hotspot_validation_b3its_hvox_all_splits"

python scripts/validation/run_hotspot_validation_b3its_hvox_classwise_hne_pet_all_splits.py \
  --study-tag "$STUDY_TAG" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --hne-phenotypes-csv data/hotspot_validation/hne_validation_phenotypes_its.csv \
  --hne-continuous-cols frac_neoplastic,frac_Inflammatory,frac_Connective \
  --prototype-names aggressiveness,instability,suppression \
  --folds 1,2,3,4,5 \
  --query-split all \
  --top-fraction 0.20 \
  --attention-source hot_w \
  --out-dir "$ALL_SPLITS_OUT"

python scripts/validation/plot_stageIII_IV_pet_intensity_over_volume_and_hotspot_by_fold_all_train_val_test_v2.py \
  --classwise-csv "$ALL_SPLITS_OUT/hotspot_class_hne_pet_per_patient.csv" \
  --labels-csv "$LABELS_CSV" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --out-dir "$ALL_SPLITS_OUT/figures" \
  --prototype-order aggressiveness,instability,suppression \
  --stage-col Clinical_Stage \
  --stages III,IV \
  --panel-a-mode volume \
  --tumour-intensity-col active_pet_mean \
  --tumour-volume-col n_active_locations \
  --panel-a-label "Tumour Volume"
```

</details>

<details>
<summary><strong>Qualitative PET hotspot visualisation</strong></summary>

```bash
export VOL_MANIFEST="data/${STUDY_TAG}/b3i/b3i_volume_manifest.csv"
export VIS_OUT="$RESULT_ROOT/visualisations/B3iTS_HVox_painted_hotspots_vs_pet"

for FOLD in 1 2 3 4 5; do
  python scripts/visualisation/plot_b3its_painted_hotspots_with_pet.py \
    --volume_manifest_csv "$VOL_MANIFEST" \
    --cv_manifest_csv "$CV_MANIFEST" \
    --checkpoint_pt "$RESULT_ROOT/internal_cv_b3i_ts_hvox/fold_${FOLD}/checkpoints/best_student_model.pt" \
    --fold "$FOLD" \
    --split test \
    --out_dir "$VIS_OUT/fold_${FOLD}" \
    --tumour_label 1 \
    --mask_axis_order zyx \
    --max_voxels 20000 \
    --sampling_mode top_pet \
    --save_npz
done
```

These figures are qualitative model-inspection outputs and must not be presented as pathology-confirmed spatial maps.

</details>

<details>
<summary><strong>Common-cohort retrieval benchmark</strong></summary>

```bash
export BENCH_ROOT="$RESULT_ROOT/benchmark_common_b1b2b3_external_hvox"

python scripts/benchmark/run_common_cohort_retrieval_benchmark.py \
  --study-tag "$STUDY_TAG" \
  --labels-csv "$LABELS_CSV" \
  --cv-manifest-csv "$CV_MANIFEST" \
  --folds 1,2,3,4,5 \
  --external-methods PET_Original_FirstOrder_Shape,MahbodStyle_ResNet50_PET_MIP,MahbodStyle_DenseNet121_PET_MIP \
  --include-global \
  --label-cols Clinical_Stage,Survival,Treatment_Group \
  --subgroup-cols Sex,Clinical_Stage,Treatment_Group \
  --ks 1,3,5,7,10 \
  --reference-method B3iTS_HVox_hotspot \
  --n-boot 2000 \
  --n-perm 10000 \
  --seed 7 \
  --out-dir "$BENCH_ROOT"
```

Fold and subgroup summaries:

```bash
python scripts/visualisation/summarise_fold_metrics_mean_std.py \
  --input-csv "$BENCH_ROOT/benchmark/fold_metrics_summary.csv" \
  --out-dir "$BENCH_ROOT/summary_tables" \
  --primary-metric mAP \
  --primary-k 3

python scripts/visualisation/summarise_fold_metrics_mean_std.py \
  --input-csv "$BENCH_ROOT/benchmark/subgroup_metrics_summary.csv" \
  --out-dir "$BENCH_ROOT/summary_tables" \
  --primary-metric mAP \
  --primary-k 5
```

Across-fold figures:

```bash
python scripts/draw_across_fold_panels_k3_k5_k7.py \
  --csv "$BENCH_ROOT/summary_tables/across_fold_mean_std_by_k.csv" \
  --out-dir "$BENCH_ROOT/summary_tables" \
  --ks 3,5,7

python scripts/draw_across_fold_panels_k3_k5_k7_with_stats_uncertainty.py \
  --csv "$BENCH_ROOT/summary_tables/fold_metrics_with_metric_base_and_k.csv" \
  --out-dir "$BENCH_ROOT/summary_tables" \
  --ks 3,5,7 \
  --metrics mAP,nDCG,MRR \
  --reference-method B3iTS_HVox_hotspot \
  --uncertainty ci95 \
  --n-perm 10000
```

</details>

<details>
<summary><strong>Phenotype–survival comparison</strong></summary>

The supplied working command used the seed-6 study because it contained both required phenotype exports.

```bash
export PHENO_STUDY_TAG="pre_b4_fair_full_cv5_seed6"
export PHENO_CLINICAL_CSV="data/fair_pre_b4/${PHENO_STUDY_TAG}/clinical_labels_common.csv"
export PHENO_CV_MANIFEST="data/splits/${PHENO_STUDY_TAG}_cv5/cv_manifest_long.csv"

python scripts/analysis/compare_aggression_proportion_survival.py \
  --study-tag "$PHENO_STUDY_TAG" \
  --clinical-csv "$PHENO_CLINICAL_CSV" \
  --cv-manifest-csv "$PHENO_CV_MANIFEST" \
  --survival-col auto \
  --explicit-hotspot-csv auto \
  --hvox-hotspot-csv auto \
  --aggressive-pattern aggress \
  --out-dir "results/${PHENO_STUDY_TAG}/phenotype_survival_aggression_comparison"
```

Treat the outcome analysis as exploratory unless its hypothesis, thresholds, and statistical model were independently predeclared.

</details>

---

## Evaluation and outputs

### Retrieval evaluation

All compared methods should use the same:

- patient-level fold membership;
- test-query and gallery definitions;
- clinical labels and subgroup variables;
- patient-coverage rules;
- values of `k`; and
- bootstrap and permutation settings.

Recommended retrieval metrics include:

- mean average precision (mAP);
- normalised discounted cumulative gain (nDCG);
- precision at `k`;
- mean reciprocal rank (MRR); and
- tie-aware majority-vote metrics where configured.

### Statistical reporting

The benchmark supports:

- patient-level bootstrap confidence intervals;
- fold-level mean and variability summaries;
- paired per-query randomisation tests;
- subgroup performance summaries; and
- multiplicity-aware comparison tables where implemented.

### Typical generated outputs

```text
results/<study-tag>/
├── internal_cv_b3i_ts_hvox/                 # Fold-specific models and embeddings
├── attention_pseudovoxel_deletion_b3its_hvox/
├── hotspot_validation_b3its_hvox/
├── hotspot_validation_b3its_hvox_all_splits/
├── benchmark_common_b1b2b3_external_hvox/
└── visualisations/
```

Generated outputs are intentionally ignored by Git.

---

## Reproducibility

For every final experiment:

1. Use patient-level splits and prevent overlap across train, validation, and test sets.
2. Fit alignment, clustering, preprocessing, and cohort-dependent baselines using training data only.
3. Archive resolved configurations, software versions, random seeds, fold manifests, and method coverage.
4. Report point estimates together with confidence intervals and fold variability.
5. Use paired per-query tests for pre-specified comparisons.
6. Separate held-out validation from descriptive analyses that include training or validation cases.
7. Describe PET-adapted external methods as transfer comparators rather than exact reproductions of their original-domain studies.
8. Do not interpret patient-level H&E resemblance as spatial histological concordance.

### Suggested pre-run checks

```bash
python scripts/diagnose_runtime_environment.py
pytest -q
```

### Suggested pre-publication checks

```bash
git status --short
git diff --cached --name-only
git check-ignore -v data/clinical_labels_all.csv
git check-ignore -v results/example/checkpoints/model.pt
```

---

## Data governance

The repository-level `.gitignore` is intentionally conservative and excludes:

- clinical tables and patient manifests;
- PET, CT, mask, and histopathology images;
- tile-level and patient-level embeddings;
- model weights and checkpoints;
- NumPy archives and serialized intermediate objects;
- generated figures, logs, and result directories;
- local environment files and secrets; and
- locally cloned third-party repositories.

If private files were previously tracked, `.gitignore` alone is insufficient:

```bash
git rm -r --cached data results
```

Then verify the staged file list before committing. If sensitive content exists in repository history, rewrite the history using an approved tool and independently confirm that the material has been removed before publishing.

---

## Limitations

- The framework depends on locally generated PET and H&E inputs whose upstream preprocessing and encoder checkpoints must be documented separately.
- B2 raw-space pseudo-label supervision is an ablation and is not evidence of a biologically shared modality space.
- B3 and B3iTS-HVox learn non-spatial cross-modal associations; neither performs PET-to-slide registration.
- Attention faithfulness indicates model dependence on selected evidence, not causal or histopathological validity.
- Internal cross-validation does not replace independent external validation.
- Small subgroups can produce unstable estimates despite favourable mean performance.
- PET-adapted CNN or foundation-model comparators should not be described as exact reproductions of studies performed in other imaging domains.

---

## Citation

A formal software or manuscript citation has not yet been assigned. Until a versioned release or associated publication is available, cite the repository name together with the exact commit hash used for the analysis. Add a `CITATION.cff` file when the author list, repository URL, version, and DOI have been finalised.

---

## References

- Denner S, Zimmerer D, Bounias D, et al. *Leveraging Foundation Models for Content-Based Medical Image Retrieval in Radiology*. arXiv:2403.06567, 2024.
- Mahbod A, Saeidi N, Hatamikia S, Woitek R. *Evaluating pre-trained convolutional neural networks and foundation models as feature extractors for content-based medical image retrieval*. Engineering Applications of Artificial Intelligence. 2025;150:110571.
- Na I, Rue N, Chung J, Park H. *RadiomicsRetrieval: A Customizable Framework for Medical Image Retrieval Using Radiomics Features*. MICCAI, 2025:556–566.
- Lee HH, Santamaria-Pang A, Merkow J, et al. *Region-based Contrastive Pretraining for Medical Image Retrieval with Anatomic Query*. arXiv:2305.05598, 2023.

---

## Licence

Unless otherwise stated, the original source code and documentation in this repository are licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) for the complete terms and [`NOTICE`](NOTICE) for repository attribution.

This licence applies only to material that the relevant copyright holder or contributor is authorised to license. It does **not** grant rights to clinical data, patient information, PET or H&E images, derived embeddings, trained checkpoints, pretrained model weights, generated results, manuscript figures, or other governed research artefacts. These materials are not distributed as part of the public repository and must remain subject to their original institutional, ethical, contractual, and data-governance requirements.

Third-party libraries, pretrained models, datasets, copied code, and optional external repositories remain governed by their respective upstream licences and terms. Content cloned locally into `external/` is intentionally excluded from this repository and is not relicensed under Apache-2.0. Users are responsible for reviewing licence compatibility, preserving required notices, and obtaining any permissions needed for third-party material.

---

## Release checklist

- [x] Add the Apache License 2.0 and repository NOTICE file.
- [ ] Confirm that all repository copyright holders are authorised to publish their contributions under Apache-2.0.
- [ ] Add the final repository metadata and `CITATION.cff`.
- [ ] Add upstream PET and H&E encoder names, versions, and checkpoint identifiers.
- [ ] Confirm that no governed data, embeddings, checkpoints, figures, or outputs are staged.
- [ ] Freeze final fold manifests and resolved experiment configurations.
- [ ] Run unit tests and runtime diagnostics.
- [ ] Add `CITATION.cff` and, where appropriate, a versioned release DOI.
- [ ] Review all clinical and scientific claims against the final validated experiments.
