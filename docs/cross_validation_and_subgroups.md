# Patient-level 5-fold cross-validation, subgroup analysis and uncertainty reporting

## Rationale and study scope

This amendment implements **patient-level outer 5-fold cross-validation** on the existing cohort. It does not increase the number of recruited patients and must not be described as cohort expansion. Each patient is held out as a test query exactly once. In each fold, the proposed model and all cohort-fitted comparison methods are trained or fitted without access to the held-out test patients, and retrieval is assessed against a training-gallery index.

This protocol addresses the reviewer request to assess stability and external comparison while limiting optimistic bias from selecting a single train/test split. It remains an internal validation design; independent external validation would still be required for claims of generalisability.

## Fold design

| Element | Specification |
|---|---|
| Outer validation | Five mutually exclusive patient-level test folds. |
| Query set | The outer `test` partition in the current fold. |
| Gallery/index set | The outer `train` partition in the current fold. |
| Validation set | By default, 10% of the outer development partition is held aside for model selection/early stopping; it is excluded from the retrieval gallery. |
| Stratification | Primary stratification by the pre-specified retrieval label, recommended as `Clinical_Stage`; rare joint strata are collapsed and, if insufficient for valid stratification, the script falls back to seeded shuffled K-fold with a recorded audit warning. |
| Repetition | Each patient contributes to the pooled held-out analysis once only. |
| Seed | Declared in the manifest audit file and fixed before running methods. |

### Create the fold manifest

The clinical-label CSV can additionally contain subgroup variables, for example `Sex`, `Treatment_Group`, tumour site or a pre-defined baseline uptake category. Use only variables legitimately available for the local cohort.

```bash
python scripts/make_cv_manifest.py \
  --patients_csv data/clinical_labels.csv \
  --out_dir data/splits/cv5_seed0 \
  --n_splits 5 \
  --stratify_cols Clinical_Stage \
  --audit_cols Clinical_Stage,Survival,Sex,Treatment_Group \
  --val_frac 0.10 --seed 0
```

Generated files:

| Output | Meaning |
|---|---|
| `cv_manifest_long.csv` | Long table containing each patient's `train`, `val` or `test` assignment in each outer fold. |
| `fold_1.csv` ... `fold_5.csv` | Directly usable fold-specific split manifests for training and baseline fitting. |
| `fold_distribution_audit.csv` | Fold-by-split counts of declared outcome/subgroup variables. |
| `cv_manifest_audit.json` | Seed, requested/applied stratification, rare-stratum handling and partition counts. |

## Leakage-controlled model comparison in every fold

### Method classes

| Method class | Examples in this repository | Required handling inside each fold |
|---|---|---|
| Proposed learned representations | `B1_hotspot`, `B2_hotspot`, `B3_hotspot`, `internal_global` if derived from a trained fold model | Retrain separately on the fold's `train` cases; any model selection uses `val` only; encode `train` and `test` patients with the resulting fold checkpoint. |
| Cohort-fitted comparison methods | PET radiomics after median imputation/standardisation; a locally trained/adapted RadiomicsRetrieval representation | Fit all preprocessing or adaptation using `train` cases only; output one NPZ per fold. |
| Frozen, label-free external feature extractors | PET-MIP ResNet50/DenseNet121; Denner/Mahbod foundation-model vectors when used only as frozen extractors | A single patient-vector NPZ may be evaluated in all folds, provided no cohort-label fitting or test-informed selection was performed. |

The CV benchmark CLI accepts `{fold}` path templates. For learned or cohort-fitted methods, list their names in `--fitted_methods`; the evaluator then rejects a single global NPZ to prevent accidental leakage.

### Materialise fold-specific proposed-model configurations

```bash
python scripts/prepare_cv_configs.py \
  --cv_dir data/splits/cv5_seed0 \
  --b1_config configs/distillation_b1.yaml \
  --b2_config configs/distillation_b2.yaml \
  --b3_config configs/distillation_b3_aligned.yaml \
  --out_dir configs/cv \
  --results_root results/cv \
  --seed_mode fixed
```

`--seed_mode fixed` is recommended for the primary stability analysis because fold composition, rather than additional random initialisation changes, is the principal varying factor. A supplementary repeated-seed analysis can use `--seed_mode offset` or independent fixed seeds.

### Train and export B1/B2/B3 embeddings for each fold

```bash
for fold in 1 2 3 4 5; do
  python scripts/run_distillation_config.py --config configs/cv/b1_fold_${fold}.yaml
  python scripts/run_distillation_config.py --config configs/cv/b2_fold_${fold}.yaml
  python scripts/run_distillation_config.py --config configs/cv/b3_fold_${fold}.yaml

  for method in B1 B2 B3; do
    python scripts/build_retrieval_index.py \
      --data_root ignored --data_mode json_embeddings \
      --pet_json_folder data/tile_embeddings_json/PET \
      --module1_tiles_csv data/module1_tiles_common.csv \
      --module1_score_threshold 0.0 --d_pet_in 512 \
      --pet_only --device cpu \
      --ckpt results/cv/fold_${fold}/${method}/student_pet_only.pt \
      --out_dir results/cv/fold_${fold}/${method}_index

    python scripts/baselines/export_internal_index.py \
      --index_npz results/cv/fold_${fold}/${method}_index/index.npz \
      --key z_hot \
      --out_npz results/cv/fold_${fold}/embeddings/${method}_hotspot.npz
  done
done
```

The index extraction may encode all available patient images because it applies a fold-trained model without using evaluation labels; the CV evaluator selects the declared `train` gallery and held-out `test` queries for that fold.

### Generate fold-specific PET radiomics

Radiomics normalisation is data-fitted and therefore must be repeated per fold. The extractor now accepts a long CV manifest plus `--fold`, or an individual `fold_<n>.csv` file.

```bash
for fold in 1 2 3 4 5; do
  python scripts/baselines/extract_pet_radiomics.py \
    --manifest_csv data/pet_manifest.csv \
    --splits_csv data/splits/cv5_seed0/cv_manifest_long.csv --fold ${fold} \
    --fit_split train \
    --params_yaml configs/baselines/pet_radiomics_suvbw_example.yaml \
    --out_npz results/cv/fold_${fold}/embeddings/PET_radiomics.npz
done
```

When an upstream literature method is fine-tuned, normalised using cohort statistics, or adapted using local patients, run it separately for each fold and export to `results/cv/fold_<n>/embeddings/<method>.npz`. Frozen zero-shot vectors may remain in `results/embeddings/<method>.npz`.

## Unified fold-wise evaluation against literature methods

A representative command is:

```bash
python scripts/benchmark_retrieval_cv.py \
  --method 'B3_hotspot=results/cv/fold_{fold}/embeddings/B3_hotspot.npz' \
  --method 'B2_hotspot=results/cv/fold_{fold}/embeddings/B2_hotspot.npz' \
  --method 'B1_hotspot=results/cv/fold_{fold}/embeddings/B1_hotspot.npz' \
  --method 'PET_radiomics=results/cv/fold_{fold}/embeddings/PET_radiomics.npz' \
  --method 'Mahbod_ResNet50_PET_MIP=results/embeddings/Mahbod_ResNet50_PET_MIP.npz' \
  --method 'Mahbod_DenseNet121_PET_MIP=results/embeddings/Mahbod_DenseNet121_PET_MIP.npz' \
  --method 'Denner_FM_export=results/embeddings/Denner_FM_export.npz' \
  --method 'RadiomicsRetrieval_img=results/cv/fold_{fold}/embeddings/RadiomicsRetrieval_img.npz' \
  --fitted_methods B3_hotspot,B2_hotspot,B1_hotspot,PET_radiomics,RadiomicsRetrieval_img \
  --labels_csv data/clinical_labels.csv \
  --cv_manifest_csv data/splits/cv5_seed0/cv_manifest_long.csv \
  --label_cols Clinical_Stage,Survival \
  --subgroup_cols Sex,Clinical_Stage,Treatment_Group \
  --ks 1,3,5,7,10 --reference_method B3_hotspot \
  --min_subgroup_queries 10 --n_boot 2000 --n_perm 10000 --seed 0 \
  --out_dir results/cv5_benchmark
```

Use only those external representations that you successfully generate. `Denner_FM_export` and `Mahbod_*` remain PET-domain-transfer baselines unless their upstream method is specifically trained or validated on PET; `RadiomicsRetrieval_img` remains a local PET adaptation of a 3-D tumour-retrieval framework originally evaluated on CT/MRI.

By default, evaluation fails if an embedding method is missing a required fold patient. If unavoidable exclusions occur, add `--allow_common_subset`; the evaluator then uses the exact shared subset and writes `method_coverage_by_fold.csv`, which must be reported with the results.

## Output tables and uncertainty metrics

| File | Contents | Reporting use |
|---|---|---|
| `metrics_per_query_cv.csv` | Per-query metric values with outer fold identifier. | Audit and paired analysis. |
| `fold_metrics_summary.csv` | Metric mean and patient-bootstrap interval separately for every fold. | Fold stability plot/table. |
| `cv_metrics_summary.csv` | Pooled held-out query mean, bootstrap 95% CI, macro-fold mean, fold-to-fold SD, fold bootstrap CI, minimum and maximum fold score for every metric. | Main quantitative table. |
| `cv_pairwise_significance.csv` | B3-minus-comparator paired effect, bootstrap CI, fold-delta SD, paired-randomisation p-value and BH-FDR adjusted p-value. | Claims of performance gain. |
| `subgroup_metrics_summary.csv` | Each method's performance and patient-bootstrap 95% CI within predeclared subgroups. | Heterogeneity analysis. |
| `subgroup_pairwise_significance.csv` | B3-minus-comparator deltas within subgroups with separate exploratory FDR correction. | Exploratory effect-modification assessment. |
| `method_coverage_by_fold.csv` | Per-method availability of required train-gallery and test-query patients. | Missingness/coverage disclosure. |
| `label_query_eligibility_by_fold.csv` | Number of held-out queries with at least one relevant training-gallery patient for each clinical relevance label. | Disclosure of label-specific evaluability. |
| `cv_evaluation_protocol.json` | Methods, vectors, fold sizes, statistics and leakage restrictions. | Submission audit trail. |

All retrieval metrics already supported in the repository are reported with uncertainty: **Precision@k, Recall@k, mAP@k, nDCG@k, HitRate@k, mMV@k and MRR@k**.

### Interpretation of uncertainty

Two uncertainty summaries are deliberately retained. First, pooled query-level bootstrap confidence intervals quantify uncertainty over held-out patients, where each patient occurs in the test set once. Second, between-fold standard deviation and macro-fold confidence intervals assess sensitivity to the training/gallery partition. Since there are only five folds, the fold-level confidence interval is descriptive and should not be overinterpreted.

## Subgroup analysis requirements

Subgroups must be specified before inspecting model performance and should be clinically motivated. Candidate variables include sex, clinical stage, treatment group, tumour location, scanner/reconstruction category or a prespecified baseline uptake stratum. For each subgroup:

1. Report the number of held-out query patients and the number of represented folds.
2. Suppress quantitative claims when a subgroup has fewer than the predeclared minimum number of queries; the provided default is 10.
3. Interpret subgroup comparisons as exploratory unless the study was powered for interaction testing.
4. Avoid defining subgroups post hoc from model scores or retrieval errors.
5. Report whether subgroup imbalance or missing baseline exports reduced the common evaluable cohort.

## Manuscript-ready Methods addition

**Cross-validation, external comparators and subgroup analysis.** To assess stability without increasing the available cohort, we used patient-level five-fold outer cross-validation. In each fold, held-out patients served exclusively as retrieval queries, whereas the training subset formed the gallery and was the only subset used to train the proposed PET-only student or to fit cohort-dependent preprocessing for comparison methods. A validation subset drawn from the outer development partition was reserved for model selection. All internal and external CBMIR representations were evaluated using identical query/gallery assignments, cosine similarity, relevance labels and top-*k* retrieval metrics. Learned or locally adapted baseline representations were regenerated independently in every fold; fixed off-the-shelf feature extractors were permitted to reuse label-free vectors across folds. Performance was reported as pooled held-out-query means with bootstrap 95% confidence intervals and as macro-fold means with between-fold standard deviations. Differences between B3 hotspot embeddings and each comparator were tested using paired randomisation tests on held-out query-level metric differences, with Benjamini–Hochberg false-discovery-rate correction. Predeclared clinical subgroups were analysed descriptively using the same metrics and bootstrap intervals, with results suppressed for subgroups below the minimum query-count threshold.


## B3 train-fold alignment requirement

B3 is the preferred proposed method in the revised study. In each outer fold it fits its PET--H&E alignment only on patients labelled `train`, saves `alignment_training_patients.csv` and `alignment_metadata.json`, freezes the projection heads, and then trains the teacher/student pathway. Add B3 to every fold-wise comparison and list it in `--fitted_methods`, because the B3 embedding is cohort-fitted and cannot be reused across folds. B2 should remain visible only as the raw-space ablation.
