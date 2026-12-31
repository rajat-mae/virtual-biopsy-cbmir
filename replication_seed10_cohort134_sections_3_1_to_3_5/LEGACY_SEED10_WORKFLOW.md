# Seed-10 cohort-134 reproducibility workflow

This package reproduces the Seed-10 experiments reported in Sections 3.1–3.7:
patient-level folds and provenance, nested hyperparameter optimisation, empirical
chance, controlled representation ablations, teacher–student deployment,
established PET baselines, cross-fold paired tests, and hotspot deletion
faithfulness.

No research data are distributed. The repository contains code, public
configuration templates, and schema documentation only. Clinical tables,
patient manifests, NIfTI files, H&E embeddings, learned embeddings, checkpoints,
logs, statistical outputs, and patient-level figures must remain under ignored
`private_data/` and `runs/` directories.

## 1. Design and leakage controls

- Cohort: 134 patients with clinical labels, PET/segmentation inputs, and H&E
  phenotype embeddings.
- Outer evaluation: five patient-level folds generated with Seed 10. Every
  patient is an outer-test case exactly once.
- Per outer fold: approximately 107 patients remain after the 27/26-patient
  test partition; 11 of those are locked as the outer validation partition and
  approximately 96 are used for training. Exact counts are written to
  `folds/cv_manifest_long.csv`.
- Optimisation: three inner folds are built only from the corresponding outer
  training partition. The outer validation and test patients are never used to
  choose loss weights or OT settings.
- Final fitting: the selected configuration for each outer fold is refit from
  scratch using the full architecture and 100 teacher + 100 student epochs.
- Retrieval: each outer-test query retrieves only from that fold's outer-train
  gallery.
- H&E phenotypes used by the model are Tumour Aggressiveness, Tumour
  Instability, and Tumour Suppression. Tumour Microenvironment and Tumour
  Adaptation are excluded.

The fold files are hashed in `fold_lock.json`; downstream configurations embed
those hashes and fail if a fold changes.

## 2. Environment

WSL2 with NVIDIA CUDA is recommended. The original experiments used the
`knee-ssl` Conda environment.

```bash
git clone https://github.com/rajat-mae/virtual-biopsy-cbmir.git
cd virtual-biopsy-cbmir
conda activate knee-ssl
python -m pip install -r replication_seed10_cohort134_sections_3_1_to_3_5/requirements-seed10.txt
export SEED10_PYTHON="$(command -v python)"
export SEED10_GPUS=0,1
```

The nnFoundation comparison additionally requires a locally obtained
nnFoundationViT checkpoint and its compatible encoder dependencies. The
checkpoint is not redistributed.

## 3. Private input layout

Place governed inputs beneath `private_data/seed10/` or change the paths in
`config/seed10.yaml`. The complete column and file contract is in
[`DATA_CONTRACT.md`](DATA_CONTRACT.md).

```text
private_data/
├── pretrained/nnFoundationViT/checkpoint_final.pth
└── seed10/
    ├── clinical_labels_134.csv
    ├── source_manifest_134.csv
    ├── b3i_volume_manifest.csv
    ├── hne/*_tile_embeddings*.json
    ├── pet_lesion_nifti/*.nii.gz
    └── nnfoundation/
        ├── pretrained_no_mask.csv
        └── extract_nnfoundation_pet_embeddings.py
```

Do not put any private input under a tracked path. Both `private_data/` and
`runs/` are ignored by Git.

## 4. One-command execution

The full workflow is resumable: existing complete products are skipped unless
`--force` is passed.

```bash
bash replication_seed10_cohort134_sections_3_1_to_3_5/run_all_seed10_wsl.sh
```

For a quick plumbing check, add `--smoke`; this reduces train-fitted models to
one epoch and must not be used for manuscript results.

## 5. Stage-by-stage execution

Set a short package variable:

```bash
PKG=replication_seed10_cohort134_sections_3_1_to_3_5
```

### 5.1 Folds, provenance, and leakage audit

```bash
bash "$PKG/run_stage_seed10_wsl.sh" prepare
```

This verifies the 134-patient intersection, PET/H&E coverage, clinical columns,
phenotype exclusions, balanced Seed-10 splits, outer-test-once invariant, and
fold hashes. It also snapshots the exact executable code and renders locked
downstream configurations.

### 5.2 Nested loss and OT optimisation

```bash
bash "$PKG/run_stage_seed10_wsl.sh" tune --full-grid
```

Loss search jointly varies teacher/student label loss, embedding and prototype
distillation, H&E contrastive, student OT, diversity, and sparsity weights. OT
search compares nearest assignment, temperature softmax, and Sinkhorn OT;
epsilon/temperature values 0.03, 0.07, 0.15, and 0.30; uniform,
empirical-frequency, and phenotype-balanced marginals; and OT coefficients
0.25, 0.75, and 1.50. Successive halving screens candidates on one inner fold
and confirms promoted candidates on all three inner folds. Selection uses
inner-validation mAP@3 with collapse-aware tie breaking. Outer test embeddings
do not exist at this stage.

### 5.3 Fresh proposed-model embeddings

```bash
bash "$PKG/run_stage_seed10_wsl.sh" hvox
```

Each outer fold is trained from scratch with its independently selected nested
configuration. The PET-only student is the deployable representation; the
multimodal teacher uses H&E during training/inference analysis and is not the
deployment model.

### 5.4 Controlled internal ablations and teacher–student analysis

```bash
bash "$PKG/run_stage_seed10_wsl.sh" ablation
bash "$PKG/run_stage_seed10_wsl.sh" ablation_report
```

The cumulative representation path is PET-only HVox → H&E alignment → soft
assignment → Sinkhorn OT → distillation. The report also includes supervised
3-D PET CNN, PET-only 3-D SSL, distilled PET student, final tuned HVox, and the
multimodal teacher without duplicating stages already represented.

### 5.5 Established PET comparisons

```bash
bash "$PKG/run_stage_seed10_wsl.sh" baselines
```

The same folds, train galleries, test queries, preprocessing policy, and
retrieval evaluator are used for:

- PET radiomics (shape and first-order intensity);
- 2-D PET maximum-intensity-projection ResNet-50 and DenseNet-121;
- supervised 3-D PET CNN;
- PET-only 3-D self-supervised model;
- nnFoundationViT using all tumour-containing slices;
- nnFoundationViT using the original PET/segmentation tumour bounding box with
  an eight-voxel margin; and
- proposed HVox / distilled systems.

### 5.6 Retrieval evaluation and clinical endpoints

```bash
bash "$PKG/run_stage_seed10_wsl.sh" evaluate
```

The manuscript comparison figures show only mAP@3, Precision@3, Recall@3, and
nDCG@3. Additional audit metrics are retained in CSV files. Clinical stage is
the primary endpoint; treatment group, sex, event, survival category, and
survival months are exploratory. The evaluator also runs empirical-chance
permutations and produces the PET tumour-volume / hotspot-class distribution
figure by fold.

### 5.7 Cross-fold paired statistical tests

```bash
bash "$PKG/run_stage_seed10_wsl.sh" statistics
```

For each of the four prespecified metrics, this performs a two-sided paired
t-test on the five matched outer-fold means. External tests compare proposed
HVox with each established baseline. Internal tests compare final tuned HVox
with each controlled ablation. Figures show notched boxplots, individual fold
points, mean diamonds, and raw paired-test p-values. No BH-adjusted values are
used for this figure. Because multiple unadjusted comparisons and only five
folds are shown, the p-values are descriptive and must be interpreted
cautiously. Exact paired sign-flip p-values are retained in the CSV as a
distribution-free robustness analysis; their smallest possible two-sided value
with five folds is 0.0625.

### 5.8 Hotspot deletion and faithfulness

```bash
bash "$PKG/run_stage_seed10_wsl.sh" faithfulness
```

For 5%, 10%, 20%, and 30% deletion, the analysis contrasts top-attention,
random, and low-attention pseudo-voxels. Panels A–C quantify prototype
confidence, hotspot-embedding perturbation, and global-embedding perturbation;
panels D–F quantify retrieval stability at k=3, 5, and 7. The four retrieval
losses (mAP@3, Precision@3, Recall@3, nDCG@3), paired top-versus-random effects,
bootstrap intervals, permutation p-values, and BH q-values are saved alongside
the combined figure.

## 6. Output map

All generated products are local and ignored:

```text
runs/seed10_nested/
├── folds/                         # locked outer/inner manifests and hashes
├── nested_cv/                     # train-only tuning manifests
├── model_outputs/                 # embeddings/checkpoints per fold
├── code_snapshot/                 # exact executable snapshot
├── configs/                       # rendered, hash-locked configs
├── logs/
└── analysis/
    ├── section_3_1/
    ├── nested_selection/
    ├── section_3_2/
    ├── section_3_3_3_4_tuned_seed10/
    ├── section_3_5/
    ├── section_3_5_external_and_3_3_internal_four_metrics/
    ├── cross_fold_paired_statistics/
    └── section_3_7_hotspot_faithfulness_seed10/
```

Key paired-test products are
`external_cross_fold_paired_tests.csv`,
`internal_cross_fold_paired_tests.csv`, and their annotated PNG/PDF figures.

## 7. Reproducibility and privacy checks

Before publishing code changes:

```bash
python -m pytest "$PKG/tests"
python -m py_compile "$PKG"/src/*.py
bash -n "$PKG"/*.sh
git status --short
git check-ignore private_data/seed10/clinical_labels_134.csv runs/seed10_nested/example.csv
```

Never use `git add .` for this study. Stage explicit source/config/documentation
paths and inspect `git diff --cached --name-only` before every push.
