# Validation record

Validation performed for the cleaned repository on 2026-05-22. These checks verify software wiring and interfaces; they do not constitute private-cohort performance evaluation or reproduction of literature results.

## Completed checks

| Check | Scope | Outcome |
|---|---|---|
| Python compilation | `src/` and `scripts/` modules | Passed |
| Unit tests | Metric calculations, standard embedding interface, optimiser-state regression guard, patient-level fold integrity, fold-specific fitted-method guard, subgroup/uncertainty output generation | Passed in prior B3 package (11 tests; expanded to 13 tests in B4 package) |
| B2 configuration dry run | YAML-to-CLI translation, including explicit weight decay | Passed |
| One-epoch toy training and inference | Corrected teacher/student training path and output generation on synthetic toy data | Passed |
| Fixed-split benchmark CLI smoke test | Common evaluator with synthetic B2/external embeddings; summary, per-query, significance and protocol files | Passed |
| Five-fold CV CLI smoke test | Synthetic 20-patient data with one fold-specific method and one frozen comparator; fold, pooled, subgroup, coverage and eligibility output files | Passed |
| Internal index export adapter | Conversion of an existing supplied 104-patient `z_hot` index to `pids`/`embeddings` NPZ format | Passed |
| External-output adapters | Synthetic generic per-patient exports and RadiomicsRetrieval image/radiomics database layouts | Passed |

## Newly implemented analyses requiring local study data

- Full patient-level five-fold B1/B2/B3 retraining and external-baseline comparison on the study cohort.
- Clinical subgroup result tables from real held-out patient queries.
- Study-cohort uncertainty estimates; the code paths were validated using synthetic data only.

## Not executed in this package preparation

- Full B1/B2/B3 retraining on the private PET/H&E dataset.
- Numerical comparison against external methods on the study cohort.
- Execution of third-party repositories or download of their weights.

These analyses require the local study data, authorised external model assets and the pre-declared common split described in the README and `docs/external_baselines.md`.

## Version 0.3.0 hotspot-validation amendment

The repository now contains software pathways for three reviewer-requested held-out analyses; no private-cohort biological validation results are claimed in this package.

| Check | Status | Scope |
|---|---|---|
| Mask-to-tile assignment on synthetic tumour and normal oesophagus masks | Passed | Confirms tumour/clean-normal region labels and optional PET-feature extraction. |
| Fold-specific perturbation representation export | Passed | Confirms high-attention, low-attention and random deletion/subset vectors are written using a PET-only student. |
| Retrieval-faithfulness evaluation | Passed | Confirms query-level metric reductions, bootstrap summaries and paired tests are generated. |
| Anatomical localisation evaluation | Passed | Confirms tumour-versus-clean-normal metrics, B2/B1 comparison outputs, chance-comparison output and intratumour PET summaries are generated. |
| Non-spatial H&E phenotype concordance evaluation | Passed | Confirms patient-level similarity-agreement summaries and control-representation tests are generated without assuming PET–H&E registration. |

**Interpretation boundary:** Actual evidence for hotspot relevance requires executing this workflow locally using fold-specific trained checkpoints, expanded PET tile embeddings covering tumour and normal oesophagus, aligned masks and independent H&E phenotype targets not used in B2 training.

## Version 0.4.0 B3 aligned-supervision amendment

| Check | Status | Scope |
|---|---|---|
| B3 projection/alignment unit tests | Passed | Confirms patient-level symmetric InfoNCE training, parameter freezing, audit outputs and aligned-space weak-label assignment. |
| B3 YAML-to-CLI dry run | Passed | Confirms declared alignment hyperparameters are passed to the training command. |
| B3 one-fold synthetic teacher/student smoke run | Passed | Confirms train-fold alignment files, teacher checkpoint and PET-only student checkpoint are written. |
| B3 train-only leakage audit | Passed | Synthetic fold contains a held-out test patient; `alignment_training_patients.csv` and `alignment_metadata.json` include only the three training patients. |

**Interpretation boundary:** B3 resolves the unsupported use of raw PET--H&E cosine similarity as the preferred pseudo-label construction method by learning a train-fold-only aligned latent space. It does not introduce spatial PET--H&E correspondence and does not establish validated biopsy targets without the held-out hotspot analyses and additional translational evidence.

## Version 0.5.0 B4a/B4b CONCH-anchored PET amendment

The B4 addition is an experimental model pathway. It provides software for PET-to-CONCH-compatible rendering and train-fold CONCH-anchored adaptation, but does not claim that CONCH has been clinically validated for PET or that private-cohort results have been obtained.

| Check | Status | Scope |
|---|---|---|
| Python compilation | Passed | Compiled `src/`, `scripts/` and `tests/`, including B4 modules. |
| Full repository test suite | Passed (13 tests) | Executed with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 pytest -q`. |
| PET pseudo-RGB preprocessing unit test | Passed | Confirms quantitative PET tile centres are converted to RGB images and preprocessing metadata are recorded. |
| B4a adapter unit test | Passed | Confirms train-fold PET-adapter training, normalised embeddings and per-patient attention output. |
| Synthetic B4a training smoke test | Passed | Produces `b4a_pet_conch_adapter.pt`, training audit files and `B4a_hotspot/global.npz`. |
| Synthetic B4b distillation smoke test | Passed | Produces compact `student_pet_only.pt`, training audit files and `B4b_hotspot/global.npz`. |
| B4a/B4b hotspot-validation integration smoke test | Passed | Generates faithfulness, localisation and non-spatial H&E concordance outputs using the existing common evaluator. |
| B4a qualitative plotting smoke test | Passed | Generates a PET hotspot PNG from a held-out B4a attention export. |

**Not executed:** official CONCH feature extraction with real gated weights, full cross-validation on private data, or any numerical B4-versus-B3 performance comparison. Those require user-authorised CONCH assets and the local cohort.

**Interpretation boundary:** B4a/B4b operate with PET-only input at inference but are experimental domain-transfer methods. They test whether H&E-CONCH-anchored training improves PET retrieval representations; they do not establish spatial histopathology correspondence or validated biopsy targets.

## Version 0.5.1 installation patch: optional PyRadiomics separation

The `medical-images` installation extra previously included PyRadiomics, which can fail during source installation under modern pip build isolation because the upstream build step imports NumPy before it is available in the temporary build environment. Version 0.5.1 removes PyRadiomics from the general imaging extra so B1--B4 training, PET-to-CONCH preprocessing and hotspot validation are not blocked by an optional radiomics comparator. Separate installation instructions for the radiomics baseline are provided in `docs/pyradiomics_optional_install.md`.

## Version 0.5.2 CSV/fold-manifest robustness patch

Two execution issues encountered with real user inputs were patched. First, externally supplied CSV files are now loaded through a shared UTF-8-first reader with an auditable Windows-1252/Latin-1 fallback, addressing Excel-exported clinical labels containing bytes such as `0x92`. Second, both `scripts/prepare_cv_configs.py` and `scripts/b4/prepare_b4_cv_configs.py` now select only numbered fold files (`fold_<integer>.csv`) and ignore splitter audit outputs such as `fold_balance_audit.csv`.

| Check | Status | Scope |
|---|---|---|
| Windows-1252 CSV fallback smoke check | Passed | Clinical label file containing a smart apostrophe is read and can be converted to UTF-8. |
| B1/B2/B3 config preparation with `fold_balance_audit.csv` present | Passed | Only numbered fold files generate configurations. |
| B4a/B4b config preparation with `fold_balance_audit.csv` present | Passed | Only numbered fold files generate configurations. |
| Full repository tests after patch | Passed | Existing B1--B4, CV and hotspot-validation tests retained. |
