# Change log

## 0.3.0-hotspot-validation — 2026-05-24

- Added held-out retrieval-faithfulness testing using high-attention deletion against low-attention, random and optional high-SUV controls.
- Added tumour-versus-patient-matched-normal-oesophagus localisation with boundary exclusion, tile-level discrimination, attention enrichment and uncertainty reporting.
- Added optional within-tumour PET uptake/heterogeneity comparisons when aligned PET volumes are supplied.
- Added non-spatial held-out H&E phenotype concordance using patient-similarity agreement for top-attention, low-attention, random, full-hotspot and global PET representations.
- Added validation configuration, schemas, manuscript guidance, command-line wrappers and synthetic tests.


## 0.2.0-cross-validation — 2026-05-22

- Implemented patient-level outer 5-fold cross-validation manifests with optional stratification, inner validation partitions and distribution audits.
- Added fold-aware benchmarking for B1/B2 and literature-derived baselines, including fold-specific enforcement for learned or cohort-fitted methods.
- Added pooled held-out-query confidence intervals, macro-fold stability summaries, between-fold variability, paired effect tests and FDR correction.
- Added predeclared subgroup analysis with minimum-query suppression and separate exploratory multiple-testing correction.
- Added method-coverage and label-query-eligibility audits to prevent silent comparison on unequal cohorts.
- Added local protocol documentation, fold-configuration materialisation and a five-fold execution example.

## 0.1.0-review-ready — 2026-05-22

- Converted the supplied source bundle into an installable `src/`-layout repository.
- Removed generated outputs, checkpoints and bytecode caches from distributable source; added `.gitignore` and licence notice.
- Added explicit B1/B2 YAML experiment specifications and a YAML-based runner.
- Patched distillation to accept architecture/optimisation overrides, fixed split manifests, resolved configuration logs and training-history exports.
- Corrected a training defect in the supplied teacher loop: AdamW state is now retained across epochs by default; an opt-in legacy reset flag is available only for auditing historical outputs.
- Added a uniform CBMIR benchmark evaluator with fixed query/gallery cohorts, standard retrieval metrics, bootstrap confidence intervals, paired randomisation tests and false-discovery-rate adjustment.
- Added adapters for internal retrieval indices, generic external embeddings and official RadiomicsRetrieval database outputs.
- Added PET radiomics and PET-MIP pretrained-backbone baseline extraction scripts for local same-cohort experiments.
- Added documentation addressing reviewer concerns, external-method integration, limitations and data interfaces.
- Added unit tests and GitHub Actions workflow.

## 0.4.0-b3-aligned-supervision — 2026-05-24

- Added B3 as the preferred cross-modal strategy: train-fold-only PET--H&E projection learning followed by frozen aligned-space weak PET-tile supervision.
- Added `src/vb_agent/alignment.py` with modality-specific projection heads, patient-level symmetric InfoNCE fitting, frozen aligned-tile similarity calculation and alignment audit export.
- Added `configs/distillation_b3_aligned.yaml` and updated five-fold materialisation to emit B3 configurations.
- Retained B2 as an explicit raw-space ablation rather than a preferred biological-supervision model.
- Updated external-baseline, hotspot-validation and reviewer-response documentation to use B3 as the primary method.
- Added tests for alignment freezing, train-patient audit output and aligned-space pseudo-label construction.

## 0.5.0 — Experimental CONCH-anchored PET adaptation (B4a/B4b)

- Added `B4a`, a CONCH-anchored PET adapter that learns patient-level PET hotspot representations against frozen H&E-CONCH patient anchors within each training fold.
- Added `B4b`, a compact PET-only student distilled from the corresponding fold-specific B4a model.
- Added PET-to-CONCH preprocessing from quantitative PET volumes using declared orthogonal-view pseudo-RGB rendering and SUV clipping.
- Added an authorised-weight-only CONCH feature extraction utility for both PET pseudo-RGB and H&E tile images; no CONCH weights are redistributed.
- Added fold configuration generation, B4a/B4b training, B4a hotspot-validation export and B4a qualitative plotting utilities.
- Added B4 methodological documentation and local runbooks for real-data training, comparison and visualisation.
- B3 remains the preferred corrected baseline until real held-out results establish whether the experimental B4 strategies improve performance.


## 0.5.3 — WSL runtime-loader safeguards

- Added runtime diagnostics for nested Conda plus virtualenv shells.
- Hardened `scripts/run_distillation_config.py` to filter Conda-derived native-loader variables when launching B1/B2/B3 child training from a mixed environment.
- Added reproducible clean-environment instructions for WSL final training.
- Added `scripts/run_clean_env.sh` for direct B4a/B4b or diagnostic subprocess launches from an already contaminated shell.
