# Reviewer-comment response and manuscript revision map

This file maps each substantive concern to a code/documentation amendment and to material that should be inserted into the revised manuscript. It does not assert that new empirical results have already been run on the private cohort.

| Reviewer concern | Implemented repository response | Manuscript revision required after local experiments |
|---|---|---|
| Dense writing, acronyms unfamiliar to SIGIR; PET undefined | README glossary and plain-language task statement added. | Define PET, H&E and CBMIR at first occurrence; reduce nested acronyms; include a concise system overview figure. |
| Token counts/loss weights unexplained | Explicit B1/B2/B3 YAML files and `docs/implementation_details.md` added. | Add Implementation Details subsection and either justify values as computational constraints or report pre-specified ablations. |
| Preprocessing/training details insufficient for reproduction | Data schemas, split generation, resolved run logs and required missing upstream details listed; corrected teacher optimiser-state retention is explicitly documented. | Specify upstream PET/H&E encoder versions, PET intensity processing, tile generation, cohort inclusion and segmentation provenance. |
| Comparisons restricted to internal variants | Literature integration/adapters added for Denner, Mahbod and RadiomicsRetrieval families; PET radiomics/CNN baselines runnable. | Populate the results table with same-split external baseline results and clearly distinguish exact reproduction from PET domain-transfer adaptation. |
| Statistical evidence absent | Common evaluator outputs per-query metrics, bootstrap CIs, paired randomisation tests and FDR adjustment. | Pre-specify a primary metric/label; report effect size, CI and adjusted p-value against strongest external comparator. |
| Experimental settings difficult to parse | Benchmark protocol JSON logs common cohort, query/gallery split, metric definitions and method sources. | Add a table stating query cases, gallery cases, label, embedding, similarity, `k`, and whether models were trained or zero-shot. |
| Conclusion restates abstract | Repository documents limitations preventing overstated claims. | Rewrite conclusion to state validated gain, whether it generalises beyond internal baselines, key limitation (weak cross-modal supervision/domain transfer), and next validation step. |
| Grammar/formatting issues | Documentation uses consistent terminology and defined abbreviations. | Apply a full language edit; standardise equation symbols, table captions, figure references and method naming across manuscript/supplement. |

## Proposed revised results table structure

| Representation | Source / training regime | Query modality | Gallery | Clinical Stage mAP@5 (95% CI) | Survival mAP@5 (95% CI) | B2 delta (adjusted p) | Notes |
|---|---|---|---|---:|---:|---:|---|
| Internal global | Same architecture | PET | Train cohort | Run locally | Run locally | Run locally | Internal baseline |
| B1 hotspot | Teacher-distilled PET student | PET | Train cohort | Run locally | Run locally | Run locally | No tile pseudo-label term |
| B2 hotspot | Teacher-distilled PET student | PET | Train cohort | Run locally | Run locally | Reference | Proposed method |
| PET radiomics | Handcrafted lesion features | PET + mask | Train cohort | Run locally | Run locally | Run locally | Gallery-fitted standardisation |
| ResNet50 PET-MIP | Mahbod-style feature comparator adapted to PET | PET MIP | Train cohort | Run locally | Run locally | Run locally | Zero-shot transfer |
| DenseNet121 PET-MIP | Mahbod-style feature comparator adapted to PET | PET MIP | Train cohort | Run locally | Run locally | Run locally | Zero-shot transfer |
| External FM export | Denner/Mahbod upstream workflow adapted to PET | PET rendering | Train cohort | Run locally | Run locally | Run locally | Declare model/checkpoint |
| RadiomicsRetrieval export | Na et al. upstream workflow adapted to PET | PET + mask | Train cohort | Run locally | Run locally | Run locally | Declare local adaptation |

## Conclusion content to add after results are available

A revised conclusion should answer four questions rather than repeat aims: (1) did hotspot-conditioned PET retrieval outperform the strongest *external* comparator on the pre-specified primary endpoint; (2) how large and uncertain was the paired effect; (3) what is the key translational limitation, particularly weak H&E pseudo-labels and PET domain transfer of external baselines; and (4) what independent multicentre or biopsy-yield validation is required before clinical decision support claims are made.


## Additional reviewer-request amendment: stability, subgroups and uncertainty

| Reviewer-facing concern | Implemented addition | Result to report after local execution |
|---|---|---|
| Performance may depend on a single patient split | Patient-level outer five-fold CV manifest generation and fold-aware evaluation (`scripts/make_cv_manifest.py`, `scripts/benchmark_retrieval_cv.py`). | Macro-fold and pooled held-out-query results for every method and metric. |
| External comparators should be assessed fairly within each fold | Fold-specific path templates and `--fitted_methods` leakage guard; literature-derived vectors are evaluated on identical held-out queries and training galleries. | Fold-wise B2 versus PET radiomics, Mahbod-style CNN, Denner-export and RadiomicsRetrieval-export results where successfully generated. |
| Performance may vary across clinically important patient groups | Predeclared subgroup evaluation and minimum-query suppression threshold. | Subgroup counts, estimates and bootstrap 95% CIs; exploratory B3-minus-baseline deltas. |
| Mean retrieval metrics do not communicate uncertainty | Query bootstrap 95% CIs, between-fold SD, descriptive fold bootstrap CIs, paired effect intervals and FDR-corrected randomisation tests. | Main table containing uncertainty for all retrieval metrics and a paired-comparison table. |

No expanded cohort is claimed in this amendment. Five-fold cross-validation improves internal stability assessment but does not replace independent external-cohort validation.

## Additional amendment: direct validation of hotspot relevance

| Reviewer concern | Implemented repository response | Manuscript revision required after local execution |
|---|---|---|
| Attention maps were described as biologically meaningful without direct validation | Added `scripts/validation/` and `src/vb_agent/hotspot_validation.py` for held-out faithfulness, tumour-versus-normal localisation and non-spatial H&E phenotype concordance analyses. | Replace unqualified “biologically meaningful hotspots” with “histopathology-informed PET hotspots” unless all prespecified analyses support the stronger interpretation. |
| No clinically relevant localisation reference | Added patient-matched tumour and normal oesophagus mask interface, boundary exclusion and localisation metrics with bootstrap CIs. | Report attention enrichment, AUROC/AUPRC and top-hotspot tumour precision in held-out folds. |
| No causal/faithfulness evidence for attention | Added high-attention deletion with matched random, low-attention and optional high-SUV controls. | Report the pre-specified `mAP@5` drop at 10% deletion and uncertainty/significance tests. |
| PET and H&E are not spatially registered | Added patient-level H&E similarity-concordance evaluation using independent phenotype features, explicitly excluding direct spatial correspondence claims. | State that positive findings demonstrate pathology association, not microscopically verified hotspot localisation or biopsy guidance. |

## Additional amendment: B3 aligned PET--H&E supervision

| Reviewer concern | Implemented repository response | Manuscript revision required after local execution |
|---|---|---|
| Raw PET and H&E embeddings may not be directly comparable despite equal vector dimensionality | Added B3 (`configs/distillation_b3_aligned.yaml`, `src/vb_agent/alignment.py`): each outer training fold learns PET/H&E projection heads with patient-level symmetric InfoNCE, freezes them, and generates weak PET-tile labels only in the aligned latent space. | Present B3 as the preferred cross-modal approach; describe B2 only as a raw-space ablation. |
| Cross-modal alignment could leak held-out information | B3 writes `alignment_training_patients.csv` and `alignment_metadata.json`; the aligner is fitted only on `split=train` patients in each fold and frozen before any held-out evaluation. | Report the fold-level leakage-control procedure and retain audit artefacts. |
| No spatial PET-to-H&E correspondence exists | B3 uses paired patient identity rather than spatial tile matching for alignment, and documentation explicitly forbids spatial biopsy-target interpretation. | Limit claims to pathology-informed PET hotspot representations and held-out non-spatial pathology association. |

### Revised preferred method hierarchy

| Method | Cross-modal supervision | Interpretation |
|---|---|---|
| B1 hotspot | No H&E tile pseudo-label term | Distilled hotspot baseline. |
| B2 hotspot | Raw-space nearest H&E weak labels | Historical/raw-space ablation only. |
| B3 hotspot | Frozen train-fold-aligned H&E weak labels | Preferred proposed method. |

All primary paired retrieval comparisons and hotspot-validity comparisons should use **B3** as the reference method after real-data execution.
