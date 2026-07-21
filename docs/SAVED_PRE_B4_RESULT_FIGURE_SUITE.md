# Saved Pre-B4 Result Figure Suite

This post-hoc plotting module visualises a completed pre-B4 experiment without rerunning training, feature extraction, retrieval evaluation or statistics.

## Why plot types differ by result table

The repository writes both raw distributions and summary/statistical tables. They are not interchangeable.

| Analysis | Preferred data input | Appropriate plot |
|---|---|---|
| Overall CBMIR performance | `cv_metrics_summary.csv` | Mean with 95% CI forest plot and metric-at-k line plots |
| B1/B2/B3 and external comparator differences | `cv_pairwise_significance.csv` | Paired delta forest plot centred at zero |
| Raw held-out query distributions | `metrics_per_query_cv.csv`, when available | Boxplots with jittered query points |
| Subgroup effects | `subgroup_pairwise_significance.csv` | Exploratory subgroup delta forest plots |
| Attention faithfulness | Per-query deletion table, when available | High versus random versus low-attention boxplot |
| ROI-stratified attention enrichment | Per-patient localisation table, when available | Boxplots with null reference lines |
| Independent H&E concordance | Per-query concordance table, when available | Representation boxplot |
| B3 supervision and PET overlap handling | Audit CSV tables | Bar chart or histogram |

A boxplot is **not** generated from a significance table or a row of bootstrap summary values, because that would misrepresent uncertainty estimates as individual observations.

## Installation

Copy `scripts/visualisation/plot_saved_pre_b4_results.py` into the existing repository or unzip the cumulative patch at the repository root.

## Run on the completed CV3 analysis

```bash
conda activate vb_b4
cd "$HOME/projects/vb_b4"

python scripts/visualisation/plot_saved_pre_b4_results.py \
  --results-root results/pre_b4_common_cohort_cv3_seed0 \
  --data-root data/pre_b4_common_cohort_cv3_seed0 \
  --out-dir results/pre_b4_common_cohort_cv3_seed0/figures/main_result_suite \
  --primary-label Clinical_Stage \
  --primary-metric mAP@5 \
  --metrics mAP@5,nDCG@5,mMV@5 \
  --dpi 300 \
  --update-archive \
  --archive-dir run_archive/pre_b4_common_cohort_cv3_seed0 \
  --archive-tar pre_b4_common_cohort_cv3_seed0_results_metadata.tar.gz
```

## Output structure

```text
results/pre_b4_common_cohort_cv3_seed0/figures/main_result_suite/
├── 00_main_figures/
├── 01_cohort/
├── 02_primary_comparison/
├── 03_distributions/
├── 04_ablation_and_external_deltas/
├── 05_subgroups/
├── 06_validation_faithfulness/
├── 07_validation_roi_enrichment/
├── 08_validation_hne_concordance/
├── 09_implementation_audits/
├── figure_manifest.csv
├── figure_input_availability_audit.csv
└── figure_suite_protocol.json
```

## Figures recommended for the paper

Main figures:

1. `main_retrieval_ablation_Clinical_Stage_mAP_5`: overall comparison and paired effect sizes.
2. `faithfulness_boxplot_Clinical_Stage_mAP_5`: removal of high- versus random/low-attention tiles.
3. `roi_enrichment_boxplot_attention_auroc` or tumour-normal enrichment: ROI-derived biological relevance validation.
4. `hne_concordance_boxplot`: association of PET attention representations with independent H&E phenotype signals.

Supplementary figures:

- full metric-at-k curves;
- subgroup effect forests;
- pseudo-label coverage and overlap-handling audits;
- qualitative overlay images.

## Reporting constraints

The ROI result is an ROI-stratified attention-enrichment analysis because existing lesion and normal PET embeddings were assigned by source provenance, rather than independently remapped against full-volume masks. Qualitative overlays omitted because of duplicate source-manifest IDs should not be treated as exclusions from quantitative analyses.
