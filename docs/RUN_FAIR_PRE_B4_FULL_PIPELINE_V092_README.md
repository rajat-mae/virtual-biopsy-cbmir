# Fair Pre-B4 full B1/B2/B3 pipeline v0.9.2

This patch provides one clean implementation:

`python scripts/run_fair_pre_b4.py`

It does not reuse old common-label files. It always rebuilds the cohort from the current PET/H&E embedding folders and writes inclusion/exclusion audits.

The training cohort uses clinical labels, Module-1 rows, lesion PET embeddings and H&E embeddings. If radiomics/PET-MIP external baselines are requested, the source PET/mask manifest is also required so external and internal benchmark methods are compared on the same cohort.

Normal PET embeddings and H&E phenotype rows are used for a separate H&E/ROI validation subset, so they no longer force the training cohort back to the old 79-patient subset.

The final visualisation is internal-only and saves/ verifies top-30 tile-level annotations and figures.
