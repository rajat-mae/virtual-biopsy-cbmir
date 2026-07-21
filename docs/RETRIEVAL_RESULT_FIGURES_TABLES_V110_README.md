# v1.1.0 Retrieval result figures and summary tables

Adds:

`scripts/visualisation/plot_retrieval_result_comparisons.py`

The script reads held-out fold retrieval results and creates figures/tables comparing:
- internal B1/B2/B3 methods;
- external PET/radiomics comparators;
- ablation deltas versus B3_hotspot;
- per-fold performance;
- attention/tile-deletion faithfulness where available.

Primary outputs are saved under:

`results/<study_tag>/visualisations/retrieval_result_figures/`
