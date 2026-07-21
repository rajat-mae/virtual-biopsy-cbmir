# v0.8.6 Fresh increased common cohort + full CV5 evaluation

This patch adds two scripts:

1. `scripts/data/prepare_fresh_common_cohort_from_tile_jsons.py`  
   Builds a fresh increased common cohort from the intersection of clinical labels, Module-1 PET tiles, PET JSONs and H&E JSONs.

2. `scripts/pipeline/run_b1_b2_b3_cv5_full_eval_top30.py`  
   Runs B1/B2/B3 CV5 training, internal hotspot/global ablations, optional external comparator methods, optional PET-MIP baselines, optional H&E/hotspot validation, and top-30 visualisation.

External methods are included in benchmark tables only. Visualisations are deliberately restricted to internal B1/B2/B3 methods.
