# v0.8.8 Radiomics/external baseline export and benchmark fix

The benchmark failure was caused by a missing external method NPZ:

`results/external/PET_Original_FirstOrder_Shape.npz`

The training had already progressed to benchmark stage. To fix this, export radiomics baselines from a radiomics CSV into NPZ format before rerunning `benchmark_retrieval_cv.py`.

This patch adds:

`scripts/baselines/export_tabular_baseline_npz.py`

It can export:
- original first-order + shape radiomics
- original texture radiomics
- all original radiomics
- all numeric tabular features

External methods are included in benchmark tables only. They should not be added to PET visualisation, which remains internal B1/B2/B3 only.
