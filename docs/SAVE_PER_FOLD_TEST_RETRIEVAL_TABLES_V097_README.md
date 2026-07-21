# v0.9.7 Per-fold held-out test retrieval tables

This patch adds:

`scripts/benchmark_export_fold_label_tables.py`

It saves explicit per-fold held-out test comparison tables for B1/B2/B3 internal methods and external PET baselines.

Labels covered:
- Clinical_Stage
- Survival
- Treatment_Group

Methods covered by default:
- B1_hotspot / B1_global
- B2_hotspot / B2_global
- B3_hotspot / B3_global
- PET_Original_FirstOrder_Shape
- MahbodStyle_ResNet50_PET_MIP
- MahbodStyle_DenseNet121_PET_MIP

Main output:
`results/<study_tag>/benchmark/fold_test_label_tables/`
