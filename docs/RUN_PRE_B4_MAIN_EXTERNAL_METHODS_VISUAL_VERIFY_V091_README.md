# v0.9.1 run_pre_b4_main external-method and visualisation verification patch

This patch updates `scripts/run_pre_b4_main.py` to support the requested convenience argument:

`--external_methods PET_Original_FirstOrder_Shape,MahbodStyle_ResNet50_PET_MIP,MahbodStyle_DenseNet121_PET_MIP`

It generates and benchmarks the selected external methods alongside B1/B2/B3 hotspot/global internal ablations.

Visualisation remains internal-only and B3-only when `--visualise-b3` is used. The script now writes `visualisation_tile_annotation_verification.json` confirming that the B3 top-30 tile-level annotation CSV, figures, tile-overlap audit, and phenotype-composition CSV were saved.
