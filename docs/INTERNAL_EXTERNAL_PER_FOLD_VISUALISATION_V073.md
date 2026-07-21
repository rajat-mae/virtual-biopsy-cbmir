# Internal and External Per-Fold Performance Visualisation (v0.7.3)

## Purpose

The proposed-model family remains restricted to **B1/B2/B3**. This extension adds reviewer-facing per-fold plots showing the available PET-adapted external comparators alongside the internal representations; it does not reintroduce B4.

## Included methods

The internal family comprises `B1_global`, `B1_hotspot`, `B2_global`, `B2_hotspot`, `B3_global` and `B3_hotspot`. External comparator methods are included dynamically when they are available in `fold_metrics_summary.csv`: `PET_Original_FirstOrder_Shape`, `MahbodStyle_ResNet50_PET_MIP`, `MahbodStyle_DenseNet121_PET_MIP` and `Torchvision_ViT_B16_PET_MIP`.

## Figures

For each endpoint and metric, the script generates:

| Figure | Interpretation |
|---|---|
| Two-panel fold trend | Internal B1/B2/B3 trends and B3 hotspot versus external baselines on a shared performance axis. |
| Combined heatmap | Annotated internal/external mean metric by fold. |
| Stability boxplot | Descriptive variation of fold means across all available methods. |
| Delta heatmap | `B3_hotspot − comparator` per fold; positive values favour B3 hotspot. |
| Delta trend | Whether directional gains/losses are consistent across folds. |

## Comparability rule

The script audits fold membership and held-out query count for each method relative to `B3_hotspot`. By default, it stops if any comparison uses incomplete fold coverage or mismatched query counts, preventing misleading plots from unequal evaluation sets.

## Statistical interpretation

These per-fold visualisations are descriptive. Formal performance claims should rely on the existing paired held-out query comparisons, bootstrap confidence intervals and multiple-comparison-corrected p-values from the quantitative benchmark workflow.
