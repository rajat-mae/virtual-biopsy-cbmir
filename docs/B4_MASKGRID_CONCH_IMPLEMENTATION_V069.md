# B4 Mask-Aligned CONCH-Anchored PET Implementation (v0.6.9)

## Rationale

B4 is an experimental extension of the virtual-biopsy CBMIR framework. It tests whether a pathology-derived foundation-model representation can supervise a PET-only hotspot retrieval representation. CONCH is used as a frozen feature extractor and H&E anchoring space; it is not asserted to be a pretrained PET model.

A critical change from earlier B4 drafts is that PET pseudo-RGB tiles are now re-extracted from the original PET volume and aligned label-1/label-2 masks. This is necessary because imported PET embedding coordinates could not be reliably reconciled with the full-volume mask geometry in earlier validation. The new B4 candidate grid therefore supports ROI-restricted tumour-versus-normal attention enrichment in a consistent PET/mask coordinate system.

## B4a

B4a encodes mask-aligned PET pseudo-RGB tiles with frozen CONCH, then learns a low-capacity PET adapter and attention pooler against pooled frozen H&E-CONCH anchors from training-fold patients only. H&E is used as a patient-level anchor, not as a spatially corresponding PET annotation.

## B4b

B4b is an optional compact PET-only deployment student distilled from B4a. It is permitted only when compact PET tile embeddings have been extracted on exactly the same B4 mask-aligned coordinate grid. The patched training script stops if the coordinates differ.

## Interpretation boundary

B4a versus B3 is evaluated on the same patients, folds and clinical endpoints, but B4a uses a newly re-extracted mask-aligned candidate grid. It is therefore a pipeline-level comparison. A strict architecture-only comparison requires B3 inputs to be regenerated on the same mask-aligned tile grid.

## Files added or replaced

- `scripts/b4/build_b4_mask_aligned_tile_manifest.py`
- `scripts/b4/preprocess_pet_for_conch.py`
- `scripts/b4/extract_conch_embeddings.py`
- `scripts/b4/audit_b4_input_coverage.py`
- `scripts/b4/train_b4b_distilled_student.py`
- `scripts/b4/export_b4a_hotspot_validation_cv.py`
- `scripts/visualisation/plot_saved_b4_results.py`
- `configs/b4/distillation_b4a_maskgrid_conch_anchor.yaml`
- `configs/b4/distillation_b4b_maskgrid_conch_distilled.yaml`
