# B1/B2/B3 PET JSON-Grid Hotspot Phenotype Visualisation (v0.7.7)

## Critical correction

The displayed lesion grid is now defined from the `coord: [z,y,x]` entries in the lesion PET embedding JSON used for PET-only inference. It is no longer defined from segmentation label 1 and is not clipped by a PET-threshold mask.

## Figure behaviour

- The first panel displays all PET JSON input tiles. When an original PET volume is supplied, colour indicates mean PET signal sampled at each input-tile coordinate.
- B1, B2 and B3 panels display the identical PET JSON tile support as a faint context grid and overlay the top-attention tiles using saved PET-student-inferred weak phenotype labels.
- Every saved hotspot coordinate is audited against the JSON coordinate set. A missing match indicates that the visualisation has been pointed to a different PET JSON input than the one used for inference.

## Claim boundary

These figures visualise the PET-only model evidence on its actual input coordinate grid. The inferred phenotype labels remain weak, model-derived attributions and do not imply spatial PET–H&E correspondence.
