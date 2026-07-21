# B1/B2/B3 Saved Hotspot Phenotype Visualisation (v0.7.5)

## Change from the previous plotting approach

The prior plotting notebook reloaded PET and H&E embeddings, performed a fresh nearest-H&E cosine match and then split an individual PET tile into bands for multiple phenotype labels. This does not reflect the PET-only inference outputs of the trained B1/B2/B3 student models.

The replacement workflow uses only the phenotype label stored for each top-attention PET coordinate after fold-specific PET-only inference:

- **Panel A:** labelled PET tumour ROI.
- **Panel B:** B1 saved hotspot phenotype labels.
- **Panel C:** B2 saved hotspot phenotype labels.
- **Panel D:** B3 saved hotspot phenotype labels.

One argmax phenotype label is painted per saved coordinate. No new H&E matching is performed during visualisation.

## Phenotype convention

The current repository loader maps weak H&E labels as follows:

| ID | Saved display label |
|---:|---|
| 0 | Tumour Suppression |
| 1 | Tumour Instability |
| 2 | Tumour Aggressiveness |

## Scientific interpretation boundary

These visualisations show PET-student-inferred weak phenotype labels over attention-selected PET coordinates in held-out patients. They are interpretable model evidence displays, not spatial PET–H&E registration and not independent histopathological confirmation.
