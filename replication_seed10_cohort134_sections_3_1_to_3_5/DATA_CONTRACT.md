# Seed-10 private data contract

This document describes required local inputs without distributing any data.

## Clinical table

`clinical_labels_134.csv` contains one row per patient and must include unique
`patient_id`, `Clinical_Stage`, `Treatment_Group`, `Sex`, `Event`, `Survival`,
and `Survival_months` columns. Clinical stage values used for primary retrieval
are `III` and `IV`. Missing values may be empty but are explicitly represented
in fold-balancing audits.

## Source and volume manifests

`source_manifest_134.csv` is the provenance source used by the volume-manifest
builder. `b3i_volume_manifest.csv` must contain one row per patient, a `status`
column equal to `ok` for usable records, and the PET and segmentation NIfTI path
columns accepted by `scripts/implicit_b3/build_b3i_volume_manifest.py` and the
training loader. Paths may be absolute or relative to the repository root.

The strict cohort check requires the set of usable volume IDs to equal the set
of 134 clinical IDs exactly.

## H&E embeddings

The H&E directory contains JSON files named
`<patient_id>_tile_embeddings*.json`. Each JSON record contains a `label` and
the embedding fields expected by the training loader. Accepted labels are
Tumour Aggressiveness, Tumour Instability, and Tumour Suppression. Tumour
Microenvironment and Tumour Adaptation are audited and excluded. Unknown labels
cause preparation to stop.

## PET inputs for baselines

The lesion-NIfTI directory contains pre-extracted PET volumes retaining all
tumour-containing slices. The bbox+8 nnFoundation path separately loads the
original PET and segmentation, extracts the tumour bounding box with an
eight-voxel margin, and retains all PET signal inside that box, including the
surrounding tissue.

## nnFoundation

Provide the frozen nnFoundationViT checkpoint and compatible encoder script
locally. `pretrained_no_mask.csv` is the local index of frozen tumour-slice
embeddings. Neither checkpoint nor embeddings belong in Git.

## Prohibited repository contents

Do not commit patient identifiers, clinical/manifests CSVs, NIfTI or DICOM
images, H&E JSON/tiles, NumPy embeddings, model checkpoints, run logs,
per-patient figures, or statistical outputs derived from the private cohort.
