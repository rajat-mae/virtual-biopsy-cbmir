# B1/B2/B3 CV5 Seed-2 Training, Validation and Standalone Inference Patch v0.8.4

## Included scripts

- `scripts/pipeline/run_b1_b2_b3_cv5_training_validation_top30.py`  
  One-command five-fold B1/B2/B3 training, retrieval validation and top-30 PET phenotype visualisation.

- `scripts/inference/infer_new_pet_patient_b3_cv5_ensemble_top30.py`  
  New-patient PET-only inference and retrieval using saved B3 fold models, with optional B1/B2/B3 research comparison.

- `scripts/visualisation/export_b1_b2_b3_heldout_hotspot_labels_cv.py`  
  Exports saved PET-student top-30 hotspot phenotype attributions on held-out patients.

- `scripts/visualisation/build_pet_original_value_manifest_from_folder.py`  
  Maps `Non_Masked_Zero_<id>.nii` images to SOG-labelled inference IDs.

- `scripts/visualisation/plot_b1_b2_b3_saved_hotspot_phenotype_maps.py`  
  Restores the working native NIfTI coordinate convention and supports both held-out and new-patient figure titles.

## Design decisions

The final visualisation retains the native NIfTI index convention of the user's working code: saved `[z,y,x]` PET tile coordinates are applied directly to the NIfTI array before the array is transposed only for rendering. PET lesion appearance is derived from the continuous lesion-masked PET volume using a configurable uptake threshold. No segmentation-label clipping, PET-to-H&E rematching or within-tile banded labelling is used.

Top-30 visualisation increases coverage over top-10 but remains an attention-ranked evidence map rather than exhaustive full-lesion annotation.
