# Plot all B1/B2/B3 patients from original PET image files and PET JSON grids

This update replaces the one-patient `SOG591 -> 591` setup with a cohort-level workflow. It scans all files matching `data/PET_image_mask/Non_Masked_Zero_*.nii*`, maps each local numeric identifier to the matching held-out hotspot-label patient identifier, and writes the source PET manifest and ID mapping files automatically.

The displayed lesion support remains defined by the lesion PET embedding JSON coordinates used during inference. The `Non_Masked_Zero_*` PET files supply original PET values sampled at those coordinates for the PET panel only. No segmentation mask defines or clips the displayed support.
