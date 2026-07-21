# B3-Implicit hotspot learning

B3i trains a 3D PET encoder under B3 multimodal PET-H&E alignment and learns soft tumour prototype clusters inside tumour label=1. It avoids explicit 5x5x5 PET training tiles and avoids the PET_image_mask folder.

Outputs are compatible with existing retrieval benchmarking as B3i_hotspot.npz and B3i_global.npz.
