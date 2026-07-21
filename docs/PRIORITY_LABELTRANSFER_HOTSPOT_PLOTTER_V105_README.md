# v1.0.5 priority label-transfer hotspot plotter

This patch fixes label transfer by assigning labels into a voxel-level priority volume before plotting.

Rule:
- candidate voxels = PET mask ∩ shifted hotspot tile
- smaller hotspot_rank wins in overlapping voxels

It also adds explicit:
- `--label_col`
- `--label_id_col`

Use `--label_col` to force the exact saved tile-level phenotype column.
