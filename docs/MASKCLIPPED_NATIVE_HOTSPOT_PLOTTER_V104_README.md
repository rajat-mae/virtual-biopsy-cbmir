# v1.0.4 mask-clipped native hotspot plotter

This fixes the issue where hotspot labels appear as large cuboids rather than resembling the original PET lesion.

The plotter now:
- uses native PET lesion voxels as the display silhouette;
- shifts saved JSON/local hotspot coordinates into native PET coordinates;
- paints only PET-mask voxels that lie inside each shifted hotspot tile.

The key visual operation is:

`coloured voxels = PET_mask ∩ shifted_hotspot_tile`

not a full 5x5x5 cuboid.
