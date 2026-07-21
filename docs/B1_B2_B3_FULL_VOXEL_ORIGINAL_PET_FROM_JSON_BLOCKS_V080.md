# B1/B2/B3 Original PET Voxel Plot from JSON-Defined Blocks (v0.8.0)

## Error corrected

The previous visualisation compressed every PET JSON coordinate into one cube and coloured it using a single tile-level mean or maximum value. That displayed a tile grid, not original PET pixels.

## New display rule

For each coordinate in the lesion PET embedding JSON, the corresponding full `5×5×5` block is selected from the original PET volume. The PET panel now preserves the original voxel intensities within the union of these model-input blocks. B1, B2 and B3 inferred hotspot labels are painted in the same full-resolution PET voxel space.

## Data integrity audit

The script writes `displayed_original_pet_intensity_audit.csv`. If `appears_binary_zero_one=True`, the supplied `Non_Masked_Zero_*` image behaves as a mask rather than an original PET-intensity image and must be replaced before interpreting the PET colour scale.
