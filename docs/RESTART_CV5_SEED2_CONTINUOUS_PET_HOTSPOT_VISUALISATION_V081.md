# CV5 Seed-2 Continuous PET Hotspot Visualisation Restart (v0.8.1)

## Final correction

The files `Non_Masked_Zero_<id>.nii` contain continuous lesion PET values with zero outside the lesion. The correct visual support is therefore the intersection of:

1. full PET blocks specified by the lesion PET embedding JSON coordinates used at inference; and
2. non-zero PET voxels in the lesion-masked continuous PET image.

This preserves original PET voxel values and lesion shape while remaining constrained to the model-input coordinate space.

## Removed failure modes

- No segmentation label is used.
- No per-tile PET intensity averaging is used.
- Zero-valued background voxels inside complete JSON blocks are not plotted.
- No PET–H&E nearest-neighbour matching is repeated during visualisation.
- The run is correctly labelled as five-fold seed-2 rather than CV3.

## Audit rule

The output includes a whole-image continuous-value audit and a JSON-covered display-region audit. If the source PET image has continuous values but the JSON-covered region contains only 0/1 values, the issue is treated as a coordinate/axis compatibility warning rather than incorrectly declaring the PET image binary.
