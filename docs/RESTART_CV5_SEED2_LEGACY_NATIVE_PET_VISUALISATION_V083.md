# Diagnosis from the Original Working Plot and Replacement Visualisation (v0.8.3)

## Root cause

The original working plot applied PET tile coordinates directly to the native array returned by `nibabel`:

```python
vol = nib.load(str(nii_path)).get_fdata()
Z, Y, X = vol.shape
submask = mask[z:z+tile_size, y:y+tile_size, x:x+tile_size]
```

The newer plotting workflow incorrectly transposed the NIfTI array before applying those coordinates. It also changed the PET display support from the native PET-derived lesion mask to a JSON block union. These two changes explain the failure in which all patients had no non-zero PET values within the interpreted JSON blocks.

## Current correction

The v0.8.3 plotter restores:
- native NIfTI array indexing;
- PET lesion silhouette from continuous lesion-masked PET values, using the original 5% maximum threshold by default;
- tile painting on PET lesion voxels at the saved coordinates.

It retains the scientifically improved element of the B1/B2/B3 evaluation:
- phenotype labels are taken from saved PET-only inference outputs;
- no new PET–H&E matching is performed;
- no top-k band splitting is performed within a tile.
