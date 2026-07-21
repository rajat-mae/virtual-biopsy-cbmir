# v1.0.0 voxel-faithful hotspot plotter

This patch replaces the plotter with one that follows the previous working code logic:

- z,y,x coordinate convention;
- PET lesion mask = PET > lesion_threshold * max(PET);
- ax.voxels display with np.transpose(mask, (2,1,0));
- phenotype labels painted into a 3D label volume;
- painted voxels restricted to the PET lesion mask;
- axes synchronised to the PET lesion bounding box.

This should correct the previous incorrect detached/scattered bar plots.
