# v1.0.2 JSON-grid-faithful hotspot plotter

This replaces the mask-gated hotspot plotter with a JSON-grid plotter.

The plotter uses the PET embedding JSON coordinates as the lesion tile support. This avoids the repeated failure where labels disappear after being intersected with a thresholded PET mask in a different coordinate/axis convention.

Panels:
- PET panel: JSON tile grid coloured by original PET values sampled from the NIfTI.
- B1/B2/B3 panels: same JSON grid in grey + saved top-k labels in colour.
