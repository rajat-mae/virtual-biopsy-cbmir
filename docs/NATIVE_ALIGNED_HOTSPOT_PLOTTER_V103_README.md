# v1.0.3 native-aligned hotspot plotter

This version fixes the local-coordinate versus native-coordinate mismatch.

It computes a translation from PET JSON tile coordinates to the native PET NIfTI coordinate frame using bounding-box alignment, then applies that same shift to the saved B1/B2/B3 hotspot labels.

New audit:
- `coordinate_alignment_audit.csv`

Key columns:
- `shift_zyx`
- `json_bbox_min_zyx`
- `pet_bbox_min_zyx`
- `n_shifted_json_tiles_with_nonzero_pet`
