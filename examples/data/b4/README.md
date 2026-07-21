# B4 input templates

- `pet_volume_manifest_template.csv`: quantitative PET volumes in the coordinate system used by PET tile centres.
- `hne_image_manifest_template.csv`: H&E tile image paths for frozen CONCH extraction. The label column is retained for provenance; B4a's patient-level anchor does not assume spatial tile matching.

Copy these files to `data/b4/`, populate local paths, and run `scripts/b4/preprocess_pet_for_conch.py` followed by `scripts/b4/extract_conch_embeddings.py` as described in `docs/b4_conch_pet_adaptation.md`.
