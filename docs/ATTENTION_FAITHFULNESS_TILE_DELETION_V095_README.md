# Attention faithfulness through tile deletion v0.9.5

This patch adds the missing validation experiment to the updated fair Pre-B4 repository.

New script:
- `scripts/validation/run_attention_tile_deletion_cv.py`

Updated script:
- `scripts/run_fair_pre_b4.py`

The experiment removes high-attention, random, or low-attention PET tiles from held-out patients and measures:
- change in predicted phenotype confidence;
- change in z_hot embedding;
- change in retrieval stability@k.

The expected faithfulness pattern is that deleting top-attention tiles should reduce confidence and disrupt embeddings/retrieval more than random or low-attention deletion.
