# B3: fold-specific aligned PET--H&E supervision

## Why B3 was added

B2 retains the original exploratory mechanism: it gives each PET tile a weak histology category by selecting the most cosine-similar H&E tile in the **raw upstream embedding space**. Equal embedding widths do not establish that PET and H&E vectors are comparable. B2 is therefore retained only as an ablation and must not be treated as the preferred biological supervision strategy.

B3 addresses this methodological concern by learning a shared PET--H&E latent space within each outer training fold before any H&E-derived PET tile pseudo-label is assigned.

## B3 procedure within one cross-validation fold

1. Read only the patients marked `split=train` in `fold_<n>.csv`.
2. Load paired PET and H&E tile embeddings for those training patients.
3. Apply separate learned projection heads to PET and H&E tile embeddings.
4. Mean-pool projected tile embeddings per patient and L2-normalise them.
5. Fit the projection heads using symmetric patient-level InfoNCE, where the paired PET and H&E representation from the same training patient is the positive pair.
6. Freeze the fitted projection heads.
7. For teacher supervision, project individual PET and H&E tiles through the frozen heads; assign the weak label of the nearest **aligned-space** H&E tile within the same training patient to each PET tile.
8. Train the multimodal teacher using those aligned-space weak labels, then distil the PET-only student as in B1/B2.
9. Evaluate the PET-only student on held-out patients. H&E and the aligner are not required at PET-only inference.

## Implemented objective

For training patients indexed by `i`, let `P_i` and `H_i` denote PET and H&E tile-embedding sets, and let `g_P` and `g_H` denote learned modality-specific projection heads. The patient-level representations are:

```text
u_i = normalise(mean_t(g_P(P_i[t])))
v_i = normalise(mean_s(g_H(H_i[s])))
```

The alignment loss is symmetric InfoNCE over the training patients in the current fold:

```text
L_align = 0.5 * CE((U V^T) / tau, identity_pair_index)
        + 0.5 * CE((V U^T) / tau, identity_pair_index)
```

After fitting, `g_P` and `g_H` are frozen. For a PET tile `p_it`, B3 selects an H&E weak label only after alignment:

```text
j* = argmax_j cosine(g_P(p_it), g_H(h_ij))
pseudo_label(p_it) = weak_H&E_label(h_i,j*)
```

This is a **non-spatial weak-supervision step**. It must not be interpreted as PET-to-H&E spatial registration or confirmed biopsy-target localisation.

## Reproducibility and leakage safeguards

B3 writes the following files under each fold-specific result directory:

| Output | Purpose |
|---|---|
| `cross_modal_aligner.pt` | Frozen train-fold projection heads. |
| `alignment_training_history.csv` | Alignment loss and paired train retrieval trace. |
| `alignment_training_patients.csv` | Exact patients used to fit the projection heads. |
| `alignment_metadata.json` | Audit declaring train-only fitting, freezing and no spatial correspondence claim. |
| `teacher_tile_pseudo_label_coverage.csv` | Patient-level percentage of PET tiles retained for aligned weak supervision after similarity thresholding. |
| `resolved_experiment_config.json` | Full teacher/student/alignment arguments and training-patient list. |

The `alignment_training_patients.csv` file must contain only training-fold patients. This is enforced in the software tests and should be retained with reported experimental outputs.

## Configuration

The fully specified B3 configuration is:

```text
configs/distillation_b3_aligned.yaml
```

Key alignment hyperparameters in the included starting configuration are:

| Setting | Value | Rationale/status |
|---|---:|---|
| Shared alignment dimension | 32 | Matches the lightweight teacher latent width; must be sensitivity-tested for final reporting. |
| Projection-head hidden dimension | 0 | Linear projections reduce overfitting risk in the small cohort. |
| Alignment epochs | 250 | Declared starting setting; use validation patients only for any tuning. |
| Alignment optimiser | AdamW | Same optimiser family as teacher/student. |
| Alignment learning rate | 0.001 | Declared starting setting. |
| Alignment weight decay | 0.01 | Declared regularisation. |
| InfoNCE temperature | 0.07 | Declared starting setting; report sensitivity if changed. |

## Five-fold commands

After creating the five-fold manifests:

```bash
python scripts/prepare_cv_configs.py \
  --cv_dir data/splits/cv5_seed0 \
  --b1_config configs/distillation_b1.yaml \
  --b2_config configs/distillation_b2.yaml \
  --b3_config configs/distillation_b3_aligned.yaml \
  --out_dir configs/cv --results_root results/cv --seed_mode fixed

for fold in 1 2 3 4 5; do
  python scripts/run_distillation_config.py --config configs/cv/b3_fold_${fold}.yaml
done
```

B3 should be the primary cross-modal method in the revised analysis. B2 is informative as an ablation showing whether apparent performance depends on unaligned raw-space pseudo-label construction.

## Required comparisons

| Method | Alignment | Tile-level H&E pseudo-label supervision | Role |
|---|---|---|---|
| `z_global` | None | None | Internal global retrieval comparator. |
| B1 hotspot | None | None | Teacher/student hotspot baseline without H&E tile pseudo-labels. |
| B2 hotspot | None/raw cosine | Yes | Historical/raw-space ablation only. |
| B3 hotspot | Train-fold-fitted shared space | Yes, after alignment | Preferred proposed cross-modal strategy. |
| External baselines | Method-specific | None | Broader CBMIR comparison. |

## Interpretation boundary

B3 improves the validity of **how** H&E informs PET supervision, but it does not solve the absence of spatial PET--H&E registration. Positive B3 results support pathology-informed PET representation learning and non-spatial pathology association; they do not prove microscopic localisation or clinical biopsy guidance.
