# B4: CONCH-anchored PET adaptation and compact distillation

## Purpose and scientific status

B4 tests a different hypothesis from B3. In B3, existing PET and H&E embeddings are aligned using train-fold projection heads before weak supervision. In B4, the H&E phenotype space is anchored to the pathology foundation model **CONCH**, and PET regions are represented by passing a PET-compatible pseudo-RGB rendering through the same frozen CONCH vision encoder before learning a small PET adaptation module.

B4 is implemented as an **experimental comparator**, not as a validated replacement for B3. CONCH was trained for computational pathology rather than positron emission tomography (PET); therefore, evidence from B4 must be demonstrated on held-out patients and cannot be assumed from model initialisation alone.

## B4 variants

| Variant | Training-time information | Inference input | Purpose |
|---|---|---|---|
| **B4a: CONCH-anchored PET adapter** | Frozen H&E-CONCH tile embeddings and frozen PET pseudo-RGB CONCH features from training patients; trainable PET adapter/attention pooler | PET volume → pseudo-RGB tiles → frozen CONCH encoder → PET adapter | Tests whether a pathology-anchored visual representation can produce phenotype-associated PET retrieval evidence. |
| **B4b: distilled compact PET student** | B4a PET-only attention and embeddings as teacher targets in the corresponding training fold | Existing compact PET tile embeddings only | Tests whether B4a evidence can be transferred to the lightweight deployment model used by B1–B3. |

Neither variant assumes spatial correspondence between PET and H&E tiles. H&E is used at patient level as a training anchor; held-out H&E phenotype concordance remains non-spatial.

## PET preprocessing for frozen CONCH feature extraction

CONCH expects 2-D three-channel images. For each PET tile centre `c=(z,y,x)` in the broader oesophageal PET field, the repository constructs one pseudo-RGB tile:

| Channel | PET plane through the tile centre | Purpose |
|---|---|---|
| Red | axial `(y,x)` plane at `z` | Transverse uptake morphology. |
| Green | coronal `(z,x)` plane at `y` | Cranio-caudal extension/context. |
| Blue | sagittal `(z,y)` plane at `x` | Longitudinal oesophageal context. |

Each plane is cropped to the declared context window, default `33 × 33` PET voxels, clipped using physical SUV limits (`0–15` SUVbw by default), linearly mapped to `0–255`, stacked into an RGB image and resized to `224 × 224` pixels. PET images and tile coordinates must be in the same voxel coordinate system. The default physical clipping thresholds are declared before cross-validation and must not be tuned on the held-out folds.

### Required input manifest

`data/b4/pet_volume_manifest.csv`

```csv
patient_id,pet_volume_path
SOG001,data/pet_suvbw/SOG001_pet.npy
SOG002,data/pet_suvbw/SOG002_pet.npy
```

Coordinates are supplied through `data/hotspot_validation/module1_tiles_oesophagus_all.csv`, which must contain:

```csv
patient_id,z,y,x,score
SOG001,100,95,0,1.0
SOG001,100,100,0,1.0
```

For tumour-versus-normal validation, this coordinate table must cover both tumour and normal oesophagus regions before masks are applied as evaluation annotations.

## Frozen CONCH embedding extraction

The repository does not redistribute CONCH weights. The user must obtain authorised weights and install the official CONCH package locally. PET pseudo-RGB and H&E images must be embedded with the same model and embedding mode. The recommended mode for B4 is projected, normalised contrastive embeddings (`proj_contrast=True`, `normalize=True`) so that both modality inputs begin in the same declared CONCH feature space.

If previously generated H&E embeddings were extracted with another mode, they must be regenerated or the PET extraction mode must be changed consistently. The B4a training script checks available extraction metadata and refuses PET/H&E mode mismatches.

## B4a objective

Let `u_{p,i}` denote the frozen CONCH vector from PET pseudo-RGB tile `i` of patient `p`, and let `v_{p,j}` denote the frozen CONCH vector from H&E tile `j`. The trainable PET adapter produces:

\[
q_{p,i} = \operatorname{LN}(f_{\mathrm{PET-adapt}}(u_{p,i})).
\]

An attention pooler assigns tile weights:

\[
a_{p,i} = \operatorname{softmax}_i(w_a^\top \tanh(W_a q_{p,i})),
\quad
z_p^{\mathrm{B4a-hot}} = \operatorname{LN}\left(\sum_i a_{p,i}q_{p,i}\right).
\]

The frozen H&E-CONCH vectors are pooled per patient and passed through a low-capacity comparison projection fitted only in the training partition:

\[
z_p^{HE} = \operatorname{LN}\left(W_{HE}\,\operatorname{LN}\left(\frac{1}{M_p}\sum_j v_{p,j}\right)\right).
\]

The default B4a latent dimension is `32`, matching the compact B4b student representation so embedding distillation is dimensionally valid.

The B4a loss is:

\[
\mathcal{L}_{\mathrm{B4a}} =
\mathcal{L}_{\mathrm{InfoNCE}}(z^{\mathrm{B4a-hot}},z^{HE})
+ \lambda_{anchor}\left\|z^{\mathrm{B4a-hot}} - z^{HE}\right\|_2^2.
\]

Only training-fold patients contribute to this fit. The H&E image encoder and CONCH PET feature extractor are frozen; the PET adapter, PET attention pooler and low-capacity H&E comparison projection are trainable.

## B4b compact-student distillation

B4b uses the existing compact PET student input representation and learns to approximate the fold-trained B4a PET evidence. For matched PET coordinates, the B4b student is optimised against the B4a tile attention and patient representations:

\[
\mathcal{L}_{\mathrm{B4b}} =
\lambda_h\|\hat{h}^{B4b} - h^{B4a}\|_2^2 +
\lambda_z\|z_{hot}^{B4b} - z_{hot}^{B4a}\|_2^2 +
\lambda_g\|z_{global}^{B4b} - z_{global}^{B4a}\|_2^2.
\]

B4b is trained independently per outer fold. Its inference pathway uses the compact PET embeddings used in the existing deployment pipeline and does not require CONCH or H&E at query time.

## Required comparisons

B4 is not justified by architecture alone. Its value should be tested against:

| Comparison | Interpretation |
|---|---|
| B4a versus B3 | Does CONCH-anchored PET adaptation improve on learned embedding-space PET–H&E alignment? |
| B4b versus B4a | What evidence is lost when the CONCH-anchored representation is distilled into the compact PET student? |
| B4b versus B3 | Does the deployment-efficient B4 variant outperform the preferred prior student approach? |
| B4a/B4b versus PET-only and external baselines | Does pathology anchoring improve retrieval beyond PET feature/retrieval comparators? |
| Hotspot deletion and tumour-normal localisation | Are B4 hotspot maps faithful and anatomically plausible? |
| Independent H&E concordance | Do B4 PET representations preserve held-out patient-level pathology phenotype similarity? |

## Interpretation boundary

B4a and B4b do not establish microscopic PET–H&E localisation. They evaluate whether a CONCH-anchored training strategy improves PET-only hotspot representations at the patient level. Claims of optimal biopsy targeting still require spatially mapped pathology or prospective hotspot-guided tissue sampling.
