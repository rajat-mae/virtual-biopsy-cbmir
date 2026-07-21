# External literature baselines: local integration protocol

## Objective

The original comparison focused predominantly on internal representations (`z_global`, `z_hot` and phenotype-derived variants). To answer the reviewer, external comparison should measure the proposed PET hotspot embedding against reproducible CBMIR representations on **the identical local patient split, query/gallery protocol, labels, similarity function and metrics**.

There is no published method identified here that was originally trained and validated specifically for oesophageal PET–H&E virtual biopsy. Consequently, all external applications to the present PET cohort must be labelled either **zero-shot domain-transfer baseline** or **locally adapted baseline**, not an exact reproduction of original-domain results.

## Baseline set recommended for the revised experiments

| Baseline | Publication / available code evidence | Suitability | Repository integration |
|---|---|---|---|
| ImageNet ResNet50 and DenseNet121 feature retrieval | Mahbod et al. (2025) evaluated these pretrained CNN feature extractors alongside foundation models using cosine retrieval and mAP/mMV/ACC metrics; official repository is available. | Low-compute, reproducible transfer baselines; method does not exploit hotspots. | Directly runnable using `extract_pet_mip_backbone.py` with PET orthogonal MIP triptychs. |
| Foundation-model radiology CBMIR features | Denner et al. (2024) evaluated foundation models as off-the-shelf feature extractors in radiology CBMIR; official repository is available. | Stronger zero-shot external representation baseline, but requires a declared PET rendering/adaptation. | Run upstream extraction locally and convert vectors via `import_embeddings.py`. |
| Radiomics-only PET retrieval | Radiomics are a standard lesion representation and are especially relevant for PET; this also creates a non-neural comparator. | Directly applicable to 3-D PET when volumes and masks exist. | Directly runnable using `extract_pet_radiomics.py`, with preprocessing fitted on gallery only. |
| RadiomicsRetrieval image/radiomics representation | Na et al. (MICCAI 2025) provide official code for a 3-D tumour-level retrieval framework using image embeddings and 72 normalised radiomics features; their repository documents database exports. | Closest recent external 3-D tumour retrieval family, although published data are CT/MRI rather than PET. | Run official repository locally and import its database with `import_radiomicsretrieval_db.py`. |
| RegionMIR | Lee et al. (2023) propose region-based contrastive retrieval using anatomical ROI queries. | Methodologically close to hotspot localisation. | Include only after obtaining a reliable implementation/checkpoint; the present repo does not fabricate one. |

At minimum, the results table should include: internal global embedding, B1 hotspot embedding, B2 raw-space ablation embedding, B3 aligned hotspot embedding, PET radiomics, ResNet50 PET-MIP, DenseNet121 PET-MIP, and one official-export foundation/radiomics retrieval representation when local execution succeeds.

## Step 1: clone official external repositories without vendoring them

```bash
bash scripts/baselines/install_external_repos.sh external
```

This clones:

```text
external/foundation-models-for-cbmir/     # Denner et al.
external/MedImageRetrieval/               # Mahbod et al.
external/RadiomicsRetrieval/               # Na et al.
```

Do not copy external source into this repository or remove upstream licences. Cite each method used in a final manuscript.

## Step 2: define the identical PET cohort and split

Create once and reuse for all baseline extraction and scoring:

```bash
python scripts/make_split_manifest.py \
  --patients_csv data/clinical_labels.csv \
  --out_csv data/splits/patient_splits_seed0.csv \
  --train_frac 0.70 --val_frac 0.10 --seed 0 \
  --stratify_col Clinical_Stage
```

For every method, only vectors for patients appearing in this manifest should be used. Never choose an external method's subset after viewing its retrieval scores without reporting excluded patients.

## Step 3: immediately executable PET-specific comparison baselines

### 3.1 Radiomics comparator

`extract_pet_radiomics.py` uses PET volumes and lesion masks. Feature extraction includes original first-order, shape, GLCM, GLRLM and GLSZM features. Missing values, means and standard deviations are fitted on `train` patients only and then applied to all patients.

```bash
python scripts/baselines/extract_pet_radiomics.py \
  --manifest_csv data/pet_manifest.csv \
  --splits_csv data/splits/patient_splits_seed0.csv \
  --fit_split train \
  --params_yaml configs/baselines/pet_radiomics_suvbw_example.yaml \
  --out_npz results/embeddings/PET_radiomics.npz
```

The bundled `configs/baselines/pet_radiomics_suvbw_example.yaml` is an explicit example for SUVbw data, using original images, 2-mm isotropic resampling and a 0.25-SUV bin width. Confirm these assumptions against your DICOM-to-NIfTI conversion and prespecify them before final analysis. The extractor writes the full PyRadiomics settings, features and gallery-fitted standardisation parameters to a preprocessing audit JSON; a final study should include an IBSI-aligned rationale and sensitivity analysis for spacing/bin width.

### 3.2 Mahbod-style CNN feature-extractor comparators adapted to PET

Mahbod et al. evaluated image feature extractors including ResNet50 and DenseNet121 with cosine retrieval. Because their test datasets are not your oesophageal PET volumes, this repo creates three-channel inputs using axial, coronal and sagittal maximum-intensity projections of the lesion-focused PET volume after robust within-volume scaling. This is a controlled transfer baseline rather than an exact reimplementation of their original experiments.

```bash
python scripts/baselines/extract_pet_mip_backbone.py \
  --manifest_csv data/pet_manifest.csv --model resnet50 \
  --out_npz results/embeddings/Mahbod_ResNet50_PET_MIP.npz --device cpu

python scripts/baselines/extract_pet_mip_backbone.py \
  --manifest_csv data/pet_manifest.csv --model densenet121 \
  --out_npz results/embeddings/Mahbod_DenseNet121_PET_MIP.npz --device cpu
```

Optional models supported by the script include `efficientnet_v2_m`, `vit_b_16` and `dinov2_vits14`. The latter downloads the official DINOv2 model through `torch.hub` when Internet access is available locally.

## Step 4: use official literature implementations where feasible

### 4.1 Denner et al.: foundation models for radiology CBMIR

The official repository benchmarks foundation-model features on radiological images and reports precision-at-retrieval. To apply it to your PET cohort:

1. Prepare a declared 2-D PET representation for every patient, preferably the same lesion-focused orthogonal-MIP triptych used for other 2-D feature baselines.
2. Use the upstream repository's feature extraction workflow with a chosen published model; record upstream commit, model/checkpoint identifier, image transform and vector dimension.
3. Export one vector per patient into a directory as `<patient_id>.npy`, or a CSV with numerical features.
4. Convert into the common evaluator format:

```bash
python scripts/baselines/import_embeddings.py \
  --embedding_dir external_outputs/denner_model/ \
  --manifest_csv data/splits/patient_splits_seed0.csv \
  --out_npz results/embeddings/Denner_FM_export.npz
```

Report this as a zero-shot radiology foundation-model baseline adapted to PET rendering; do not imply the upstream repository trained on PET.

### 4.2 Mahbod et al.: foundation-model exports

The official repository includes 2-D and 3-D workflows and lists VGG19, ResNet50, DenseNet121, EfficientNetV2M, MedCLIP, BioMedCLIP, OpenCLIP, CONCH and UNI. For foundation models requiring significant memory or access-controlled weights, run their upstream code locally, export patient vectors and import them:

```bash
python scripts/baselines/import_embeddings.py \
  --embedding_dir external_outputs/mahbod_foundation_model/ \
  --manifest_csv data/splits/patient_splits_seed0.csv \
  --out_npz results/embeddings/Mahbod_foundation_export.npz
```

If a histopathology-pretrained model such as CONCH or UNI is evaluated on PET renderings, clearly label this as a cross-domain stress test, not a clinically natural PET baseline.

### 4.3 RadiomicsRetrieval: 3-D tumour retrieval

The official RadiomicsRetrieval repository documents a database containing `img_embeddings/<id>.npy` and `radiomics_normalized.json`, and supports retrieval using image or radiomics search spaces. Its published data are lung CT and brain MRI; applying it to PET is a domain-transfer/adaptation experiment.

1. Use the official preprocessing/database workflow on your lesion-centred PET volumes and masks only after verifying its expected intensity and spatial assumptions.
2. Generate its database under a local output folder.
3. Import either representation:

```bash
python scripts/baselines/import_radiomicsretrieval_db.py \
  --db_dir external_outputs/RadiomicsRetrieval/db \
  --mode img --out_npz results/embeddings/RadiomicsRetrieval_img.npz

python scripts/baselines/import_radiomicsretrieval_db.py \
  --db_dir external_outputs/RadiomicsRetrieval/db \
  --mode radiomics --out_npz results/embeddings/RadiomicsRetrieval_rad.npz
```

A strict comparison should not fine-tune external methods on test-query labels. Any training on your PET cohort must be restricted to `train` cases and described as a locally adapted external baseline.

## Step 5: evaluate once, uniformly

```bash
python scripts/benchmark_retrieval.py \
  --method B3_hotspot=results/embeddings/B3_hotspot.npz \
  --method B2_hotspot=results/embeddings/B2_hotspot.npz \
  --method B1_hotspot=results/embeddings/B1_hotspot.npz \
  --method internal_global=results/embeddings/internal_global.npz \
  --method PET_radiomics=results/embeddings/PET_radiomics.npz \
  --method Mahbod_ResNet50_PET_MIP=results/embeddings/Mahbod_ResNet50_PET_MIP.npz \
  --method Mahbod_DenseNet121_PET_MIP=results/embeddings/Mahbod_DenseNet121_PET_MIP.npz \
  --method RadiomicsRetrieval_img=results/embeddings/RadiomicsRetrieval_img.npz \
  --labels_csv data/clinical_labels.csv --label_cols Clinical_Stage,Survival \
  --splits_csv data/splits/patient_splits_seed0.csv \
  --query_split test --gallery_split train --ks 1,3,5,7,10 \
  --reference_method B3_hotspot --n_boot 2000 --n_perm 10000 --seed 0 \
  --out_dir results/benchmark_seed0
```

## Statistical reporting requirements

- Define one primary endpoint before analysis, for example `mAP@5` for clinical stage retrieval using B3 hotspot embedding against the best external baseline.
- Report per-method means with bootstrap 95% confidence intervals for all requested retrieval metrics.
- Report paired B3-minus-baseline effect estimates and FDR-adjusted paired randomisation p-values.
- Retain per-query outputs and identify the exact number of eligible queries and gallery cases.
- Do not interpret superiority if methods were evaluated on different patient subsets without a sensitivity analysis on the common subset.

## Source-verification notes

The integration protocol was based on the official repositories/papers checked in May 2026: Denner et al.'s repository states a radiology CBMIR foundation-model evaluation; Mahbod et al.'s official repository lists the CNN/foundation-model extractors, cosine similarity and mAP/mMV/ACC metrics; RadiomicsRetrieval's official repository documents its 3-D tumour retrieval database exports and Apache-2.0 licence. RegionMIR was identified from its paper; a reproducible official implementation was not confirmed during preparation of this repository, so it is not bundled or presented as runnable here.


## Amendment: use external methods inside the patient-level five-fold analysis

For the revised stability analysis, the single fixed split above is a debugging workflow only. The principal experiment uses the long-format five-fold manifest and `scripts/benchmark_retrieval_cv.py`, following `docs/cross_validation_and_subgroups.md`. The distinction below must be maintained:

- **Fold-specific outputs required:** B1, B2, B3, PET radiomics after gallery-fitted normalisation, and any external method that is trained, fine-tuned, calibrated or normalised using the local cohort.
- **Fold-independent exports permitted:** a frozen off-the-shelf feature extractor applied identically to each PET rendering without access to local labels or cohort-fitted statistics.
- **Mandatory disclosure:** all methods are compared on identical fold query/gallery patients; any common-subset exception is recorded in `method_coverage_by_fold.csv`.

This extension permits a fair fold-wise comparison against the established CBMIR families already described here while avoiding retraining leakage from held-out patients.


## B3 as the proposed reference method

The revised primary comparison should use `B3_hotspot` as the reference method because it replaces raw PET--H&E nearest-neighbour pseudo-labelling with train-fold-only learned alignment. `B2_hotspot` remains a transparent methodological ablation and must not be interpreted as an independently validated biological representation.
