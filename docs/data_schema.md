# Data interfaces and validation requirements

This repository does not distribute patient data. Prepare local inputs using pseudonymised patient identifiers and retain data governance approvals outside the repository.

## Clinical labels CSV

Required for retrieval evaluation. The identifier column should be named `patient_id`; the remaining relevance columns are user-selected in `--label_cols`.

```csv
patient_id,Clinical_Stage,Survival,Sex,Treatment_Group
SOG001,III,Alive_with_disease,Female,CXRT
SOG002,III,Deceased_with_disease,Male,Chemotherapy
```

Rules: one row per patient; no missing value for any evaluated label; no query/gallery leakage through duplicate identifiers.

## Patient split CSV

Required for defensible comparison. It freezes which patients train/index the gallery and which patients are queried.

```csv
patient_id,split
SOG001,train
SOG002,test
```

The proposed protocol uses `train` as gallery and `test` as query. The same file must be passed when evaluating every internal and external method.

## Raw PET/mask manifest for baseline extraction

Only required for PET radiomics and PET-MIP backbones:

```csv
patient_id,pet_path,mask_path
SOG001,data/pet/SOG001_PET.nii.gz,data/masks/SOG001_SEG.nii.gz
```

`pet_path` should identify an identically processed PET volume for each patient. `mask_path` is required for radiomics and recommended for lesion-focused MIP baselines. Report PET units, image spacing/resampling, segmentation provenance and normalisation.

## Proposed-method PET embedding JSON

One JSON file per patient. Accepted file naming conventions inherited from the supplied code include `<pid>_tile_embeddings.json`, `<pid>_tile_embeddings_pet.json`, `<pid>_tile_embeddings(pet).json` and `<pid>.json`.

```json
[
  {"coord": [100, 95, 0], "embedding": [0.01, 0.02, 0.03]}
]
```

The real-data B1/B2/B3 YAML configurations expect 512 values in each `embedding` array. Every retained coordinate must correspond to a tile in the Module-1 CSV.

## H&E embedding JSON

One JSON file per patient for teacher training:

```json
[
  {"embedding": [0.01, 0.02, 0.03], "label": "proliferative"}
]
```

B2 derives PET-tile pseudo-labels by nearest-cosine H&E tile matching in the raw upstream space and is retained only as an ablation. B3 fits PET--H&E projection heads on paired training-fold patients only, freezes the projections, and derives weak tile labels in the aligned space. Both strategies map strings to three heuristic subtype buckets; preserve the original label vocabulary and report the mapping used.

## Common baseline embedding NPZ

Every proposed or external retrieval method is reduced to a standard interface:

```python
np.savez_compressed("method.npz", pids=np.array(["SOG001", "SOG002"]), embeddings=np.asarray([[...], [...]], dtype=np.float32))
```

Requirements: one finite two-dimensional vector per unique patient; the evaluator applies L2 normalisation before cosine retrieval. Radiomics features must be imputed/scaled using training/gallery cases only; `extract_pet_radiomics.py` implements this safeguard.


## Five-fold cross-validation manifest

`scripts/make_cv_manifest.py` creates a long manifest with `patient_id`, `fold` and `split` columns (a minimal structural example is provided in `examples/data/cv_manifest_template.csv`). Each patient must appear once in each fold and once in the held-out test partitions across all five folds. Optional subgroup columns remain in the clinical labels CSV and are referenced by `--subgroup_cols` during evaluation; do not use model-derived errors or post hoc categories as subgroup definitions.


For a subgroup that is also the relevance label (for example, reporting stage-specific performance when stage defines relevance), interpret the output as class-wise retrieval performance rather than an independent effect-modification analysis.

## Hotspot-validation data additions

### Patient-matched anatomical mask manifest

The held-out hotspot-localisation workflow accepts `data/hotspot_validation/mask_manifest.csv`, following `examples/data/hotspot_mask_manifest_template.csv`.

| Column | Required | Type | Description |
|---|---:|---|---|
| `patient_id` | Yes | string | Patient identifier matching PET tile JSON and CV manifest. |
| `tumour_mask_path` | Yes | path | Binary 3-D tumour mask aligned to PET coordinates. |
| `normal_mask_path` | Yes | path | Binary 3-D normal oesophagus mask aligned to PET coordinates and non-overlapping with tumour. |
| `pet_volume_path` | No | path | Aligned PET SUV/intensity volume for optional high-SUV and intratumour PET-plausibility controls. |

The localisation validation requires PET tile embeddings covering both tumour and normal oesophagus or a broader oesophageal evaluation field. A lesion-only tile JSON is insufficient because it conditions evaluation on tumour inclusion.

### Independent H&E phenotype validation table

The non-spatial pathology-concordance workflow accepts `data/hotspot_validation/hne_validation_phenotypes.csv`, following `examples/data/hne_validation_phenotypes_template.csv`.

| Column | Required | Description |
|---|---:|---|
| `patient_id` | Yes | Patient identifier. |
| Quantitative pathology features | At least one | Independent H&E phenotype values, for example tumour-cell fraction, stromal fraction, lymphocyte density or necrosis fraction. |
| Optional pathology categories | No | Independently assessed grade or morphology cluster for future secondary retrieval analyses. |

Features used as B2 weak pseudo-label targets are not acceptable as confirmatory H&E validation endpoints; they may be reported only as exploratory associations.


## B3 train-fold alignment audit outputs

Each fold-specific B3 result directory contains `cross_modal_aligner.pt`, `alignment_training_history.csv`, `alignment_training_patients.csv` and `alignment_metadata.json`. Confirm that `alignment_training_patients.csv` is a subset of the corresponding fold manifest rows with `split=train`; no test patient may be used to fit or tune the alignment.
