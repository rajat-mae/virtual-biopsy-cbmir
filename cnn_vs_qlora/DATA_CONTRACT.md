# Private input specification

## Prepared reference directory

The runners consume existing, locked partitions. They do not derive new folds or reconstruct source imaging.

~~~
reference/
  folds/
    cv_manifest_long.csv
    fold_1.csv
    ...
    fold_5.csv
  nested_cv/
    leakage_audit_summary.csv
    outer_1/cv_manifest_long.csv
    ...
    outer_5/cv_manifest_long.csv
  inputs/
    clinical_labels_134.csv
  model_inputs/
    b3i_volume_manifest.csv
  analysis_all134_cs_i_ii_combined/
    inputs/clinical_labels_134_cs_i_ii_combined.csv
    configs/clinical_endpoints.yaml
    configs/section_3_3_3_4.yaml
    configs/section_3_2.yaml
~~~

BASE_ANALYSIS may override the final directory. The clinical input in that directory takes precedence over reference/inputs/clinical_labels_134.csv.

Each long manifest requires patient_id, fold and split. Outer manifests use fold values 1–5 and explicit train, val and test assignments. Inner manifests retain the three existing train/validation partitions for their corresponding outer training partition. Evaluation fold_X.csv tables require patient_id and split. Explicit validation assignments are required for the intended protocol; a test partition must not substitute for validation.

The leakage audit requires status and held_out_overlap_count. Every row must contain PASS and zero held-out overlap. The current preflight additionally requires 134 distinct usable PET/segmentation records. The dataset size and fold counts remain implementation constraints.

## PET volume manifest

The manifest requires one usable row per patient, with patient_id, status, pet_path and seg_path. Usable status is ok. The loader also consumes the saved tumour bounding box when present: z_min, z_max, y_min, y_max, x_min and x_max. Preserve the coordinates and axis conventions from preparation; do not infer new boxes from previously painted maps.

PET and segmentation are matched NIfTI volumes with compatible geometry. Resolve file paths to accessible Linux/WSL locations. The primary crop uses the tumour bounding box plus an eight-voxel halo.

## H&E patch embeddings

HNE_DIR contains one JSON collection per patient, conventionally named <patient_id>_tile_embeddings.json. A collection can contain a tiles list with records of the following form:

~~~json
{
  "tiles": [
    {"embedding": [0.1, 0.2, 0.3, 0.4], "label": "Tumour Aggressiveness"}
  ]
}
~~~

The example illustrates structure only; the actual embedding dimension must match the complete source representation. All retained embeddings require compatible dimensions. Labels used for the primary analyses are Tumour Aggressiveness, Tumour Instability and Tumour Suppression. Other phenotype records do not enter the three-label reference. Training and reporting preserve their original patch-sampling and smoothing definitions.

Patch fractions do not represent calibrated tissue area. Physical patch area and spatial PET–H&E registration are not supplied by this format.

## Clinical endpoints and evaluation configurations

The clinical table contains unique patient_id values and Clinical_Stage, Treatment_Group and Survival for the three retrieval endpoints. Preserve the original categorical definitions. Clinical-stage reporting combines I/II into CS I/II and retains III and IV. Survival is evaluated as the stored category rather than a continuous survival-time prediction.

The prepared clinical_endpoints.yaml requires a study mapping with clinical_csv and fold_dir, and a methods mapping containing each comparator's embedding path. Paths may contain a literal {fold} placeholder. Embedding archives contain patient identifiers and feature vectors in the layout expected by the evaluator.

section_3_3_3_4.yaml supplies the original ablation study configuration, including its output_root. section_3_2.yaml supplies the empirical-chance study, analysis and methods settings. The runners derive model-specific configurations from these files. The external evaluator retains the original comparator set and therefore requires those comparator embeddings or previously generated comparison tables. These private reference artifacts are not created by the model-training package.

## nnFoundationViT inputs

ENCODER_SOURCE identifies the compatible encoder extraction implementation, and NNFOUNDATION_CHECKPOINT identifies the pretrained checkpoint. QLoRA adaptation also requires the matching upstream architecture dependencies. The source and checkpoint are supplied locally; no model download is initiated by these wrappers.

## Private outputs

Store patient identifiers, clinical tables, manifests, NIfTI/DICOM images, H&E records, embeddings, adapters, token caches, checkpoints, logs and patient-level figures outside tracked source directories. The package runs/, analysis/, outputs/ and figures/ directories are ignored by Git. Existing completed runs may be referenced through environment variables without relocating them.
