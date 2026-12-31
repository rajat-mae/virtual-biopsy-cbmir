# Seed-10 CNN and QLoRA-NN: training and post-training analysis

This package provides the two independent PET-only deployment methods used for the 134-patient, five-fold comparison:

| Method | PET encoder | Downstream habitat model |
|---|---|---|
| **CNN** | Dense 3-D CNN, dual-channel PET, 64³ crop and 16³ feature grid | Phenotype-anchored HVox Habitat-V2 teacher/student |
| **QLoRA-NN** | nnFoundationViT, NF4 QLoRA adaptation, 192³ encoder input and fold-specific token cache | HVox heads using the **CNN-selected fold-specific loss and spatial settings** |

QLoRA-NN replaces the PET encoder with an adapted foundation transformer. It does not independently search the HVox hyperparameters. The released workflow preserves the settings actually used for the completed experiments. There is no combined or ensemble method.

The five original outer folds, train galleries, held-out queries and three H&E labels are shared. Training and selection use H&E/spatial objectives; clinical stage, treatment and survival are post-selection retrieval endpoints, not supervision for these two primary methods. Only Tumour Aggressiveness, Tumour Instability and Tumour Suppression enter phenotype analysis. H&E is available during development; deployed PET embeddings and painting require PET plus the tumour mask.

## Environment and local inputs

Use Linux/WSL2 and a CUDA-enabled PyTorch installation. Activate your environment, install the base dependencies, then the optional QLoRA dependencies:

~~~bash
conda activate knee-ssl
python -m pip install -r replication_seed10_cohort134_sections_3_1_to_3_5/requirements-seed10.txt
python -m pip install -r replication_seed10_cohort134_sections_3_1_to_3_5/requirements-qlora.txt
export SEED10_PYTHON="$(command -v python)"
export SEED10_GPUS=0,1
export PKG="$PWD/replication_seed10_cohort134_sections_3_1_to_3_5"
~~~

nnFoundationViT requires its matching encoder source, checkpoint and compatible upstream dependencies, obtained separately under their own terms. This repository does not download or redistribute model weights or patient data.

Set paths to the existing prepared run and completed model runs. These examples match the original WSL experiment; change them for your machine:

~~~bash
export SEED10_RUNS_ROOT=/mnt/d/data/cohort_2_OAC/seed10_replication_cohort134/runs
export SOURCE_RUN="$SEED10_RUNS_ROOT/other/seed10_nested"
export CNN_V2_RUN="$SEED10_RUNS_ROOT/seed10_cnn_hvox_habitat_v2_all134"
export QLORA_RUN="$SEED10_RUNS_ROOT/seed10_nnfoundation_bbox8_qlora_habitat_v2_all134"
export HNE_DIR=/home/rajat/projects/vb_b4/data/tile_embeddings_json/hne
export VOLUME_MANIFEST="$SOURCE_RUN/model_inputs/b3i_volume_manifest.csv"
export ENCODER_SOURCE=/path/to/extract_nnfoundation_pet_embeddings.py
export NNFOUNDATION_CHECKPOINT=/path/to/nnFoundationViT/checkpoint_final.pth
~~~

SOURCE_RUN must contain folds/, nested_cv/, model_inputs/b3i_volume_manifest.csv and the prepared clinical/configuration inputs. The wrappers also recognize the original package/runs/seed10_nested and SEED10_RUNS_ROOT/seed10_nested locations. See [DATA_CONTRACT.md](DATA_CONTRACT.md) for input schemas. For a new governed dataset installation, the original preparation, baseline extraction and fold-lock workflow is retained in [LEGACY_SEED10_WORKFLOW.md](LEGACY_SEED10_WORKFLOW.md). Existing endpoint configurations must resolve to your local baseline embeddings.

Keep imaging, clinical tables, H&E JSON, token caches, checkpoints and patient figures under ignored private_data/ or runs/ trees. Publishing the code does not publish those results.

## Train or resume CNN

The CNN first searches its predefined H&E/spatial candidates within the existing inner folds. The outer test partitions remain held out. Three repeat seeds support map-stability assessment. Clinical/retrieval scores are excluded from candidate selection.

~~~bash
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh" preflight
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh" tune
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh" select
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh" train
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh" control
~~~

For the full CNN sequence, including its original post-training stages:

~~~bash
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh" all
~~~

Completed outputs are reused according to each stage's existing checks. --force deliberately recomputes a stage; it is not required to resume missing folds. Preserve the selected candidate files:

~~~
CNN_V2_RUN/analysis/habitat_v2_hyperparameter_selection/selected/fold_1.json
...
CNN_V2_RUN/analysis/habitat_v2_hyperparameter_selection/selected/fold_5.json
~~~

[HABITAT_V2_ANALYSIS.md](HABITAT_V2_ANALYSIS.md) describes the CNN objectives and selection domains.

## Train or resume QLoRA-NN with CNN-selected HVox settings

Run this after the five CNN selections exist:

~~~bash
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_nnfoundation_bbox8_qlora_seed10_wsl.sh" preflight
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_nnfoundation_bbox8_qlora_seed10_wsl.sh" adapt-cache
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_nnfoundation_bbox8_qlora_seed10_wsl.sh" heads
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_nnfoundation_bbox8_qlora_seed10_wsl.sh" evaluate
~~~

Or run/resume all four stages:

~~~bash
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_nnfoundation_bbox8_qlora_seed10_wsl.sh" all
~~~

adapt-cache fits one NF4 QLoRA adapter per outer fold using that fold's train patients, selects its checkpoint on validation H&E/spatial loss and exports fold-matched adapted tokens. Test patients do not train or select the adapter. heads fits the teacher/student HVox heads from the cache. It reads each CNN-selected candidate JSON and translates its loss, anchor, hotspot, OT and spatial settings into the token-head arguments. The historical candidates list in the QLoRA YAML is retained for provenance and is **not searched by this runner**.

The adapter configuration stays fixed: rank 8, alpha 16, dropout 0.05, last four transformer blocks, NF4 with double quantization, bfloat16 computation, learning rate 0.00002, weight decay 0.0001, maximum 20 epochs and patience 5. Its temporary adaptation head is discarded after token export. Compatible completed adapters/caches may be reused; do not mix adapters or token caches across folds.

### Settings actually used

The aim is an encoder replacement with inherited CNN-selected HVox settings. The completed implementations also have the fixed differences below; these are preserved rather than silently changed:

| Setting | CNN | QLoRA-NN |
|---|---|---|
| Outer folds / galleries / H&E labels | Original Seed-10 partitions | Same |
| Selected HVox loss, anchor, OT epsilon/marginal and spatial values | CNN inner-fold selection | Copy corresponding selected CNN candidate |
| Teacher / student epoch limits | 60 / 60 | 60 / 60 |
| Patience | 12 | 12 |
| Head learning rate / weight decay | 0.0002 / 0.0001 | Same |
| Projection dimension | 128 | 128 |
| H&E patches / OT PET-location cap | 256 / 1024 | Same |
| Hotspot temperature / confidence coefficient | 0.5 / 1 | Same |
| Batch size | 4 | 8 |
| Entropy regularizer | sparsity_weight = 0 | entropy_weight = 0.01 |
| Sinkhorn iteration cap / tolerance | 40 / 0.0001 | 50 / 0.0001 |
| Training repeats | Three, select validation checkpoint | One downstream head fit, seed 10 |
| PET representation | CNN channels/grid | Official transformer preprocessing/tokens plus 256-wide token adapter |

The encoder-specific LoRA stage has no CNN counterpart. Spatial edges are constructed on each method's native grid, so equal spatial coefficients do not imply identical physical receptive fields. Use checkpoint args and selected/fold_X.json for exact fold-specific provenance. See [CNN_QLORA_TRAINING_SETTINGS.md](CNN_QLORA_TRAINING_SETTINGS.md) for the argument mapping and an audit command. These implementation differences mean the completed experiments should not be described as numerically identical training configurations.

## Post-training evaluation and figures

First produce the saved endpoint evaluation tables, if absent:

~~~bash
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh" evaluate
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_nnfoundation_bbox8_qlora_seed10_wsl.sh" evaluate
~~~

Evaluation uses cosine retrieval from each fold's training gallery for the same held-out clinical-stage, treatment and categorical-survival queries. It does not fit or select the representation. The external plot keeps the historical baselines as comparators, QLoRA-NN as method 6 and CNN as the last bar, method 7. These are two independent proposed encoders; no eighth method is added.

The new post-training launcher reads saved predictions/checkpoints and never invokes tune, select or training:

~~~bash
export ANALYSIS_ROOT="$QLORA_RUN/analysis/cnn_qlora_only"

bash "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh" retrieval
bash "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh" hne
bash "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh" distributions
bash "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh" tables
bash "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh" faithfulness
bash "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh" painted
~~~

Or run the complete post-training sequence:

~~~bash
bash "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh" all
~~~

faithfulness uses GPU 0 by default; set SEED10_FAITHFULNESS_GPU for another device. painted exports **every held-out patient in every fold for both methods**, using --max-patients-per-fold 0. Large 3-D figures and deletion assays can be slow; select stages independently to avoid repeating expensive work.

| Stage / output folder | Saved analysis |
|---|---|
| retrieval / external_comparison/ | Numbered seven-method 3×3 external comparison, k=1,3,5,7; fold means ± SD, paired tests and method key |
| hne / hne_composition/ | Same saved painted maps as retrieval; three-label H&E fractions, hard original-voxel fractions, patient shuffle controls, summary statistics and all-patient composition heatmap |
| hne / hne_composition/fold_specific_hard/ | Five fold-specific scatter rows, phenotype voxel fraction y-axis, composition/entropy errors, patient-bootstrap intervals and source audits |
| hne / hne_by_fold_stage/ | H&E percentage panel A and CNN/QLoRA native prototype-mass panels B–F by clinical stage; matched H&E diamonds and Holm-adjusted paired significance stars |
| distributions / pet_volume_hotspot_distribution/ | Original total PET tumour volume by clinical stage plus both methods' native hotspot distributions for all five folds |
| tables / fold_tables/ | Per-fold CNN/QLoRA endpoint scores and paired summaries |
| faithfulness / faithfulness/cnn/ and faithfulness/qlora_nn/ | Each completed method's original native-location deletion protocol and retrieval-stability curves |
| painted / section_3_7_spatial_painted_hotspots_3d/ | Fold-specific original PET intensity and hard painted-phenotype voxel pairs, PNG/PDF, both methods |

CNN is gray, QLoRA-NN purple; stage I/II is plain, III diagonal and IV dotted. Phenotype painting retains Aggressiveness orange, Instability blue and Suppression green. Fold sample counts and patient identifiers are omitted from the revised composition heatmap and fold-specific agreement plot.

### Interpretation and statistical units

H&E references are **three-label patch fractions**, not measured 3-D tumour volumes or calibrated tissue areas. There is no spatial PET–H&E registration. These analyses assess patient-level phenotype composition, not microscopic localization.

The H&E agreement plots reuse each model's saved, name-matched hard painted labels on original tumour voxels. The separate volume/hotspot and fold/stage prototype-mass panels use the original native-grid soft prototype-mass definition. These quantities have different denominators and must not be interchanged.

H&E agreement includes within-fold patient-shuffled references; fold/stage significance stars mark differences from the matched H&E composition, not proof of agreement. The seven-method retrieval plot retains raw paired fold-level tests against CNN and identifies the largest mean-minus-SD.

The original CNN deletion assay keeps the training gallery fixed, while the original QLoRA-NN assay perturbs queries and gallery. Preserve and report them separately; their numbers are not a matched head-to-head deletion test. Neither assay is raw PET occlusion or proof of biological localization. Do not average their summaries.

## Output provenance and validation

Each model keeps its own model_outputs/, configs/, logs/ and analysis/ directories. QLoRA adapters live in qlora/final/fold_X/adapter/ and caches in token_cache/fold_X/. The combined post-training reports live only in ANALYSIS_ROOT; model inputs and training artifacts are read only.

Checks for the two-method release:

~~~bash
python -m pytest "$PKG/tests/test_cnn_qlora_release.py" "$PKG/tests/test_seed10_protocol.py"
python -m py_compile "$PKG"/src/*.py
bash -n "$PKG/run_cnn_hvox_habitat_v2_seed10_wsl.sh"
bash -n "$PKG/run_nnfoundation_bbox8_qlora_seed10_wsl.sh"
bash -n "$PKG/run_cnn_qlora_posttraining_seed10_wsl.sh"
~~~

The tests use synthetic data and check preserved settings, selected-parameter mapping, source dependencies, native-grid student exports and post-training command construction. Patient data and generated figures are excluded from Git.
