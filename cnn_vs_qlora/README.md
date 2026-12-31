# CNN versus QLoRA-NN for phenotype-informed PET virtual biopsy

## Study scope

This package implements two independent PET representation models for phenotype-informed tumour characterisation and content-based medical image retrieval. Both methods use a phenotype-anchored teacher-student framework with patient-matched H&E supervision during development. The deployed student requires PET and a tumour segmentation mask.

| Method | PET representation | Phenotype model |
|---|---|---|
| CNN | Dense three-dimensional convolutional encoder; two PET channels; 64³ input and 16³ feature grid | Spatially regularised HVox teacher and PET-only student |
| QLoRA-NN | nnFoundationViT with NF4 low-rank adaptation; 192³ input; fold-specific token cache | HVox heads using the corresponding CNN-selected parameters |

The three phenotype labels are Tumour Aggressiveness, Tumour Instability and Tumour Suppression. Clinical stage, treatment and categorical survival are evaluated after model selection. They do not supervise either primary representation.

The released runners retain the completed study design: 134 patients, five predefined outer folds and three inner folds. They do not generate new partitions. Model settings and the numerical random-state configuration are preserved; directory names and experiment labels are independent of the random seed.

## Installation

Run the following commands from the repository root in Linux or WSL2 with a compatible CUDA-enabled PyTorch installation.

~~~bash
python -m pip install -r cnn_vs_qlora/requirements.txt
python -m pip install -r cnn_vs_qlora/requirements-qlora.txt
export PKG="$PWD/cnn_vs_qlora"
export CNN_QLORA_PYTHON="$(command -v python)"
export CNN_QLORA_GPUS=0,1
~~~

QLoRA-NN additionally requires the compatible nnFoundationViT encoder source and pretrained checkpoint. These must be obtained separately under the upstream distribution terms.

## Input specification

The complete input schema is provided in [DATA_CONTRACT.md](DATA_CONTRACT.md). Define local paths before training or analysing completed experiments:

~~~bash
export CNN_QLORA_RUNS_ROOT=/path/to/private/runs
export SOURCE_RUN="$CNN_QLORA_RUNS_ROOT/reference"
export CNN_V2_RUN="$CNN_QLORA_RUNS_ROOT/cnn"
export QLORA_RUN="$CNN_QLORA_RUNS_ROOT/qlora_nn"
export HNE_DIR=/path/to/private/hne
export VOLUME_MANIFEST="$SOURCE_RUN/model_inputs/b3i_volume_manifest.csv"
export ENCODER_SOURCE=/path/to/extract_nnfoundation_pet_embeddings.py
export NNFOUNDATION_CHECKPOINT=/path/to/checkpoint_final.pth
export BASE_ANALYSIS="$SOURCE_RUN/analysis_all134_cs_i_ii_combined"
~~~

SOURCE_RUN is the prepared reference dataset: it contains the locked outer and inner manifests, leakage audit, clinical table and volume manifest. BASE_ANALYSIS supplies the existing endpoint, ablation and empirical-chance configuration files. Their embedding paths must resolve locally. These prepared private inputs are required; raw cohort preparation and baseline training are outside this package.

The same environment variables can point to previously completed CNN and QLoRA-NN runs. Renaming or copying existing training artifacts is unnecessary. All five fold-specific adapters, token caches, selected parameter files and student checkpoints must retain their original fold association.

## CNN training and nested selection

The CNN input is the tumour bounding box with an eight-voxel halo. Two channels represent robust-normalised PET and training-partition-standardised log-transformed PET. The tumour mask defines the active grid.

Candidate selection uses H&E composition, local phenotype semantics, spatial coherence, repeat stability and non-collapse criteria within the existing inner folds. Three training repeats support the stability assessment. Outer test data and clinical retrieval scores are excluded from candidate selection.

~~~bash
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_wsl.sh" preflight
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_wsl.sh" tune
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_wsl.sh" select
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_wsl.sh" train
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_wsl.sh" control
~~~

The complete sequence, including the original CNN analysis stages, is available through:

~~~bash
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_wsl.sh" all
~~~

Completed stages are reused according to their output checks. The optional --force argument recomputes the requested stage. The five parameter selections are stored at:

~~~
CNN_V2_RUN/analysis/habitat_v2_hyperparameter_selection/selected/fold_X.json
~~~

The model formulation and selection domains are described in [HABITAT_V2_ANALYSIS.md](HABITAT_V2_ANALYSIS.md).

## QLoRA-NN training with inherited HVox parameters

Run QLoRA-NN after the five CNN parameter selections are available.

~~~bash
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_qlora_nn_wsl.sh" preflight
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_qlora_nn_wsl.sh" adapt-cache
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_qlora_nn_wsl.sh" heads
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_qlora_nn_wsl.sh" evaluate
~~~

The complete QLoRA-NN sequence can be resumed with:

~~~bash
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_qlora_nn_wsl.sh" all
~~~

The adaptation stage fits an outer-fold-specific NF4 adapter on training patients and selects its checkpoint using validation H&E/spatial loss. Adapted tokens are then cached for the corresponding fold. Test patients do not update or select the adapter.

The head-training stage reads the CNN-selected candidate for the same outer fold. It inherits the selected loss, anchor, hotspot, optimal-transport and spatial parameters. It does not conduct an independent HVox search. The candidate list retained in the QLoRA configuration records provenance and is not searched by this runner.

The adapter settings are rank 8, alpha 16, dropout 0.05 and adaptation of the final four transformer blocks. Quantization uses NF4 with double quantization and bfloat16 computation. Adaptation uses learning rate 0.00002, weight decay 0.0001, a 20-epoch limit and patience 5. The temporary adaptation head is discarded following token export.

### Preserved implementation settings

| Property | CNN | QLoRA-NN |
|---|---|---|
| Outer folds and three H&E labels | Predefined | Identical partitions and labels |
| Selected HVox parameters | Inner-fold CNN selection | Corresponding CNN candidate |
| Teacher/student epoch limits | 60/60 | 60/60 |
| Patience | 12 | 12 |
| Head learning rate / weight decay | 0.0002 / 0.0001 | Same |
| Projection dimension | 128 | 128 |
| H&E patch / OT PET-location caps | 256 / 1024 | Same |
| Hotspot temperature / confidence coefficient | 0.5 / 1 | Same |
| Batch size | 4 | 8 |
| Entropy regularisation | Sparsity weight 0 | Entropy weight 0.01 |
| Sinkhorn iteration cap / tolerance | 40 / 0.0001 | 50 / 0.0001 |
| Downstream training repeats | Three; validation-selected checkpoint | One head fit |
| Local representation | Dense CNN grid | Transformer tokens and 256-wide token adapter |

These retained differences preclude describing the experiments as numerically identical training configurations. Identical spatial coefficients also operate on different native grids. [CNN_QLORA_TRAINING_SETTINGS.md](CNN_QLORA_TRAINING_SETTINGS.md) specifies the argument mapping and checkpoint audit.

## Post-training evaluation and figures

Endpoint evaluation uses cosine retrieval with each outer fold's training gallery and held-out test queries. To generate or refresh the endpoint tables:

~~~bash
OUTPUT_RUN="$CNN_V2_RUN" bash "$PKG/run_cnn_wsl.sh" evaluate
OUTPUT_RUN="$QLORA_RUN" bash "$PKG/run_qlora_nn_wsl.sh" evaluate
~~~

The post-training launcher operates on saved predictions and checkpoints:

~~~bash
export ANALYSIS_ROOT="$CNN_QLORA_RUNS_ROOT/analysis/cnn_vs_qlora"
bash "$PKG/run_posttraining_wsl.sh" retrieval
bash "$PKG/run_posttraining_wsl.sh" hne
bash "$PKG/run_posttraining_wsl.sh" distributions
bash "$PKG/run_posttraining_wsl.sh" tables
bash "$PKG/run_posttraining_wsl.sh" faithfulness
bash "$PKG/run_posttraining_wsl.sh" painted
~~~

Use all to execute the complete sequence. The launcher does not invoke training or parameter search. The retrieval stage requires the saved external-baseline comparison tables; the remaining stages use the specified model, reference and clinical inputs.

| Stage | Analysis and saved figures |
|---|---|
| retrieval | Clinical-stage, treatment and survival retrieval at k=1,3,5,7; external comparator plot with numbered methods; CNN remains the final bar |
| hne | Three-label H&E composition; original-voxel hard-label agreement; within-fold shuffled-reference controls; patient-matched composition heatmaps; fold-specific scatter/error plots |
| hne | Fold and clinical-stage phenotype fractions with matched H&E diamonds and multiplicity-adjusted paired significance annotations |
| distributions | Original PET tumour volume by clinical stage and both models' native hotspot distributions within each outer fold |
| tables | Paired five-fold endpoint summaries and statistical comparison |
| faithfulness | Method-specific native-location deletion assays and retrieval-stability figures |
| painted | Original PET intensity and phenotype-painted 3-D voxel figures for every held-out patient in every fold |

Analysis outputs are written to separate subdirectories beneath ANALYSIS_ROOT. CNN is represented in grey and QLoRA-NN in purple. Clinical-stage hatching is plain for I/II, diagonal for III and dotted for IV. Painting uses orange for Aggressiveness, blue for Instability and green for Suppression. Patient identifiers and fold sample-count labels are omitted from the composition heatmap and fold-specific agreement plots.

The painted stage processes all held-out patients by setting --max-patients-per-fold 0. Native-location deletion assays and full 3-D exports can be computationally intensive. CNN_QLORA_FAITHFULNESS_GPU selects the deletion-analysis GPU.

## Interpretation and statistical reporting

H&E references are fractions of patches assigned to the three phenotype labels. They are not calibrated tissue areas or measured three-dimensional tumour volumes. No spatial PET-H&E registration is available; the comparisons quantify patient-level composition.

Hard-label agreement reuses the saved phenotype assignments employed in the original painted-voxel comparison. Native-grid prototype-mass plots retain their original soft-assignment definition. Their denominators differ, and the two quantities require separate interpretation.

Stars in the fold/stage composition figures indicate significant differences from the matched H&E reference. They do not establish agreement or spatial correspondence. The external retrieval plot retains its original paired fold-level significance definition; fold tables additionally report Holm-adjusted comparisons.

The CNN deletion assay retains a fixed training gallery, whereas the QLoRA-NN assay perturbs both query and gallery representations. Their outputs are reported separately because the protocols differ. The assays evaluate downstream feature-location deletion rather than raw-PET occlusion.

## Verification and provenance

~~~bash
python -m pytest -q "$PKG/tests/test_workflow.py"
python -m compileall -q "$PKG/src"
bash -n "$PKG/run_cnn_wsl.sh"
bash -n "$PKG/run_qlora_nn_wsl.sh"
bash -n "$PKG/run_posttraining_wsl.sh"
~~~

Synthetic tests verify the retained settings, transfer of CNN-selected parameters, post-training command dispatch and native-grid student-map exports. Each run retains its own configurations, logs, model outputs and analysis. QLoRA adapters are stored under qlora/final/fold_X/adapter/ and adapted tokens under token_cache/fold_X/. Patient data, pretrained weights, trained models and generated patient-level outputs are excluded from version control.
