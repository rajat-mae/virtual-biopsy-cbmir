# CNN versus QLoRA-NN for phenotype-informed PET virtual biopsy

This branch provides a standalone implementation of two PET representation models for content-based medical image retrieval and phenotype-informed tumour characterisation. The models comprise a dense three-dimensional convolutional encoder (**CNN**) and a quantized foundation transformer adapted using low-rank fine-tuning (**QLoRA-NN**).

The implementation, training configurations, statistical analyses and figure-generation commands are contained in [cnn_vs_qlora/](cnn_vs_qlora/README.md). The accompanying documentation specifies the common phenotype-anchored framework, the inherited fold-specific hyperparameters and the implementation differences retained from the completed experiments.

| Resource | Description |
|---|---|
| [Training and analysis workflow](cnn_vs_qlora/README.md) | Environment, private inputs, training stages and post-training figures |
| [Data contract](cnn_vs_qlora/DATA_CONTRACT.md) | Required image, H&E, clinical and locked-partition inputs |
| [Training configuration comparison](cnn_vs_qlora/CNN_QLORA_TRAINING_SETTINGS.md) | Parameter correspondence and reproducibility audit |
| [CNN model and selection protocol](cnn_vs_qlora/HABITAT_V2_ANALYSIS.md) | H&E-informed spatial objectives and nested selection |
| [Synthetic verification](cnn_vs_qlora/tests/test_workflow.py) | Configuration, command and model-export checks |

Both methods use the same predefined outer partitions and three H&E phenotype labels: Aggressiveness, Instability and Suppression. Clinical stage, treatment and categorical survival are evaluated after representation selection. H&E provides patient-level supervision during development; PET and the tumour mask are required for deployment.

Patient-level composition agreement does not establish spatial PET-histology correspondence. The implemented data checks retain the original 134-patient, five-outer-fold protocol. Private patient data, pretrained weights, trained checkpoints and derived figures are not distributed.

This standalone branch contains source code, configuration, scientific documentation, synthetic verification and licence notices. Its history is independent of the legacy development branch. Tests generate fictional inputs at runtime; no example clinical tables or patient artifacts are distributed.
