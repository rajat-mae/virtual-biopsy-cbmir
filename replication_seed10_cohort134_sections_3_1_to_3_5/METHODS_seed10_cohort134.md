# Methods: seed-10 replication on the extended 134-patient cohort

## Study design and objectives

This experiment was designed as a complete seed-10 replication of Sections 3.1-3.5 using the extended cohort of 134 patients for whom clinical data, PET with tumour segmentation, and H&E-derived patch embeddings were available. The objectives were to: (i) establish auditable cohort provenance and leakage controls; (ii) test whether PET retrieval exceeded empirical chance; (iii) isolate the contribution of each component of the proposed weakly supervised representation; (iv) compare the multimodal teacher with the deployable PET-only student; and (v) compare the proposed representation with radiomics, 2-D PET, conventional 3-D CNN, PET self-supervised, and nnFoundation baselines. Tumour Microenvironment and Tumour Adaptation were excluded from the phenotype ontology. The retained H&E phenotypes were Tumour Aggressiveness, Tumour Instability (reported as Genome Instability in the manuscript), and Tumour Suppression.

Clinical Stage was the prespecified primary retrieval endpoint. To remain comparable with the preceding experiments, primary stage retrieval included Stage III and IV only: 90 Stage III and 28 Stage IV patients. The remaining 16 Stage I/II patients were retained in the 134-patient cohort for representation learning and for exploratory endpoints where their clinical values were available. Treatment group, sex, event status, survival status, and survival time in months were prespecified as exploratory endpoints. These variables were used only as evaluation labels and never as input to the PET radiomics baseline, thereby preventing circular evaluation.

## PET and H&E inputs

For the proposed HVox model, the original PET and segmentation NIfTIs were loaded from the 134-patient volume manifest. The tumour bounding box was obtained from segmentation label 1 and expanded by four voxels for the original HVox training path. All PET signal inside the crop was retained; PET intensity was not masked to the tumour. PET values were robustly standardised using the tumour median and interquartile range, clipped to [-5, 8], transposed to a consistent z-y-x convention where required, and resized by trilinear interpolation. The segmentation mask was resized by nearest-neighbour interpolation.

H&E input consisted of labelled patch embeddings. Patient matching first used the exact identifier and then a unique numeric identifier match when an exact name was unavailable. One such mapping was required and was recorded in the private provenance audit; identifiers are not distributed. Patch labels were normalised to the fixed three-phenotype ontology. Unknown labels were rejected, and a maximum of 256 patches per patient was selected with phenotype-aware sampling. The empirical pre-subsampling phenotype frequency was retained for the empirical-frequency OT marginal.

The conventional supervised and self-supervised 3-D PET baselines used the pre-extracted lesion NIfTIs containing every slice on which tumour was present. These volumes retained the full in-plane PET image on the included slices. They were not cropped again and no tumour mask was applied during training. The whole volume was Z-standardised, converted from x-y-z to z-y-x, and resized to 64 x 64 x 64 voxels.

## Outer cross-validation and cohort balancing

A deterministic five-fold outer cross-validation design was generated with seed 10. Two thousand candidate stage-stratified five-fold partitions were considered. Candidate partitions were ranked by a weighted sum of absolute differences between each test fold and the full cohort for Clinical Stage, treatment group, sex, event status, and survival status. The respective balance weights were 4, 2, 1, 1, and 1, giving priority to the primary stage endpoint while improving balance for the exploratory variables.

The selected folds contained 27 test patients in folds 1-4 and 26 in fold 5. From the non-test patients in each fold, an 11-patient validation set was selected from 2,000 candidate stage-stratified splits using the same multivariable balance objective. The resulting training sizes were 96 patients in folds 1-4 and 97 in fold 5. Every patient served as an outer-test patient exactly once. Fold manifests were hashed with SHA-256 and were checked before evaluation. Test patients were retrieval queries, training patients formed the gallery, and validation patients were excluded from the final retrieval calculation.

The rationale for balancing variables in addition to stage was to avoid a seed-specific fold assignment in which treatment or outcome distributions could differ markedly across test folds. These variables were used only to choose a balanced partition and were not used to train the proposed PET representation.

## Nested hyperparameter selection

Loss weights and OT parameters were selected independently within each outer training partition. For every outer fold, the 96 or 97 outer-training patients were divided into three stage-stratified inner folds using seed (10,000 + f), where (f) was the outer-fold number. Each outer-training patient appeared in an inner validation set exactly once. The outer validation and outer test patients were absent from every inner manifest; this was verified by an automated overlap audit.

The selection criterion was inner-validation mAP@3 for Stage III/IV retrieval, using inner-validation patients as queries and inner-training patients as the gallery. Candidate configurations were first screened on inner fold 1 for 8 teacher and 10 student epochs and then confirmed across all three inner folds for 25 teacher and 35 student epochs. When the pipeline is called with `--full-grid`, all candidates are confirmed across all inner folds. Otherwise, the ten best loss configurations and twelve best OT configurations are promoted. Candidates were ranked first by ascending collapse indicator and then by descending mean mAP@3. This ordering prevents a numerically favourable retrieval score from selecting a representation that has collapsed to one phenotype.

### Loss-weight search

The baseline loss weights were: teacher phenotype-composition loss 1.0, student phenotype-composition loss 1.0, embedding distillation 1.0, prototype distillation 0.5, student H&E contrastive loss 0.20, student OT loss 1.0, diversity regularisation 0.03, and sparsity regularisation 0.01. Each weight was tested separately at its lower and upper bound, together with eight fractional-factorial joint configurations. Including the baseline, this produced 25 loss candidates. During loss-weight search, assignment was fixed to Sinkhorn OT with epsilon 0.07, uniform target marginal, and teacher OT coefficient 0.75.

### OT search

After selecting the loss weights for an outer fold, 51 assignment configurations were evaluated:

- nearest-patch assignment with OT-loss coefficient 0.25, 0.75, or 1.50;
- temperature-softmax assignment with temperature 0.03, 0.07, 0.15, or 0.30 and each of the three coefficients;
- Sinkhorn assignment with entropy regularisation 0.03, 0.07, 0.15, or 0.30, uniform, empirical-frequency, or phenotype-balanced target marginal, and each of the three coefficients.

Thus, no outer test information influenced the selected loss weights or OT mechanism. After selection, the configuration for that outer fold was frozen. The final original HVox teacher and student were trained for 100 epochs each on the outer training partition. The outer validation partition was used only to select the checkpoint after the configuration had been frozen. The outer test partition was evaluated once.

## Proposed B3iTS-HVox architecture

The PET encoder was a compact 3-D convolutional network with Instance Normalisation and GELU activations. Starting from eight channels, the encoder produced a feature grid with 32 channels. A 1 x 1 x 1 convolution generated three phenotype assignment maps. A local projection mapped each PET grid location to a 128-dimensional space, and a patient-level projection produced L2-normalised hotspot and global embeddings.

Global pooling averaged all active tumour-grid locations. Hotspot pooling was deliberately distinct: a learned hotspot score was combined with prototype-assignment confidence and passed through a masked spatial softmax with temperature 0.50. The selectively weighted feature-grid locations were then pooled. An automated audit rejected the algebraically degenerate case in which hotspot and global embeddings were identical.

The multimodal teacher projected the mean H&E embedding into the same 128-dimensional space and fused it with the PET hotspot vector. The PET-only student was initialised from the teacher's PET encoder and was trained to reproduce the teacher representation and phenotype assignments without requiring H&E at inference.

## Patch-level PET-H&E assignment

For active PET feature-grid location (i) and projected H&E patch (j), the cost was

[
C_{ij}=1-leftlangle rac{p_i}{|p_i|_2},rac{h_j}{|h_j|_2}ightangle,
]

clamped to [0,2]. At most 1,024 active PET locations and 256 H&E patches were used per patient. The PET source marginal was uniform over sampled active PET locations.

For the uniform target marginal, every H&E patch received equal mass. For the empirical-frequency marginal, mass was assigned according to the patient's pre-subsampling phenotype frequency with additive 0.05 smoothing and was distributed equally among patches of the same phenotype. For the phenotype-balanced marginal, mass was divided equally among phenotypes present in the patient and then equally among their patches.

Sinkhorn optimisation was performed in the log domain for at most 40 iterations. Marginal residuals were checked every five iterations, and convergence was declared when the maximum absolute row or column residual was at most (10^{-4}). PET and H&E features used to construct the cost, the transport plan, and the transport-derived phenotype targets were stop-gradient quantities. Gradients therefore entered through the predicted PET phenotype probabilities rather than through a moving assignment target. The assignment loss was the mean location-wise KL divergence between the transport-derived phenotype distribution and the PET phenotype probability.

Assignment diagnostics included entropy, number of utilised phenotypes, effective phenotype count, marginal residual, iterations to convergence, phenotype support, and mean cosine cost. Collapse was flagged when more than one phenotype was available but the effective phenotype count was below 1.5 or a single phenotype received more than 90% of the assignment mass.

## Section 3.1: provenance and leakage controls

The provenance experiment documented the 134-patient clinical, PET/segmentation, and H&E intersection; clinical and phenotype class counts; fold membership; H&E filename resolution; volume coverage; fold hashes; and inner/outer leakage audits. It also verified that every patient occurred in one outer test set and that Microenvironment and Adaptation were absent from the modelled ontology.

The rationale was that weakly supervised multimodal studies can be affected by patient duplication, aliasing between modalities, or reuse of held-out cases during tuning. A machine-readable audit allows the reported cohort and leakage claims to be independently checked.

## Section 3.2: retrieval versus empirical chance

For each outer fold, eligible Stage III/IV test patients were used as queries and eligible outer-training patients as the gallery. Embeddings were L2-normalised and ranked by cosine similarity. The primary metric was mAP@3. Secondary metrics were MRR@3, Precision@3, Recall@3, nDCG@3, CMC@1, and CMC@3.

Empirical chance was generated by 10,000 within-fold permutations of gallery stage labels while leaving the patient embeddings, similarities, rankings, query labels, and exact Stage III/IV gallery prevalence unchanged. Observed performance and observed-minus-chance effects were pooled over out-of-fold queries. Ninety-five percent confidence intervals were obtained using 5,000 patient-level bootstrap replicates. One-sided empirical permutation P values tested whether observed performance exceeded chance, and Benjamini-Hochberg false-discovery-rate correction was applied globally and within metric families.

The rationale was to address whether retrieval exceeded what could be obtained from the class prevalence alone. A prevalence-preserving null is more appropriate than assuming a balanced two-class chance level because Stage III and IV were not equally frequent.

## Section 3.3: controlled representation ablations

Five cumulative stages were trained from scratch on the same seed-10 folds:

1. **PET-only:** PET augmentation contrastive learning plus phenotype diversity and sparsity regularisation.
2. **H&E alignment:** PET-only training plus patient-level PET-H&E contrastive alignment.
3. **Soft assignment:** the preceding objectives plus KL supervision from the patient's soft H&E phenotype composition.
4. **OT:** the preceding objectives plus patch-level PET-H&E assignment using the fold-selected OT configuration.
5. **Distillation:** the multimodal teacher was supplemented with a PET-only student trained using embedding and prototype distillation.

All five controlled stages used the same 48 x 48 x 48 input, eight-channel base architecture, batch size four, 25 teacher epochs, 35 student epochs, and fold-selected loss/assignment parameters where applicable. The chain was evaluated using identical outer test queries, training galleries, similarity function, and retrieval metrics. Adjacent-stage differences were calculated per query, with 5,000 bootstrap replicates and 10,000 paired sign-flip permutations. Benjamini-Hochberg correction was applied to the family of adjacent-stage comparisons.

The rationale for a cumulative design was to attribute any performance change to the newly introduced source of supervision while keeping the data partition, backbone, optimisation budget, and evaluator fixed. The separately trained 100/100-epoch, 64-cubed original HVox model was included as the full-capacity reference, but it should not be interpreted as a one-component ablation because its training budget differs from the controlled chain.

## Section 3.4: teacher, student, and deployment efficiency

The multimodal teacher and distilled PET-only student from the distillation stage were evaluated on exactly the same out-of-fold queries and galleries. Per-query student-minus-teacher differences were reported with bootstrap confidence intervals. Deployment efficiency was measured for each fold using parameter count, checkpoint size, and batch-one inference latency. Latency was measured over 30 repetitions. Teacher latency did not include upstream H&E feature extraction and was therefore interpreted as a lower-bound estimate.

The teacher was treated as an H&E-assisted performance ceiling, whereas the student represented the deployable system. This experiment tests whether H&E information can be transferred into a PET-only model while quantifying the deployment cost saved by removing H&E at inference.

## Section 3.5: comparison with established PET baselines

Every baseline used the same outer folds, test-query/training-gallery construction, cosine retrieval evaluator, and Stage III/IV primary endpoint.

### PET radiomics

Twenty-eight PET-only first-order and shape descriptors were extracted from segmentation label 1, including tumour voxel count and volume, bounding-box dimensions and occupancy, centroid fractions, intensity range and quantiles, mean, standard deviation, median, interquartile range, median absolute deviation, RMS, energy, 64-bin entropy, skewness, and kurtosis. Missing-value imputation, zero-variance feature removal, centring, and scaling were fit using the outer training patients only and then applied unchanged to validation and test patients. No stage, treatment, survival, event, or other clinical endpoint was included as a feature.

This baseline tests whether the retrieval signal can be explained by conventional handcrafted PET intensity and geometry descriptors.

### Two-dimensional PET MIP CNNs

The original PET was masked to segmentation label 1. Maximum-intensity projections were calculated along the three orthogonal axes and stacked as a three-channel image. Values were robustly scaled using the tumour 1st and 99th percentiles. Frozen ImageNet-pretrained ResNet-50 and DenseNet-121 encoders generated patient embeddings without cohort-specific fine-tuning.

These models test whether a computationally inexpensive 2-D projection strategy captures sufficient tumour morphology and uptake information, while the two backbones provide an architecture sensitivity check.

### Supervised 3-D PET CNN

A four-block 3-D CNN with base width 16, Instance Normalisation, GELU activation, adaptive global pooling, and a 256-dimensional embedding was trained to discriminate Stage III from IV using outer-training labels only. Validation cross-entropy selected the checkpoint. Training used AdamW with learning rate (2 x 10^{-4}), weight decay (10^{-4}), batch size four, at most 60 epochs, and patience 12.

This is a direct label-supervised comparator and tests whether explicit stage supervision outperforms the weakly supervised phenotype representation.

### PET-only 3-D self-supervised model

The same 3-D encoder was trained without stage labels using an NT-Xent objective with temperature 0.15. Two augmented views were generated using random axis flips, intensity scaling, intensity shifting, and Gaussian noise. Validation contrastive loss selected the checkpoint. This baseline separates the benefit of general 3-D PET representation learning from the benefit of H&E-derived supervision.

### nnFoundation representations

The frozen MIC-DKFZ nnFoundationViT/PrimusX encoder was evaluated in two input conditions. The full-slice condition used the pre-extracted PET NIfTI containing all tumour-bearing slices and full in-plane PET context. The original PET bbox+8 condition loaded the original PET and segmentation, cropped the tumour bounding box with an eight-voxel margin, and retained all PET signal, including non-tumour surrounding tissue, inside that crop. Both inputs were Z-standardised, centre-cropped or padded to 192 x 192 x 192, and represented by the mean of valid patch tokens, producing 1,056-dimensional frozen embeddings.

The two conditions distinguish the effect of broad tumour-slice context from local tumour-plus-margin context and provide a strong pretrained 3-D foundation-model comparator.

### Proposed representations

The final comparison included the freshly trained full-capacity HVox student, the controlled distilled PET-only student, and the multimodal teacher. The teacher was reported as a non-deployable ceiling because it requires H&E at inference.

For each method and metric, means and 95% patient-bootstrap confidence intervals were reported. Proposed-HVox-minus-comparator differences were tested by paired sign-flip permutation using 10,000 permutations. FDR correction was applied to the relevant comparison family.

## Exploratory clinical endpoint analysis

For treatment group, sex, event status, and survival status, relevance was defined as an exact match between query and gallery category. A query was included only if at least one outer-training gallery patient had the same category. Queries excluded because of an absent gallery category were reported in the endpoint eligibility audit rather than counted as retrieval failures. This is especially important for the treatment group "EMR then surgery", which contains only one patient.

For survival time, the continuous endpoint was the mean absolute difference in months between the query and its three highest-ranked gallery patients; lower values indicated better clinical proximity. Each method was compared with the proposed HVox representation using paired per-query differences, bootstrap confidence intervals, and paired sign-flip tests. Benjamini-Hochberg correction was performed separately within each clinical endpoint. These analyses were labelled exploratory because the folds and hyperparameters were optimised for the primary Stage III/IV retrieval task rather than for these additional clinical variables.

## Reproducibility

All fold manifests, clinical-balance tables, modality and alias audits, nested-CV manifests, selected configurations, model protocols, embedding paths, and SHA-256 hashes are stored under the isolated seed-10 run directory. Random seeds are fixed, and the supervised/SSL 3-D baseline enables deterministic cuDNN behaviour. Existing fold-level outputs are skipped on resumption unless `--force` is supplied. One-epoch smoke runs are intended only for pipeline validation and must not be used for manuscript results.
