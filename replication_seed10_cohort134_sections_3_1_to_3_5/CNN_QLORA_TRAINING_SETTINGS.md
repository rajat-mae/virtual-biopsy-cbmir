# Completed CNN / QLoRA-NN training settings

The completed QLoRA-NN experiment is an encoder replacement with inherited CNN-selected HVox parameters. It is not a new independent HVox search. This release preserves the training code and numerical configuration used for the results.

run_nnfoundation_bbox8_qlora_full.py reads:
~~~
CNN_V2_RUN/analysis/habitat_v2_hyperparameter_selection/selected/fold_X.json
~~~

The candidate's learning rate, weight decay, anchor temperature, hotspot temperature/confidence, assignment temperature, OT epsilon/marginal, teacher/student label and OT weights, teacher fusion weight, embedding/prototype distillation weights, student H&E contrastive weight, H&E/PET anchor weights, local cross-modal weight, diversity weight and spatial TV/sigma/neighbourhood are passed to the token-head trainer. No retrieval or clinical label is used to select them.

The head epoch budgets, patience, batch size and projection/hidden widths come from head_training in config/nnfoundation_bbox8_habitat_v2_qlora.yaml. The unused historical candidates list is retained for provenance and is not searched by this runner.

Preserved completed-run differences:

| Property | CNN | QLoRA-NN |
|---|---|---|
| Batch size | 4 | 8 |
| Entropy regularization | sparsity_weight 0 | entropy_weight 0.01 |
| Sinkhorn maximum iterations | 40 | 50 |
| Training repeats | 3, validation-selected checkpoint | 1 downstream head fit |
| Encoder | CNN trained from scratch | NF4 QLoRA transformer, then cached-token head training |
| Input resolution | 64³, dual PET channels | 192³, transformer-specific preprocessing |
| Local feature adapter | CNN feature channels | 256-wide token adapter |

Both head pipelines use 60 teacher and 60 student epochs, patience 12, lr 0.0002, weight decay 0.0001, projection dimension 128, up to 256 H&E patches and 1024 PET locations for OT. The adapter-only stage has fixed rank 8, alpha 16, dropout 0.05, four last blocks and its own 20-epoch budget; see the config and README.

To verify all five completed folds directly from checkpoint arguments:

~~~bash
python "$PKG/src/audit_cnn_qlora_training_settings.py" \
  --cnn-run "$CNN_V2_RUN" \
  --qlora-run "$QLORA_RUN" \
  --output-dir "$QLORA_RUN/analysis/cnn_qlora_only/training_settings_audit"
~~~

This writes a per-fold argument comparison and a summary of selected-parameter mismatches. It reads trusted local checkpoints and does not modify training, refit a model, read clinical labels or change predictions. Equality of selected parameters is audited separately from equality of every training argument.

The completed original five-fold audit reported zero selected-CNN-parameter mismatches. The four retained training-argument differences above are intentional for reproducing these completed runs. Existing results are not relabelled as a newly corrected or strictly identical training configuration.
