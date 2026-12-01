from pathlib import Path
import yaml
P=Path(__file__).parents[1]
C=yaml.safe_load((P/"config/seed10.yaml").read_text())
def test_seed_and_cohort():
 assert C["study"]["seed"]==10 and C["study"]["expected_patients"]==134 and C["study"]["n_folds"]==5
def test_endpoints_and_exclusions():
 assert C["analysis"]["primary_endpoint"]=="Clinical_Stage"
 assert set(C["analysis"]["categorical_endpoints"])=={"Clinical_Stage","Treatment_Group","Sex","Event","Survival"}
 assert set(C["analysis"]["continuous_endpoints"])=={"Survival_months"}
 assert set(C["phenotypes"]["excluded"])=={"Tumour Microenvironment","Tumour Adaptation"}
def test_no_clinical_endpoint_features_in_radiomics_builder():
 text=(P/"src/build_radiomics_baseline.py").read_text()
 for field in ["Treatment_Group","Clinical_Stage","Survival_months"]:
  assert field not in text
def test_ablation_run_name_is_stable():
 text=(P/"src/run_pipeline.py").read_text()
 assert '"--run_name",stage' in text

def test_ablation_matches_final_training_budget():
 text=(P/"src/run_pipeline.py").read_text()
 assert 'int(o["teacher_epochs"])' in text
 assert 'int(o["student_epochs"])' in text
 assert '"--fixed_shape",o["fixed_shape"]' in text
 assert '"--projection_dim",o["projection_dim"]' in text

def test_ablation_report_and_figures_are_wired():
 text=(P/"src/run_pipeline.py").read_text()
 assert '"ablation_report"' in text
 assert 'evaluate_ablation_seed10.py' in text
 assert 'plot_ablation_teacher_student_pillow.py' in text
 assert (P/"run_ablation_teacher_student_wsl.sh").exists()

 assert '__outer_fold_' not in text

def test_public_configuration_is_portable_and_data_safe():
 assert C["study"]["project_root"] == "."
 assert not Path(C["study"]["run_dir"]).is_absolute()
 assert str(C["sources"]["clinical_csv"]).startswith("private_data/")
 assert str(C["environment"]["nnfoundation_checkpoint"]).startswith("private_data/")
 public = "\n".join(path.read_text(errors="ignore") for path in
                    list((P/"config").glob("*.yaml")) + list((P/"templates").glob("*.yaml")))
 assert "/home/" not in public and "/mnt/" not in public

def test_cross_fold_statistics_are_exact_and_wired():
 text=(P/"src/cross_fold_paired_statistics.py").read_text()
 assert "exact_sign_flip" in text
 assert "paired_t_p" in text
 assert "bh_q_within_metric" not in text
 assert "n_paired_folds" in text
 pipeline=(P/"src/run_pipeline.py").read_text()
 assert '"statistics"' in pipeline
 assert "cross_fold_paired_statistics.py" in pipeline

def test_faithfulness_is_portable_and_wired():
 text=(P/"src/run_seed10_hotspot_faithfulness.py").read_text()
 assert "/home/" not in text and "/mnt/" not in text
 assert "STABILITY_K=(3,5,7)" in text
 pipeline=(P/"src/run_pipeline.py").read_text()
 assert '"faithfulness"' in pipeline
