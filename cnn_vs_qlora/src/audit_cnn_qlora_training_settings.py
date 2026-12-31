#!/usr/bin/env python3
"""Audit actual completed CNN/QLoRA-NN checkpoint arguments without changing training."""
from pathlib import Path
import argparse,json
import pandas as pd

CANDIDATE_FLAGS = {
    'lr':'--lr','weight_decay':'--weight-decay','anchor_temperature':'--anchor-temperature',
    'hotspot_pooling_temperature':'--hotspot-temperature','hotspot_confidence_weight':'--hotspot-confidence-weight',
    'assignment_temperature':'--assignment-temperature','ot_epsilon':'--ot-epsilon','marginal_scheme':'--marginal',
    'teacher_label_weight':'--teacher-label-weight','student_label_weight':'--student-label-weight',
    'teacher_ot_weight':'--teacher-ot-weight','student_ot_weight':'--student-ot-weight',
    'teacher_fusion_weight':'--fusion-weight','distill_embedding_weight':'--distill-embedding-weight',
    'distill_proto_weight':'--distill-prototype-weight','student_hne_contrastive_weight':'--student-hne-weight',
    'hne_patch_anchor_weight':'--hne-patch-anchor-weight','pet_anchor_weight':'--pet-anchor-weight',
    'cross_modal_local_weight':'--cross-modal-local-weight','diversity_weight':'--diversity-weight',
    'spatial_tv_weight':'--spatial-tv-weight','spatial_edge_sigma':'--spatial-edge-sigma',
    'spatial_neighbourhood':'--spatial-neighbourhood',
}
SHARED = {**{k:v[2:].replace('-','_') for k,v in CANDIDATE_FLAGS.items()},
          **{k:k for k in ['teacher_epochs','student_epochs','patience','batch_size','max_hne_patches',
                          'projection_dim','temperature','ot_iters','ot_tolerance','seed']},
          'max_pet_locations_ot':'max_pet_tokens','sparsity_weight':'entropy_weight'}
def equal(a,b):
    try:return abs(float(a)-float(b))<=1e-12
    except (ValueError,TypeError):return str(a)==str(b)
def audit(cnn_run,qlora_run):
    import torch
    rows=[]
    for fold in range(1,6):
        cpath=cnn_run/f'model_outputs/cnn_hvox_habitat_v2/fold_{fold}/checkpoints/best_student_model.pt'
        qpath=qlora_run/f'model_outputs/nnfoundation_bbox8_qlora_habitat_v2/fold_{fold}/checkpoints/best_model.pt'
        c=torch.load(cpath,map_location='cpu',weights_only=False)['args']
        q=torch.load(qpath,map_location='cpu',weights_only=False)['args']
        if not isinstance(c,dict):c=vars(c)
        if not isinstance(q,dict):q=vars(q)
        selected=cnn_run/f'analysis/habitat_v2_hyperparameter_selection/selected/fold_{fold}.json'
        payload=json.loads(selected.read_text());candidate=payload['candidate']
        if payload.get('selection_uses_retrieval') or payload.get('selection_uses_clinical_labels'):
            raise ValueError(f'Invalid selection provenance: fold {fold}')
        for ck,qk in SHARED.items():
            cv,qv=c.get(ck),q.get(qk)
            rows.append(dict(fold=fold,cnn_argument=ck,qlora_argument=qk,cnn_value=cv,qlora_value=qv,
                equal=equal(cv,qv),copied_from_selected_candidate=ck in CANDIDATE_FLAGS and ck in candidate,
                selected_candidate_value=candidate.get(ck),
                qlora_matches_selected=equal(qv,candidate[ck]) if ck in CANDIDATE_FLAGS and ck in candidate else None))
        rows.append(dict(fold=fold,cnn_argument='repeat_seeds',qlora_argument='head_repeats',
                         cnn_value=c.get('repeat_seeds'),qlora_value=1,equal=False,
                         copied_from_selected_candidate=False))
        del c,q
    return pd.DataFrame(rows)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cnn-run',required=True,type=Path);p.add_argument('--qlora-run',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();data=audit(a.cnn_run,a.qlora_run);a.output_dir.mkdir(parents=True,exist_ok=True)
    data.to_csv(a.output_dir/'cnn_qlora_training_argument_audit.csv',index=False)
    mapped=data[data.copied_from_selected_candidate]
    failures=mapped[mapped.qlora_matches_selected.eq(False)]
    report=dict(folds=5,cnn_run=str(a.cnn_run),qlora_run=str(a.qlora_run),
        selected_cnn_parameter_mismatches=len(failures),all_training_arguments_identical=bool(data.equal.all()),
        differing_arguments=sorted(data.loc[~data.equal,'cnn_argument'].unique().tolist()),
        training_modified=False,results_recomputed=False,
        note='Preserve completed settings. Equal selected HVox parameters do not imply identical encoders or all training defaults.')
    (a.output_dir/'training_settings_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if len(failures):raise SystemExit('Selected CNN hyperparameters differ from saved QLoRA args; inspect audit CSV.')
if __name__=='__main__':main()
