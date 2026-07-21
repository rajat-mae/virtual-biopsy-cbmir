# Windows/WSL path-length-safe installation

This package uses the short root directory `vb_b4` and concise names for legacy evaluation scripts because Windows Explorer may fail when copying a deeply nested extracted repository with error `0x80010135: Path too long`.

## Recommended extraction in WSL

```bash
mkdir -p ~/projects
cd ~/projects
unzip -q /mnt/c/Users/uqrvashi/Downloads/vb_b4_v054_shortpath.zip
cd vb_b4
```

Keep real-data paths or symbolic links under `~/projects/vb_b4/data`. Do not copy an already extracted repository into a second long folder under `C:\Users\...\Downloads\CONCH-main\...`.

## Renamed legacy scripts

| Earlier filename | Short filename |
|---|---|
| `evaluate_multi_query_retrieval_student_query.py` | `eval_retrieval.py` |
| `evaluate_multi_query_retrieval_student_query_with_summary.py` | `eval_retrieval_summary.py` |
| `evaluate_multi_query_retrieval_student_query_with_summary_with_phenotype.py` | `eval_retrieval_phenotype.py` |
| `evaluate_multi_query_retrieval_student_query_with_summary_with_phenotype_all_subtypes_v2.py` | `eval_retrieval_phenotypes_all.py` |
| `evaluate_multi_query_retrieval_student_query_with_summary_with_phenotype_subtype_filter.py` | `eval_retrieval_phenotype_filter.py` |
| `evaluate_single_query_retrieval_student_query.py` | `eval_single_query.py` |
| `build_retrieval_index_with_phenotype.py` | `build_index_phenotype.py` |
| `build_retrieval_index_with_phenotype_all_subtypes.py` | `build_index_phenotypes_all.py` |

These scripts retain the same purpose; only their paths were shortened.
