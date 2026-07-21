# CSV input encoding troubleshooting

User-supplied clinical, mask and phenotype CSV files may have been exported from Microsoft Excel as Windows-1252 rather than UTF-8. A typical symptom is:

```text
UnicodeDecodeError: 'utf-8' codec can't decode byte 0x92 ...
```

Byte `0x92` commonly represents a curly apostrophe in Windows-1252. The repository now reads externally supplied CSV inputs using this auditable order: `utf-8-sig`, then `cp1252`, then `latin-1`. A runtime warning is emitted when a fallback is required. For the final analysis archive, convert source CSVs to UTF-8 before training:

```bash
python scripts/utilities/convert_csv_to_utf8.py \
  --input_csv data/clinical_labels.csv --in_place
```

The original file is backed up as `data/clinical_labels.csv.encoding_backup`. Apply the same conversion to `module1_tiles_common.csv`, PET/mask manifests and H&E phenotype tables when they originate from Excel or legacy Windows software.

The conversion changes text encoding only; it does not modify patient identifiers, labels or numerical values.
