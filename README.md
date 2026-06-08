# D-ImmuneScore

Interpretable differentiable immune scoring for colorectal cancer multi-marker
immunohistochemistry images.

This repository contains the core code used to build patient/image manifests,
extract DAB optical-density features, construct marker-region histograms, train
D-ImmuneScore models, and run the Clinical-Core + D-ImmuneScore fusion
experiments reported in the manuscript.

## Data

The code expects the public CRC-ICM-v1 dataset to be placed at the repository
root:

- `CRC_ICM_v1_Clinical_Data.xlsx`
- `CRC_ICM_v1_Images/`

These raw data files are not included in this code package.

## Main Commands

Build manifests and image features:

```bash
python scripts/build_manifest.py --config configs/default.json
python scripts/extract_features.py --config configs/default.json
python scripts/build_histograms.py --config configs/default.json
```

Run the main D-ImmuneScore and validation workflows:

```bash
python scripts/run_end_to_end.py --config configs/default.json
python scripts/run_advanced_validation.py --config configs/default.json
python scripts/run_paper_outputs.py --config configs/default.json
```

Run the Clinical-Core + D-ImmuneScore region-specific fusion suite:

```bash
python scripts/run_clinical_core_dimmune_fusion.py --config configs/default.json
```

## Clinical-Core + D-ImmuneScore Fusion Outputs

The fusion suite writes:

- `outputs/results/clinical_core_dimmune_fusion_results.csv`
- `outputs/results/clinical_core_dimmune_fusion_predictions.csv`
- `outputs/results/clinical_core_dimmune_fusion_selected_params.csv`
- `outputs/results/clinical_core_dimmune_fusion_paired_comparison.csv`
- `outputs/results/clinical_core_dimmune_fusion_region_selection.csv`
- `outputs/results/clinical_core_dimmune_fusion_summary.csv`

All model selection uses patient-level splitting, nested cross-validation, and
training-only preprocessing.

