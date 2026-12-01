# QGraph-XAI

Research implementation for eight-class gastrointestinal endoscopic image classification on Kvasir v2. The model combines EfficientNetB3 and ResNet50 feature extraction, a spatial graph convolutional network, and a simulated four-qubit variational classifier. The study includes matched controls and explainability analyses.

## Repository contents

- `qgraph_xai/`: model, data handling, metrics and explanation modules.
- `train_phase4.py`, `run_experiment_matrix.py`: training and experiment orchestration.
- `evaluate_locked_test.py`: locked test evaluation.
- `data/phase3/`: split manifests and dataset integrity records; no source images are included.
- `pretest_freeze.json` and `explanation_protocol.json`: recorded experiment decisions.
- `QGraph_XAI_reproducible_experiments.ipynb`: experiment companion notebook.
- `phase_*_report.md`: selected experiment and evaluation reports.
- `requirements.lock.txt`: recorded Python dependencies.
- `runs/locked_test_v1/`: frozen aggregate metrics, ensemble and individual-seed predictions, and explanation JSON records. These support independent checks of the reported locked-test results.
- `QGraph_XAI_internal_reproducibility_notes.md`: claim-to-artifact mapping and the recorded evaluation sequence.
- `figures/`: selected scripts for generating method figures.

## Data and execution

Obtain Kvasir v2 from [Simula Research Laboratory](https://datasets.simula.no/kvasir/) under its dataset terms. Image data and trained checkpoints are not included in this repository. The manifests retain the original experiment split; local dataset paths must be configured for the environment. The scripts provide command-line help via `--help` where supported. The dependency lock captures the original environment and may require platform-specific adjustments. Frozen predictions and metrics can be inspected without rerunning training. Exact checkpoint-based inference cannot be reproduced until the trained weights are supplied.

The split is duplicate-group aware; patient and examination independence cannot be established from the available metadata. The quantum circuit is simulated. The full model did not demonstrate an improvement over the strongest ResNet50 comparator under the reported test protocol.

## Availability

This is a private author-review repository. Checkpoints, raw images, full training logs, and a public archival DOI are not yet provided. Rights and license terms for repository contents remain to be confirmed by the author team. The original training environment and a clean-environment end-to-end run have not been independently validated for this release.
