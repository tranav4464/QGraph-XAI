# QGraph-XAI

Research implementation for eight-class gastrointestinal endoscopic image classification on Kvasir v2. The model combines EfficientNetB3 and ResNet50 feature extraction, a spatial graph convolutional network, and a simulated four-qubit variational classifier. The study includes matched controls and explainability analyses.

## Repository contents

- `qgraph_xai/`: model, data handling, metrics and explanation modules.
- `train_phase4.py`, `run_experiment_matrix.py`: training and experiment orchestration.
- `evaluate_locked_test.py`: locked test evaluation.
- `data/phase3/`: split manifests and dataset integrity records; no source images are included.
- `pretest_freeze.json` and `explanation_protocol.json`: recorded experiment decisions.
- `notebooks/reproducible_experiments.ipynb`: experiment companion notebook.
- `docs/reports/`: selected experiment and evaluation reports.
- `requirements.lock.txt`: recorded Python dependencies.
- `runs/locked_test_v1/`: frozen aggregate metrics, ensemble and individual-seed predictions, and explanation JSON records. These support independent checks of the reported locked-test results.
- `docs/reproducibility_notes.md`: claim-to-artifact mapping and the recorded evaluation sequence.
- `figures/`: selected scripts for generating method figures.
- `runs/phase4/` and `runs/phase7/`: per-run configuration, training history, selection record and validation predictions for available runs.
- `manuscript/`: LaTeX manuscript and its figure assets; `references.bib` is in the repository root.
- `CITATION.cff`: citation metadata for the research software.
- `tools/`: result verification, audit, notebook and manifest utilities. Run these as modules from the repository root (for example, `python -m tools.analyze_validation_errors --help`).

## Verify the reported results

Python 3 is sufficient for this check; no packages, images, GPU, or trained models are required:

```sh
python -m tools.verify_results
```

The script checks every frozen ensemble prediction against the test manifest and verifies its probabilities, predicted class, confusion matrix, accuracy and macro-F1 against `metrics.json` for all 12 reported arms. This checks the consistency of the stored results; it does not rerun model inference, the bootstrap, robustness analysis, or explanation checks.

## Build the manuscript

With a LaTeX distribution containing `latexmk`, `pdflatex` and BibTeX, from the repository root:

```sh
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

This creates `manuscript/main.pdf`. The manuscript and author declarations are an author-review draft and must be checked before public release or submission. Figure assets are included for the manuscript build; complete regeneration of every figure from raw evidence is not yet verified.

## Environment and training

The recorded environment uses Python 3.10. A starting point for recreating it is:

```sh
python -m venv .venv
python -m pip install -r requirements.lock.txt
python train_phase4.py --help
python evaluate_locked_test.py --help
```

Activate the virtual environment for your operating system before installing dependencies. Inspect the per-run `config.json` files and the freeze record for the original settings. Dataset paths and pretrained weight availability must be configured for the local machine. Installing the lock file and repeating the full training workflow in a fresh environment has not yet been tested for this repository.

## Data and execution

Obtain Kvasir v2 from [Simula Research Laboratory](https://datasets.simula.no/kvasir/) under its dataset terms. Image data and trained checkpoints are not included in this repository. The manifests retain the original experiment split; local dataset paths must be configured for the environment. The scripts provide command-line help via `--help` where supported. The dependency lock captures the original environment and may require platform-specific adjustments. Frozen predictions and metrics can be inspected without rerunning training. Exact checkpoint-based inference cannot be reproduced until the trained weights are supplied.

The split is duplicate-group aware; patient and examination independence cannot be established from the available metadata. The quantum circuit is simulated. The full model did not demonstrate an improvement over the strongest ResNet50 comparator under the reported test protocol.

## Availability

This is a private author-review repository. Checkpoints, raw images, full training logs, and a public archival DOI are not yet provided. Rights and license terms for repository contents remain to be confirmed by the author team. The original training environment and a clean-environment end-to-end run have not been independently validated for this release.
