# QGraph-XAI research artifact

This repository accompanies **QGraph-XAI: a dual-backbone graph and simulated quantum classifier for eight-class gastrointestinal endoscopic image classification on Kvasir v2**. It preserves the implementation, frozen evaluation records, split manifests, explanation audits, figure sources and manuscript source used for the reported study.

The repository is organised for reviewer inspection: a fast recorded-result audit is available without the image archive or a GPU, while a separate workflow describes data preparation and retraining.

## Repository structure

```text
artifact/
├── qgraph_xai/             Model, data, metrics and explanation modules
├── data/phase3/            Split manifests and duplicate-group audit
├── results/
│   ├── raw/                Saved predictions and training records
│   ├── derived/            Frozen metrics and selection records
│   └── audits/             Explanation and integrity audits
├── figures/                Figure-generation utilities
├── notebooks/              Reproducibility companion notebook
├── tests/                  Lightweight integrity tests
├── tools/                  Verification and audit utilities
└── requirements.lock.txt   Recorded Python dependencies
docs/                       Reproduction, results and data notes
literature/                 Manuscript bibliography and citation record
\.github/workflows/         Continuous recorded-result verification
manuscript/                 LaTeX source and manuscript figure assets
ARTIFACT_ID.txt             Release-candidate identity
CITATION.cff                Citation metadata
RESULT_MANIFEST.sha256      SHA-256 manifest of tracked Git content
```

## Fast verification

Run these commands from the repository root:

```text
python -m artifact.tools.verify_recorded_results
python -m unittest discover -s artifact/tests -p "test_*.py"
```

The verifier reconstructs the saved prediction, confusion-matrix, accuracy and macro-F1 records for all 12 model arms. The tests additionally check split counts, split disjointness, locked metric ranges and the presence of the integrity manifest. These commands audit recorded outputs; they do not claim a fresh neural-network inference run.

The same audit runs automatically in GitHub Actions. Release and CI details are documented in [`docs/CI_AND_RELEASES.md`](docs/CI_AND_RELEASES.md).

## Data and environment

Kvasir v2 must be obtained separately from the [Simula Research Laboratory dataset page](https://datasets.simula.no/kvasir/). The original images are not redistributed here. Install the recorded dependencies in a Python 3.10 environment:

```text
cd artifact
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.lock.txt
```

Configure local dataset paths before running `build_data_split.py`, `train_phase4.py` or `evaluate_locked_test.py`. The split manifests and integrity records are under `artifact/data/phase3/`; the locked-test records are under `artifact/results/raw/locked_test_v1/`.

The trained checkpoints are not included. Therefore, the repository supports an audit of the included predictions and metrics, while exact fresh inference or full retraining requires locally available checkpoints and the Kvasir v2 archive. See [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md) and [`docs/DATA_AND_CHECKPOINTS.md`](docs/DATA_AND_CHECKPOINTS.md).

## Results and interpretation

The primary locked-test comparison is **B8 versus B2**. The other arms provide component and control evidence. The four-qubit circuit is simulated, and the public archive does not provide patient or examination identifiers; the results therefore support image-benchmark performance rather than patient-level clinical deployment. A map from manuscript claims to stored evidence is provided in [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md).

## Manuscript and figures

From `manuscript/`, build the article with:

```text
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The figure-generation scripts and included figure assets are retained for auditability. Do not edit recorded result files while revising the manuscript; if a result changes, rerun the relevant audit and regenerate the checksum manifest.

## Integrity and citation

`RESULT_MANIFEST.sha256` records SHA-256 digests for tracked Git content, excluding the manifest itself. After staging an intended release change, regenerate it with:

```text
python -m artifact.tools.generate_integrity_manifest
```

Citation metadata are available in [`CITATION.cff`](CITATION.cff). The repository is currently a private research release candidate and has no public DOI or selected software license. The authors should choose the release license and access policy before public distribution.
