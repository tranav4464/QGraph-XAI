# QGraph-XAI research artifact

This repository contains the code, locked evaluation records, explanations, figures, bibliography, and manuscript source for **QGraph-XAI**, a dual-backbone graph and simulated four-qubit classifier for eight-class gastrointestinal endoscopic image classification on Kvasir v2.

The release is designed for reviewer inspection and reproducibility. It separates original recorded outputs from derived metrics and audit reports, while keeping the manuscript and its cited evidence traceable.

## Contents

- `artifact/qgraph_xai/` — data, model, metrics, robustness, and explanation modules.
- `artifact/data/phase3/` — split manifests, duplicate-group decisions, and integrity records.
- `artifact/results/` — raw predictions, derived metrics, and explanation audits.
- `artifact/tests/` — integrity and component-contract tests.
- `artifact/tools/` — result verification, notebook, and manifest utilities.
- `manuscript/` — LaTeX source and figures used in the article.
- `literature/` — manuscript bibliography and citation verification record.
- `docs/` — reproduction instructions and result-to-artifact mapping.

## Environment

The reference environment uses Python 3.10. Install the pinned dependencies from the artifact directory:

```text
cd artifact
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.lock.txt
```

Kvasir v2 must be obtained separately from the [official Simula Research Laboratory distribution](https://datasets.simula.no/kvasir/). The images and trained checkpoints are not redistributed in this repository.

## Fast verification

From the repository root:

```text
python -m artifact.tools.verify_recorded_results
python -m unittest discover -s artifact/tests -p "test_*.py"
```

These commands verify the included split, predictions, metrics, explanation records, and integrity manifest. They audit the recorded experiment; they do not claim a fresh training or inference run.

## Reproduction and results

The primary locked-test comparison is **B8 versus B2**. The remaining arms provide component and control evidence. Frozen metrics are stored in `artifact/results/derived/`, raw predictions in `artifact/results/raw/`, and explanation audits in `artifact/results/audits/`.

For the complete workflow, see [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md), [`docs/DATA_AND_CHECKPOINTS.md`](docs/DATA_AND_CHECKPOINTS.md), and [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md).

The four-qubit circuit is simulated. Because the public archive does not provide patient or examination identifiers, the reported results support image-benchmark evaluation rather than patient-level clinical deployment.

## Manuscript

Build the article from the manuscript directory with:

```text
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The manuscript figures are included under `manuscript/figures/`; figure-generation source is retained under `artifact/figures/`.

## Integrity, citation, and license

`RESULT_MANIFEST.sha256` records SHA-256 digests for the tracked release files. Regenerate it after an intentional release change with:

```text
python -m artifact.tools.generate_integrity_manifest
```

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). The software is released under the [MIT License](LICENSE). The manuscript and Kvasir v2 dataset remain subject to their respective publication and dataset terms.
