# QGraph-XAI

Reviewer-facing reproducibility release for **QGraph-XAI**, a dual-backbone graph and simulated four-qubit classifier for eight-class gastrointestinal endoscopic image classification on Kvasir v2.

## What this repository contains

| Directory | Purpose |
|---|---|
| `src`-style package: `qgraph_xai/` | Reusable data, model, metric, robustness, and explanation modules |
| `data/phase3/` | Locked split manifests, duplicate-group decisions, and integrity records |
| `results/raw/` | Recorded prediction files and training records |
| `results/derived/` | Frozen metrics and selected-case summaries |
| `results/audits/` | Explanation and independent audit records |
| `scripts/` | Reproduction, training, evaluation, freeze, and audit entry points |
| `tests/` | Component-contract and recorded-artifact tests |
| `configs/` | Frozen protocol and selection configuration |
| `notebooks/` | Reproducibility companion notebook |
| `figures/` | Figure-generation source |
| `manuscript/` | LaTeX manuscript and figures used in the article |
| `literature/` | Bibliography and citation verification |
| `docs/` | Reproduction guide, result map, and archived phase reports |

## Scope of the release

The repository is designed for journal reviewers and independent verification. It includes the exact recorded predictions and metrics used in the manuscript. It does not claim a new clinical deployment or quantum speedup: the four-qubit circuit is simulated, and Kvasir v2 does not provide patient or examination identifiers.

The public release does not redistribute Kvasir v2 images or trained checkpoints. Obtain Kvasir v2 from the [official Simula Research Laboratory distribution](https://datasets.simula.no/kvasir/). Checkpoint-dependent retraining is optional; the recorded-result audit runs without checkpoints.

## Quick verification

From the repository root:

```bash
python -m pip install -r requirements/requirements.lock.txt
python tools/verify_recorded_results.py
python -m unittest discover -s tests -p "test_*.py"
```

The verifier checks all 12 frozen arms against the locked test manifest and stored metrics. The tests validate model components and artifact integrity; they do not silently retrain models.

## Reproduction path

Read [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md) first. The primary comparison is B8 versus B2; the remaining arms are component and control evidence. The complete result-to-file mapping is in [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md).

Build the manuscript with:

```bash
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Integrity and citation

`RESULT_MANIFEST.sha256` records the SHA-256 digest of every tracked release file. After an intentional release change, stage the files and run:

```bash
python tools/generate_integrity_manifest.py
git add RESULT_MANIFEST.sha256
```

Citation metadata are in [`CITATION.cff`](CITATION.cff). Software is released under the MIT License. The manuscript and Kvasir v2 dataset remain subject to their respective terms.

