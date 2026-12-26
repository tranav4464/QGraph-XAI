# QGraph-XAI

## An auditable graphâ€“quantum framework for eight-class gastrointestinal endoscopic image classification

[![License: MIT](https://img.shields.io/badge/License-MIT-0b7285.svg)](LICENSE)
[![Dataset: Kvasir v2](https://img.shields.io/badge/Dataset-Kvasir%20v2-2f855a.svg)](https://datasets.simula.no/kvasir/)
[![Reproducibility](https://img.shields.io/badge/Artifact-locked%20results-6b46c1.svg)](docs/REPRODUCTION_GUIDE.md)
[![Tests](https://img.shields.io/badge/Tests-component%20%2B%20artifact%20checks-2b6cb0.svg)](.github/workflows/reproducibility.yml)

QGraph-XAI is a complete research artifact for a hybrid endoscopic-image classifier that combines dual CNN feature extraction, spatial feature-region graph reasoning, a residual graph network, a simulated four-qubit variational head, and quantitative explanation audits. The study addresses **eight-class gastrointestinal endoscopic image classification on Kvasir v2**. Polyp-related categories are analysed as part of the eight-class benchmark; the task is not presented as a polyp-only clinical diagnosis system.

![QGraph-XAI architecture](manuscript/figures/architecture_overview.png)

## What is distinctive about this work

The contribution is an integrated and auditable design in which every major component is exposed to a controlled comparison under one frozen protocol:

1. **Dual-backbone spatial representation.** EfficientNetB3 and ResNet50 produce complementary feature maps that are aligned, projected, and fused before classification.
2. **Explicit feature-region graph.** The fused 7 Ã— 7 map becomes a fixed 49-node four-neighbour graph with self-loops and symmetric normalization, preserving spatial adjacency without claiming that nodes are anatomical lesion segments.
3. **Graph-to-quantum decision path.** Residual graph propagation is followed by a four-dimensional angle projection and a simulated four-qubit variational circuit with rotation gates, ring entanglement, and Pauli-Z measurements.
4. **Component-value evaluation.** CNN, graph-only, quantum-only, ablation, and full-path arms are evaluated from the same duplicate-aware split, validation freeze, and locked-test manifest.
5. **Reliability and explanation evidence.** The release includes per-class metrics, calibration records, paired uncertainty analysis, robustness perturbations, Grad-CAM checks, region-level SHAP records, and independent audit files.

The individual building blocks are established techniques. The research contribution is their specific, reproducible integration for this benchmark together with a controlled component-value and explanation-quality evaluation. The simulated circuit is not used to claim quantum speedup or hardware advantage.

## Verified study scope

The public release contains the exact recorded evidence used by the manuscript:

- 12 frozen model arms evaluated on the locked test manifest.
- Primary comparison: **B8 versus B2**; the remaining arms provide component and control evidence.
- 1,200 locked-test images per arm across the eight Kvasir v2 classes.
- Stored accuracy, macro-F1, per-class scores, confusion matrices, calibration, robustness, and explanation audits.
- Duplicate-aware split manifests and integrity records.
- A reproducibility notebook and executable verification commands.

The recorded verifier reproduces the stored metrics without requiring a GPU, fresh training, or access to test images beyond the included prediction records. The benchmark is image-level and does not provide patient or examination identifiers; therefore, the results support controlled benchmark evaluation rather than direct patient-level clinical deployment.

## Repository map

| Path | Contents |
|---|---|
| `qgraph_xai/` | Core data loaders, model components, graph operations, metrics, robustness, and explanation utilities |
| `data/phase3/` | Split manifests, duplicate-group decisions, inventory, quarantine, and integrity records |
| `results/raw/` | Recorded predictions and training/validation records |
| `results/derived/` | Frozen metrics and selected explanation cases |
| `results/audits/` | Independent explanation and consistency audits |
| `configs/` | Frozen protocol, selection, and SHAP-background configuration |
| `scripts/` | Named training, evaluation, split, freeze, explanation, and audit entry points |
| `tests/` | Model-component, metric, graph, quantum-repeatability, and recorded-artifact tests |
| `notebooks/` | Executable research companion for the locked evidence |
| `figures/` | Figure-generation source |
| `manuscript/` | LaTeX source and the figures used in the article |
| `literature/` | Bibliography and citation verification |
| `docs/` | Reproduction guide, result map, data/checkpoint notes, and archived phase reports |

## Quick verification

From the repository root:

```bash
python -m pip install -r requirements/requirements.lock.txt
python tools/verify_recorded_results.py
python -m unittest discover -s tests -p "test_*.py"
```

Expected behaviour is verification of all 12 arms followed by the component-contract test suite. These commands audit the recorded study; they do not silently retrain models or select a favourable test result.

## Reproduction workflow

Read [`docs/REPRODUCTION_GUIDE.md`](docs/REPRODUCTION_GUIDE.md) before running any experiment. The intended order is:

1. Obtain Kvasir v2 from the [official Simula Research Laboratory distribution](https://datasets.simula.no/kvasir/).
2. Rebuild or verify the duplicate-aware split in `data/phase3/`.
3. Install the pinned dependencies from `requirements/requirements.lock.txt`.
4. Run component and recorded-artifact tests.
5. Train only when checkpoints and the local dataset are available.
6. Freeze model selection from validation records before any locked-test evaluation.
7. Use the result map in [`docs/RESULTS_MAP.md`](docs/RESULTS_MAP.md) to trace manuscript tables and figures to their source files.

Build the manuscript with:

```bash
cd manuscript
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Data, checkpoints, and interpretation boundaries

Kvasir v2 images and trained checkpoints are not redistributed here. The dataset remains subject to its provider's terms, and the checkpoint collection is too large for a normal GitHub release. A complete retraining run therefore requires the official dataset and locally retained checkpoints. The included prediction records, metrics, audit files, source code, and manifests are sufficient for independent verification of the recorded study.

The four-qubit circuit is analytically simulated. Nothing in this repository establishes quantum advantage, clinical lesion localization, patient-level generalization, or prospective deployment performance.

## Citation and license

Use the metadata in [`CITATION.cff`](CITATION.cff) when citing the artifact. The software is released under the [MIT License](LICENSE). The manuscript, figures, and Kvasir v2 dataset remain subject to their respective publication and dataset terms.

## Integrity record

`RESULT_MANIFEST.sha256` contains SHA-256 digests for the tracked release files. After an intentional release change, stage the files and regenerate the manifest:

```bash
python tools/generate_integrity_manifest.py
git add RESULT_MANIFEST.sha256
```
