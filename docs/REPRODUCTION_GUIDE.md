# Reproduction guide

This guide separates the quick audit of the recorded study from a complete retraining run. The two workflows answer different questions and should not be conflated.

## 1. Fast recorded-result audit

From the repository root:

```text
python -m artifact.tools.verify_recorded_results
python -m unittest discover -s artifact/tests -p "test_*.py"
```

The audit uses the included manifests, prediction records, confusion matrices and metric files. It does not require Kvasir v2 images, trained checkpoints or a GPU.

## 2. Environment for retraining

Create a clean Python 3.10 environment and install the pinned dependencies:

```text
cd artifact
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.lock.txt
```

Download Kvasir v2 from the official Simula Research Laboratory distribution. The images are not redistributed in this repository. Configure the local archive path and manifest paths before running any training command.

## 3. Data-integrity checks

Run the split verifier before training:

```text
python verify_data_split.py --help
```

The locked manifests, duplicate audit, class counts and split hashes are under `artifact/data/phase3/`. The public archive does not provide patient or examination identifiers; therefore, duplicate-group control must not be described as patient-level independence.

## 4. Recorded evaluation

The frozen locked-test records are under `artifact/results/raw/locked_test_v1/`. Run the independent verifier first. A full inference rerun requires the trained checkpoints, which are intentionally not included in the repository.

## 5. Manuscript and figures

Build the manuscript from `manuscript/` with `latexmk -pdf main.tex`. Figure-generation scripts and the figure assets used by the manuscript are kept under `artifact/figures/` and `manuscript/`.

## 6. Integrity record

`RESULT_MANIFEST.sha256` records SHA-256 digests for tracked Git content. Regenerate it only after staging the intended release changes:

```text
python -m artifact.tools.generate_integrity_manifest
```

Do not edit recorded result files while preparing a manuscript revision. If a result changes, rerun the relevant audit and regenerate the manifest.
