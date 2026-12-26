"""Audit completed-run metadata and per-image validation predictions.

This script reads only locked validation manifests and saved outputs from real
Kvasir runs. It does not load images, run a model, or inspect the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def audit_run(run_dir: Path, manifest: list[dict[str, str]], class_index: dict[str, int]) -> dict:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    complete = json.loads((run_dir / "complete.json").read_text(encoding="utf-8"))
    if complete["status"] != "complete" or complete["run_name"] != config["run_name"] != run_dir.name:
        raise AssertionError(f"Run identity/status mismatch: {run_dir}")
    if not (run_dir / "selected.pt").is_file():
        raise AssertionError(f"Missing selected checkpoint: {run_dir}")
    predictions = read_csv(run_dir / "selected_val_predictions.csv")
    expected_ids = [row["image_id"] for row in manifest]
    actual_ids = [row["image_id"] for row in predictions]
    if len(predictions) != 1200 or actual_ids != expected_ids or len(set(actual_ids)) != 1200:
        raise AssertionError(f"Validation IDs/order differ from locked manifest: {run_dir}")
    labels = np.array([int(row["label"]) for row in predictions], dtype=np.int64)
    expected_labels = np.array([class_index[row["label"]] for row in manifest], dtype=np.int64)
    if not np.array_equal(labels, expected_labels):
        raise AssertionError(f"Validation labels differ from locked manifest: {run_dir}")
    probabilities = np.array([[float(row[f"p{i}"]) for i in range(8)] for row in predictions])
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise AssertionError(f"Invalid probabilities: {run_dir}")
    max_sum_error = float(np.max(np.abs(probabilities.sum(axis=1) - 1.0)))
    if max_sum_error > 1e-5:
        raise AssertionError(f"Probability normalization failed ({max_sum_error}): {run_dir}")
    predicted = probabilities.argmax(axis=1)
    if not np.array_equal(predicted, np.array([int(row["prediction"]) for row in predictions])):
        raise AssertionError(f"Stored predictions differ from probabilities: {run_dir}")
    confusion = np.bincount(labels * 8 + predicted, minlength=64).reshape(8, 8)
    f1 = np.divide(2 * confusion.diagonal(), confusion.sum(axis=0) + confusion.sum(axis=1),
                   out=np.zeros(8, dtype=float), where=(confusion.sum(axis=0) + confusion.sum(axis=1)) > 0)
    macro_f1 = float(f1.mean())
    if not math.isclose(macro_f1, complete["selected_macro_f1"], abs_tol=1e-12):
        raise AssertionError(f"Selected macro-F1 differs from predictions: {run_dir}")
    epochs = [json.loads(line) for line in (run_dir / "epochs.jsonl").read_text(encoding="utf-8").splitlines()]
    chosen = max(epochs, key=lambda row: (row["validation"]["macro_f1"],
                                          -row["validation"]["cross_entropy"], -row["epoch"]))
    if not chosen["selected_improved"] or not math.isclose(chosen["validation"]["macro_f1"], macro_f1, abs_tol=1e-12):
        raise AssertionError(f"Selected epoch inconsistent with predictions: {run_dir}")
    if "selected_stage" in complete and (chosen["stage"], chosen["epoch"]) != (complete["selected_stage"], complete["selected_epoch"]):
        raise AssertionError(f"Selected epoch metadata inconsistent: {run_dir}")
    has_logits = all(f"z{i}" in predictions[0] for i in range(8))
    max_softmax_error = None
    if has_logits:
        logits = np.array([[float(row[f"z{i}"]) for i in range(8)] for row in predictions])
        if not np.isfinite(logits).all():
            raise AssertionError(f"Invalid logits: {run_dir}")
        exp_shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        from_logits = exp_shifted / exp_shifted.sum(axis=1, keepdims=True)
        max_softmax_error = float(np.max(np.abs(from_logits - probabilities)))
        if max_softmax_error > 1e-5:
            raise AssertionError(f"Logits do not reproduce probabilities: {run_dir}")
    return {"run": run_dir.name, "status": "pass", "validation_images": len(predictions),
            "selected_stage": chosen["stage"], "selected_epoch": chosen["epoch"],
            "macro_f1": macro_f1, "accuracy": float(np.trace(confusion) / len(predictions)),
            "max_probability_sum_error": max_sum_error, "has_raw_logits": has_logits,
            "max_softmax_error": max_softmax_error, "logged_seconds": complete["seconds"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("runs/completed_validation_audit.json"))
    args = parser.parse_args()
    manifest = read_csv(Path("data/phase3/val_manifest.csv"))
    class_index = {name: i for i, name in enumerate(sorted({row["label"] for row in manifest}))}
    completed = sorted(args.runs_root.glob("phase*/**/complete.json"))
    results = [audit_run(path.parent, manifest, class_index) for path in completed
               if not any(part.endswith("_pilots") for part in path.parts)]
    if not results:
        raise RuntimeError("No completed full-budget runs found")
    report = {"scope": "completed full-budget validation runs only; no test access", "runs": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


