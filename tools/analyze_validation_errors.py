"""Compare saved full-budget runs on the locked real-image validation set.

The analysis is diagnostic and must not be presented as a locked-test result.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from build_duplicate_aware_split import CLASSES
from qgraph_xai.metrics import classification_metrics


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = rows(Path("data/phase3/val_manifest.csv"))
    ids = [row["image_id"] for row in manifest]
    true = np.array([CLASSES.index(row["label"]) for row in manifest], dtype=np.int64)
    run_arrays = {}
    run_probabilities = {}
    results = {}
    for directory in args.runs:
        completion = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        if completion.get("status") != "complete":
            raise ValueError(f"Incomplete run: {directory}")
        saved = rows(directory / "selected_val_predictions.csv")
        if [row["image_id"] for row in saved] != ids or not np.array_equal(
            np.array([int(row["label"]) for row in saved]), true
        ):
            raise ValueError(f"Run predictions do not match locked validation manifest: {directory}")
        probability = np.array([[float(row[f"p{i}"]) for i in range(8)] for row in saved])
        if not np.isfinite(probability).all() or np.max(np.abs(probability.sum(axis=1) - 1)) > 1e-4:
            raise ValueError(f"Invalid probabilities: {directory}")
        predicted = probability.argmax(axis=1)
        metrics = classification_metrics(true.tolist(), predicted.tolist())
        if abs(metrics["macro_f1"] - completion["selected_macro_f1"]) > 1e-9:
            raise ValueError(f"Completion score disagrees with predictions: {directory}")
        confusion = np.asarray(metrics["confusion_matrix"])
        off_diagonal = sorted(
            ({"true": CLASSES[i], "predicted": CLASSES[j], "count": int(confusion[i, j])}
             for i in range(8) for j in range(8) if i != j and confusion[i, j] > 0),
            key=lambda entry: (-entry["count"], entry["true"], entry["predicted"]),
        )
        errors = np.flatnonzero(predicted != true)
        high_confidence_errors = sorted(errors.tolist(), key=lambda index: (-probability[index, predicted[index]], ids[index]))[:10]
        results[directory.name] = {
            "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "error_count": len(errors), "per_class_f1": dict(zip(CLASSES, metrics["per_class_f1"])),
            "largest_confusions": off_diagonal[:10],
            "highest_confidence_errors": [
                {"image_id": ids[index], "true": CLASSES[true[index]],
                 "predicted": CLASSES[predicted[index]],
                 "predicted_probability": float(probability[index, predicted[index]])}
                for index in high_confidence_errors
            ],
        }
        run_arrays[directory.name] = predicted
        run_probabilities[directory.name] = probability
    pairwise = []
    names = list(run_arrays)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1:]:
            first_error = run_arrays[left] != true
            second_error = run_arrays[right] != true
            mean_probability = (run_probabilities[left] + run_probabilities[right]) / 2
            mean_metrics = classification_metrics(true.tolist(), mean_probability.argmax(axis=1).tolist())
            pairwise.append({"first": left, "second": right,
                             "shared_errors": int(np.sum(first_error & second_error)),
                             "first_only_errors": int(np.sum(first_error & ~second_error)),
                             "second_only_errors": int(np.sum(~first_error & second_error)),
                             "prediction_disagreements": int(np.sum(run_arrays[left] != run_arrays[right])),
                             "exploratory_mean_probability_macro_f1": mean_metrics["macro_f1"],
                             "exploratory_mean_probability_errors": int(len(true) - np.trace(mean_metrics["confusion_matrix"]))})
    report = {"scope": "locked real-image validation outputs only; preliminary diagnostic, no test access",
              "image_count": len(ids), "runs": results, "pairwise": pairwise}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"runs": {name: {"macro_f1": value["macro_f1"],
                                    "error_count": value["error_count"],
                                    "top_confusions": value["largest_confusions"][:3]}
                               for name, value in results.items()}, "pairwise": pairwise}, indent=2))


if __name__ == "__main__":
    main()


