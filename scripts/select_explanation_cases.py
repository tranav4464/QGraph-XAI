"""Prespecified, class-stratified explanation cases from real saved predictions.

The test mode is gated on completed frozen metrics and reads predictions/manifest
metadata only. Image pixels are loaded later by the explanation workflow.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from build_duplicate_aware_split import CLASSES
from verify_data_split import verify


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_cases(predictions: list[dict[str, str]], manifest: list[dict[str, str]]) -> dict:
    """Choose median-confidence correct, confident error, and low-margin cases.

    Rules are applied independently within every true class. An error slot is
    explicitly empty when no error exists. No image or heatmap is inspected.
    """
    if len(predictions) != len(manifest) or [r["image_id"] for r in predictions] != [r["image_id"] for r in manifest]:
        raise ValueError("Prediction IDs/order do not match locked manifest")
    if len({row["image_id"] for row in predictions}) != len(predictions):
        raise ValueError("Duplicate prediction ID")
    by_class: dict[int, list[dict]] = {index: [] for index in range(len(CLASSES))}
    for prediction, source in zip(predictions, manifest):
        label = CLASSES.index(source["label"])
        if int(prediction["label"]) != label:
            raise ValueError(f"Prediction label does not match manifest: {source['image_id']}")
        probabilities = np.asarray([float(prediction[f"p{i}"]) for i in range(len(CLASSES))], dtype=np.float64)
        if not np.isfinite(probabilities).all() or np.any(probabilities < 0) or abs(float(probabilities.sum()) - 1) > 1e-4:
            raise ValueError(f"Invalid probabilities: {source['image_id']}")
        predicted = int(probabilities.argmax())
        if int(prediction["prediction"]) != predicted:
            raise ValueError(f"Predicted class disagrees with probabilities: {source['image_id']}")
        ordered = np.sort(probabilities)
        by_class[label].append({
            "image_id": source["image_id"], "true_class": label, "predicted_class": predicted,
            "confidence": float(ordered[-1]), "margin_top1_top2": float(ordered[-1] - ordered[-2]),
            "correct": predicted == label,
        })
    chosen: list[dict] = []
    coverage: list[dict] = []
    for class_index, members in by_class.items():
        if not members:
            raise ValueError(f"Missing class {class_index}")
        correct = [row for row in members if row["correct"]]
        errors = [row for row in members if not row["correct"]]
        used: set[str] = set()
        slots = {}
        if correct:
            median = float(np.median([row["confidence"] for row in correct]))
            slots["correct_median_confidence"] = min(correct, key=lambda row: (abs(row["confidence"] - median), row["image_id"]))
            used.add(slots["correct_median_confidence"]["image_id"])
        else:
            slots["correct_median_confidence"] = None
        if errors:
            slots["confident_error"] = min(errors, key=lambda row: (-row["confidence"], row["image_id"]))
            used.add(slots["confident_error"]["image_id"])
        else:
            slots["confident_error"] = None
        remaining = [row for row in members if row["image_id"] not in used]
        slots["uncertain_smallest_margin"] = min(remaining, key=lambda row: (row["margin_top1_top2"], row["image_id"])) if remaining else None
        for name, record in slots.items():
            if record is not None:
                chosen.append({"case_type": name, "class_name": CLASSES[class_index], **record})
        coverage.append({"class_name": CLASSES[class_index], "available": len(members),
                         "correct": len(correct), "errors": len(errors),
                         "filled_slots": [name for name, record in slots.items() if record is not None],
                         "empty_slots": [name for name, record in slots.items() if record is None]})
    if len({row["image_id"] for row in chosen}) != len(chosen):
        raise AssertionError("Selected explanation cases must be distinct")
    return {"selection_rule": {
        "stratification": "within each true class",
        "correct_median_confidence": "correct prediction closest to median top-class confidence among correct cases; tie by image ID",
        "confident_error": "incorrect prediction with highest wrong-class confidence; tie by image ID; empty if none",
        "uncertain_smallest_margin": "remaining case with smallest top-1 minus top-2 probability margin; tie by image ID",
        "overlap": "case slots are distinct within and across classes",
        "target_logit": "for each frozen B8 member, explain its final predicted-class logit; for ensemble-selected errors also explain the true-class logit and disclose member/ensemble disagreement",
    }, "coverage": coverage, "cases": chosen}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--prediction-csv", type=Path, help="Required for validation; test uses frozen B8 ensemble")
    parser.add_argument("--output", type=Path, help="Required for validation; test output is fixed")
    args = parser.parse_args()
    if args.split == "val":
        if args.prediction_csv is None or args.output is None:
            parser.error("Validation mode requires --prediction-csv and --output")
        prediction_path, output_path = args.prediction_csv, args.output
        freeze_sha = None
    else:
        if args.prediction_csv is not None or args.output is not None:
            parser.error("Test input/output paths are fixed by the frozen protocol")
        from evaluate_locked_test import OUT, preflight
        freeze, freeze_sha = preflight()
        metrics_path = Path("results/derived/locked_test_v1_metrics.json")
        if not metrics_path.exists():
            raise FileNotFoundError("Completed frozen test metrics required before explanation case selection")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics["pretest_freeze_sha256"] != freeze_sha or "B8" not in freeze["selected"]:
            raise ValueError("Test metrics do not match the current pretest freeze")
        prediction_path = OUT / "B8_ensemble_predictions.csv"
        if sha256(prediction_path) != metrics["arm_metrics"]["B8"]["ensemble_prediction_sha256"]:
            raise ValueError("B8 ensemble predictions changed after the locked evaluation")
        output_path = Path("results/derived/locked_test_v1_explanation_case_selection.json")
        if output_path.exists():
            raise FileExistsError("Explanation cases already selected for this locked evaluation")
    verify(Path("data/phase3"), lock=False)
    manifest_path = Path(f"data/phase3/{args.split}_manifest.csv")
    predictions = read_rows(prediction_path)
    manifest = read_rows(manifest_path)
    selected = select_cases(predictions, manifest)
    selected.update({"split": args.split, "prediction_csv": str(prediction_path),
                     "prediction_sha256": sha256(prediction_path),
                     "manifest_sha256": sha256(manifest_path),
                     "pretest_freeze_sha256": freeze_sha,
                     "scope": "deterministic case selection from saved real-image predictions; no image or heatmap inspection"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(json.dumps({"status": "selected", "split": args.split, "cases": len(selected["cases"]),
                      "empty_slots": sum(len(row["empty_slots"]) for row in selected["coverage"]),
                      "output": str(output_path)}, indent=2))


if __name__ == "__main__":
    main()


