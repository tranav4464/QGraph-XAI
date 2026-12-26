"""One frozen, resumable locked-test evaluation of all preregistered arms."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from build_duplicate_aware_split import CLASSES, sha256_file
from verify_data_split import verify
from qgraph_xai.data import CLASS_TO_INDEX, KvasirZipDataset
from qgraph_xai.evaluation import paired_group_bootstrap
from qgraph_xai.metrics import classification_metrics
from qgraph_xai.models import QGraphModel
from qgraph_xai.robustness import EDIT_NAMES
from train_baseline_matrix import evaluate, save_predictions


FREEZE = Path("configs/pretest_evaluation_freeze.json")
OUT = Path("results/raw/locked_test_v1")
DERIVED = Path("results/derived")
REQUIRED = {"B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "A1", "A2", "A3"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path, expected_ids: list[str], expected_labels: list[int]) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [row["image_id"] for row in rows] != expected_ids:
        raise ValueError(f"IDs or order differ from locked test manifest: {path}")
    if [int(row["label"]) for row in rows] != expected_labels:
        raise ValueError(f"Labels differ from locked test manifest: {path}")
    probability = np.asarray([[float(row[f"p{i}"]) for i in range(8)] for row in rows])
    if not np.isfinite(probability).all() or np.any(probability < 0) or np.max(np.abs(probability.sum(axis=1) - 1)) > 1e-4:
        raise ValueError(f"Invalid probabilities: {path}")
    if not all(f"z{i}" in rows[0] for i in range(8)):
        raise ValueError(f"Missing raw logits: {path}")
    logits = np.asarray([[float(row[f"z{i}"]) for i in range(8)] for row in rows])
    if not np.isfinite(logits).all():
        raise ValueError(f"Invalid logits: {path}")
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    from_logits = shifted / shifted.sum(axis=1, keepdims=True)
    if np.max(np.abs(from_logits - probability)) > 1e-4:
        raise ValueError(f"Logits and probabilities disagree: {path}")
    if not np.array_equal(probability.argmax(axis=1), np.asarray([int(row["prediction"]) for row in rows])):
        raise ValueError(f"Stored predicted labels disagree: {path}")
    return rows


def expected_calibration_error(probabilities: np.ndarray, true: np.ndarray) -> float:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == true
    ece = 0.0
    for low, high in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence >= low) & (confidence < high if high < 1 else confidence <= high)
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    return ece


def preflight() -> tuple[dict, str]:
    if not FREEZE.exists():
        raise FileNotFoundError("Validation selection must be frozen before test evaluation")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if not REQUIRED.issubset(freeze["selected"]):
        raise ValueError("Required arms missing from pretest freeze")
    if freeze["primary_comparator"] not in {f"B{i}" for i in range(1, 8)}:
        raise ValueError("Primary comparator is not a frozen nonquantum arm")
    verify(Path("data/phase3"), lock=False)
    if digest(Path("data/phase3/split_lock.json")) != freeze["split_lock_sha256"]:
        raise ValueError("Split lock changed after freeze")
    if freeze["source_sha256"] != {name: digest(Path(name)) for name in freeze["source_sha256"]}:
        raise ValueError("Source code changed after pretest freeze")
    lock = json.loads(Path("data/phase3/split_lock.json").read_text(encoding="utf-8"))
    if sha256_file(Path("data/raw/kvasir-dataset-v2.zip")) != lock["archive_sha256"]:
        raise ValueError("Official archive hash changed")
    for arm, selection in freeze["selected"].items():
        for run in selection["runs"]:
            directory = Path(run["directory"])
            for name, filename in (("checkpoint_sha256", "selected.pt"), ("config_sha256", "config.json"), ("validation_predictions_sha256", "selected_val_predictions.csv")):
                if digest(directory / filename) != run[name]:
                    raise ValueError(f"Frozen run artifact changed: {directory / filename}")
    return freeze, digest(FREEZE)


def main() -> None:
    freeze, freeze_sha = preflight()
    started_path = DERIVED / "locked_test_v1_started.json"
    metrics_path = DERIVED / "locked_test_v1_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("Locked-test metrics already exist; no adaptive rerun")
    OUT.mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)
    if started_path.exists():
        started = json.loads(started_path.read_text(encoding="utf-8"))
        if started["pretest_freeze_sha256"] != freeze_sha:
            raise ValueError("Existing locked-test run used a different freeze")
    else:
        with started_path.open("x", encoding="utf-8") as handle:
            json.dump({"pretest_freeze_sha256": freeze_sha, "started_utc": datetime.now(timezone.utc).isoformat(), "scope": "same frozen checkpoints can resume after technical interruption; no test-based selection"}, handle, indent=2)
    dataset = KvasirZipDataset("test", check_lock=False)
    expected_ids = [row["image_id"] for row in dataset.rows]
    expected_labels = [CLASS_TO_INDEX[row["label"]] for row in dataset.rows]
    true = np.asarray(expected_labels, dtype=np.int64)
    group_ids = [row["group_id"] for row in dataset.rows]
    loaders = {"original": DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)}
    for edit in EDIT_NAMES:
        edited = KvasirZipDataset("test", check_lock=False, image_edit=edit)
        if [row["image_id"] for row in edited.rows] != expected_ids:
            raise ValueError(f"Edited dataset order changed: {edit}")
        loaders[edit] = DataLoader(edited, batch_size=4, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prediction_dir = OUT / "seed_predictions"
    prediction_dir.mkdir(exist_ok=True)
    all_probabilities = {}
    edited_probabilities = {edit: {} for edit in EDIT_NAMES}
    per_seed_metrics = {}
    for arm, selection in freeze["selected"].items():
        seed_probabilities = []
        seed_results = []
        edited_seed_probabilities = {edit: [] for edit in EDIT_NAMES}
        for run in selection["runs"]:
            seed = run["seed"]
            paths = {condition: prediction_dir / (f"{arm}_seed{seed}.csv" if condition == "original" else f"{arm}_seed{seed}_{condition}.csv")
                     for condition in loaders}
            missing = [condition for condition, path in paths.items() if not path.exists()]
            if missing:
                model = QGraphModel(arm, pretrained=False).to(device)
                model.load_state_dict(torch.load(Path(run["directory"]) / "selected.pt", map_location=device, weights_only=True))
                for condition in missing:
                    _, rows = evaluate(model, loaders[condition], device, amp=device.type == "cuda")
                    if [row["image_id"] for row in rows] != expected_ids:
                        raise ValueError(f"Inference order changed: {condition}")
                    temporary = paths[condition].with_suffix(".tmp")
                    save_predictions(temporary, rows)
                    os.replace(temporary, paths[condition])
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            rows = read_rows(paths["original"], expected_ids, expected_labels)
            probability = np.asarray([[float(row[f"p{i}"]) for i in range(8)] for row in rows], dtype=np.float64)
            seed_probabilities.append(probability)
            seed_results.append({"seed": seed, "prediction_sha256": digest(paths["original"]), **classification_metrics(expected_labels, probability.argmax(axis=1).tolist())})
            for edit in EDIT_NAMES:
                edit_rows = read_rows(paths[edit], expected_ids, expected_labels)
                edited_seed_probabilities[edit].append(np.asarray([[float(row[f"p{i}"]) for i in range(8)] for row in edit_rows], dtype=np.float64))
            print(f"Frozen original and six edited predictions ready: {arm} seed {seed}", flush=True)
        all_probabilities[arm] = np.stack(seed_probabilities).mean(axis=0)
        for edit in EDIT_NAMES:
            edited_probabilities[edit][arm] = np.stack(edited_seed_probabilities[edit]).mean(axis=0)
        per_seed_metrics[arm] = seed_results
    arm_metrics = {}
    ensemble_predictions = {}
    for arm, probabilities in all_probabilities.items():
        predicted = probabilities.argmax(axis=1)
        ensemble_predictions[arm] = predicted
        metrics = classification_metrics(expected_labels, predicted.tolist())
        metrics["cross_entropy"] = float(-np.log(np.clip(probabilities[np.arange(len(true)), true], 1e-12, 1)).mean())
        metrics["ece_10_bins"] = expected_calibration_error(probabilities, true)
        metrics["per_seed"] = per_seed_metrics[arm]
        arm_metrics[arm] = metrics
        ensemble_path = OUT / f"{arm}_ensemble_predictions.csv"
        with ensemble_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_id", "label", "prediction", *[f"p{i}" for i in range(8)]])
            for image_id, label, prediction, probability in zip(expected_ids, expected_labels, predicted, probabilities):
                writer.writerow([image_id, label, int(prediction), *probability.tolist()])
        metrics["ensemble_prediction_sha256"] = digest(ensemble_path)
    comparator = freeze["primary_comparator"]
    spatial_control = max(("B4", "B5"), key=lambda arm: (freeze["selected"][arm]["validation_ensemble"]["macro_f1"], -freeze["selected"][arm]["validation_ensemble"]["cross_entropy"]))
    contrasts = {
        "primary_B8_minus_validation_selected_nonquantum": ("B8", comparator),
        "graph_B6_minus_validation_selected_spatial_control": ("B6", spatial_control),
        "quantum_B8_minus_B7": ("B8", "B7"),
        "edges_B8_minus_A1": ("B8", "A1"),
        "entanglement_B8_minus_A2": ("B8", "A2"),
        "depth_B8_minus_A3": ("B8", "A3"),
    }
    if "A5" in all_probabilities:
        contrasts["quantum_B8_minus_equal_parameter_sine"] = ("B8", "A5")
    paired = {name: {"first_arm": first, "second_arm": second, **paired_group_bootstrap(true, ensemble_predictions[first], ensemble_predictions[second], group_ids)} for name, (first, second) in contrasts.items()}
    robustness = {}
    for edit, by_arm in edited_probabilities.items():
        arm_results = {}
        for arm, probabilities in by_arm.items():
            predicted = probabilities.argmax(axis=1)
            metrics = classification_metrics(expected_labels, predicted.tolist())
            metrics["cross_entropy"] = float(-np.log(np.clip(probabilities[np.arange(len(true)), true], 1e-12, 1)).mean())
            metrics["ece_10_bins"] = expected_calibration_error(probabilities, true)
            metrics["delta_macro_f1_from_original"] = metrics["macro_f1"] - arm_metrics[arm]["macro_f1"]
            metrics["delta_accuracy_from_original"] = metrics["accuracy"] - arm_metrics[arm]["accuracy"]
            path = OUT / f"{arm}_{edit}_ensemble_predictions.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["image_id", "label", "prediction", *[f"p{i}" for i in range(8)]])
                for image_id, label, prediction, probability in zip(expected_ids, expected_labels, predicted, probabilities):
                    writer.writerow([image_id, label, int(prediction), *probability.tolist()])
            metrics["ensemble_prediction_sha256"] = digest(path)
            arm_results[arm] = metrics
        robustness[edit] = arm_results
    robust_paired = {}
    for arm in ("B8", comparator):
        original_pred = ensemble_predictions[arm]
        for edit in EDIT_NAMES:
            robust_paired[f"{arm}_original_minus_{edit}"] = paired_group_bootstrap(
                true, original_pred, edited_probabilities[edit][arm].argmax(axis=1), group_ids)
        robust_paired[f"{arm}_overlay_mask_minus_equal_area_mask"] = paired_group_bootstrap(
            true, edited_probabilities["overlay_mask"][arm].argmax(axis=1),
            edited_probabilities["equal_area_mask"][arm].argmax(axis=1), group_ids)
    for edit in EDIT_NAMES:
        robust_paired[f"{edit}_B8_minus_{comparator}"] = paired_group_bootstrap(
            true, edited_probabilities[edit]["B8"].argmax(axis=1),
            edited_probabilities[edit][comparator].argmax(axis=1), group_ids)
    result = {
        "pretest_freeze_sha256": freeze_sha,
        "scope": "one frozen eight-class Kvasir v2 locked-test evaluation; no post-test model choice",
        "image_count": len(expected_ids), "classes": list(CLASSES),
        "primary_margin_absolute_macro_f1": freeze["primary_margin_absolute_macro_f1"],
        "primary_comparator": comparator,
        "arm_metrics": arm_metrics, "paired_contrasts": paired,
        "robustness_protocol": {"edits": list(EDIT_NAMES), "scope": "same frozen models, real Kvasir test images edited before the common centre crop; no test-based selection"},
        "robustness_arm_metrics": robustness, "robustness_paired_contrasts": robust_paired,
    }
    temporary = OUT / "metrics.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(temporary, metrics_path)
    print("Locked-test metrics complete for all frozen arms; see results/derived/locked_test_v1_metrics.json", flush=True)


if __name__ == "__main__":
    main()


