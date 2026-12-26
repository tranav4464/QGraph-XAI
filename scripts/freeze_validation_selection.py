"""Freeze all arm/LR/seed choices from validation before locked-test access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from build_duplicate_aware_split import read_csv
from verify_data_split import verify
from qgraph_xai.data import CLASS_TO_INDEX
from qgraph_xai.evaluation import macro_f1_from_labels, paired_group_bootstrap
from run_training_matrix import ARMS, SEEDS, candidate_lrs_for_arm, run_dir


REQUIRED_ARMS = tuple(arm for arm in ARMS if arm != "A5")
COMPARATOR_ORDER = ("B7", "B6", "B4", "B5", "B3", "B1", "B2")
FROZEN_SOURCES = (
    "qgraph_xai/models.py", "qgraph_xai/data.py", "qgraph_xai/metrics.py",
    "qgraph_xai/evaluation.py", "qgraph_xai/robustness.py",
    "qgraph_xai/explain.py", "qgraph_xai/shap_regions.py", "qgraph_xai/explanation_checks.py",
    "scripts/select_explanation_cases.py", "scripts/generate_validation_explanations.py",
    "scripts/generate_locked_test_explanations.py", "scripts/audit_locked_test_explanations.py",
    "scripts/freeze_explanation_protocol.py", "configs/explanation_protocol.json",
    "configs/shap_background_train_ids.json",
    "scripts/train_baseline_matrix.py", "scripts/run_training_matrix.py", "scripts/evaluate_locked_test.py", "scripts/freeze_validation_selection.py",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_predictions(path: Path, ids: list[str], true: np.ndarray) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(ids) or [row["image_id"] for row in rows] != ids:
        raise ValueError(f"Prediction order/IDs differ from locked validation manifest: {path}")
    if not np.array_equal(np.asarray([int(row["label"]) for row in rows]), true):
        raise ValueError(f"Validation labels differ: {path}")
    probabilities = np.asarray([[float(row[f"p{i}"]) for i in range(8)] for row in rows], dtype=np.float64)
    if not np.isfinite(probabilities).all() or np.max(np.abs(probabilities.sum(axis=1) - 1)) > 1e-4:
        raise ValueError(f"Invalid probabilities: {path}")
    return probabilities


def ensemble_metrics(probabilities: np.ndarray, true: np.ndarray) -> dict:
    mean = probabilities.mean(axis=0)
    predicted = mean.argmax(axis=1)
    return {
        "macro_f1": macro_f1_from_labels(true, predicted),
        "accuracy": float(np.mean(predicted == true)),
        "cross_entropy": float(-np.log(np.clip(mean[np.arange(len(true)), true], 1e-12, 1)).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true", help="List missing runs without freezing anything")
    args = parser.parse_args()
    verify(Path("data/phase3"), lock=False)
    manifest = read_csv(Path("data/phase3/val_manifest.csv"))
    ids = [row["image_id"] for row in manifest]
    true = np.asarray([CLASS_TO_INDEX[row["label"]] for row in manifest], dtype=np.int64)
    groups = [row["group_id"] for row in manifest]
    current_lock_sha = sha256(Path("data/phase3/split_lock.json"))
    missing = []
    available = {}
    for arm in ARMS:
        for lr in candidate_lrs_for_arm(arm):
            seed_probabilities = []
            run_records = []
            for seed in SEEDS:
                directory = run_dir(arm, seed, lr)
                required = [directory / name for name in ("complete.json", "config.json", "selected.pt", "selected_val_predictions.csv")]
                if not all(path.exists() for path in required):
                    missing.append(str(directory))
                    continue
                config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
                complete = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
                if config["arm"] != arm or config["seed"] != seed or config["head_lr"] != lr or config.get("pilot") or complete.get("status") != "complete":
                    raise ValueError(f"Run metadata conflicts with frozen matrix: {directory}")
                if config["split_lock_sha256"] != current_lock_sha:
                    raise ValueError(f"Split lock changed: {directory}")
                probabilities = load_predictions(directory / "selected_val_predictions.csv", ids, true)
                predicted = probabilities.argmax(axis=1)
                measured = macro_f1_from_labels(true, predicted)
                if abs(measured - complete["selected_macro_f1"]) > 1e-9:
                    raise ValueError(f"Saved validation F1 conflicts with completion marker: {directory}")
                seed_probabilities.append(probabilities)
                run_records.append({
                    "seed": seed, "directory": str(directory),
                    "checkpoint_sha256": sha256(directory / "selected.pt"),
                    "config_sha256": sha256(directory / "config.json"),
                    "validation_predictions_sha256": sha256(directory / "selected_val_predictions.csv"),
                    "validation_macro_f1": measured,
                })
            if len(seed_probabilities) == len(SEEDS):
                probabilities = np.stack(seed_probabilities)
                available[(arm, lr)] = {"metrics": ensemble_metrics(probabilities, true), "probabilities": probabilities, "runs": run_records}
    required_missing = [name for name in missing if Path(name).name.split("_")[0] in REQUIRED_ARMS]
    if args.audit_only:
        print(json.dumps({"required_missing": len(required_missing), "optional_missing": len(missing) - len(required_missing), "complete_arm_lr_trials": len(available), "first_missing": missing[:10]}, indent=2))
        return
    if required_missing:
        raise RuntimeError(f"Cannot freeze: {len(required_missing)} required runs incomplete; first: {required_missing[:3]}")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Commit source and protocol changes before creating the pretest freeze")
    selected = {}
    for arm in REQUIRED_ARMS + (("A5",) if not any(Path(name).name.startswith("A5_") for name in missing) else ()):
        options = [(lr, available[(arm, lr)]) for lr in candidate_lrs_for_arm(arm)]
        lr, chosen = max(options, key=lambda pair: (pair[1]["metrics"]["macro_f1"], -pair[1]["metrics"]["cross_entropy"], -pair[0]))
        selected[arm] = {
            "head_lr": lr, "validation_ensemble": chosen["metrics"], "runs": chosen["runs"],
            "all_lr_validation": {str(rate): record["metrics"] for rate, record in options},
        }
    comparator = max(COMPARATOR_ORDER, key=lambda arm: (selected[arm]["validation_ensemble"]["macro_f1"], -selected[arm]["validation_ensemble"]["cross_entropy"], -COMPARATOR_ORDER.index(arm)))
    explanation_path = Path("configs/explanation_protocol.json")
    if not explanation_path.exists():
        raise RuntimeError("Trained B8 validation explanation protocol is required before the pretest freeze")
    explanation = json.loads(explanation_path.read_text(encoding="utf-8"))
    if explanation.get("status") != "trained_validation_mechanics_checked":
        raise ValueError("Trained explanation protocol lacks completed validation checks")
    evidence_path = Path(explanation["trained_validation_report"])
    if sha256(evidence_path) != explanation["trained_validation_report_sha256"]:
        raise ValueError("Trained explanation validation report changed")
    from freeze_explanation_protocol import inspect_report
    evidence = inspect_report(evidence_path)["report"]
    if evidence["run"] != explanation["trained_b8_run"]:
        raise ValueError("Explanation protocol and trained report identify different B8 runs")
    selected_b8_run = next((run for run in selected["B8"]["runs"] if Path(run["directory"]).name == explanation["trained_b8_run"]), None)
    if selected_b8_run is None or selected_b8_run["checkpoint_sha256"] != explanation["b8_checkpoint_sha256"] or selected_b8_run["validation_predictions_sha256"] != explanation["b8_validation_predictions_sha256"]:
        raise ValueError("Explanation evidence does not belong to a selected B8 checkpoint")
    if explanation["validation_manifest_sha256"] != sha256(Path("data/phase3/val_manifest.csv")) or explanation["shap_background_sha256"] != sha256(Path("configs/shap_background_train_ids.json")):
        raise ValueError("Explanation data/reference lock changed")
    if explanation["reference_count"] != 10 or explanation["shap_model_evaluations_per_run"] != 500 * explanation["paths_per_reference"]:
        raise ValueError("Explanation reference/path budget is inconsistent")
    b8 = available[("B8", selected["B8"]["head_lr"])]["probabilities"].mean(axis=0).argmax(axis=1)
    control = available[(comparator, selected[comparator]["head_lr"])]["probabilities"].mean(axis=0).argmax(axis=1)
    precision = paired_group_bootstrap(true, b8, control, groups, repeats=10_000)
    interval_width = precision["confidence_interval_95_percentile"][1] - precision["confidence_interval_95_percentile"][0]
    freeze = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "validation-only selection; no test image or test prediction used",
        "split_lock_sha256": current_lock_sha,
        "validation_manifest_sha256": sha256(Path("data/phase3/val_manifest.csv")),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {name: sha256(Path(name)) for name in FROZEN_SOURCES},
        "explanation_protocol_sha256": sha256(explanation_path),
        "selected": selected,
        "phase7_common_lr_selection_sha256": sha256(Path("results/raw/phase7_common_lr_selection.json")),
        "primary_comparator": comparator,
        "primary_margin_absolute_macro_f1": 0.02,
        "planning_rule": "If validation paired-group 95% interval width exceeds 0.04, label the later primary test contrast exploratory for limited precision; this does not change the margin or comparator",
        "validation_precision_diagnostic": precision,
        "primary_precision_status": "exploratory" if interval_width > 0.04 else "adequate_planning_precision",
        "test_evaluation_rule": "One time for all frozen arms, ensemble three seed probabilities per arm; no test-based re-selection",
    }
    out = Path("configs/pretest_evaluation_freeze.json")
    if out.exists():
        raise FileExistsError(f"Pretest freeze already exists: {out}")
    out.write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(json.dumps({"status": "frozen", "primary_comparator": comparator, "selected_arms": list(selected), "primary_precision_status": freeze["primary_precision_status"], "path": str(out)}, indent=2))


if __name__ == "__main__":
    main()


