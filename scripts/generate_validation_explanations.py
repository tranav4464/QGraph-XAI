"""Trained B8 attribution stability/sanity screen on real validation images.

This script cannot load test images. It is run after a full-budget B8 checkpoint
exists and before explanation budgets or test use are frozen.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from verify_data_split import verify
from qgraph_xai.data import KvasirZipDataset, image_transform
from qgraph_xai.explain import final_logit_grad_cam
from qgraph_xai.explanation_checks import deletion_check, rank_stability, region_means, stable_rank
from qgraph_xai.models import QGraphModel
from qgraph_xai.shap_regions import permutation_shap_regions
from select_explanation_cases import select_cases


CASE_TYPES = ("correct_median_confidence", "confident_error", "uncertain_smallest_margin")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reset_downstream(model: QGraphModel) -> None:
    """Randomize the learned fusion/graph/circuit/classifier, preserving CNNs."""
    torch.manual_seed(20261105)
    for name in ("b3_project", "resnet_project", "fuse", "gcn", "to_angles", "classifier"):
        module = getattr(model, name)
        for child in module.modules():
            if hasattr(child, "reset_parameters"):
                child.reset_parameters()
    with torch.no_grad():
        model.quantum.angles.uniform_(-0.1, 0.1)


def fixed_pilot_cases(cases: list[dict]) -> list[dict]:
    """One of each case type from classes 0, 1, 2; scan forward if empty."""
    chosen = []
    for start_class, case_type in enumerate(CASE_TYPES):
        eligible = [case for case in cases if case["case_type"] == case_type and case["true_class"] >= start_class]
        if not eligible:
            eligible = [case for case in cases if case["case_type"] == case_type]
        if eligible:
            chosen.append(eligible[0])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-count", type=int, default=10)
    parser.add_argument("--paths-per-reference", type=int, default=4)
    parser.add_argument("--all-cases", action="store_true", help="Use all deterministic per-class cases, not only the 3-case budget pilot")
    parser.add_argument("--audit-only", action="store_true", help="Verify real validation IDs, B8 run and reference set without loading image pixels")
    args = parser.parse_args()
    if Path("configs/pretest_evaluation_freeze.json").exists():
        raise RuntimeError("Trained validation explanation development is closed after pretest freeze")
    if not 1 <= args.reference_count <= 10 or not 1 <= args.paths_per_reference <= 20:
        parser.error("Reference count must be 1..10 and paths per reference 1..20")
    verify(Path("data/phase3"), lock=False)
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    complete = json.loads((args.run_dir / "complete.json").read_text(encoding="utf-8"))
    if config["arm"] != "B8" or config.get("pilot") or complete.get("status") != "complete" or config["run_name"] != args.run_dir.name:
        raise ValueError("Use only a completed full-budget B8 run")
    manifest_path = Path("data/phase3/val_manifest.csv")
    prediction_path = args.run_dir / "selected_val_predictions.csv"
    manifest = csv_rows(manifest_path)
    predictions = csv_rows(prediction_path)
    selected = select_cases(predictions, manifest)
    cases = selected["cases"] if args.all_cases else fixed_pilot_cases(selected["cases"])
    background_path = Path("configs/shap_background_train_ids.json")
    background = json.loads(background_path.read_text(encoding="utf-8"))
    train_manifest_path = Path("data/phase3/train_manifest.csv")
    if background["train_manifest_sha256"] != digest(train_manifest_path):
        raise ValueError("Frozen real-training SHAP reference manifest changed")
    reference_records = background["images"][:args.reference_count]
    train_lookup = {row["image_id"]: row for row in csv_rows(train_manifest_path)}
    if any(record["image_id"] not in train_lookup or record["sha256"] != train_lookup[record["image_id"]]["sha256"] for record in reference_records):
        raise ValueError("SHAP reference IDs/hashes differ from locked training manifest")
    budget = args.reference_count * args.paths_per_reference * 50
    if args.audit_only:
        print(json.dumps({"status": "pass", "scope": "saved real-validation predictions and real-training reference metadata only",
                          "run": args.run_dir.name, "selected_cases": cases,
                          "references": [record["image_id"] for record in reference_records],
                          "complete_model_evaluations_per_shap_run": budget}, indent=2))
        return
    out = Path("results/audits/phase8_trained_validation_explanations") / args.run_dir.name / f"refs{args.reference_count}_paths{args.paths_per_reference}_{'all' if args.all_cases else 'pilot'}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "report.json").exists():
        raise FileExistsError("Existing trained-validation explanation report must be reviewed before rerun")
    train = KvasirZipDataset("train", check_lock=False)
    train.transform = image_transform("val")
    val = KvasirZipDataset("val", check_lock=False)
    train_positions = {row["image_id"]: index for index, row in enumerate(train.rows)}
    val_positions = {row["image_id"]: index for index, row in enumerate(val.rows)}
    references = [train[train_positions[record["image_id"]]][0] for record in reference_records]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    checkpoint = torch.load(args.run_dir / "selected.pt", map_location=device, weights_only=True)
    model = QGraphModel("B8", pretrained=False).to(device).eval()
    model.load_state_dict(checkpoint)
    randomized = QGraphModel("B8", pretrained=False).to(device).eval()
    randomized.load_state_dict(checkpoint)
    reset_downstream(randomized)
    results = []
    for case in cases:
        query, label, image_id = val[val_positions[case["image_id"]]]
        if image_id != case["image_id"] or label != case["true_class"]:
            raise ValueError("Selected explanation case disagrees with locked validation data")
        target = case["predicted_class"]
        logits, cams = final_logit_grad_cam(model, query.unsqueeze(0).to(device), target)
        _, random_cams = final_logit_grad_cam(randomized, query.unsqueeze(0).to(device), target)
        cam_checks = {}
        for backbone, cam in cams.items():
            scores = region_means(cam)
            random_scores = region_means(random_cams[backbone])
            cam_checks[backbone] = {
                "regions_7x7": scores.reshape(7, 7).tolist(),
                "head_randomization": rank_stability(scores, random_scores),
                "deletion": deletion_check(model, query, references, target_class=target, ranked=stable_rank(scores)),
            }
        shap_first = permutation_shap_regions(model, query, references, target_class=target,
                                               seed=20261103, paths_per_reference=args.paths_per_reference,
                                               max_model_evals=budget)
        shap_second = permutation_shap_regions(model, query, references, target_class=target,
                                                seed=20261104, paths_per_reference=args.paths_per_reference,
                                                max_model_evals=budget)
        shap_values = np.asarray(shap_first["values_7x7"], dtype=float).reshape(49)
        shap_check = {"first": shap_first, "second": shap_second,
                      "order_stability": rank_stability(shap_values, np.asarray(shap_second["values_7x7"]).reshape(49)),
                      "deletion": deletion_check(model, query, references, target_class=target,
                                                 ranked=stable_rank(shap_values))}
        result = {"case": case, "checkpoint_predicted_class": int(logits.argmax(dim=1).item()),
                  "target_class": target, "grad_cam": cam_checks, "shap": shap_check}
        results.append(result)
        temporary = out / f"{image_id}.tmp"
        temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
        os.replace(temporary, out / f"{image_id}.json")
        print(f"Trained validation explanations ready: {case['case_type']} {image_id}", flush=True)
    report = {"status": "complete", "scope": "real locked validation queries and real training references; trained B8; no test access",
              "run": args.run_dir.name, "checkpoint_sha256": digest(args.run_dir / "selected.pt"),
              "validation_predictions_sha256": digest(prediction_path), "validation_manifest_sha256": digest(manifest_path),
              "shap_background_sha256": digest(background_path), "reference_ids": [record["image_id"] for record in reference_records],
              "paths_per_reference": args.paths_per_reference, "shap_model_evaluations_per_run": budget,
              "case_rule": selected["selection_rule"], "cases": results,
              "interpretation_limit": "Attribution/perturbation metrics are model-behavior checks, not lesion or clinical validation"}
    temporary = out / "report.tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, out / "report.json")
    print(json.dumps({"status": "complete", "cases": len(results), "report": str(out / "report.json")}, indent=2))


if __name__ == "__main__":
    main()


