"""Resumable, frozen B8 member explanations on prespecified real test cases.

This entry point refuses to load a test image until the pretest freeze, the
one-time locked metrics, the deterministic case selection, and the trained
validation explanation protocol all pass their hash/integrity gates.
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

from evaluate_locked_test import DERIVED, OUT as TEST_OUT, preflight, read_rows
from build_duplicate_aware_split import CLASSES
from qgraph_xai.data import KvasirZipDataset, image_transform
from qgraph_xai.explain import final_logit_grad_cam
from qgraph_xai.explanation_checks import deletion_check, rank_stability, region_means, stable_rank
from qgraph_xai.models import QGraphModel
from qgraph_xai.shap_regions import permutation_shap_regions
from generate_validation_explanations import reset_downstream
from select_explanation_cases import select_cases


OUT = Path("results/audits/locked_test_v1_explanations")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def preflight_explanations() -> tuple[dict, dict, dict, dict, dict]:
    freeze, freeze_sha = preflight()
    if freeze.get("inference_rule", "original") != "original":
        raise RuntimeError("Final explanations must be adapted to the frozen non-original inference rule before test access")
    metrics_path = DERIVED / "locked_test_v1_metrics.json"
    selection_path = DERIVED / "locked_test_v1_explanation_case_selection.json"
    if not metrics_path.exists() or not selection_path.exists():
        raise FileNotFoundError("Completed locked metrics and deterministic explanation case selection are required")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if metrics["pretest_freeze_sha256"] != freeze_sha or selection["pretest_freeze_sha256"] != freeze_sha:
        raise ValueError("Locked metrics/cases do not match pretest freeze")
    ensemble_path = TEST_OUT / "B8_ensemble_predictions.csv"
    manifest_path = Path("data/phase3/test_manifest.csv")
    if digest(ensemble_path) != metrics["arm_metrics"]["B8"]["ensemble_prediction_sha256"]:
        raise ValueError("Frozen B8 ensemble predictions changed")
    if selection["prediction_sha256"] != digest(ensemble_path) or selection["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Explanation cases differ from frozen ensemble predictions or manifest")
    if selection["split"] != "test" or Path(selection["prediction_csv"]).name != ensemble_path.name:
        raise ValueError("Explanation cases were not selected from the frozen test B8 ensemble")
    manifest = csv_rows(manifest_path)
    if metrics["image_count"] != len(manifest):
        raise ValueError("Locked metric image count differs from test manifest")
    frozen_member_hashes = {row["seed"]: row["prediction_sha256"] for row in metrics["arm_metrics"]["B8"]["per_seed"]}
    for run in freeze["selected"]["B8"]["runs"]:
        seed = run["seed"]
        member_path = TEST_OUT / "seed_predictions" / f"B8_seed{seed}.csv"
        if digest(member_path) != frozen_member_hashes[seed]:
            raise ValueError(f"Frozen B8 member prediction changed: seed {seed}")
    ensemble_rows = csv_rows(ensemble_path)
    expected_cases = select_cases(ensemble_rows, manifest)
    if selection["cases"] != expected_cases["cases"] or selection["selection_rule"] != expected_cases["selection_rule"]:
        raise ValueError("Saved explanation cases differ from the deterministic selection rule")
    if len(selection["cases"]) < 16 or {case["case_type"] for case in selection["cases"]} != {
        "correct_median_confidence", "confident_error", "uncertain_smallest_margin"
    }:
        raise ValueError("Explanation case coverage is incomplete")
    protocol_path = Path("configs/explanation_protocol.json")
    if digest(protocol_path) != freeze["explanation_protocol_sha256"]:
        raise ValueError("Trained-validation explanation protocol changed after freeze")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["status"] != "trained_validation_mechanics_checked" or protocol["final_case_rule"] != selection["selection_rule"]:
        raise ValueError("Explanation case rule was not frozen from trained validation")
    background_path = Path("configs/shap_background_train_ids.json")
    background = json.loads(background_path.read_text(encoding="utf-8"))
    train_manifest_path = Path("data/phase3/train_manifest.csv")
    if protocol["shap_background_sha256"] != digest(background_path) or background["train_manifest_sha256"] != digest(train_manifest_path):
        raise ValueError("Fixed real-training SHAP background changed")
    if protocol["reference_ids"] != [row["image_id"] for row in background["images"]] or protocol["reference_count"] != 10:
        raise ValueError("Final SHAP references differ from the trained-validation protocol")
    if protocol["shap_model_evaluations_per_run"] != 500 * protocol["paths_per_reference"] or len(protocol["shap_order_seeds"]) != 2:
        raise ValueError("Frozen SHAP query budget or order seeds are invalid")
    if len(freeze["selected"]["B8"]["runs"]) != 3:
        raise ValueError("Frozen B8 explanation requires three selected seed models")
    identity = {
        "pretest_freeze_sha256": freeze_sha,
        "locked_metrics_sha256": digest(metrics_path),
        "case_selection_sha256": digest(selection_path),
        "test_manifest_sha256": digest(manifest_path),
        "explanation_protocol_sha256": digest(protocol_path),
        "shap_background_sha256": digest(background_path),
        "selected_b8_runs": freeze["selected"]["B8"]["runs"],
        "scope": "real locked test cases selected by frozen rule; B8 members; no case or method selection from heatmaps",
    }
    return freeze, metrics, selection, protocol, identity


def explain_target(model: QGraphModel, randomized: QGraphModel, query: torch.Tensor,
                   references: list[torch.Tensor], *, target: int, protocol: dict) -> dict:
    device = next(model.parameters()).device
    logits, cams = final_logit_grad_cam(model, query.unsqueeze(0).to(device), target)
    _, randomized_cams = final_logit_grad_cam(randomized, query.unsqueeze(0).to(device), target)
    cam_checks = {}
    for backbone, cam in cams.items():
        scores = region_means(cam)
        randomized_scores = region_means(randomized_cams[backbone])
        cam_checks[backbone] = {
            "regions_7x7": scores.reshape(7, 7).tolist(),
            "randomized_head_regions_7x7": randomized_scores.reshape(7, 7).tolist(),
            "head_randomization": rank_stability(scores, randomized_scores),
            "deletion": deletion_check(model, query, references, target_class=target, ranked=stable_rank(scores)),
        }
    budget = protocol["shap_model_evaluations_per_run"]
    paths = protocol["paths_per_reference"]
    seeds = protocol["shap_order_seeds"]
    shap_runs = [permutation_shap_regions(model, query, references, target_class=target,
                                          seed=seed, paths_per_reference=paths, max_model_evals=budget)
                 for seed in seeds]
    values = [np.asarray(run["values_7x7"], dtype=float).reshape(49) for run in shap_runs]
    shap_check = {
        "first": shap_runs[0], "second": shap_runs[1],
        "order_stability": rank_stability(values[0], values[1]),
        "deletion": deletion_check(model, query, references, target_class=target,
                                   ranked=stable_rank(values[0])),
    }
    return {"target_class": target, "fp32_model_predicted_class": int(logits.argmax(dim=1).item()),
            "fp32_target_logit": float(logits[0, target].item()),
            "grad_cam": cam_checks, "shap": shap_check}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true", help="Check frozen metadata without opening test image pixels")
    args = parser.parse_args()
    freeze, metrics, selection, protocol, identity = preflight_explanations()
    if args.audit_only:
        print(json.dumps({"status": "pass", "cases": len(selection["cases"]),
                          "b8_seeds": [run["seed"] for run in freeze["selected"]["B8"]["runs"]],
                          "shap_model_evaluations_per_target_order": protocol["shap_model_evaluations_per_run"],
                          "scope": "frozen metadata and saved predictions only; no test image pixels"}, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Final exhaustive explanation run requires the validated CUDA environment")
    OUT.mkdir(parents=True, exist_ok=True)
    identity_path = OUT / "started.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Existing explanation run used another freeze, case set or checkpoint")
    else:
        with identity_path.open("x", encoding="utf-8") as handle:
            json.dump(identity, handle, indent=2)
    report_path = OUT / "report.json"
    if report_path.exists():
        raise FileExistsError("Final explanation report already exists; do not adaptively rerun")
    background = json.loads(Path("configs/shap_background_train_ids.json").read_text(encoding="utf-8"))
    train_rows = csv_rows(Path("data/phase3/train_manifest.csv"))
    train_lookup = {row["image_id"]: row for row in train_rows}
    for reference in background["images"]:
        source = train_lookup[reference["image_id"]]
        if source["sha256"] != reference["sha256"] or source["label"] != reference["label"]:
            raise ValueError("Real-training reference differs from frozen manifest")
    train = KvasirZipDataset("train", check_lock=False)
    train.transform = image_transform("val")
    train_positions = {row["image_id"]: index for index, row in enumerate(train.rows)}
    references = [train[train_positions[row["image_id"]]][0] for row in background["images"]]
    test = KvasirZipDataset("test", check_lock=False)
    test_positions = {row["image_id"]: index for index, row in enumerate(test.rows)}
    test_ids = [row["image_id"] for row in test.rows]
    test_labels = [CLASSES.index(row["label"]) for row in test.rows]
    device = torch.device("cuda")
    expected_files = []
    for run in freeze["selected"]["B8"]["runs"]:
        seed = run["seed"]
        member_path = TEST_OUT / "seed_predictions" / f"B8_seed{seed}.csv"
        member_rows = read_rows(member_path, test_ids, test_labels)
        member_lookup = {row["image_id"]: row for row in member_rows}
        model = QGraphModel("B8", pretrained=False).to(device).eval()
        model.load_state_dict(torch.load(Path(run["directory"]) / "selected.pt", map_location=device, weights_only=True))
        randomized = QGraphModel("B8", pretrained=False).to(device).eval()
        randomized.load_state_dict(model.state_dict())
        reset_downstream(randomized)
        for case in selection["cases"]:
            image_id = case["image_id"]
            member_predicted = int(member_lookup[image_id]["prediction"])
            target_classes = [member_predicted]
            if not case["correct"]:
                for target in (case["predicted_class"], case["true_class"]):
                    if target not in target_classes:
                        target_classes.append(target)
            query, label, actual_id = test[test_positions[image_id]]
            if actual_id != image_id or label != case["true_class"]:
                raise ValueError("Explanation case differs from locked test image/label")
            for target in target_classes:
                result_path = OUT / f"{image_id}_seed{seed}_target{target}.json"
                expected_files.append(result_path)
                if result_path.exists():
                    saved = json.loads(result_path.read_text(encoding="utf-8"))
                    if (saved["case"] != case or saved["seed"] != seed or saved["target_class"] != target
                            or saved["checkpoint_sha256"] != run["checkpoint_sha256"]
                            or saved["member_prediction_csv_sha256"] != digest(member_path)):
                        raise ValueError(f"Existing per-target explanation differs from freeze: {result_path}")
                    continue
                explanation = explain_target(model, randomized, query, references, target=target, protocol=protocol)
                result = {"case": case, "seed": seed, "member_saved_predicted_class": member_predicted,
                          "ensemble_predicted_class": case["predicted_class"], "target_class": target,
                          "checkpoint_sha256": run["checkpoint_sha256"],
                          "member_prediction_csv_sha256": digest(member_path),
                          "source_test_image_id": image_id, **explanation}
                temporary = result_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
                os.replace(temporary, result_path)
                print(f"Frozen real-test attribution ready: {image_id} seed{seed} target{target}", flush=True)
        del model, randomized
        torch.cuda.empty_cache()
    summaries = []
    for path in expected_files:
        record = json.loads(path.read_text(encoding="utf-8"))
        shap = record["shap"]
        stability = shap["order_stability"]
        if any(abs(shap[key]["additivity_residual"]) > 1e-4 for key in ("first", "second")):
            raise ValueError(f"Final SHAP additivity failed: {path}")
        summaries.append({"image_id": record["case"]["image_id"], "seed": record["seed"],
                          "target_class": record["target_class"],
                          "shap_spearman": stability["spearman_49_regions"],
                          "shap_top10_overlap": stability["top_k_absolute_overlap"],
                          "shap_top_minus_bottom_drop": shap["deletion"]["top_minus_bottom_logit_drop"],
                          "cam": {name: {"randomized_head_spearman": check["head_randomization"]["spearman_49_regions"],
                                         "top_minus_bottom_drop": check["deletion"]["top_minus_bottom_logit_drop"]}
                                  for name, check in record["grad_cam"].items()},
                          "artifact": str(path), "artifact_sha256": digest(path)})
    final = {"status": "complete", "scope": identity["scope"], "started_sha256": digest(identity_path),
             "case_selection_sha256": identity["case_selection_sha256"],
             "explanation_protocol_sha256": identity["explanation_protocol_sha256"],
             "case_count": len(selection["cases"]), "member_count": len(freeze["selected"]["B8"]["runs"]),
             "target_explanation_count": len(summaries), "per_target": summaries,
             "interpretation_limit": "Member final-logit explanations and off-distribution patch perturbations do not validate ensemble clinical lesion localization"}
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(final, indent=2), encoding="utf-8")
    os.replace(temporary, report_path)
    print(json.dumps({"status": "complete", "case_count": final["case_count"],
                      "target_explanation_count": final["target_explanation_count"],
                      "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()


