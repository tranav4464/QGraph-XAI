"""Independently audit saved frozen B8 attribution artifacts without image pixels."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from evaluate_locked_test import OUT as TEST_OUT, read_rows
from build_duplicate_aware_split import CLASSES
from qgraph_xai.explanation_checks import rank_stability
from generate_locked_test_explanations import OUT, csv_rows, digest, preflight_explanations


def finite_map(values: object, label: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (7, 7) or not np.isfinite(array).all():
        raise ValueError(f"Invalid 7x7 finite attribution map: {label}")
    return array.reshape(49)


def same_rank(saved: dict, measured: dict, label: str) -> None:
    overlap = saved.get("top_k_absolute_overlap", saved.get("top10_overlap"))
    if overlap != measured["top_k_absolute_overlap"]:
        raise ValueError(f"Top-region overlap changed: {label}")
    first = saved["spearman_49_regions"]
    second = measured["spearman_49_regions"]
    if first is None or second is None:
        if first != second:
            raise ValueError(f"Attribution rank statistic changed: {label}")
    elif not math.isclose(first, second, abs_tol=1e-10):
        raise ValueError(f"Attribution rank statistic changed: {label}")


def check_deletion(saved: dict, label: str, *, reference_count: int = 10) -> None:
    if saved["reference_count"] != reference_count or saved["regions_replaced"] != 10:
        raise ValueError(f"Deletion-reference count differs from frozen protocol: {label}")
    if len(saved["per_reference_top_drops"]) != reference_count or len(saved["per_reference_bottom_drops"]) != reference_count:
        raise ValueError(f"Deletion reference list incomplete: {label}")
    values = [saved[key] for key in ("original_logit", "mean_top_region_logit_drop",
                                       "mean_bottom_region_logit_drop", "top_minus_bottom_logit_drop")]
    values += saved["per_reference_top_drops"] + saved["per_reference_bottom_drops"]
    if not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError(f"Nonfinite deletion check: {label}")
    if not math.isclose(saved["mean_top_region_logit_drop"] - saved["mean_bottom_region_logit_drop"],
                        saved["top_minus_bottom_logit_drop"], abs_tol=1e-8):
        raise ValueError(f"Deletion drop arithmetic differs: {label}")
    if (not math.isclose(float(np.mean(saved["per_reference_top_drops"])),
                         saved["mean_top_region_logit_drop"], abs_tol=1e-8)
            or not math.isclose(float(np.mean(saved["per_reference_bottom_drops"])),
                                saved["mean_bottom_region_logit_drop"], abs_tol=1e-8)):
        raise ValueError(f"Deletion reference means differ: {label}")


def main() -> None:
    freeze, _, selection, protocol, identity = preflight_explanations()
    started_path = OUT / "started.json"
    report_path = OUT / "report.json"
    if not started_path.exists() or not report_path.exists():
        raise FileNotFoundError("Completed frozen explanation artifacts are required")
    if json.loads(started_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Saved explanation identity changed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["status"] != "complete" or report["started_sha256"] != digest(started_path):
        raise ValueError("Final explanation report does not match started identity")
    if report["case_selection_sha256"] != identity["case_selection_sha256"] or report["explanation_protocol_sha256"] != identity["explanation_protocol_sha256"]:
        raise ValueError("Final report case/protocol hash changed")
    manifest = csv_rows(Path("data/phase3/test_manifest.csv"))
    ids = [row["image_id"] for row in manifest]
    labels = [CLASSES.index(row["label"]) for row in manifest]
    expected = {}
    for run in freeze["selected"]["B8"]["runs"]:
        seed = run["seed"]
        member_path = TEST_OUT / "seed_predictions" / f"B8_seed{seed}.csv"
        member_rows = read_rows(member_path, ids, labels)
        member_by_id = {row["image_id"]: row for row in member_rows}
        for case in selection["cases"]:
            member_prediction = int(member_by_id[case["image_id"]]["prediction"])
            targets = [member_prediction]
            if not case["correct"]:
                for target in (case["predicted_class"], case["true_class"]):
                    if target not in targets:
                        targets.append(target)
            for target in targets:
                path = OUT / f"{case['image_id']}_seed{seed}_target{target}.json"
                expected[str(path)] = (case, seed, target, member_prediction, run["checkpoint_sha256"], digest(member_path))
    summary = report["per_target"]
    if report["case_count"] != len(selection["cases"]) or report["member_count"] != 3 or report["target_explanation_count"] != len(summary):
        raise ValueError("Final explanation report coverage count changed")
    if len(summary) != len(expected) or {row["artifact"] for row in summary} != set(expected):
        raise ValueError("Final explanation report omits or duplicates a frozen case/seed/target")
    weak_shap = 0
    weak_cam = 0
    for item in summary:
        path = Path(item["artifact"])
        case, seed, target, member_prediction, checkpoint_hash, member_csv_hash = expected[str(path)]
        if digest(path) != item["artifact_sha256"]:
            raise ValueError(f"Per-target explanation hash changed: {path}")
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if (artifact["case"] != case or artifact["seed"] != seed or artifact["target_class"] != target
                or artifact["member_saved_predicted_class"] != member_prediction
                or artifact["ensemble_predicted_class"] != case["predicted_class"]
                or artifact["checkpoint_sha256"] != checkpoint_hash
                or artifact["member_prediction_csv_sha256"] != member_csv_hash):
            raise ValueError(f"Per-target identity changed: {path}")
        shap = artifact["shap"]
        first = finite_map(shap["first"]["values_7x7"], f"{path} SHAP first")
        second = finite_map(shap["second"]["values_7x7"], f"{path} SHAP second")
        same_rank(shap["order_stability"], rank_stability(first, second), str(path))
        if (shap["first"]["seed"] != protocol["shap_order_seeds"][0]
                or shap["second"]["seed"] != protocol["shap_order_seeds"][1]):
            raise ValueError(f"SHAP order seeds changed: {path}")
        for key in ("first", "second"):
            record = shap[key]
            if (record["target_class"] != target or record["reference_count"] != 10
                    or record["paths_per_reference"] != protocol["paths_per_reference"]
                    or record["complete_model_image_evaluations"] != protocol["shap_model_evaluations_per_run"]
                    or abs(record["additivity_residual"]) > 1e-4):
                raise ValueError(f"SHAP configuration/additivity changed: {path}")
        check_deletion(shap["deletion"], str(path))
        if (item["shap_spearman"] != shap["order_stability"]["spearman_49_regions"]
                or item["shap_top10_overlap"] != shap["order_stability"]["top_k_absolute_overlap"]
                or item["shap_top_minus_bottom_drop"] != shap["deletion"]["top_minus_bottom_logit_drop"]):
            raise ValueError(f"SHAP summary changed: {path}")
        thresholds = protocol["stability_thresholds_set_before_trained_run"]
        if (item["shap_spearman"] is None or item["shap_spearman"] < thresholds["shap_spearman_min"]
                or item["shap_top10_overlap"] < thresholds["shap_top10_overlap_min"]):
            weak_shap += 1
        if set(artifact["grad_cam"]) != {"efficientnet_b3", "resnet50"}:
            raise ValueError(f"Missing backbone CAM: {path}")
        for backbone, cam in artifact["grad_cam"].items():
            values = finite_map(cam["regions_7x7"], f"{path} {backbone} CAM")
            randomized = finite_map(cam["randomized_head_regions_7x7"], f"{path} {backbone} randomized")
            same_rank(cam["head_randomization"], rank_stability(values, randomized), f"{path} {backbone}")
            check_deletion(cam["deletion"], f"{path} {backbone}")
            if (item["cam"][backbone]["randomized_head_spearman"] != cam["head_randomization"]["spearman_49_regions"]
                    or item["cam"][backbone]["top_minus_bottom_drop"] != cam["deletion"]["top_minus_bottom_logit_drop"]):
                raise ValueError(f"Grad-CAM summary changed: {path}")
            correlation = cam["head_randomization"]["spearman_49_regions"]
            if correlation is None or correlation >= thresholds["gradcam_randomized_head_spearman_max_exclusive"]:
                weak_cam += 1
    result = {"status": "pass", "scope": "all frozen real-test attribution JSON artifacts and saved metadata; no image pixels loaded",
              "report_sha256": digest(report_path), "case_count": len(selection["cases"]),
              "member_count": 3, "target_explanation_count": len(expected),
              "shap_maps_below_predeclared_stability": weak_shap,
              "cam_maps_failing_predeclared_randomization": weak_cam,
              "interpretation_limit": "Integrity and numerical sanity do not establish clinical lesion localization"}
    output = OUT / "independent_audit.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


