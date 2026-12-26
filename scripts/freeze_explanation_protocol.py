"""Record trained-validation evidence and a fixed explanation budget before test.

Weak stability or randomization results are retained as limitations; they do
not turn a descriptive attribution map into clinical localization evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_report(report_path: Path) -> dict:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "complete" or len(report.get("cases", [])) < 3:
        raise ValueError("Need a completed trained B8 validation explanation report with three cases")
    expected_types = {"correct_median_confidence", "confident_error", "uncertain_smallest_margin"}
    case_types = {entry["case"]["case_type"] for entry in report["cases"]}
    if not expected_types.issubset(case_types):
        raise ValueError(f"Trained validation cases lack required correct/error/uncertain coverage: {case_types}")
    if len(report["reference_ids"]) != 10 or report["shap_model_evaluations_per_run"] != 500 * report["paths_per_reference"]:
        raise ValueError("Expected all ten fixed real-training references and 50 evaluations per path")
    shap_summary = []
    cam_summary = []
    for entry in report["cases"]:
        stability = entry["shap"]["order_stability"]
        shap_summary.append({"image_id": entry["case"]["image_id"],
                             "spearman": stability["spearman_49_regions"],
                             "top10_overlap": stability["top_k_absolute_overlap"],
                             "additivity_residuals": [entry["shap"][key]["additivity_residual"] for key in ("first", "second")],
                             "top_minus_bottom_drop": entry["shap"]["deletion"]["top_minus_bottom_logit_drop"]})
        for backbone, check in entry["grad_cam"].items():
            randomization = check["head_randomization"]
            cam_summary.append({"image_id": entry["case"]["image_id"], "backbone": backbone,
                                "randomized_head_spearman": randomization["spearman_49_regions"],
                                "top10_overlap": randomization["top_k_absolute_overlap"],
                                "top_minus_bottom_drop": check["deletion"]["top_minus_bottom_logit_drop"]})
    if any(abs(value) > 1e-4 for rec in shap_summary for value in rec["additivity_residuals"]):
        raise ValueError("SHAP path additivity failed")
    shap_stable = all(rec["spearman"] is not None and rec["spearman"] >= 0.7 and rec["top10_overlap"] >= 7 for rec in shap_summary)
    cam_randomization_sensitive = all(rec["randomized_head_spearman"] is not None and rec["randomized_head_spearman"] < 0.8 for rec in cam_summary)
    return {"report": report, "shap_summary": shap_summary, "cam_summary": cam_summary,
            "shap_order_stable_by_predeclared_rule": shap_stable,
            "gradcam_head_randomization_sensitive_by_predeclared_rule": cam_randomization_sensitive}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if Path("configs/pretest_evaluation_freeze.json").exists():
        raise RuntimeError("Explanation protocol must be frozen before the pretest freeze")
    checked = inspect_report(args.report)
    report = checked["report"]
    interpretation = "technical_attribution_only" if checked["shap_order_stable_by_predeclared_rule"] and checked["gradcam_head_randomization_sensitive_by_predeclared_rule"] else "unstable_or_sanity_warning_descriptive_only"
    protocol = {"status": "trained_validation_mechanics_checked", "source_split": "validation queries, fixed real training references",
                "trained_b8_run": report["run"], "trained_validation_report": str(args.report),
                "trained_validation_report_sha256": digest(args.report),
                "b8_checkpoint_sha256": report["checkpoint_sha256"],
                "b8_validation_predictions_sha256": report["validation_predictions_sha256"],
                "validation_manifest_sha256": report["validation_manifest_sha256"],
                "shap_background_sha256": report["shap_background_sha256"],
                "reference_ids": report["reference_ids"],
                "reference_count": len(report["reference_ids"]),
                "paths_per_reference": report["paths_per_reference"],
                "shap_model_evaluations_per_run": report["shap_model_evaluations_per_run"],
                "shap_order_seeds": [20261103, 20261104],
                "final_case_rule": report["case_rule"],
                "final_scope": "all deterministic per-class correct/error/uncertain cases, all three frozen B8 seed models",
                "stability_thresholds_set_before_trained_run": {"shap_spearman_min": 0.7, "shap_top10_overlap_min": 7, "gradcam_randomized_head_spearman_max_exclusive": 0.8},
                "shap_summary": checked["shap_summary"], "gradcam_summary": checked["cam_summary"],
                "shap_order_stable": checked["shap_order_stable_by_predeclared_rule"],
                "gradcam_head_randomization_sensitive": checked["gradcam_head_randomization_sensitive_by_predeclared_rule"],
                "interpretation": interpretation,
                "limit": "Even stable technical attributions are not clinically validated lesion localizations; report weak/negative checks"}
    out = Path("configs/explanation_protocol.json")
    if out.exists():
        raise FileExistsError("Existing explanation protocol must not be replaced after validation selection")
    out.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(json.dumps({"status": protocol["status"], "interpretation": interpretation,
                      "trained_b8_run": protocol["trained_b8_run"], "path": str(out)}, indent=2))


if __name__ == "__main__":
    main()


