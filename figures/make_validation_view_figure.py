"""Plot the audited exploratory two-view result from real validation outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = Path("runs/validation_screens/B1_seed11_lr1e-04/original_same_device_full_frame")
    record = json.loads((source / "paired_uncertainty.json").read_text(encoding="utf-8"))
    if digest(source / "screen_metrics.json") != record["screen_report_sha256"]:
        raise ValueError("Saved real-validation screen changed")
    if digest(source / "independent_audit.json") != record["independent_screen_audit_sha256"]:
        raise ValueError("Independent screen audit changed")
    labels = list(record["per_class_f1_change"])
    if len(labels) != 8:
        raise ValueError("Expected all eight Kvasir v2 classes")
    effects = np.asarray([record["per_class_f1_change"][name] for name in labels]) * 100
    observed = record["paired_group_bootstrap"]["observed_difference"] * 100
    lower, upper = np.asarray(record["paired_group_bootstrap"]["confidence_interval_95_percentile"]) * 100
    fig, (class_ax, overall_ax) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [2.4, 1]})
    positions = np.arange(len(labels))
    class_ax.barh(positions, effects, color=["#1b7f79" if value >= 0 else "#b75d38" for value in effects])
    class_ax.set_yticks(positions, labels)
    class_ax.invert_yaxis()
    class_ax.axvline(0, color="#333333", linewidth=0.9)
    class_ax.set_xlabel("F1 change, percentage points")
    class_ax.set_title("Per-class change")
    class_ax.grid(axis="x", alpha=0.18)
    class_ax.set_axisbelow(True)
    overall_ax.errorbar(observed, 0, xerr=np.asarray([[observed - lower], [upper - observed]]),
                        fmt="o", markersize=8, capsize=5, color="#1b5f95", linewidth=2)
    overall_ax.axvline(0, color="#333333", linewidth=0.9)
    overall_ax.set_xlim(min(-0.5, lower - 0.35), max(2.8, upper + 0.35))
    overall_ax.set_ylim(-0.8, 0.8)
    overall_ax.set_yticks([])
    overall_ax.set_xlabel("Macro-F1 change, percentage points")
    overall_ax.set_title("Paired group bootstrap 95% CI")
    overall_ax.grid(axis="x", alpha=0.18)
    overall_ax.set_axisbelow(True)
    fig.suptitle("Exploratory two-view inference: one B1 checkpoint, Kvasir v2 validation", fontsize=12)
    fig.text(0.5, 0.015, "Same validation data identified and evaluated the candidate; interval is descriptive, not independent confirmation.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    output = Path("figures")
    output.mkdir(exist_ok=True)
    png = output / "validation_two_view_diagnostic.png"
    pdf = output / "validation_two_view_diagnostic.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"png": str(png), "pdf": str(pdf), "observed_pp": observed, "interval_pp": [lower, upper]}, indent=2))


if __name__ == "__main__":
    main()
