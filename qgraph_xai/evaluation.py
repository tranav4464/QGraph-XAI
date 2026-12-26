"""Paired, class-stratified duplicate-group bootstrap for eight-class predictions."""

from __future__ import annotations

from collections import defaultdict

import numpy as np


def macro_f1_from_labels(true: np.ndarray, predicted: np.ndarray, classes: int = 8) -> float:
    confusion = np.bincount(true * classes + predicted, minlength=classes * classes).reshape(classes, classes)
    tp = confusion.diagonal()
    denom = confusion.sum(axis=0) + confusion.sum(axis=1)
    return float(np.divide(2 * tp, denom, out=np.zeros(classes, dtype=float), where=denom > 0).mean())


def paired_group_bootstrap(
    true: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    group_ids: list[str],
    *,
    repeats: int = 10_000,
    seed: int = 20261103,
) -> dict:
    """Estimate first-minus-second macro-F1 with paired group resampling.

    Groups are sampled within their known class so each bootstrap draw retains
    all eight classes. All models use the same sampled group indices per draw.
    This does not model between-patient variation when patient IDs are absent.
    """
    true = np.asarray(true, dtype=np.int64)
    first = np.asarray(first, dtype=np.int64)
    second = np.asarray(second, dtype=np.int64)
    if not (len(true) == len(first) == len(second) == len(group_ids)):
        raise ValueError("Prediction arrays and group IDs must align")
    if any(np.any(values < 0) or np.any(values >= 8) for values in (true, first, second)):
        raise ValueError("All labels must be in 0..7")
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, group_id in enumerate(group_ids):
        grouped[group_id].append(index)
    by_class: dict[int, list[np.ndarray]] = defaultdict(list)
    for indices in grouped.values():
        labels = np.unique(true[indices])
        if len(labels) != 1:
            raise ValueError("Duplicate group spans classes")
        by_class[int(labels[0])].append(np.asarray(indices, dtype=np.int64))
    if set(by_class) != set(range(8)):
        raise ValueError("All eight classes must be present")
    rng = np.random.default_rng(seed)
    differences = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        indices = np.concatenate([
            np.concatenate([groups[j] for j in rng.integers(0, len(groups), size=len(groups))])
            for _, groups in sorted(by_class.items())
        ])
        differences[repeat] = macro_f1_from_labels(true[indices], first[indices]) - macro_f1_from_labels(true[indices], second[indices])
    observed = macro_f1_from_labels(true, first) - macro_f1_from_labels(true, second)
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {
        "metric": "macro-F1 difference, first minus second",
        "observed_difference": observed,
        "confidence_interval_95_percentile": [float(lower), float(upper)],
        "repeats": repeats, "seed": seed, "groups": len(grouped),
        "resampling": "paired, class-stratified duplicate groups",
        "unit_limit": "No patient identifiers; group bootstrap does not establish patient-level generalization",
    }


