"""Fixed eight-class image-level metrics used for validation and test."""

from __future__ import annotations

import numpy as np


def classification_metrics(labels: list[int], predictions: list[int], n_classes: int = 8) -> dict:
    truth = np.asarray(labels, dtype=np.int64)
    pred = np.asarray(predictions, dtype=np.int64)
    if truth.shape != pred.shape or truth.ndim != 1:
        raise ValueError("Labels and predictions must be equally sized vectors")
    if np.any((truth < 0) | (truth >= n_classes) | (pred < 0) | (pred >= n_classes)):
        raise ValueError("Out-of-range class index")
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (truth, pred), 1)
    tp = np.diag(matrix)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(n_classes, dtype=float), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(n_classes, dtype=float), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(n_classes, dtype=float), where=precision + recall != 0)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(tp.sum() / max(len(truth), 1)),
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "support": support.tolist(),
        "confusion_matrix": matrix.tolist(),
    }


