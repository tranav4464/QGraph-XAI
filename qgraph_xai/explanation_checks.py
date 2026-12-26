"""Predeclared checks for full-path attributions on real Kvasir images.

Masked images are perturbations of a real query with patches from real training
references. They are not a synthetic classification test set.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr


def region_means(cam: torch.Tensor) -> np.ndarray:
    if cam.shape != (224, 224) or not torch.isfinite(cam).all():
        raise ValueError("Grad-CAM must be a finite 224x224 map")
    return cam.float().reshape(7, 32, 7, 32).mean(dim=(1, 3)).numpy().reshape(49)


def stable_rank(values: np.ndarray) -> list[int]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.shape != (49,) or not np.isfinite(values).all():
        raise ValueError("Expected 49 finite region values")
    return sorted(range(49), key=lambda index: (-values[index], index))


def replace_regions(query: torch.Tensor, reference: torch.Tensor, indices: list[int]) -> torch.Tensor:
    if query.shape != reference.shape or query.shape != (3, 224, 224):
        raise ValueError("Query and reference must be matching normalized real 224x224 RGB tensors")
    edited = query.clone()
    for index in indices:
        if not 0 <= index < 49:
            raise ValueError(f"Invalid 7x7 region index {index}")
        row, col = divmod(index, 7)
        edited[:, row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32] = reference[:, row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32]
    return edited


def deletion_check(model, query: torch.Tensor, references: list[torch.Tensor],
                   *, target_class: int, ranked: list[int], count: int = 10) -> dict:
    """Compare target-logit drops after replacing top vs bottom ranked regions."""
    if not 0 <= target_class < 8 or not 1 <= count <= 24 or len(ranked) != 49 or set(ranked) != set(range(49)):
        raise ValueError("Invalid target, region count or region rank")
    if not references:
        raise ValueError("Use one or more fixed real training references")
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        original = float(model(query.unsqueeze(0).to(device))[0, target_class].float().item())
        top = []
        bottom = []
        for reference in references:
            top_query = replace_regions(query, reference, ranked[:count])
            bottom_query = replace_regions(query, reference, ranked[-count:])
            scores = model(torch.stack((top_query, bottom_query)).to(device))[:, target_class].float().cpu().tolist()
            top.append(original - scores[0])
            bottom.append(original - scores[1])
    return {"target_class": target_class, "regions_replaced": count,
            "original_logit": original,
            "mean_top_region_logit_drop": float(np.mean(top)),
            "mean_bottom_region_logit_drop": float(np.mean(bottom)),
            "top_minus_bottom_logit_drop": float(np.mean(top) - np.mean(bottom)),
            "per_reference_top_drops": top, "per_reference_bottom_drops": bottom,
            "reference_count": len(references),
            "limit": "Real-image patch hybrids can be off distribution; larger drop suggests local model sensitivity, not lesion localization"}


def rank_stability(first: np.ndarray, second: np.ndarray, *, top_k: int = 10) -> dict:
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    if first.shape != second.shape or first.shape != (49,) or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Compare two finite 49-region attributions")
    correlation = float(spearmanr(first, second).statistic)
    return {"spearman_49_regions": correlation if np.isfinite(correlation) else None,
            "top_k": top_k,
            "top_k_absolute_overlap": len(set(stable_rank(np.abs(first))[:top_k]) & set(stable_rank(np.abs(second))[:top_k])),
            "constant_map": bool(np.all(first == first[0]) or np.all(second == second[0]))}


