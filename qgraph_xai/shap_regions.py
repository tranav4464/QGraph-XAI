"""Permutation Shapley attribution for 7x7 input-image regions."""

from __future__ import annotations

import time

import numpy as np
import torch


def permutation_shap_regions(
    model,
    query: torch.Tensor,
    references: list[torch.Tensor],
    *,
    target_class: int,
    seed: int = 20261103,
    paths_per_reference: int = 1,
    batch_size: int = 4,
    max_model_evals: int = 256,
) -> dict:
    """Estimate Shapley values by random coalition-addition orders.

    Every query and reference is a real Kvasir image after the same 224x224
    preprocessing. Hybrid masked images are explanation perturbations, not a
    synthetic classification dataset or a model-input feasibility test.
    One full permutation path requires 50 complete-model image evaluations.
    """
    if query.shape != (3, 224, 224) or not references or any(ref.shape != query.shape for ref in references):
        raise ValueError("Query and every reference must be normalized [3,224,224] real images")
    if not 0 <= target_class < 8 or paths_per_reference < 1 or batch_size < 1:
        raise ValueError("Invalid explanation configuration")
    evaluations = len(references) * paths_per_reference * 50
    if evaluations > max_model_evals:
        raise ValueError(f"Planned {evaluations} complete-model image evaluations exceeds {max_model_evals}")
    model.eval()
    device = next(model.parameters()).device
    query_cpu = query.detach().cpu()
    rng = np.random.default_rng(seed)
    contributions = np.zeros(49, dtype=np.float64)
    baselines = []
    full_scores = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for reference in references:
            for _ in range(paths_per_reference):
                ordering = rng.permutation(49)
                current = reference.detach().cpu().clone()
                states = [current.clone()]
                for node in ordering:
                    row, col = divmod(int(node), 7)
                    current = current.clone()
                    current[:, row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32] = query_cpu[:, row * 32 : (row + 1) * 32, col * 32 : (col + 1) * 32]
                    states.append(current)
                scores = []
                for offset in range(0, len(states), batch_size):
                    logits = model(torch.stack(states[offset : offset + batch_size]).to(device))
                    scores.extend(logits[:, target_class].float().cpu().tolist())
                scores = np.asarray(scores, dtype=np.float64)
                baselines.append(float(scores[0]))
                full_scores.append(float(scores[-1]))
                contributions[ordering] += np.diff(scores)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    values = contributions / (len(references) * paths_per_reference)
    expected_value = float(np.mean(baselines))
    query_value = float(np.mean(full_scores))
    residual = float(values.sum() - (query_value - expected_value))
    if abs(residual) > 1e-4:
        raise AssertionError(f"Shapley path additivity failed: residual {residual}")
    return {
        "values_7x7": values.reshape(7, 7).tolist(),
        "target_class": target_class,
        "expected_reference_logit": expected_value,
        "query_logit": query_value,
        "additivity_residual": residual,
        "complete_model_image_evaluations": evaluations,
        "reference_count": len(references),
        "paths_per_reference": paths_per_reference,
        "seed": seed,
        "seconds": seconds,
        "method": "Monte Carlo permutation Shapley values for 49 spatial input regions; one real training reference per path",
        "interpretation_limit": "Hybrid region replacements may be off the real-image distribution; values are input sensitivity, not lesion segmentation",
    }


