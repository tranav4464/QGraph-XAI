"""Final-logit Grad-CAM through the complete QGraph-XAI prediction path."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def final_logit_grad_cam(model, image: torch.Tensor, target_class: int | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return logits and 224x224 CAMs for each active CNN map, for one real image.

    The caller supplies an image transformed by the locked Kvasir loader. A
    separate forward call is required for each target class. No gradients or
    activations are taken from a surrogate backbone-only classifier.
    """
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Grad-CAM expects one [1,3,H,W] image")
    model.eval()
    captures: dict[str, torch.Tensor] = {}

    def hook(name):
        def capture(_module, _inputs, output):
            output.retain_grad()
            captures[name] = output
        return capture

    handles = []
    if model.uses_b3:
        handles.append(model.b3.register_forward_hook(hook("efficientnet_b3")))
    if model.uses_resnet:
        handles.append(model.resnet.register_forward_hook(hook("resnet50")))
    try:
        with torch.enable_grad():
            input_image = image.detach().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(input_image)
            selected = int(logits.argmax(dim=1).item()) if target_class is None else target_class
            if not 0 <= selected < logits.shape[1]:
                raise ValueError(f"Invalid class {selected}")
            logits[0, selected].backward()
            cams = {}
            for name, activation in captures.items():
                gradient = activation.grad
                if gradient is None or not torch.isfinite(gradient).all() or not torch.isfinite(activation).all():
                    raise RuntimeError(f"Invalid final-logit gradient for {name}")
                if gradient.abs().max() == 0:
                    raise RuntimeError(f"Zero final-logit gradient for {name}")
                weights = gradient.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
                cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                cams[name] = cam.detach().float().cpu()
            return logits.detach().float().cpu(), cams
    finally:
        for handle in handles:
            handle.remove()


