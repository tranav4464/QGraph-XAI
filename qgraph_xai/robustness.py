"""Prespecified image edits for the Kvasir shortcut/robustness analysis."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance


EDIT_NAMES = ("overlay_mask", "equal_area_mask", "brightness_80", "brightness_120", "contrast_80", "contrast_120")


def edit_real_image(image: Image.Image, name: str) -> Image.Image:
    """Apply the same edit to each class before the locked evaluation crop."""
    if name not in EDIT_NAMES:
        raise ValueError(name)
    image = image.convert("RGB")
    if name.startswith("brightness_"):
        return ImageEnhance.Brightness(image).enhance(0.8 if name.endswith("80") else 1.2)
    if name.startswith("contrast_"):
        return ImageEnhance.Contrast(image).enhance(0.8 if name.endswith("80") else 1.2)
    values = np.asarray(image).copy()
    height, width = values.shape[:2]
    start_y = round(0.65 * height)
    middle_x = width // 2
    # A per-image neutral fill from the centre, fixed without labels or scores.
    central = values[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    fill = np.median(central.reshape(-1, 3), axis=0).astype(np.uint8)
    if name == "overlay_mask":
        values[start_y:, :middle_x] = fill
    else:
        values[start_y:, middle_x:] = fill
    return Image.fromarray(values, mode="RGB")


