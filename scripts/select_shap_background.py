"""Freeze ten class-stratified real Kvasir training reference images for SHAP."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from build_duplicate_aware_split import CLASSES, read_csv
from verify_data_split import verify


def main() -> None:
    verify(Path("data/phase3"), lock=False)
    path = Path("configs/shap_background_train_ids.json")
    if path.exists():
        raise FileExistsError("Training background is already frozen")
    manifest = Path("data/phase3/train_manifest.csv")
    rows = read_csv(manifest)
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["label"]].append(row)
    rng = np.random.default_rng(20261103)
    extra_classes = set(rng.choice(CLASSES, size=2, replace=False).tolist())
    selected = []
    for label in CLASSES:
        # One representative image per duplicate group; no near-duplicate repeats.
        unique_groups = {}
        for row in sorted(by_class[label], key=lambda item: item["image_id"]):
            unique_groups.setdefault(row["group_id"], row)
        candidates = list(unique_groups.values())
        count = 2 if label in extra_classes else 1
        choices = rng.choice(len(candidates), size=count, replace=False)
        for index in choices:
            row = candidates[int(index)]
            selected.append({key: row[key] for key in ("image_id", "label", "group_id", "archive_path", "sha256")})
    assert len(selected) == 10 and len({row["image_id"] for row in selected}) == 10
    record = {
        "scope": "ten real training images only; one per eight classes plus one each from two seeded extra classes",
        "seed": 20261103,
        "extra_classes": sorted(extra_classes),
        "train_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "images": selected,
        "usage": "Fixed reference set for 7x7 input-region SHAP; no model or validation score used in selection",
    }
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"path": str(path), "count": len(selected), "extra_classes": sorted(extra_classes), "image_ids": [row["image_id"] for row in selected]}, indent=2))


if __name__ == "__main__":
    main()


