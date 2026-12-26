"""Independent invariants and lock for the Phase 3 Kvasir v2 split."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_duplicate_aware_split import CLASSES, read_csv, sha256_file


def verify(output: Path, lock: bool) -> None:
    inventory = {row["image_id"]: row for row in read_csv(output / "inventory.csv")}
    quarantine = {row["image_id"] for row in read_csv(output / "quarantine.csv")}
    expected_ids = set(inventory) - quarantine
    manifests = {name: read_csv(output / f"{name}_manifest.csv") for name in ("train", "val", "test")}
    all_rows = [row for part in manifests.values() for row in part]
    seen = [row["image_id"] for row in all_rows]
    assert len(seen) == len(set(seen)), "Image ID appears more than once"
    assert set(seen) == expected_ids, "Manifest IDs do not match eligible inventory"
    for name, part in manifests.items():
        assert all(row["split"] == name for row in part), f"Wrong split flag in {name}"
        for row in part:
            source = inventory[row["image_id"]]
            assert (row["archive_path"], row["label"], row["sha256"]) == (source["archive_path"], source["label"], source["sha256"]), "Inventory field mismatch"
    group_splits = defaultdict(set)
    for row in all_rows:
        group_splits[row["group_id"]].add(row["split"])
    assert all(len(value) == 1 for value in group_splits.values()), "Duplicate group crosses splits"
    lookup = {row["image_id"]: row for row in all_rows}
    for path, include_if in ((output / "exact_duplicates.csv", lambda row: True), (output / "near_duplicate_candidates.csv", lambda row: row["decision"] == "same")):
        for pair in read_csv(path):
            a, b = pair["image_id_a"], pair["image_id_b"]
            if a in lookup and b in lookup and include_if(pair):
                assert lookup[a]["group_id"] == lookup[b]["group_id"], f"Confirmed pair not grouped: {a},{b}"
    class_counts = {name: Counter(row["label"] for row in part) for name, part in manifests.items()}
    assert set(class_counts["train"]) == set(CLASSES)
    assert set(class_counts["val"]) == set(CLASSES)
    assert set(class_counts["test"]) == set(CLASSES)
    assert all(class_counts["val"][label] == 150 and class_counts["test"][label] == 150 for label in CLASSES)
    report = json.loads((output / "split_report.json").read_text(encoding="utf-8"))
    hashes = {name: sha256_file(output / f"{name}_manifest.csv") for name in manifests}
    assert hashes == report["manifest_sha256"], "Manifest hash mismatch"
    lock_record = {"archive_sha256": json.loads((output / "audit.json").read_text(encoding="utf-8"))["archive_sha256"], "split_report_sha256": sha256_file(output / "split_report.json"), "manifest_sha256": hashes, "image_count": len(all_rows), "class_counts": {name: dict(class_counts[name]) for name in manifests}, "quarantine_sha256": sha256_file(output / "quarantine.csv"), "decision_sha256": sha256_file(output / "near_duplicate_candidates.csv")}
    existing = output / "split_lock.json"
    if existing.exists():
        assert json.loads(existing.read_text(encoding="utf-8")) == lock_record, "Locked split has changed"
    elif lock:
        existing.write_text(json.dumps(lock_record, indent=2), encoding="utf-8")
    print(json.dumps({"verified_images": len(all_rows), "split_sizes": {name: len(part) for name, part in manifests.items()}, "groups": len(group_splits), "locked": existing.exists()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/phase3"))
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    verify(args.output, args.lock)


