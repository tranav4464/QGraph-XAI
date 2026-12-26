"""Kvasir v2 Phase 3 integrity audit and leakage-aware split preparation.

Runs entirely on the official ZIP. It never trains a model or accesses labels for
model selection. `inspect` writes inventory and near-duplicate candidate files;
`split` requires an explicitly reviewed candidate-decision CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import platform
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np


CLASSES = (
    "dyed-lifted-polyps",
    "dyed-resection-margins",
    "esophagitis",
    "normal-cecum",
    "normal-pylorus",
    "normal-z-line",
    "polyps",
    "ulcerative-colitis",
)
PIPELINE_VERSION = "0.5.0"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
FIELDNAMES = [
    "image_id", "archive_path", "label", "sha256", "phash", "width",
    "height", "bytes", "decoder_error",
]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phash64(image: np.ndarray) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(small))[:8, :8]
    flat = dct.flatten()
    median = float(np.median(flat[1:]))
    bits = flat > median
    value = 0
    for bit in bits:
        value = (value << 1) | bool(bit)
    return int(value)


def label_from_path(name: str) -> str | None:
    parts = PurePosixPath(name).parts
    found = [part for part in parts if part in CLASSES]
    return found[0] if len(found) == 1 else None


def safe_zip_name(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(p.parts) and not p.is_absolute() and ".." not in p.parts and ":" not in name


def inspect(archive: Path, output: Path) -> None:
    if not archive.is_file():
        raise FileNotFoundError(archive)
    if not zipfile.is_zipfile(archive):
        raise ValueError("Archive is not a valid ZIP; check download completion")

    archive_hash = sha256_file(archive)
    rows: list[dict] = []
    extra: list[str] = []
    with zipfile.ZipFile(archive) as zf:
        bad_crc = zf.testzip()
        if bad_crc:
            raise ValueError(f"ZIP CRC failure at {bad_crc}")
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = member.filename
            if not safe_zip_name(name):
                raise ValueError(f"Unsafe archive path: {name}")
            if PurePosixPath(name).suffix.lower() not in IMAGE_EXT:
                extra.append(name)
                continue
            label = label_from_path(name)
            if label is None:
                raise ValueError(f"Image has ambiguous/unknown label path: {name}")
            raw = zf.read(member)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            error = "" if image is not None else "decode_failed"
            rows.append({
                "image_id": hashlib.sha256(name.encode("utf-8")).hexdigest()[:20],
                "archive_path": name,
                "label": label,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "phash": f"{phash64(image):016x}" if image is not None else "",
                "width": image.shape[1] if image is not None else "",
                "height": image.shape[0] if image is not None else "",
                "bytes": len(raw),
                "decoder_error": error,
            })
    rows.sort(key=lambda row: row["archive_path"])
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Image ID collision")
    write_csv(output / "inventory.csv", rows, FIELDNAMES)
    exact, near = find_candidates(rows)
    write_csv(output / "exact_duplicates.csv", exact, ["image_id_a", "image_id_b", "label_a", "label_b", "reason"])
    write_csv(output / "near_duplicate_candidates.csv", near, ["image_id_a", "image_id_b", "label_a", "label_b", "phash_distance", "ssim_256", "decision", "notes"])
    report = {
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_sha256": sha256_file(Path(__file__)),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "archive": str(archive.resolve()),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": archive_hash,
        "image_count": len(rows),
        "class_counts": dict(sorted(Counter(row["label"] for row in rows).items())),
        "decode_failures": sum(bool(row["decoder_error"]) for row in rows),
        "exact_duplicate_pairs": len(exact),
        "near_duplicate_candidates_phash_le_5": len(near),
        "non_image_members": extra,
        "image_dimensions": dict(Counter(f"{row['width']}x{row['height']}" for row in rows).most_common()),
        "split_status": "blocked_pending_near_duplicate_adjudication",
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("archive_sha256", "image_count", "class_counts", "decode_failures", "exact_duplicate_pairs", "near_duplicate_candidates_phash_le_5")}, indent=2))


def find_candidates(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    exact: list[dict] = []
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_hash[row["sha256"]].append(row)
    for group in by_hash.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                exact.append({"image_id_a": group[i]["image_id"], "image_id_b": group[j]["image_id"], "label_a": group[i]["label"], "label_b": group[j]["label"], "reason": "same_sha256"})

    # Six disjoint pHash blocks guarantee at least one identical block when
    # Hamming distance <=5. Bucket hits are candidates, then checked exactly.
    blocks = [(0, 11), (11, 11), (22, 11), (33, 11), (44, 10), (54, 10)]
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    values = [int(row["phash"], 16) if row["phash"] else None for row in rows]
    pairs: set[tuple[int, int]] = set()
    for i, value in enumerate(values):
        if value is None:
            continue
        for block_idx, (shift, width) in enumerate(blocks):
            key = (block_idx, (value >> shift) & ((1 << width) - 1))
            pairs.update((j, i) for j in buckets[key])
            buckets[key].append(i)
    near = []
    for i, j in sorted(pairs):
        if rows[i]["sha256"] == rows[j]["sha256"]:
            continue
        distance = (values[i] ^ values[j]).bit_count()
        if distance <= 5:
            near.append({
                "image_id_a": rows[i]["image_id"], "image_id_b": rows[j]["image_id"],
                "label_a": rows[i]["label"], "label_b": rows[j]["label"],
                "phash_distance": distance, "decision": "pending", "notes": "",
            })
    return exact, near


class UnionFind:
    def __init__(self, keys: list[str]):
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        self.parent[max(ra, rb)] = min(ra, rb)


def split(output: Path) -> None:
    if (output / "split_lock.json").exists():
        raise ValueError("Split is locked; preserve manifests and create an explicitly versioned amendment if a new split is required")
    rows = read_csv(output / "inventory.csv")
    decisions = read_csv(output / "near_duplicate_candidates.csv")
    unresolved = [row for row in decisions if row["decision"] not in {"same", "different"}]
    if unresolved:
        raise ValueError(f"{len(unresolved)} near-duplicate candidates need reviewed 'same'/'different' decisions")
    if any(row["decoder_error"] for row in rows):
        raise ValueError("Decoder failures must be adjudicated before splitting")
    quarantine_path = output / "quarantine.csv"
    quarantine = read_csv(quarantine_path) if quarantine_path.exists() else []
    known_ids = {row["image_id"] for row in rows}
    quarantine_ids = {row["image_id"] for row in quarantine}
    if len(quarantine_ids) != len(quarantine) or not quarantine_ids <= known_ids:
        raise ValueError("Quarantine has duplicate or unknown image IDs")
    rows = [row for row in rows if row["image_id"] not in quarantine_ids]
    retained_ids = {row["image_id"] for row in rows}
    uf = UnionFind([row["image_id"] for row in rows])
    for row in read_csv(output / "exact_duplicates.csv"):
        if row["image_id_a"] in retained_ids and row["image_id_b"] in retained_ids:
            uf.union(row["image_id_a"], row["image_id_b"])
    for row in decisions:
        if row["decision"] == "same" and row["image_id_a"] in retained_ids and row["image_id_b"] in retained_ids:
            uf.union(row["image_id_a"], row["image_id_b"])
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[uf.find(row["image_id"])].append(row)
    conflicts = [members for members in groups.values() if len({row["label"] for row in members}) > 1]
    if conflicts:
        write_csv(output / "conflicting_label_groups.csv", [dict(row, group_id=uf.find(row["image_id"])) for members in conflicts for row in members], FIELDNAMES + ["group_id"])
        raise ValueError(f"{len(conflicts)} confirmed duplicate groups cross labels; adjudicate/quarantine before split")

    totals = Counter(row["label"] for row in rows)
    targets = {name: {label: totals[label] * proportion for label in CLASSES} for name, proportion in (("train", .70), ("val", .15), ("test", .15))}
    choices = []
    for seed in (20261102, 20261103, 20261104):
        counts = {name: Counter() for name in targets}
        sizes = Counter()
        assignment = {}
        for label in CLASSES:
            # Conflicting-label groups are blocked above, so each group belongs
            # to exactly one class. Allocate each class's groups separately.
            order = sorted(group_id for group_id, members in groups.items() if members[0]["label"] == label)
            random.Random(seed).shuffle(order)
            order.sort(key=lambda group_id: -len(groups[group_id]))
            for group_id in order:
                group_size = len(groups[group_id])
                name = max(("train", "val", "test"), key=lambda split_name: (max(0.0, (targets[split_name][label] - counts[split_name][label]) / targets[split_name][label]), -("train", "val", "test").index(split_name)))
                assignment[group_id] = name
                counts[name][label] += group_size
                sizes[name] += group_size
        final_score = sum(abs(counts[name][label] - targets[name][label]) / targets[name][label] for name in targets for label in CLASSES)
        choices.append((final_score, seed, assignment, counts, sizes))
    _, chosen_seed, assignment, counts, sizes = min(choices, key=lambda item: (item[0], item[1]))
    if any(counts[name][label] == 0 for name in targets for label in CLASSES):
        raise ValueError("At least one class absent from a split; HOLD for amended splitter")
    manifest = [{"image_id": row["image_id"], "archive_path": row["archive_path"], "label": row["label"], "group_id": uf.find(row["image_id"]), "split": assignment[uf.find(row["image_id"])], "sha256": row["sha256"]} for row in rows]
    for name in ("train", "val", "test"):
        path = output / f"{name}_manifest.csv"
        write_csv(path, [row for row in manifest if row["split"] == name], ["image_id", "archive_path", "label", "group_id", "split", "sha256"])
    report = {"pipeline_version": PIPELINE_VERSION, "pipeline_sha256": sha256_file(Path(__file__)), "quarantined_images": len(quarantine), "quarantine_sha256": sha256_file(quarantine_path) if quarantine else None, "decision_sha256": sha256_file(output / "near_duplicate_candidates.csv"), "chosen_order_seed": chosen_seed, "split_sizes": dict(sizes), "class_counts": {name: dict(counts[name]) for name in targets}, "manifest_sha256": {name: sha256_file(output / f"{name}_manifest.csv") for name in targets}}
    (output / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def contact_sheets(archive: Path, output: Path) -> None:
    """Render every pHash candidate pair for documented human adjudication."""
    inventory = {row["image_id"]: row for row in read_csv(output / "inventory.csv")}
    candidates = read_csv(output / "near_duplicate_candidates.csv")
    if not candidates:
        print("No near-duplicate candidates to render")
        return
    sheet_dir = output / "candidate_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h, cols, rows_per_sheet = 560, 210, 2, 6
    with zipfile.ZipFile(archive) as zf:
        for start in range(0, len(candidates), cols * rows_per_sheet):
            sheet = np.full((rows_per_sheet * cell_h, cols * cell_w, 3), 255, np.uint8)
            for local_i, candidate in enumerate(candidates[start:start + cols * rows_per_sheet]):
                row_i, col_i = divmod(local_i, cols)
                y, x = row_i * cell_h, col_i * cell_w
                pair_images = []
                for side, key in enumerate(("image_id_a", "image_id_b")):
                    item = inventory[candidate[key]]
                    raw = zf.read(item["archive_path"])
                    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        continue
                    pair_images.append(image)
                    thumb = cv2.resize(image, (270, 165), interpolation=cv2.INTER_AREA)
                    sheet[y:y + 165, x + 5 + side * 280:x + 275 + side * 280] = thumb
                    cv2.putText(sheet, item["label"][:25], (x + 6 + side * 280, y + 182), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1)
                    cv2.putText(sheet, item["image_id"][:12], (x + 6 + side * 280, y + 199), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1)
                if len(pair_images) == 2:
                    candidate["ssim_256"] = f"{ssim256(pair_images[0], pair_images[1]):.4f}"
                cv2.putText(sheet, f"#{start + local_i + 1} d={candidate['phash_distance']}", (x + 190, y + 207), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 200), 1)
            path = sheet_dir / f"candidates_{start + 1:05d}_{min(start + cols * rows_per_sheet, len(candidates)):05d}.jpg"
            cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    write_csv(output / "near_duplicate_candidates.csv", candidates, ["image_id_a", "image_id_b", "label_a", "label_b", "phash_distance", "ssim_256", "decision", "notes"])
    print(f"Rendered {len(candidates)} candidates in {sheet_dir}")


def ssim256(a: np.ndarray, b: np.ndarray) -> float:
    """Coarse grayscale SSIM for review; resizing makes it non-decisive."""
    a = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)
    b = cv2.resize(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    var_a = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a * mu_a
    var_b = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b * mu_b
    cov = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2))))


def overview_sheets(archive: Path, output: Path) -> None:
    """Deterministic class-stratified visual screen for borders/overlays/artifacts."""
    inventory = read_csv(output / "inventory.csv")
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in inventory:
        by_class[row["label"]].append(row)
    rng = random.Random(20261102)
    sheet_dir = output / "class_overviews"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for label in CLASSES:
            population = sorted(by_class[label], key=lambda row: row["image_id"])
            sampled = rng.sample(population, min(12, len(population)))
            sheet = np.full((3 * 210, 4 * 280, 3), 255, np.uint8)
            for i, row in enumerate(sampled):
                y, x = divmod(i, 4)
                raw = zf.read(row["archive_path"])
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                thumb = cv2.resize(image, (270, 180), interpolation=cv2.INTER_AREA)
                sheet[y * 210:y * 210 + 180, x * 280:x * 280 + 270] = thumb
                cv2.putText(sheet, row["image_id"][:12], (x * 280 + 3, y * 210 + 198), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
            cv2.imwrite(str(sheet_dir / f"{label}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Rendered {len(CLASSES)} class overview sheets in {sheet_dir}")


def artifact_audit(archive: Path, output: Path) -> None:
    """Exploratory fixed colour/position screen for ScopeGuide-like overlays."""
    inventory = read_csv(output / "inventory.csv")
    stats = []
    with zipfile.ZipFile(archive) as zf:
        for row in inventory:
            raw = zf.read(row["archive_path"])
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            lower_left = hsv[112:224, 0:78]
            green = (lower_left[:, :, 0] >= 35) & (lower_left[:, :, 0] <= 95) & (lower_left[:, :, 1] >= 60) & (lower_left[:, :, 2] >= 40)
            green_frac = float(np.mean(green))
            corners = np.concatenate((image[:40, :40].reshape(-1, 3), image[:40, -40:].reshape(-1, 3), image[-40:, :40].reshape(-1, 3), image[-40:, -40:].reshape(-1, 3)))
            black_frac = float(np.mean(np.max(corners, axis=1) < 25))
            stats.append({"image_id": row["image_id"], "label": row["label"], "green_fraction_lower_left": f"{green_frac:.5f}", "green_panel_screen_positive": int(green_frac >= .05), "black_corner_fraction": f"{black_frac:.5f}"})
    write_csv(output / "artifact_stats.csv", stats, ["image_id", "label", "green_fraction_lower_left", "green_panel_screen_positive", "black_corner_fraction"])
    summary = {}
    for label in CLASSES:
        part = [row for row in stats if row["label"] == label]
        summary[label] = {"n": len(part), "green_screen_positive": sum(row["green_panel_screen_positive"] for row in part), "green_screen_positive_fraction": sum(row["green_panel_screen_positive"] for row in part) / len(part), "mean_black_corner_fraction": sum(float(row["black_corner_fraction"]) for row in part) / len(part)}
    (output / "artifact_summary.json").write_text(json.dumps({"method": "224x224 resized BGR to HSV; lower-left 112x78; H35..95, S>=60, V>=40; positive if region fraction>=0.05. Exploratory screen, not validated overlay segmentation.", "by_class": summary}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("inspect", "contact-sheets", "overview-sheets", "artifact-audit", "split"))
    parser.add_argument("--archive", type=Path, default=Path("data/raw/kvasir-dataset-v2.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/phase3"))
    args = parser.parse_args()
    if args.command == "inspect":
        inspect(args.archive, args.output)
    elif args.command == "contact-sheets":
        contact_sheets(args.archive, args.output)
    elif args.command == "overview-sheets":
        overview_sheets(args.archive, args.output)
    elif args.command == "artifact-audit":
        artifact_audit(args.archive, args.output)
    else:
        split(args.output)


if __name__ == "__main__":
    main()


