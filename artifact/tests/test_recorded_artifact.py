import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "artifact" / "data" / "phase3"
LOCKED = ROOT / "artifact" / "results" / "raw" / "locked_test_v1"
DERIVED = ROOT / "artifact" / "results" / "derived"


class RecordedArtifactTests(unittest.TestCase):
    def test_split_manifests_have_expected_counts(self):
        expected = {"train": 5598, "val": 1200, "test": 1200}
        for split, count in expected.items():
            with self.subTest(split=split):
                with (DATA / f"{split}_manifest.csv").open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), count)
                self.assertTrue(all(row.get("archive_path") and row.get("label") for row in rows))

    def test_split_ids_are_disjoint(self):
        ids = {}
        for split in ("train", "val", "test"):
            with (DATA / f"{split}_manifest.csv").open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            ids[split] = {row.get("image_id") or row.get("archive_path") for row in rows}
        self.assertTrue(ids["train"].isdisjoint(ids["val"]))
        self.assertTrue(ids["train"].isdisjoint(ids["test"]))
        self.assertTrue(ids["val"].isdisjoint(ids["test"]))

    def test_locked_metrics_describe_twelve_arms(self):
        metrics = json.loads((DERIVED / "locked_test_v1_metrics.json").read_text(encoding="utf-8"))
        arms = metrics["arm_metrics"]
        self.assertEqual(len(arms), 12)
        self.assertIn(metrics["primary_comparator"], arms)
        for record in arms.values():
            self.assertTrue(0 <= record["accuracy"] <= 1)
            self.assertTrue(0 <= record["macro_f1"] <= 1)

    def test_manifest_is_present(self):
        manifest = ROOT / "RESULT_MANIFEST.sha256"
        self.assertTrue(manifest.exists())
        self.assertGreater(len(manifest.read_text(encoding="utf-8").splitlines()), 100)


if __name__ == "__main__":
    unittest.main()
