"""Recompute saved validation logits from a selected model checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from qgraph_xai.data import KvasirZipDataset
from qgraph_xai.models import ARMS, QGraphModel
from train_baseline_matrix import evaluate, save_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Use CPU for a parity-checked diagnostic; CUDA AMP checkpoints may require --device cuda")
    args = parser.parse_args()
    if not (args.run_dir / "complete.json").exists():
        raise RuntimeError("Only export from a completed selected run")
    config = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    if config["arm"] != args.arm:
        raise ValueError("Arm differs from run config")
    dataset = KvasirZipDataset("val")
    loader = DataLoader(dataset, batch_size=config["batch"], shuffle=False, num_workers=0)
    cuda_ready = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if args.device == "cuda" and not cuda_ready:
        raise RuntimeError("CUDA was requested but no visible CUDA device is available")
    device_name = "cuda" if args.device == "cuda" or (args.device == "auto" and cuda_ready) else "cpu"
    device = torch.device(device_name)
    model = QGraphModel(args.arm, pretrained=False).to(device)
    model.load_state_dict(torch.load(args.run_dir / "selected.pt", map_location=device, weights_only=True))
    metrics, rows = evaluate(model, loader, device, amp=device.type == "cuda")
    assert len(rows) == len(dataset) == 1200
    with (args.run_dir / "selected_val_predictions.csv").open(newline="", encoding="utf-8") as handle:
        saved = list(csv.DictReader(handle))
    assert [row["image_id"] for row in rows] == [row["image_id"] for row in saved]
    differences = np.asarray([[abs(row[f"p{i}"] - float(prior[f"p{i}"])) for i in range(8)] for row, prior in zip(rows, saved)])
    max_difference = float(differences.max())
    if max_difference > 1e-4:
        raise AssertionError(f"Selected checkpoint probabilities differ from stored validation predictions: {max_difference}")
    out = args.run_dir / "selected_val_logits.csv"
    save_predictions(out, rows)
    print(json.dumps({"status": "pass", "device": device.type, "validation_images": len(rows), "max_probability_difference": max_difference, "macro_f1": metrics["macro_f1"], "logit_csv": str(out)}, indent=2))


if __name__ == "__main__":
    main()


