"""One reproducible train/validation run for any comparison arm; test images are never loaded."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from phase_3_verify_split import verify
from qgraph_xai.data import KvasirZipDataset
from qgraph_xai.metrics import classification_metrics
from qgraph_xai.models import ARMS, QGraphModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def data_loaders(batch: int, workers: int, pilot_limit: int | None) -> tuple[DataLoader, DataLoader]:
    train = KvasirZipDataset("train", check_lock=False)
    val = KvasirZipDataset("val", check_lock=False)
    if pilot_limit is not None:
        train = Subset(train, range(min(pilot_limit, len(train))))
        val = Subset(val, range(min(pilot_limit, len(val))))
    return (
        DataLoader(train, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True, persistent_workers=workers > 0),
        DataLoader(val, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True, persistent_workers=workers > 0),
    )


def make_optimizer(model: QGraphModel, stage: str, head_lr: float) -> torch.optim.Optimizer:
    backbone = []
    head = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (backbone if name.startswith(("b3.", "resnet.")) else head).append(parameter)
    groups = [{"params": head, "lr": head_lr}]
    if backbone:
        groups.append({"params": backbone, "lr": 3e-5})
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def epoch_train(model, loader, optimizer, scaler, device, *, amp: bool, accumulation: int) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    seen = 0
    for index, (images, labels, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        group_start = (index // accumulation) * accumulation
        group_size = min(accumulation, len(loader) - group_start)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
        scaler.scale(loss / group_size).backward()
        if (index + 1) % accumulation == 0 or index + 1 == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.item()) * len(labels)
        seen += len(labels)
    return total_loss / seen


@torch.no_grad()
def evaluate(model, loader, device, *, amp: bool) -> tuple[dict, list[dict]]:
    model.eval()
    labels_all, preds_all, rows = [], [], []
    total_loss = 0.0
    for images, labels, ids in loader:
        images = images.to(device, non_blocking=True)
        labels_gpu = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels_gpu, reduction="sum")
        logits_cpu = logits.float().cpu().numpy()
        probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()
        predicted = np.argmax(probabilities, axis=1)
        total_loss += float(loss.item())
        labels_all.extend(labels.tolist())
        preds_all.extend(predicted.tolist())
        for image_id, target, prediction, logit, probability in zip(ids, labels.tolist(), predicted.tolist(), logits_cpu.tolist(), probabilities.tolist()):
            rows.append({"image_id": image_id, "label": target, "prediction": prediction, **{f"z{i}": value for i, value in enumerate(logit)}, **{f"p{i}": value for i, value in enumerate(probability)}})
    metrics = classification_metrics(labels_all, preds_all)
    metrics["cross_entropy"] = total_loss / len(labels_all)
    return metrics, rows


def save_predictions(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "label", "prediction", *[f"z{i}" for i in range(8)], *[f"p{i}" for i in range(8)]])
        writer.writeheader()
        writer.writerows(rows)


def rng_snapshot() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(ARMS), required=True)
    parser.add_argument("--seed", type=int, choices=[11, 23, 47], required=True)
    parser.add_argument("--head-lr", type=float, choices=[1e-4, 3e-4], required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--effective-batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4,
                        help="DataLoader worker processes (4 for the RTX 4050 laptop)")
    parser.add_argument("--max-a", type=int, default=30)
    parser.add_argument("--max-b", type=int, default=20)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--pilot", action="store_true", help="Write a short integration run separately from confirmatory runs")
    parser.add_argument("--pilot-limit", type=int, help="Use this many real train and validation images in a non-reportable pilot")
    parser.add_argument("--pilot-tag", type=str, help="Unique suffix for a non-reportable pilot run")
    parser.add_argument("--stop-after-one-epoch", action="store_true", help="Pilot-only interruption for resume verification")
    parser.add_argument("--resume", action="store_true", help="Resume this exact run from its last completed epoch")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    if args.effective_batch % args.batch:
        raise ValueError("Effective batch must be divisible by physical batch")
    if (args.pilot_limit is not None or args.pilot_tag is not None or args.stop_after_one_epoch) and not args.pilot:
        raise ValueError("Pilot limits and interruption are forbidden in confirmatory runs")
    if args.pilot_limit is not None and args.pilot_limit < args.batch:
        raise ValueError("Pilot limit must include at least one physical batch")
    verify(Path("data/phase3"), lock=False)
    set_seed(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA not available; use --allow-cpu only for a documented pilot")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    run_name = f"{args.arm}_seed{args.seed}_lr{args.head_lr:.0e}"
    if args.pilot_tag:
        if not args.pilot_tag.replace("_", "").isalnum():
            raise ValueError("Pilot tag must contain only letters, numbers, and underscores")
        run_name += f"_{args.pilot_tag}"
    phase = "phase4" if args.arm in {"B1", "B2", "B3", "B4", "B5"} else "phase7"
    run_dir = Path(f"runs/{phase}{'_pilots' if args.pilot else ''}") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "complete.json").exists():
        raise FileExistsError(f"Completed run already exists: {run_dir}")
    state_path = run_dir / "last_state.pt"
    config_path = run_dir / "config.json"
    if args.resume != state_path.exists():
        raise FileNotFoundError("Use --resume exactly when an incomplete last_state.pt exists")
    config = {
        **{key: value for key, value in vars(args).items() if key not in {"resume", "stop_after_one_epoch"}}, "run_name": run_name, "python": platform.python_version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "split_lock_sha256": hashlib.sha256(Path("data/phase3/split_lock.json").read_bytes()).hexdigest(),
    }
    if args.resume:
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        # DataLoader worker count is a runtime throughput setting, not a
        # model/training-protocol parameter; allow it to change on resume.
        saved_protocol = {k: v for k, v in saved_config.items() if k != "workers"}
        current_protocol = {k: v for k, v in config.items() if k != "workers"}
        if saved_protocol != current_protocol:
            raise ValueError("Resume config differs from the original run")
        resume_state = torch.load(state_path, map_location="cpu", weights_only=False)
    else:
        if config_path.exists() or (run_dir / "epochs.jsonl").exists():
            raise FileExistsError(f"Incomplete run exists; inspect before retrying: {run_dir}")
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        resume_state = None
    train_loader, val_loader = data_loaders(args.batch, args.workers, args.pilot_limit)
    model = QGraphModel(args.arm, pretrained=True).to(device)
    best_overall = tuple(resume_state["best_overall"]) if resume_state else (-1.0, math.inf, 10**9)
    best_stage = resume_state["best_stage"] if resume_state else None
    best_path = run_dir / "selected.pt"
    start_time = time.perf_counter()
    previous_seconds = resume_state["elapsed_seconds"] if resume_state else 0.0
    for stage, max_epochs in (("A", args.max_a), ("B", args.max_b)):
        if resume_state and stage < resume_state["stage"]:
            continue
        if resume_state and stage == resume_state["stage"]:
            if resume_state["stage_done"]:
                continue
            model.load_state_dict(resume_state["model"])
        elif stage == "B":
            model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        model.set_stage(stage)
        optimizer = make_optimizer(model, stage, args.head_lr)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        # Shared three-epoch warm-up, then cosine decay of each group's own LR.
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: min(1.0, (epoch + 1) / 3) if epoch < 3 else 0.5 * (1 + math.cos(math.pi * (epoch - 3) / max(1, max_epochs - 3))))
        stale = 0
        first_epoch = 1
        if resume_state and stage == resume_state["stage"]:
            optimizer.load_state_dict(resume_state["optimizer"])
            scaler.load_state_dict(resume_state["scaler"])
            scheduler.load_state_dict(resume_state["scheduler"])
            stale = resume_state["stale"]
            first_epoch = resume_state["epoch"] + 1
            restore_rng(resume_state["rng"])
        for epoch in range(first_epoch, max_epochs + 1):
            epoch_start = time.perf_counter()
            if amp:
                torch.cuda.reset_peak_memory_stats()
            train_loss = epoch_train(model, train_loader, optimizer, scaler, device, amp=amp, accumulation=args.effective_batch // args.batch)
            validation, rows = evaluate(model, val_loader, device, amp=amp)
            scheduler.step()
            score = (validation["macro_f1"], -validation["cross_entropy"], -epoch)
            previous = (best_overall[0], -best_overall[1], -best_overall[2])
            improved = score > previous
            if improved:
                best_overall = (validation["macro_f1"], validation["cross_entropy"], epoch)
                best_stage = stage
                torch.save(model.state_dict(), best_path)
                save_predictions(run_dir / "selected_val_predictions.csv", rows)
                stale = 0
            else:
                stale += 1
            entry = {"stage": stage, "epoch": epoch, "train_loss": train_loss, "validation": validation, "selected_improved": improved, "seconds": round(time.perf_counter() - epoch_start, 2), "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()) if amp else None}
            with (run_dir / "epochs.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry) + "\n")
            state = {
                "stage": stage, "epoch": epoch,
                "stage_done": stale >= args.patience or epoch == max_epochs,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "scheduler": scheduler.state_dict(),
                "best_overall": best_overall, "best_stage": best_stage,
                "stale": stale, "elapsed_seconds": previous_seconds + time.perf_counter() - start_time,
                "rng": rng_snapshot(),
            }
            temporary = state_path.with_suffix(".tmp")
            torch.save(state, temporary)
            os.replace(temporary, state_path)
            print(f"{run_name} {stage} {epoch}: train_loss={train_loss:.4f}, val_macro_f1={validation['macro_f1']:.4f}, val_ce={validation['cross_entropy']:.4f}, best={improved}", flush=True)
            if args.stop_after_one_epoch and stage == "A" and epoch == 1:
                print("Pilot stopped after a saved epoch; resume with --resume", flush=True)
                return
            if stale >= args.patience:
                break
    result = {"run_name": run_name, "selected_stage": best_stage, "selected_epoch": best_overall[2], "selected_macro_f1": best_overall[0], "selected_cross_entropy": best_overall[1], "seconds": round(previous_seconds + time.perf_counter() - start_time, 2), "checkpoint": str(best_path), "status": "complete"}
    (run_dir / "complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    state_path.unlink(missing_ok=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
