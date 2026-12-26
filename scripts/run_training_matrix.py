"""Run the fixed Kvasir comparison matrix sequentially on one laptop GPU."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import psutil

from verify_data_split import verify


ARMS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "A1", "A2", "A3", "A5")
SEEDS = (11, 23, 47)
HEAD_LRS = (1e-4, 3e-4)


def run_dir(arm: str, seed: int, lr: float) -> Path:
    phase = "phase4" if arm in {"B1", "B2", "B3", "B4", "B5"} else "phase7"
    return Path("runs") / phase / f"{arm}_seed{seed}_lr{lr:.0e}"


def candidate_lrs_for_arm(arm: str) -> tuple[float, ...]:
    """Return the protocol-prespecified rates available for this arm."""
    if arm in {"B6", "B7", "B8", "A1", "A2", "A3", "A5"}:
        selection_path = Path("results/raw/phase7_common_lr_selection.json")
        if selection_path.exists():
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            return (float(selection["selected_head_lr"]),)
    return HEAD_LRS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-new-runs", type=int, help="Stop after launching this many unfinished runs")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers for each run")
    parser.add_argument("--batch", type=int, default=4, help="Physical image batch size")
    parser.add_argument("--effective-batch", type=int, default=16, help="Gradient-accumulated batch size")
    parser.add_argument("--single-common-lr", action="store_true",
                        help="After auditing Phase 4, choose one LR by mean B1-B5 validation macro-F1 and use it for all requested Phase 7 arms")
    parser.add_argument("--wait-for-pid", type=int, help="Wait for the already running B1 process before launching other runs")
    parser.add_argument("--wait-for-matrix-pid", type=int, help="Wait for the Phase 4 matrix, audit every completed B1â€“B5 validation run, then launch the requested arms")
    parser.add_argument("--retry-failures", type=int, default=3,
                        help="Retry a failed child run this many times before aborting (default: 3)")
    args = parser.parse_args()
    if args.wait_for_pid is not None and args.wait_for_matrix_pid is not None:
        parser.error("Choose only one wait condition")
    if args.workers < 0 or args.batch < 1 or args.effective_batch < args.batch or args.effective_batch % args.batch:
        parser.error("Require workers >= 0 and effective batch to be a positive multiple of physical batch")
    if args.single_common_lr and (args.wait_for_matrix_pid is None or not set(args.arms) <= {"B6", "B7", "B8", "A1", "A2", "A3", "A5"}):
        parser.error("--single-common-lr requires the Phase 4 wait gate and Phase 7 arms only")
    verify(Path("data/phase3"), lock=False)
    if args.wait_for_pid is not None:
        if not psutil.pid_exists(args.wait_for_pid):
            raise RuntimeError(f"Expected active training PID is absent: {args.wait_for_pid}")
        process = psutil.Process(args.wait_for_pid)
        command_line = process.cmdline()
        if not any("train_baseline_matrix.py" in part for part in command_line):
            raise RuntimeError(f"PID {args.wait_for_pid} is not the expected training process: {command_line}")
        print(f"Waiting for active training PID {args.wait_for_pid}: {' '.join(command_line)}", flush=True)
        try:
            process.wait()
        except psutil.NoSuchProcess:
            pass
        existing = run_dir("B1", 11, 3e-4)
        if not (existing / "complete.json").exists():
            raise RuntimeError(f"Existing training process exited without a completion marker: {existing}")
        print(f"Existing B1 run completed: {existing}", flush=True)
    if args.wait_for_matrix_pid is not None:
        if not psutil.pid_exists(args.wait_for_matrix_pid):
            raise RuntimeError(f"Expected Phase 4 matrix PID is absent: {args.wait_for_matrix_pid}")
        process = psutil.Process(args.wait_for_matrix_pid)
        command_line = process.cmdline()
        if not any("run_training_matrix.py" in part for part in command_line) or not all(
            arm in command_line for arm in ("B1", "B2", "B3", "B4", "B5")
        ):
            raise RuntimeError(f"PID {args.wait_for_matrix_pid} is not the B1â€“B5 matrix: {command_line}")
        print(f"Waiting for Phase 4 matrix PID {args.wait_for_matrix_pid}", flush=True)
        try:
            process.wait()
        except psutil.NoSuchProcess:
            pass
        phase4 = tuple(itertools.product(("B1", "B2", "B3", "B4", "B5"), SEEDS, HEAD_LRS))
        missing = [str(run_dir(arm, seed, lr)) for arm, seed, lr in phase4
                   if not (run_dir(arm, seed, lr) / "complete.json").exists()]
        if missing:
            raise RuntimeError(f"Phase 4 matrix ended before its 30 runs completed; Phase 7 will not start: {missing[:5]}")
        from audit_completed_validation_runs import audit_run, read_csv
        manifest = read_csv(Path("data/phase3/val_manifest.csv"))
        class_index = {name: i for i, name in enumerate(sorted({row["label"] for row in manifest}))}
        for arm, seed, lr in phase4:
            audit_run(run_dir(arm, seed, lr), manifest, class_index)
        print("Phase 4 handoff audit passed for all 30 real-validation runs", flush=True)
        legacy_dir = run_dir("B1", 11, 3e-4)
        logits_path = legacy_dir / "selected_val_logits.csv"
        export_record_path = Path("results/raw/phase4_legacy_logits_export_audit.json")
        prior_export = json.loads(export_record_path.read_text(encoding="utf-8")) if export_record_path.exists() else None
        logits_sha = hashlib.sha256(logits_path.read_bytes()).hexdigest() if logits_path.exists() else None
        export_hashes = {
            "checkpoint_sha256": hashlib.sha256((legacy_dir / "selected.pt").read_bytes()).hexdigest(),
            "probability_csv_sha256": hashlib.sha256((legacy_dir / "selected_val_predictions.csv").read_bytes()).hexdigest(),
            "validation_manifest_sha256": hashlib.sha256(Path("data/phase3/val_manifest.csv").read_bytes()).hexdigest(),
            "split_lock_sha256": hashlib.sha256(Path("data/phase3/split_lock.json").read_bytes()).hexdigest(),
            "export_script_sha256": hashlib.sha256(Path("export_selected_validation_logits.py").read_bytes()).hexdigest(),
        }
        export_is_current = prior_export is not None and logits_sha is not None and all(
            prior_export.get(name) == value for name, value in export_hashes.items()
        ) and prior_export.get("logits_sha256") == logits_sha
        if not export_is_current:
            command = [sys.executable, "export_selected_validation_logits.py", "--arm", "B1",
                       "--run-dir", str(legacy_dir), "--device", "cuda"]
            print("EXPORT legacy B1 CUDA validation logits: " + " ".join(command), flush=True)
            exported = subprocess.run(command, capture_output=True, text=True)
            if exported.returncode != 0:
                raise RuntimeError(f"Legacy CUDA validation-logit export failed: {exported.stderr[-2000:]}")
            export_result = json.loads(exported.stdout)
            if export_result.get("status") != "pass" or export_result.get("validation_images") != 1200:
                raise RuntimeError(f"Legacy CUDA validation-logit export returned an invalid audit: {export_result}")
            export_record = {
                **export_result,
                "run": str(legacy_dir),
                "logits_sha256": hashlib.sha256(logits_path.read_bytes()).hexdigest(),
                **export_hashes,
            }
            export_record_path.parent.mkdir(parents=True, exist_ok=True)
            export_record_path.write_text(json.dumps(export_record, indent=2), encoding="utf-8")
            print("CUDA validation-logit parity audit passed; record=" + str(export_record_path), flush=True)
        else:
            print(f"Legacy CUDA validation-logit export already audited: {logits_path}", flush=True)
    learning_rates = HEAD_LRS
    if args.single_common_lr:
        totals = {lr: [] for lr in HEAD_LRS}
        source_results = []
        for arm, seed, lr in itertools.product(("B1", "B2", "B3", "B4", "B5"), SEEDS, HEAD_LRS):
            source_dir = run_dir(arm, seed, lr)
            completion_path = source_dir / "complete.json"
            result = json.loads(completion_path.read_text(encoding="utf-8"))
            score = float(result["selected_macro_f1"])
            totals[lr].append(score)
            source_results.append({
                "run": str(source_dir), "selected_macro_f1": score,
                "complete_sha256": hashlib.sha256(completion_path.read_bytes()).hexdigest(),
            })
        means = {f"{lr:.0e}": sum(values) / len(values) for lr, values in totals.items()}
        chosen_lr = max(HEAD_LRS, key=lambda lr: (sum(totals[lr]) / len(totals[lr]), -lr))
        split_lock = Path("data/phase3/split_lock.json")
        selection = {
            "rule": "Choose the head learning rate with the highest unweighted mean selected validation macro-F1 across B1-B5 and seeds 11, 23, 47; ties choose the smaller LR. Apply this single LR to every requested Phase 7 arm.",
            "source_runs": 30,
            "source_results": source_results,
            "mean_validation_macro_f1": means,
            "selected_head_lr": chosen_lr,
            "split_lock_sha256": hashlib.sha256(split_lock.read_bytes()).hexdigest(),
        }
        selection_path = Path("results/raw/phase7_common_lr_selection.json")
        selection_path.parent.mkdir(parents=True, exist_ok=True)
        selection_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
        learning_rates = (chosen_lr,)
        print(f"Common Phase 7 LR selected: {chosen_lr:.0e}; means={means}; record={selection_path}", flush=True)
    launched = 0
    # Phase 7 arms use the audited common LR when it is available; Phase 4
    # arms retain the full two-rate search.  This keeps the protocol gate
    # enforceable even when the controller is launched without --single-common-lr.
    for arm, seed in itertools.product(args.arms, SEEDS):
        arm_learning_rates = (candidate_lrs_for_arm(arm)
                              if arm not in {"B1", "B2", "B3", "B4", "B5"}
                              else learning_rates)
        for lr in arm_learning_rates:
            directory = run_dir(arm, seed, lr)
            if (directory / "complete.json").exists():
                result = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
                if result.get("status") != "complete":
                    raise ValueError(f"Malformed completion marker: {directory}")
                print(f"SKIP complete {directory}", flush=True)
                continue
            command = [sys.executable, "train_baseline_matrix.py", "--arm", arm, "--seed", str(seed), "--head-lr", str(lr),
                       "--batch", str(args.batch), "--effective-batch", str(args.effective_batch), "--workers", str(args.workers)]
            if (directory / "last_state.pt").exists():
                command.append("--resume")
            elif (directory / "config.json").exists() or (directory / "epochs.jsonl").exists():
                raise RuntimeError(f"Incomplete run without resumable state; inspect before proceeding: {directory}")
            if args.dry_run:
                print("WOULD RUN " + " ".join(command), flush=True)
                continue
            if args.max_new_runs is not None and launched >= args.max_new_runs:
                break
            verify(Path("data/phase3"), lock=False)
            log_dir = Path("runs/matrix_logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            attempts = 0
            while not (directory / "complete.json").exists():
                attempts += 1
                print(f"START attempt {attempts}: " + " ".join(command), flush=True)
                with (log_dir / f"{directory.name}.stdout.log").open("a", encoding="utf-8") as log:
                    log.write(f"\\n=== controller attempt {attempts} ===\\n")
                    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                        assert process.stdout is not None
                        for line in process.stdout:
                            print(line, end="", flush=True)
                            log.write(line)
                            log.flush()
                        code = process.wait()
                if (directory / "complete.json").exists():
                    break
                if code != 0 and attempts >= max(1, args.retry_failures):
                    raise RuntimeError(f"Run failed after {attempts} attempts (exit {code}): {directory}")
                if attempts >= max(1, args.retry_failures):
                    raise RuntimeError(f"Run ended without completion marker after {attempts} attempts: {directory}")
                print(f"Run did not complete; retrying from checkpoint: {directory}", flush=True)
            launched += 1
    print(f"Matrix command finished; new runs launched: {launched}", flush=True)


if __name__ == "__main__":
    main()


