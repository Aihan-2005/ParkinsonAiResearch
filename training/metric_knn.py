"""Train a CV04 contrastive or CV07 triplet projection followed by KNN."""
from __future__ import annotations

import argparse
import math
import shlex
import subprocess
import sys
from pathlib import Path

from config import ROOT_DIR
from training.representation import main as train_fold
from training.representation import parse_args as parse_training_options
from utils.baseline_checkpoints import discover_baselines
from utils.io import sha256_file, write_json
from utils.progress import emit_progress


def _run_folds(argv: list[str], *, method: str) -> None:
    cv07 = method == "triplet"
    cv04 = not cv07
    experiment = "CV07" if cv07 else "CV04"
    parser = argparse.ArgumentParser(
        description=f"Run {experiment} development folds and parameter experiments.",
        prog=f"python -m training.metric_knn {method} folds",
        epilog=f"See 'python -m training.metric_knn {method} --help' for the shared training options.",
        allow_abbrev=False,
    )
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*_last.pt")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR / "outputs" / experiment.lower())
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--margins", type=float, nargs="+")
    if cv04:
        parser.add_argument("--temperatures", type=float, nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    args, training_options = parser.parse_known_args(argv)
    if not 1 <= args.fold_start <= args.fold_end <= 25:
        parser.error("Fold range must be within development folds 1..25")

    managed_options = ("--branch", "--baseline-checkpoint", "--fold-id", "--output-dir",
                       "--margin", "--temperature")
    for option in training_options:
        flag = option.split("=", 1)[0]
        if flag.startswith("--") and any(name.startswith(flag) for name in managed_options):
            parser.error(f"{flag} is a single-fold option. Use the fold runner options shown in --help.")

    # Reuse the single-fold parser for defaults and validation before planning any jobs.
    recipe = parse_training_options([
        *training_options,
        "--baseline-checkpoint", str(args.baseline_dir),
        "--fold-id", str(args.fold_start),
    ], cv04=cv04, cv07=cv07)
    if not args.baseline_dir.is_dir() or not recipe.manifest.is_file():
        parser.error("Baseline directory and manifest must exist")

    use_temperatures = cv04 and recipe.contrastive_loss == "supcon"
    if use_temperatures:
        parameter = "temperature"
        values = args.temperatures or [recipe.temperature]
    else:
        parameter = "margin"
        values = args.margins or [recipe.margin]
    if any(not math.isfinite(value) or value <= 0 for value in values):
        parser.error("Temperatures/margins must be finite and positive")

    args.manifest = recipe.manifest
    args.allow_non_focal_baseline = recipe.allow_non_focal_baseline
    baselines = discover_baselines(args)
    objective = f"triplet_{recipe.triplet_mining}" if cv07 else recipe.contrastive_loss
    common = [
        "--manifest", str(recipe.manifest), "--root", str(recipe.root),
        "--epochs", str(recipe.epochs), "--embedding-dim", str(recipe.embedding_dim),
        "--normalize" if recipe.normalize else "--no-normalize",
        "--lr", str(recipe.lr), "--weight-decay", str(recipe.weight_decay),
        "--seed", str(recipe.seed), "--device", recipe.device,
        "--feature-batch-size", str(recipe.feature_batch_size),
        "--knn-k", str(recipe.knn_k), "--distance", recipe.distance,
        "--knn-weighting", recipe.knn_weighting,
    ]
    if cv07:
        common.extend(["--triplet-mining", recipe.triplet_mining,
                       "--positive-policy", recipe.positive_policy])
    else:
        common.extend(["--contrastive-loss", recipe.contrastive_loss, "--pair-policy", recipe.pair_policy])
    if recipe.allow_non_focal_baseline:
        common.append("--allow-non-focal-baseline")
    if recipe.progress_json:
        common.append("--progress-json")

    plan = []
    for value in sorted(set(values)):
        candidate = f"{objective}_{parameter}{value:g}"
        for fold, baseline in baselines.items():
            output = args.output_root / candidate / f"fold{fold:02d}"
            command = [
                sys.executable, "-u", "-m", "training.metric_knn", method,
                "--baseline-checkpoint", str(baseline), "--fold-id", str(fold),
                "--output-dir", str(output), f"--{parameter}", str(value), *common,
            ]
            if recipe.resume and (output / "last.pt").is_file():
                command.append("--resume")
            plan.append({"candidate": candidate, "fold": fold, "command": command})

    if not args.dry_run:
        write_json(args.output_root / "run_plan.json", {
            "manifest_sha256": sha256_file(recipe.manifest), "runs": plan,
            "test_partition_loaded_or_evaluated": False,
        })
    for entry in plan:
        fold = entry["fold"]
        print(f"{experiment} | {entry['candidate']} | fold {fold:02d}", flush=True)
        print(shlex.join(entry["command"]), flush=True)
        if args.dry_run:
            continue
        if recipe.progress_json:
            emit_progress("fold_start", fold=fold)
        result = subprocess.run(entry["command"], check=False)
        if recipe.progress_json:
            emit_progress("fold_end", fold=fold, return_code=result.returncode)
        if result.returncode:
            raise SystemExit(f"{experiment} fold {fold} failed. Fix the issue and rerun with --resume.")


def main(argv: list[str] | None = None) -> None:
    options = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Add 'folds' after the method to train across a range of development folds.",
    )
    parser.add_argument("method", choices=("contrastive", "triplet"))
    method = parser.parse_args(options[:1]).method
    if options[1:2] == ["folds"]:
        _run_folds(options[2:], method=method)
    else:
        train_fold(options[1:], cv04=method == "contrastive", cv07=method == "triplet")


if __name__ == "__main__":
    main()
