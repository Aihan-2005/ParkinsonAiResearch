"""Train DeepRBF on selected folds using fold-specific TRAIN-only margins."""
from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

from config import DATA, ROOT_DIR
from utils.baseline_checkpoints import discover_baselines


MARGIN_REPORT_VERSION = "deep-rbf-margin-calibration-train-only-v3-fold-specific"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*_last.pt")
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR / "outputs" / "deep_rbf")
    parser.add_argument("--margin-report", type=Path, required=True)
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--rbf-dim", type=int, default=64)
    parser.add_argument("--distance", choices=("l1", "l2"), default="l1")
    parser.add_argument("--distance-power", choices=("norm", "p_power"), default="norm")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin-fraction", type=float, default=0.25)
    parser.add_argument("--balance-groups", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--group-sampling", choices=("balanced_oversample", "none"), default="balanced_oversample")
    parser.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rotation-degrees", type=float, default=10.0)
    parser.add_argument("--horizontal-flip-prob", type=float, default=0.5)
    parser.add_argument("--vertical-flip-prob", type=float, default=0.0)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--allow-missing-groups", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--samples-per-group-per-batch", type=int, default=8)
    parser.add_argument("--allow-non-focal-baseline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.fold_start <= args.fold_end <= 25:
        parser.error("fold range must be between 1 and 25")
    if min(args.epochs, args.rbf_dim, args.feature_batch_size, args.samples_per_group_per_batch) < 1:
        parser.error("epochs, rbf-dim and batch sizes must be positive")
    if not math.isfinite(args.ranking_weight) or args.ranking_weight < 0:
        parser.error("ranking-weight must be finite and nonnegative")
    if not math.isfinite(args.ranking_margin_fraction) or not 0 < args.ranking_margin_fraction <= 1:
        parser.error("ranking-margin-fraction must be in (0, 1]")
    if not args.margin_report.is_file():
        parser.error(f"margin report does not exist: {args.margin_report}")
    if not args.baseline_dir.is_dir() or not args.manifest.is_file() or not args.root.is_dir():
        parser.error("baseline-dir, manifest and root must exist")
    return args


def main() -> None:
    args = parse_args()

    report = json.loads(args.margin_report.read_text(encoding="utf-8"))
    if report.get("format_version") != MARGIN_REPORT_VERSION:
        raise ValueError("Unsupported margin report. Recreate it with diagnose_deep_rbf_margins.py.")

    baselines = discover_baselines(args, require_comparable=True)
    missing = [fold for fold in baselines if str(fold) not in report.get("fold_margins", {})]
    if missing:
        raise ValueError(f"Margin report is missing fold(s): {missing}")

    for fold, baseline in baselines.items():
        output_dir = args.output_root / f"fold{fold:02d}_{args.distance}_{args.distance_power}"
        command = [
            sys.executable, "-m", "training.deep_rbf",
            "--baseline-checkpoint", str(baseline),
            "--fold-id", str(fold),
            "--manifest", str(args.manifest),
            "--root", str(args.root),
            "--output-dir", str(output_dir),
            "--margin-report", str(args.margin_report),
            "--epochs", str(args.epochs),
            "--rbf-dim", str(args.rbf_dim),
            "--distance", args.distance,
            "--distance-power", args.distance_power,
            "--beta", str(args.beta),
            "--ranking-weight", str(args.ranking_weight),
            "--ranking-margin-fraction", str(args.ranking_margin_fraction),
            "--group-sampling", args.group_sampling,
            "--rotation-degrees", str(args.rotation_degrees),
            "--horizontal-flip-prob", str(args.horizontal_flip_prob),
            "--vertical-flip-prob", str(args.vertical_flip_prob),
            "--noise-std", str(args.noise_std),
            "--lr", str(args.lr),
            "--weight-decay", str(args.weight_decay),
            "--seed", str(args.seed),
            "--device", args.device,
            "--feature-batch-size", str(args.feature_batch_size),
            "--samples-per-group-per-batch", str(args.samples_per_group_per_batch),
        ]

        command.append("--balance-groups" if args.balance_groups else "--no-balance-groups")
        command.append("--augmentation" if args.augmentation else "--no-augmentation")

        if args.allow_missing_groups:
            command.append("--allow-missing-groups")
        if args.allow_non_focal_baseline:
            command.append("--allow-non-focal-baseline")
        if args.resume and (output_dir / "last.pt").is_file():
            command.append("--resume")

        print(f"\nDeepRBF fold {fold:02d} | baseline: {baseline}")
        print(shlex.join(command))

        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
