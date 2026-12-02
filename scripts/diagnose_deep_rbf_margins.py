"""Calibrate separate DeepRBF margins using only each fold's TRAIN partition.

The report is intentionally fold-specific. A fold's margin is never estimated
from another fold, because that other fold may contain participants that are
held out for validation in the current fold.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from model.rbf import DeepRBF
from utils.baseline_checkpoints import discover_baselines
from utils.io import sha256_file
from utils.loops import select_device
from utils.reproducibility import seed_everything
from utils.representation_pipeline import extract_features, load_baseline
from utils.rbf_loss import FOUR_GROUP_NAMES, deep_rbf_group_counts


FORMAT_VERSION = "deep-rbf-margin-calibration-train-only-v3-fold-specific"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*_last.pt")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--rbf-dim", type=int, default=64)
    parser.add_argument("--distance", choices=("l1", "l2"), default="l1")
    parser.add_argument("--distance-power", choices=("norm", "p_power"), default="norm")
    parser.add_argument("--quantile", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not (1 <= args.fold_start <= args.fold_end <= 25):
        parser.error("fold range must satisfy 1 <= fold-start <= fold-end <= 25")
    if args.rbf_dim < 1 or args.feature_batch_size < 1:
        parser.error("rbf-dim and feature-batch-size must be positive")
    if not 0.50 <= args.quantile <= 0.95:
        parser.error("quantile must be between 0.50 and 0.95")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if not args.baseline_dir.is_dir():
        parser.error(f"baseline-dir does not exist: {args.baseline_dir}")
    if not args.manifest.is_file():
        parser.error(f"manifest does not exist: {args.manifest}")
    if not args.root.is_dir():
        parser.error(f"root does not exist: {args.root}")
    return args


def _describe(values: torch.Tensor, quantile: float) -> dict[str, float | int]:
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("Cannot describe an empty or non-vector distance tensor")
    values = values.detach().float().cpu()
    return {
        "count": int(values.numel()),
        "min": float(values.min().item()),
        "median": float(torch.quantile(values, 0.50).item()),
        "selected_quantile": float(torch.quantile(values, quantile).item()),
        "max": float(values.max().item()),
    }


def _positive_finite_margin(name: str, value: float, fold: int) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"Fold {fold:02d} produced invalid {name}: {value}. "
            "The selected TRAIN quantile must be finite and positive."
        )
    return value


def main() -> None:
    args = parse_args()
    discovery = SimpleNamespace(
        baseline_dir=args.baseline_dir,
        baseline_glob=args.baseline_glob,
        manifest=args.manifest,
        fold_start=args.fold_start,
        fold_end=args.fold_end,
        allow_non_focal_baseline=False,
    )
    baselines = discover_baselines(discovery, require_comparable=True)
    device = select_device(args.device)

    fold_reports: list[dict[str, Any]] = []
    fold_margins: dict[str, dict[str, float]] = {}
    common_input_dim: int | None = None

    for fold, baseline_path in baselines.items():
        print(f"Fold {fold:02d}: extracting TRAIN features only.")
        # Resetting to the same seed makes the initial RBF head comparable
        # across folds while keeping each fold's feature data isolated.
        seed_everything(args.seed)
        backbone, source = load_baseline(
            baseline_path,
            args.manifest,
            device,
            fold_id=fold,
        )
        training = extract_features(
            backbone,
            source,
            manifest=args.manifest,
            root=args.root,
            split="train",
            device=device,
            batch_size=args.feature_batch_size,
        )

        targets = training.targets.detach().cpu()
        clinical_targets = training.clinical_targets.detach().cpu()
        group_counts = deep_rbf_group_counts(targets, clinical_targets)
        missing_groups = [
            name for name in FOUR_GROUP_NAMES if group_counts[name] == 0
        ]
        if missing_groups:
            raise ValueError(
                f"Fold {fold:02d} lacks required four-group TRAIN data: "
                f"{missing_groups}; counts={group_counts}. "
                "No calibration report was written."
            )

        input_dim = int(source["feature_dim"])
        if common_input_dim is None:
            common_input_dim = input_dim
        elif input_dim != common_input_dim:
            raise ValueError(
                "Baseline feature dimensions differ across folds: "
                f"expected {common_input_dim}, found {input_dim} in fold {fold}"
            )

        seed_everything(args.seed)
        head = DeepRBF(
            input_dim=input_dim,
            rbf_dim=args.rbf_dim,
            distance=args.distance,
            distance_power=args.distance_power,
        ).to(device).eval()
        with torch.no_grad():
            distances = head(training.features.to(device)).detach().cpu()

        if distances.shape != (len(training.rows), 2):
            raise ValueError(
                f"Fold {fold:02d}: expected [N, 2] distances, got {tuple(distances.shape)}"
            )
        if not bool(torch.isfinite(distances).all()) or bool((distances < 0).any()):
            raise ValueError(f"Fold {fold:02d} produced invalid initial distances")

        known_mask = targets < 2
        unknown_mask = targets == 2
        wrong_class_indices = 1 - targets[known_mask]
        wrong_class_distances = distances[known_mask, wrong_class_indices]
        unknown_min_distances = distances[unknown_mask].min(dim=1).values
        unknown_max_distances = distances[unknown_mask].max(dim=1).values

        if wrong_class_distances.numel() == 0 or unknown_min_distances.numel() == 0:
            raise ValueError(
                f"Fold {fold:02d} has no known or expert-Unknown TRAIN distances"
            )

        # Calibrate only from this fold's TRAIN data. The nearest of the two
        # Unknown distances is the limiting distance: both class distances
        # must be pushed outside the rejection radius.
        known_margin = _positive_finite_margin(
            "known_margin",
            torch.quantile(wrong_class_distances.float(), args.quantile).item(),
            fold,
        )
        reject_margin = _positive_finite_margin(
            "reject_margin",
            torch.quantile(unknown_min_distances.float(), args.quantile).item(),
            fold,
        )

        fold_margins[str(fold)] = {
            "known_margin": known_margin,
            "reject_margin": reject_margin,
        }
        fold_reports.append(
            {
                "fold_id": int(fold),
                "baseline_path": str(baseline_path),
                "baseline_sha256": source["sha256"],
                "training_images": len(training.rows),
                "training_participants": len(
                    {row["participant_id"] for row in training.rows}
                ),
                "four_group_counts": group_counts,
                "known_margin": known_margin,
                "reject_margin": reject_margin,
                "wrong_class_distance": _describe(
                    wrong_class_distances, args.quantile
                ),
                "unknown_nearest_class_distance": _describe(
                    unknown_min_distances, args.quantile
                ),
                "unknown_farthest_class_distance": _describe(
                    unknown_max_distances, args.quantile
                ),
            }
        )

        print(
            f"Fold {fold:02d} | known_margin={known_margin:.6f} "
            f"| reject_margin={reject_margin:.6f}"
        )

        del backbone, head, training, distances
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {
        "format_version": FORMAT_VERSION,
        "method": {
            "scope": "separately calibrated within each fold's TRAIN partition",
            "known_margin": (
                "quantile of initial wrong-class distances for expert-known "
                "TRAIN examples in the same fold"
            ),
            "reject_margin": (
                "quantile of min(d_control, d_parkinson) for expert-Unknown "
                "TRAIN examples in the same fold"
            ),
            "initial_head": (
                "class-specific affine DeepRBF with deterministic Xavier initialization"
            ),
            "quantile": args.quantile,
            "no_cross_fold_pooling": True,
        },
        "rbf_config": {
            "input_dim": common_input_dim,
            "rbf_dim": args.rbf_dim,
            "distance": args.distance,
            "distance_power": args.distance_power,
            "seed": args.seed,
        },
        "fold_margins": fold_margins,
        "folds": fold_reports,
        "manifest_sha256": sha256_file(args.manifest),
        "fold_ids": [int(fold) for fold in baselines],
        "validation_loaded": False,
        "heldout_test_loaded_or_evaluated": False,
        "interpretation": (
            "These are project-selected TRAIN-only initialization-scale heuristics, "
            "calibrated independently for each fold. The thesis does not specify "
            "numeric margin values. Do not describe these quantiles as "
            "thesis-reported hyperparameters."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "format_version": FORMAT_VERSION,
                "fold_margins": fold_margins,
                "quantile": args.quantile,
                "folds": len(baselines),
                "validation_loaded": False,
                "heldout_test_loaded_or_evaluated": False,
                "report": str(args.output),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
