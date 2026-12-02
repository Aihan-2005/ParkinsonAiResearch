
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
    if not 0.5 <= args.quantile <= 0.95:
        parser.error("quantile must be between 0.50 and 0.95")
    if not args.baseline_dir.is_dir() or not args.manifest.is_file() or not args.root.is_dir():
        parser.error("baseline-dir, manifest and root must exist")
    return args


def _describe(values: torch.Tensor, quantile: float) -> dict[str, float]:
    return {
        "count": int(values.numel()),
        "min": float(values.min()),
        "median": float(torch.quantile(values, 0.50)),
        "selected_quantile": float(torch.quantile(values, quantile)),
        "max": float(values.max()),
    }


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

    pooled_wrong_class: list[torch.Tensor] = []
    pooled_unknown_min: list[torch.Tensor] = []
    pooled_unknown_max: list[torch.Tensor] = []
    fold_reports: list[dict[str, Any]] = []

    for fold, baseline_path in baselines.items():
        print(f"Fold {fold:02d}: extracting TRAIN features only.")
        seed_everything(args.seed)
        backbone, source = load_baseline(
            baseline_path, args.manifest, device, fold_id=fold
        )
        training = extract_features(
            backbone, source,
            manifest=args.manifest,
            root=args.root,
            split="train",
            device=device,
            batch_size=args.feature_batch_size,
        )
        targets = training.targets.cpu()
        group_counts = deep_rbf_group_counts(targets, training.clinical_targets.cpu())
        missing_groups = [name for name in FOUR_GROUP_NAMES if group_counts[name] == 0]
        if missing_groups:
            raise ValueError(
                f"Fold {fold:02d} lacks required four-group training data: {missing_groups}; "
                f"counts={group_counts}. No margin report was written."
            )




        seed_everything(args.seed)
        head = DeepRBF(
            input_dim=2048,
            rbf_dim=args.rbf_dim,
            distance=args.distance,
            distance_power=args.distance_power,
        ).to(device).eval()
        with torch.no_grad():
            distances = head(training.features.to(device)).cpu()

        known_mask = targets < 2
        unknown_mask = targets == 2
        wrong_class_indices = 1 - targets[known_mask]
        wrong_class_distances = distances[known_mask, wrong_class_indices]
        unknown_min_distances = distances[unknown_mask].min(dim=1).values
        unknown_max_distances = distances[unknown_mask].max(dim=1).values

        if wrong_class_distances.numel() == 0 or unknown_min_distances.numel() == 0:
            raise ValueError(f"Fold {fold:02d} has no known or expert-Unknown TRAIN distances")
        if not all(torch.isfinite(value).all() for value in (
            wrong_class_distances, unknown_min_distances, unknown_max_distances
        )):
            raise ValueError(f"Fold {fold:02d} produced nonfinite initial distances")

        pooled_wrong_class.append(wrong_class_distances)
        pooled_unknown_min.append(unknown_min_distances)
        pooled_unknown_max.append(unknown_max_distances)
        fold_reports.append({
            "fold_id": fold,
            "baseline_path": str(baseline_path),
            "baseline_sha256": source["sha256"],
            "training_images": len(training.rows),
            "training_participants": len({row["participant_id"] for row in training.rows}),
            "four_group_counts": group_counts,
            "wrong_class_distance": _describe(wrong_class_distances, args.quantile),
            "unknown_nearest_class_distance": _describe(unknown_min_distances, args.quantile),
            "unknown_farthest_class_distance": _describe(unknown_max_distances, args.quantile),
        })
        del (backbone, head, training, distances, wrong_class_distances,
             unknown_min_distances, unknown_max_distances)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_wrong = torch.cat(pooled_wrong_class)
    all_unknown_min = torch.cat(pooled_unknown_min)
    all_unknown_max = torch.cat(pooled_unknown_max)
    known_margin = float(torch.quantile(all_wrong, args.quantile))
    # Rejected samples must be outside BOTH class clusters. The nearest class
    # distance is the limiting one; calibrating from max(d_control, d_parkinson)
    # can choose a margin that does not constrain the closer class at all.
    reject_margin = float(torch.quantile(all_unknown_min, args.quantile))
    if not (math.isfinite(known_margin) and known_margin > 0):
        raise ValueError(f"Invalid calibrated known margin: {known_margin}")
    if not (math.isfinite(reject_margin) and reject_margin > 0):
        raise ValueError(f"Invalid calibrated reject margin: {reject_margin}")

    report = {
        "format_version": "deep-rbf-margin-calibration-train-only-v2",
        "method": {
            "known_margin": "quantile of initial wrong-class distances for expert-known TRAIN examples",
            "reject_margin": (
                "quantile of min(d_control, d_parkinson) for expert-Unknown TRAIN examples; "
                "nearest-class distance is the limiting distance when pushing Unknown away from both classes"
            ),
            "initial_head": "class-specific affine DeepRBF with deterministic Xavier initialization",
            "quantile": args.quantile,
        },
        "known_margin": known_margin,
        "reject_margin": reject_margin,
        "rbf_config": {
            "input_dim": 2048,
            "rbf_dim": args.rbf_dim,
            "distance": args.distance,
            "distance_power": args.distance_power,
            "seed": args.seed,
        },
        "pooled_counts": {
            "wrong_class_distances": int(all_wrong.numel()),
            "unknown_examples": int(all_unknown_min.numel()),
        },
        "pooled_distributions": {
            "wrong_class_distance": _describe(all_wrong, args.quantile),
            "unknown_nearest_class_distance": _describe(all_unknown_min, args.quantile),
            "unknown_farthest_class_distance": _describe(all_unknown_max, args.quantile),
        },
        "folds": fold_reports,
        "manifest_sha256": sha256_file(args.manifest),
        "fold_ids": list(baselines),
        "validation_loaded": False,
        "heldout_test_loaded_or_evaluated": False,
        "interpretation": (
            "These margins are project-selected TRAIN-only initialization-scale heuristics. "
            "The thesis does not specify numeric margin values; do not describe these quantiles "
            "as thesis-reported hyperparameters."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "known_margin": known_margin,
        "reject_margin": reject_margin,
        "quantile": args.quantile,
        "folds": len(baselines),
        "validation_loaded": False,
        "heldout_test_loaded_or_evaluated": False,
        "report": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
