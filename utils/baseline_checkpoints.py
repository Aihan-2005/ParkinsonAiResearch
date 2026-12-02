"""Discover an unambiguous, manifest-matched WideResNet checkpoint per fold."""
from __future__ import annotations

import argparse
from typing import Any
from pathlib import Path

import torch
from utils.io import sha256_file


def discover_baselines(args: argparse.Namespace, *, require_comparable: bool = False) -> dict[int, Path]:
    expected_manifest = sha256_file(args.manifest)
    matches: dict[int, list[Path]] = {
        fold: [] for fold in range(args.fold_start, args.fold_end + 1)
    }

    recipes = {}
    for path in sorted(args.baseline_dir.glob(args.baseline_glob)):
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError(f"Could not read baseline checkpoint {path}: {exc}") from exc

        if not isinstance(checkpoint, dict):
            continue
        if checkpoint.get("architecture") != "wide_resnet50_2":
            continue
        if checkpoint.get("label_source") != "consensus":
            continue
        if checkpoint.get("num_classes") != 3 or checkpoint.get("feature_dim") != 2048:
            continue
        if checkpoint.get("fold_manifest_sha256") != expected_manifest:
            continue

        fold = checkpoint.get("fold_id")
        if type(fold) is not int or fold not in matches:
            continue

        loss = checkpoint.get("loss")
        is_focal = isinstance(loss, dict) and loss.get("name") == "focal"
        if not is_focal and not args.allow_non_focal_baseline:
            continue

        matches[fold].append(path)
        recipes[fold] = baseline_recipe(checkpoint)

    missing = [fold for fold, paths in matches.items() if not paths]
    duplicate = {
        fold: paths for fold, paths in matches.items() if len(paths) > 1
    }
    if missing:
        raise ValueError(
            "No matching fold-specific WideResNet/Focal checkpoint for folds "
            f"{missing}. Check --baseline-dir, --baseline-glob and manifest identity."
        )
    if duplicate:
        details = {
            fold: [str(path) for path in paths]
            for fold, paths in duplicate.items()
        }
        raise ValueError(
            "More than one baseline matches a fold. Narrow --baseline-glob or "
            f"move unselected runs elsewhere: {details}"
        )
    if require_comparable:
        assert_comparable_baseline_recipes(recipes)
    return {fold: paths[0] for fold, paths in matches.items()}


def baseline_recipe(payload: dict[str, Any]) -> dict | None:
    """Return comparable recipe metadata, or None when provenance is incomplete.

    This is recipe equality, not the stricter thesis-specific gamma-2 audit.
    Old baseline trainer omitted augmentation when disabled and sampling when shuffle.
    """
    training = payload.get("training_config")
    required = {"architecture", "pretrained", "freeze_policy", "label_source", "loss",
                "focal_gamma", "focal_alpha_mode", "alpha", "image_size", "batch_size",
                "num_workers", "lr", "backbone_lr", "weight_decay", "seed"}
    if not isinstance(training, dict) or not required.issubset(training):
        return None
    if type(payload.get("epoch")) is not int or payload["epoch"] < 1:
        return None
    if not isinstance(payload.get("loss"), dict) or not payload.get("preprocessing", {}).get("sha256"):
        return None
    normalized = {"training_augmentation": None, "sampling": "shuffle", **training}
    return {
        "training_config": normalized,
        "epoch": payload["epoch"],
        "loss": payload["loss"],
        "pretrained_weights": payload.get("pretrained_weights"),
        "freeze_policy": payload.get("freeze_policy"),
        "preprocessing_sha256": payload["preprocessing"]["sha256"],
    }


def assert_comparable_baseline_recipes(recipes: dict[int, dict | None]) -> None:
    """Fail closed when pooling multiple folds with mixed/unverified recipes."""
    if len(recipes) < 2:
        return
    missing = [fold for fold, recipe in recipes.items() if recipe is None]
    if missing:
        raise ValueError(f"Incomplete baseline training provenance for folds {missing}; cannot pool them")
    first = next(iter(recipes))
    different = [fold for fold, recipe in recipes.items() if recipe != recipes[first]]
    if different:
        raise ValueError(f"Baseline training recipe differs from fold {first}: {different}")
