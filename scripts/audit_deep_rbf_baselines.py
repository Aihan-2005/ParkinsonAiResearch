"""Strictly audit the 25 fold-specific WideResNet/Focal checkpoints before RBF.

The audit refuses to mix recovered checkpoints with newly trained checkpoints
when the original training recipe is not fully recorded or differs between
folds. It reads checkpoint metadata only and never loads validation/test images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from utils.io import sha256_file

FOLDS = tuple(range(1, 26))
REQUIRED_TRAINING_CONFIG = (
    "architecture", "pretrained", "freeze_policy", "label_source", "loss",
    "focal_gamma", "focal_alpha_mode", "alpha", "image_size", "batch_size",
    "num_workers", "lr", "backbone_lr", "weight_decay", "seed",
    "training_augmentation", "sampling",
)


def _load(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint root must be a dictionary")
    return payload


def _recipe(payload: dict[str, Any], path: Path, expected_manifest: str) -> dict[str, Any]:
    reasons: list[str] = []
    fold = payload.get("fold_id")
    if type(fold) is not int or fold not in FOLDS:
        reasons.append("invalid fold_id")
    if payload.get("fold_manifest_sha256") != expected_manifest:
        reasons.append("manifest SHA-256 mismatch")
    if payload.get("architecture") != "wide_resnet50_2":
        reasons.append("architecture is not wide_resnet50_2")
    if payload.get("pretrained_backbone") is not True:
        reasons.append("backbone is not marked ImageNet-pretrained")
    if payload.get("pretrained_weights") != "Wide_ResNet50_2_Weights.IMAGENET1K_V2":
        reasons.append("pretrained weights are not pinned to ImageNet1K_V2")
    if payload.get("freeze_policy") != "early":
        reasons.append("freeze_policy is not early")
    if payload.get("feature_dim") != 2048 or payload.get("num_classes") != 3:
        reasons.append("expected a 2048-D, three-class baseline")
    if payload.get("class_names") != ["control", "parkinson", "unknown"]:
        reasons.append("class mapping differs")
    if payload.get("label_source") != "consensus":
        reasons.append("label_source is not consensus")
    if payload.get("image_size") != 224:
        reasons.append("image_size is not 224")
    if payload.get("checkpoint_kind") not in {"last", "completed_weights"}:
        reasons.append("checkpoint_kind is not resumable/final weights")
    if not isinstance(payload.get("model_state_dict"), dict) or not payload["model_state_dict"]:
        reasons.append("model_state_dict is missing or empty")

    loss = payload.get("loss")
    expected_loss = {
        "name": "focal", "gamma": 2.0, "alpha_mode": "uniform",
        "alpha": [1.0, 1.0, 1.0],
    }
    if not isinstance(loss, dict) or loss != expected_loss:
        reasons.append(f"Focal configuration must equal {expected_loss}")

    preprocessing = payload.get("preprocessing")
    if not isinstance(preprocessing, dict):
        reasons.append("preprocessing metadata is missing")
        preprocessing_sha = None
    else:
        preprocessing_sha = preprocessing.get("sha256")
        config = preprocessing.get("config")
        if not preprocessing_sha or not isinstance(config, dict):
            reasons.append("preprocessing fingerprint/config is incomplete")
        elif config.get("version") != "spiral-full-frame-v1":
            reasons.append("preprocessing version differs from spiral-full-frame-v1")

    training = payload.get("training_config")
    if not isinstance(training, dict):
        reasons.append("training_config is missing")
        training = {}
    missing = [key for key in REQUIRED_TRAINING_CONFIG if key not in training]
    if missing:
        reasons.append(f"training_config lacks provenance fields: {missing}")
    expected_training_fields = {
        "architecture": "wide_resnet50_2",
        "pretrained": True,
        "freeze_policy": "early",
        "label_source": "consensus",
        "loss": "focal",
        "focal_gamma": 2.0,
        "focal_alpha_mode": "uniform",
        "alpha": [1.0, 1.0, 1.0],
        "image_size": 224,
    }
    for key, expected in expected_training_fields.items():
        if training.get(key) != expected:
            reasons.append(f"training_config.{key} must equal {expected!r}")
    if training.get("sampling") != "class_balanced":
        reasons.append("baseline sampling is not class_balanced")
    augmentation = training.get("training_augmentation")
    if not isinstance(augmentation, dict) or augmentation.get("version") != "spiral-conventional-augmentation-v1":
        reasons.append("conventional thesis augmentation metadata is missing")

    if reasons:
        raise ValueError(f"{path}: " + "; ".join(reasons))

    # Values that should be identical across folds. Fold-specific checkpoint
    # weights and validation scores are deliberately excluded.
    return {
        "architecture": payload["architecture"],
        "pretrained_weights": payload["pretrained_weights"],
        "freeze_policy": payload["freeze_policy"],
        "feature_dim": payload["feature_dim"],
        "class_names": payload["class_names"],
        "label_source": payload["label_source"],
        "loss": loss,
        "image_size": payload["image_size"],
        "preprocessing_sha256": preprocessing_sha,
        "training_config": training,
        "epoch": int(payload.get("epoch", -1)),
    }


def audit_baseline_directory(
    baseline_dir: Path,
    manifest: Path,
    baseline_glob: str = "*_last.pt",
) -> dict[str, Any]:
    expected_manifest = sha256_file(manifest)
    by_fold: dict[int, list[Path]] = {fold: [] for fold in FOLDS}
    ignored: list[str] = []
    for path in sorted(baseline_dir.glob(baseline_glob)):
        try:
            payload = _load(path)
        except Exception as exc:
            ignored.append(f"{path}: cannot read checkpoint ({exc})")
            continue
        fold = payload.get("fold_id")
        if type(fold) is int and fold in by_fold:
            by_fold[fold].append(path)

    missing = [fold for fold, paths in by_fold.items() if not paths]
    duplicates = {
        str(fold): [str(path) for path in paths]
        for fold, paths in by_fold.items() if len(paths) > 1
    }
    errors: list[str] = []
    if missing:
        errors.append(f"missing baseline folds: {missing}")
    if duplicates:
        errors.append(f"multiple baselines found for folds: {duplicates}")

    folds: dict[str, dict[str, Any]] = {}
    canonical_recipe: dict[str, Any] | None = None
    canonical_fold: int | None = None
    if not missing and not duplicates:
        for fold in FOLDS:
            path = by_fold[fold][0]
            try:
                payload = _load(path)
                recipe = _recipe(payload, path, expected_manifest)
            except Exception as exc:
                errors.append(str(exc))
                folds[str(fold)] = {"path": str(path), "valid": False, "error": str(exc)}
                continue
            if canonical_recipe is None:
                canonical_recipe, canonical_fold = recipe, fold
            elif recipe != canonical_recipe:
                errors.append(
                    f"fold {fold} recipe differs from fold {canonical_fold}; "
                    "do not mix these baselines in a pooled RBF experiment"
                )
            folds[str(fold)] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "valid": True,
                "epoch": recipe["epoch"],
                "training_config": recipe["training_config"],
            }

    return {
        "status": "ready" if not errors else "blocked",
        "manifest_sha256": expected_manifest,
        "baseline_directory": str(baseline_dir.resolve()),
        "baseline_glob": baseline_glob,
        "fold_count": len(folds),
        "folds": folds,
        "errors": errors,
        "ignored_files": ignored,
        "validation_loaded": False,
        "heldout_test_loaded_or_evaluated": False,
        "interpretation": (
            "All 25 Focal WideResNet baselines have complete, identical training provenance."
            if not errors else
            "Do not treat the 25-fold RBF result as one comparable experiment until the listed baseline issues are resolved."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*_last.pt")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.baseline_dir.is_dir():
        parser.error(f"baseline directory does not exist: {args.baseline_dir}")
    if not args.manifest.is_file():
        parser.error(f"manifest does not exist: {args.manifest}")

    report = audit_baseline_directory(args.baseline_dir, args.manifest, args.baseline_glob)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "fold_count": report["fold_count"],
        "errors": report["errors"],
        "report": str(args.output),
        "validation_loaded": False,
        "heldout_test_loaded_or_evaluated": False,
    }, indent=2, ensure_ascii=False))
    if report["status"] != "ready":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
