

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

from model.deep_rbf_system import BUNDLE_FORMAT_VERSION
from utils.io import sha256_file

CLASS_NAMES = ["control", "parkinson", "unknown"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True,
                        help="Drive folder containing foldXX_l1_norm/combined_model.pt")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.fold_start <= args.fold_end <= 25):
        parser.error("fold range must satisfy 1 <= fold-start <= fold-end <= 25")
    if not args.bundle_root.is_dir():
        parser.error(f"bundle root does not exist: {args.bundle_root}")
    if not args.manifest.is_file():
        parser.error(f"manifest does not exist: {args.manifest}")
    return args


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _baseline_checkpoint(bundle: dict[str, Any], bundle_path: Path,
                         expected_fold: int, manifest_sha256: str,
                         bundle_sha256: str) -> dict[str, Any]:
    _require(bundle.get("format_version") == BUNDLE_FORMAT_VERSION,
             f"Unsupported bundle format in {bundle_path}")
    _require(bundle.get("fold_id") == expected_fold,
             f"Bundle fold mismatch in {bundle_path}: expected {expected_fold}")

    baseline = bundle.get("baseline")
    deep_rbf = bundle.get("deep_rbf")
    _require(isinstance(baseline, dict), f"Missing baseline section in {bundle_path}")
    _require(isinstance(deep_rbf, dict), f"Missing DeepRBF section in {bundle_path}")

    required = (
        "architecture", "freeze_policy", "feature_dim", "num_classes",
        "class_names", "label_source", "loss", "epoch", "fold_id",
        "fold_manifest_sha256", "image_size", "preprocessing",
        "checkpoint_sha256", "model_state_dict",
    )
    missing = [key for key in required if key not in baseline]
    _require(not missing, f"Baseline metadata missing {missing} in {bundle_path}")

    _require(baseline["architecture"] == "wide_resnet50_2",
             f"Unexpected baseline architecture in {bundle_path}")
    _require(baseline["freeze_policy"] == "early",
             f"Expected the freeze-early baseline in {bundle_path}")
    _require(baseline["fold_id"] == expected_fold,
             f"Baseline fold mismatch in {bundle_path}")
    _require(baseline["feature_dim"] == 2048 and baseline["num_classes"] == 3,
             f"Unexpected baseline dimensions in {bundle_path}")
    _require(baseline["class_names"] == CLASS_NAMES,
             f"Class mapping mismatch in {bundle_path}")
    _require(baseline["label_source"] == "consensus",
             f"Expected consensus labels in {bundle_path}")
    _require(
        isinstance(baseline["loss"], dict)
        and baseline["loss"].get("name") == "focal"
        and baseline["loss"].get("gamma") == 2.0
        and baseline["loss"].get("alpha_mode") == "uniform"
        and baseline["loss"].get("alpha") == [1.0, 1.0, 1.0],
        f"Expected the previous gamma=2, uniform-alpha Focal baseline in {bundle_path}",
    )
    _require(baseline["image_size"] == 224,
             f"Expected image_size=224 in {bundle_path}")
    _require(
        baseline["preprocessing"].get("config", {}).get("version") == "spiral-full-frame-v1",
        f"Unexpected preprocessing version in {bundle_path}",
    )
    _require(baseline["fold_manifest_sha256"] == manifest_sha256,
             f"Manifest SHA-256 mismatch in {bundle_path}")
    _require(deep_rbf.get("fold_id") == expected_fold,
             f"DeepRBF fold mismatch in {bundle_path}")
    _require(deep_rbf.get("baseline_sha256") == baseline["checkpoint_sha256"],
             f"Bundle baseline provenance mismatch in {bundle_path}")
    _require(deep_rbf.get("manifest_sha256") == manifest_sha256,
             f"DeepRBF manifest mismatch in {bundle_path}")
    _require(isinstance(baseline["model_state_dict"], dict)
             and bool(baseline["model_state_dict"]),
             f"Baseline model_state_dict is empty in {bundle_path}")


    return {
        "checkpoint_kind": "completed_weights",
        "optimizer_removed": True,
        "model_state_dict": baseline["model_state_dict"],
        "architecture": baseline["architecture"],
        "pretrained_backbone": True,
        "pretrained_weights": "Wide_ResNet50_2_Weights.IMAGENET1K_V2",
        "freeze_policy": baseline["freeze_policy"],
        "feature_dim": baseline["feature_dim"],
        "class_names": baseline["class_names"],
        "num_classes": baseline["num_classes"],
        "label_source": baseline["label_source"],
        "loss": baseline["loss"],
        "training_config": {
            "recovered_from_previous_deep_rbf_bundle": True,
            "original_baseline_checkpoint_sha256": baseline["checkpoint_sha256"],
        },
        "image_size": baseline["image_size"],
        "preprocessing": baseline["preprocessing"],
        "fold_id": expected_fold,
        "fold_manifest_sha256": manifest_sha256,
        "seed": 42,
        "epoch": baseline["epoch"],
        "selection_policy": "recovered_baseline_weights_from_previous_deep_rbf_bundle",
        "source_checkpoint_sha256": baseline["checkpoint_sha256"],
        "source_bundle_path": str(bundle_path.resolve()),
        "source_bundle_sha256": bundle_sha256,
    }


def main() -> None:
    args = parse_args()
    manifest_sha256 = sha256_file(args.manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    recovered: list[dict[str, Any]] = []
    missing: list[int] = []
    for fold in range(args.fold_start, args.fold_end + 1):
        bundle_path = args.bundle_root / f"fold{fold:02d}_l1_norm" / "combined_model.pt"
        if not bundle_path.is_file():
            missing.append(fold)
            print(f"Fold {fold:02d}: no old combined bundle; baseline weights need regeneration.")
            continue

        output_path = args.output_dir / (
            f"wide_resnet50_2_consensus_focal_fold{fold:02d}_recovered_last.pt"
        )
        bundle_sha256 = sha256_file(bundle_path)

        if output_path.is_file() and not args.overwrite:
            existing = torch.load(output_path, map_location="cpu", weights_only=True)
            if (
                existing.get("fold_id") == fold
                and existing.get("fold_manifest_sha256") == manifest_sha256
                and existing.get("source_bundle_sha256") == bundle_sha256
                and existing.get("checkpoint_kind") == "completed_weights"
            ):
                recovered.append({
                    "fold_id": fold,
                    "output": str(output_path),
                    "status": "already_recovered",
                    "source_bundle_sha256": bundle_sha256,
                    "source_checkpoint_sha256": existing.get("source_checkpoint_sha256"),
                })
                print(f"Fold {fold:02d}: existing recovered baseline is valid; skipping.")
                continue
            raise FileExistsError(
                f"{output_path} already exists but does not match this source bundle. "
                "Move it aside or rerun with --overwrite deliberately."
            )

        print(f"Fold {fold:02d}: reading {bundle_path.name} ({bundle_path.stat().st_size / 1e6:.1f} MB)")
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        checkpoint = _baseline_checkpoint(
            bundle, bundle_path, fold, manifest_sha256, bundle_sha256
        )
        temporary = output_path.with_name(output_path.name + ".tmp")
        try:
            torch.save(checkpoint, temporary)
            os.replace(temporary, output_path)
        finally:
            if temporary.exists():
                temporary.unlink()
        extracted_sha256 = sha256_file(output_path)
        recovered.append({
            "fold_id": fold,
            "output": str(output_path),
            "status": "recovered",
            "source_bundle_sha256": bundle_sha256,
            "source_checkpoint_sha256": checkpoint["source_checkpoint_sha256"],
            "extracted_checkpoint_sha256": extracted_sha256,
        })
        print(f"Fold {fold:02d}: recovered baseline -> {output_path.name}")
        del bundle, checkpoint

    report = {
        "format_version": "deep-rbf-baseline-recovery-v1",
        "manifest_sha256": manifest_sha256,
        "bundle_root": str(args.bundle_root.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "recovered_folds": [item["fold_id"] for item in recovered],
        "missing_old_bundle_folds": missing,
        "records": recovered,
        "old_deep_rbf_head_reused": False,
        "validation_loaded": False,
        "test_loaded_or_evaluated": False,
    }
    report_path = args.output_dir / "baseline_recovery_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nRecovery summary")
    print(json.dumps({
        "recovered_folds": report["recovered_folds"],
        "missing_old_bundle_folds": missing,
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
