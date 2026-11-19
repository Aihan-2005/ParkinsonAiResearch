

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

EXPECTED_MANIFEST_SHA256 = (
    "683328420de23adc2815dabe4184fdacc1bb1fef6693da5eecd8c169bd749623"
)

FOLDS = tuple(range(1, 26))

EXPECTED_CONFIG = {
    "architecture": "wide_resnet50_2",
    "pretrained": True,
    "freeze_policy": "early",
    "label_source": "consensus",
    "loss": "focal",
    "focal_gamma": 2.0,
    "focal_alpha_mode": "uniform",
    "image_size": 224,
    "batch_size": 8,
    "num_workers": 0,
    "lr": 1e-3,
    "backbone_lr": 1e-5,
    "weight_decay": 1e-4,
    "seed": 42,
    "sampling": "class_balanced",
}

EXPECTED_AUGMENTATION = {
    "version": "spiral-conventional-augmentation-v1",
    "rotation_degrees": 10.0,
    "horizontal_flip_probability": 0.5,
    "noise_std": 0.01,
}


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(8 * 1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_checkpoint(path, manifest):
    reasons = []

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    except Exception as exc:
        return None, [f"Cannot load checkpoint: {exc}"]

    if not isinstance(checkpoint, dict):
        return None, ["Invalid checkpoint format"]

    fold = checkpoint.get("fold_id")

    if type(fold) is not int or fold not in FOLDS:
        reasons.append("Invalid fold_id")

    if checkpoint.get("checkpoint_kind") != "last":
        reasons.append("Not a last checkpoint")

    if checkpoint.get("architecture") != "wide_resnet50_2":
        reasons.append("Wrong architecture")

    if checkpoint.get("label_source") != "consensus":
        reasons.append("Wrong label source")

    if checkpoint.get("class_names") != [
        "control", "parkinson", "unknown"
    ]:
        reasons.append("Wrong class mapping")

    if checkpoint.get("num_classes") != 3:
        reasons.append("num_classes must be 3")

    if checkpoint.get("feature_dim") != 2048:
        reasons.append("feature_dim must be 2048")

    if checkpoint.get("fold_manifest_sha256") != EXPECTED_MANIFEST_SHA256:
        reasons.append("Manifest hash mismatch")

    if int(checkpoint.get("epoch", -1)) != 15:
        reasons.append("Expected final epoch 15")

    loss = checkpoint.get("loss", {})

    if not isinstance(loss, dict) or loss.get("name") != "focal":
        reasons.append("Baseline is not Focal")

    elif (
        float(loss.get("gamma", -1)) != 2.0
        or loss.get("alpha_mode") != "uniform"
    ):
        reasons.append("Focal configuration mismatch")

    config = checkpoint.get("training_config")

    if not isinstance(config, dict):
        reasons.append("Missing training_config")

    else:
        for key, expected in EXPECTED_CONFIG.items():
            if config.get(key) != expected:
                reasons.append(
                    f"Training config mismatch: {key}"
                )

        augmentation = config.get("training_augmentation")

        if not isinstance(augmentation, dict):
            reasons.append("Missing augmentation metadata")

        else:
            for key, expected in EXPECTED_AUGMENTATION.items():
                if augmentation.get(key) != expected:
                    reasons.append(
                        f"Augmentation mismatch: {key}"
                    )

    state = checkpoint.get("model_state_dict")

    if not isinstance(state, dict) or not state:
        reasons.append("Missing model weights")

    elif any(
        str(key).startswith("projection.")
        for key in state
    ):
        reasons.append("Legacy projection checkpoint")

    if checkpoint.get("image_size") != 224:
        reasons.append("Wrong image size")

    if reasons:
        return None, reasons

    # Use the actual project loader to verify preprocessing
    # fingerprint and strict WideResNet state compatibility.
    try:
        from utils.representation_pipeline import load_baseline

        model, source = load_baseline(
            path,
            manifest,
            torch.device("cpu"),
            fold_id=fold
        )

        del model

    except Exception as exc:
        return None, [
            f"Repository baseline loader rejected checkpoint: {exc}"
        ]

    metadata = {
        "fold_id": fold,
        "path": str(Path(path).resolve()),
        "sha256": source["sha256"],
        "manifest_sha256": source["fold_manifest_sha256"],
        "epoch": checkpoint["epoch"],
        "training_config": config,
        "preprocessing_sha256": checkpoint["preprocessing"]["sha256"],
    }

    del checkpoint

    return metadata, []


def scan_baselines(directories, manifest):

    matches = {fold: [] for fold in FOLDS}
    rejected = []

    for directory in directories:

        directory = Path(directory)

        if not directory.is_dir():
            continue

        for path in sorted(directory.glob("*.pt")):

            metadata, reasons = inspect_checkpoint(
                path,
                manifest
            )

            if metadata is None:
                rejected.append({
                    "path": str(path),
                    "reasons": reasons
                })
            else:
                matches[metadata["fold_id"]].append(metadata)

    valid = {
        str(fold): items[0]
        for fold, items in matches.items()
        if len(items) == 1
    }

    missing = [
        fold for fold, items in matches.items()
        if len(items) == 0
    ]

    duplicates = {
        str(fold): [x["path"] for x in items]
        for fold, items in matches.items()
        if len(items) > 1
    }

    return {
        "valid_count": len(valid),
        "valid_folds": sorted(int(x) for x in valid),
        "valid": valid,
        "missing": missing,
        "duplicates": duplicates,
        "rejected": rejected,
    }


def audit_data(manifest, root):

    from config import CLASS_NAMES
    from data.dataloader import SpiralDataset
    from utils.rbf_loss import (
        FOUR_GROUP_NAMES,
        deep_rbf_group_counts
    )

    blockers = []
    report = {}

    development_roster = None
    validation_participants = {}
    validation_drawings = {}
    empty_validation = []

    for fold in FOLDS:

        train = SpiralDataset(
            manifest_path=manifest,
            root=root,
            fold_id=fold,
            split="train",
            label_source="consensus",
            verify_files=True,
        )

        val = SpiralDataset(
            manifest_path=manifest,
            root=root,
            fold_id=fold,
            split="val",
            label_source="consensus",
            allow_empty=True,
            verify_files=True,
        )

        train_drawings = {
            row["drawing_id"] for row in train.rows
        }

        val_drawings = {
            row["drawing_id"] for row in val.rows
        }

        train_people = {
            row["participant_id"] for row in train.rows
        }

        val_people = {
            row["participant_id"] for row in val.rows
        }

        if train_drawings & val_drawings:
            blockers.append(
                f"Fold {fold}: drawing leakage"
            )

        if train_people & val_people:
            blockers.append(
                f"Fold {fold}: participant leakage"
            )

        roster = train_drawings | val_drawings

        if development_roster is None:
            development_roster = roster
        elif roster != development_roster:
            blockers.append(
                f"Fold {fold}: inconsistent development roster"
            )

        if not val.rows:
            empty_validation.append(fold)

        for drawing in val_drawings:
            previous = validation_drawings.setdefault(
                drawing, fold
            )
            if previous != fold:
                blockers.append(
                    f"Drawing appears in multiple validation folds: {drawing}"
                )

        for participant in val_people:
            previous = validation_participants.setdefault(
                participant, fold
            )
            if previous != fold:
                blockers.append(
                    f"Participant appears in multiple validation folds: {participant}"
                )

        expert_targets = torch.tensor(
            [
                CLASS_NAMES.index(row["_label_name"])
                for row in train.rows
            ],
            dtype=torch.long
        )

        clinical_targets = []

        for row in train.rows:

            clinical = str(
                row.get("clinical_label_recorded")
                or row.get("cohort")
                or ""
            ).strip().casefold()

            clinical_targets.append({
                "control": 0,
                "parkinson": 1
            }.get(clinical, -1))

        clinical_targets = torch.tensor(
            clinical_targets,
            dtype=torch.long
        )

        try:
            counts = deep_rbf_group_counts(
                expert_targets,
                clinical_targets
            )
        except Exception as exc:
            counts = {}
            blockers.append(
                f"Fold {fold}: group validation failed: {exc}"
            )

        missing_groups = [
            name for name in FOUR_GROUP_NAMES
            if counts.get(name, 0) == 0
        ]

        if missing_groups:
            blockers.append(
                f"Fold {fold}: missing groups {missing_groups}"
            )

        report[str(fold)] = {
            "train_images": len(train.rows),
            "validation_images": len(val.rows),
            "train_participants": len(train_people),
            "validation_participants": len(val_people),
            "four_group_counts": counts,
            "missing_groups": missing_groups,
        }

        del train, val

    if empty_validation != [22]:
        blockers.append(
            f"Expected only Fold 22 to have empty validation; "
            f"found {empty_validation}"
        )

    return {
        "folds": report,
        "empty_validation_folds": empty_validation,
        "blockers": blockers,
        "test_loaded": False,
        "test_images_opened": 0,
    }


def create_baseline_bank(valid, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for item in output_dir.iterdir():
        if item.is_symlink() or item.is_file():
            item.unlink()
        else:
            raise RuntimeError(
                f"Refusing to overwrite directory: {item}"
            )

    for fold in FOLDS:

        source = Path(
            valid[str(fold)]["path"]
        ).resolve()

        target = output_dir / f"fold{fold:02d}_last.pt"

        target.symlink_to(source)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)

    parser.add_argument(
        "--baseline-dir",
        type=Path,
        action="append",
        required=True
    )

    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--link-output", type=Path, required=True)

    args = parser.parse_args()

    actual_hash = sha256_file(args.manifest)

    result = {
        "manifest_sha256": actual_hash,
        "expected_manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "test_loaded": False,
    }

    if actual_hash != EXPECTED_MANIFEST_SHA256:

        result["status"] = "blocked_manifest_mismatch"
        result["blockers"] = ["Manifest hash mismatch"]

    else:

        data = audit_data(args.manifest, args.root)

        baselines = scan_baselines(
            args.baseline_dir,
            args.manifest
        )

        blockers = list(data["blockers"])

        if baselines["missing"]:
            blockers.append(
                f"Missing baseline folds: {baselines['missing']}"
            )

        if baselines["duplicates"]:
            blockers.append(
                f"Duplicate baseline folds: {baselines['duplicates']}"
            )

        if baselines["valid_count"] != 25:
            blockers.append(
                "Exactly 25 compatible Focal checkpoints are required"
            )

        status = "ready" if not blockers else "blocked"

        result.update({
            "status": status,
            "development_data": data,
            "baseline_audit": baselines,
            "blockers": blockers,
        })

        if status == "ready":
            create_baseline_bank(
                baselines["valid"],
                args.link_output
            )

            result["baseline_bank"] = str(args.link_output)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ))


if __name__ == "__main__":
    main()
