"""Train the class-specific affine Deep-RBF branch on one development fold.

The default thesis-oriented run requires all four training groups:
known Control, known Parkinson, expert-Unknown/clinical-Control and
expert-Unknown/clinical-Parkinson. It balances these groups by replacement
oversampling and applies configurable train-only image augmentation.
Missing groups stop training unless --allow-missing-groups is selected.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from config import CLASS_NAMES, DATA, PreprocessingConfig, ROOT_DIR
from data.dataloader import SpiralDataset
from data.rbf_augmentation import SpiralRBFTrainTransform
from model.rbf import DeepRBF
from utils.io import sha256_file
from utils.loops import select_device
from utils.representation_pipeline import atomic_checkpoint, extract_features, load_baseline
from utils.reproducibility import seed_everything
from utils.rbf_loss import DeepRBFLoss, FOUR_GROUP_NAMES, deep_rbf_group_counts
from utils.rbf_pipeline import (
    DEEP_RBF_FIDELITY_NOTE,
    DEEP_RBF_FORMAT_VERSION,
    assert_no_participant_overlap,
    write_distance_table,
)
from utils.rbf_training import (
    balanced_four_group_indices,
    extract_augmented_epoch_features,
    labels_from_dataset_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, choices=range(1, 26), required=True)
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=30, help="Total epoch budget; can be increased on resume.")
    parser.add_argument("--rbf-dim", type=int, default=64,
                        help="Per-class affine output width; 64 is a project default, not specified by the thesis.")
    parser.add_argument("--distance", choices=("l1", "l2"), default="l1")
    parser.add_argument("--distance-power", choices=("norm", "p_power"), default="norm",
                        help="For L1 both forms coincide; norm follows thesis p. 99.")
    parser.add_argument("--known-margin", type=float, default=1.0, help="Alpha in the known-sample loss.")
    parser.add_argument("--reject-margin", type=float, default=1.0, help="Lambda in the rejected-sample loss.")
    parser.add_argument("--beta", type=float, default=1.0, help="Relative weight of rejected examples; tune on development data.")
    parser.add_argument("--balance-groups", action=argparse.BooleanOptionalAction, default=True,
                        help="Also average the four group losses equally.")
    parser.add_argument("--group-sampling", choices=("balanced_oversample", "none"),
                        default="balanced_oversample",
                        help="Replacement-oversample each nonempty thesis group to the largest group size.")
    parser.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply train-only rotation, flips and pixel noise; never applied to validation/test.")
    parser.add_argument("--rotation-degrees", type=float, default=10.0,
                        help="Maximum absolute train rotation; project default, not specified numerically in thesis.")
    parser.add_argument("--horizontal-flip-prob", type=float, default=0.5)
    parser.add_argument("--vertical-flip-prob", type=float, default=0.5)
    parser.add_argument("--noise-std", type=float, default=0.01,
                        help="Gaussian noise standard deviation on [0,1] RGB pixels; project default.")
    parser.add_argument(
        "--allow-missing-groups",
        action="store_true",
        help="Explicitly run a non-thesis ablation if one or more of the four training groups is absent.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--allow-non-focal-baseline", action="store_true",
                        help="Allow a CE/other baseline only as a clearly marked ablation; thesis specifies Focal.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if min(args.epochs, args.rbf_dim, args.feature_batch_size) < 1:
        parser.error("epochs, rbf-dim and feature-batch-size must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if any(not math.isfinite(v) or v <= 0 for v in (args.known_margin, args.reject_margin)):
        parser.error("known/reject margins must be finite and positive")
    if not math.isfinite(args.beta) or args.beta < 0:
        parser.error("beta must be finite and nonnegative")
    if not math.isfinite(args.rotation_degrees) or not 0 <= args.rotation_degrees <= 180:
        parser.error("rotation-degrees must be finite and in [0, 180]")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in (
        args.horizontal_flip_prob, args.vertical_flip_prob
    )):
        parser.error("flip probabilities must be finite and in [0, 1]")
    if not math.isfinite(args.noise_std) or args.noise_std < 0:
        parser.error("noise-std must be finite and nonnegative")
    return args


def _rng_payload() -> dict:
    value = {"torch_cpu_rng_state": torch.get_rng_state(), "python_rng_state": random.getstate()}
    if torch.cuda.is_available():
        value["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return value


def _restore_rng(payload: dict) -> None:
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    if "torch_cpu_rng_state" in payload:
        torch.set_rng_state(payload["torch_cpu_rng_state"])
    if torch.cuda.is_available() and payload.get("torch_cuda_rng_state_all"):
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng_state_all"])


def _resume_config_is_compatible(checkpoint: dict, config: dict, *, allow_missing_groups: bool) -> bool:
    saved_config = checkpoint.get("config")
    if saved_config == config:
        return True

    # Older checkpoints predate the strict-four-group policy and the v2
    # augmentation/sampling protocol. They are intentionally not resumable.
    return False


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)
    backbone, source = load_baseline(
        args.baseline_checkpoint, args.manifest, device, fold_id=args.fold_id
    )
    baseline_loss = source.get("baseline_loss")
    baseline_is_focal = isinstance(baseline_loss, dict) and baseline_loss.get("name") == "focal"
    if not baseline_is_focal and not args.allow_non_focal_baseline:
        raise ValueError(
            "The thesis specifies a Focal-trained WideResNet. The source checkpoint does not identify "
            "Focal Loss; pass --allow-non-focal-baseline only for an explicitly labelled ablation."
        )

    preprocessing = PreprocessingConfig.from_dict(source["preprocessing"]["config"])
    effective_augmentation = {
        "enabled": bool(args.augmentation),
        "rotation_degrees": args.rotation_degrees if args.augmentation else 0.0,
        "horizontal_flip_probability": args.horizontal_flip_prob if args.augmentation else 0.0,
        "vertical_flip_probability": args.vertical_flip_prob if args.augmentation else 0.0,
        "noise_std": args.noise_std if args.augmentation else 0.0,
    }
    train_transform = SpiralRBFTrainTransform(
        preprocessing,
        enabled=effective_augmentation["enabled"],
        rotation_degrees=effective_augmentation["rotation_degrees"],
        horizontal_flip_probability=effective_augmentation["horizontal_flip_probability"],
        vertical_flip_probability=effective_augmentation["vertical_flip_probability"],
        noise_std=effective_augmentation["noise_std"],
    )
    train_dataset = SpiralDataset(
        manifest_path=args.manifest,
        root=args.root,
        fold_id=args.fold_id,
        split="train",
        image_size=source["image_size"],
        label_source="consensus",
        transform=train_transform,
    )
    train_dataset.rows.sort(key=lambda row: row["drawing_id"])
    validation = extract_features(
        backbone, source, manifest=args.manifest, root=args.root,
        split="val", device=device, batch_size=args.feature_batch_size,
    )

    y, clinical = labels_from_dataset_rows(train_dataset.rows)
    if not ((y == 0).any() and (y == 1).any()):
        raise ValueError("DeepRBF training requires expert-known Control and Parkinson examples in this fold")

    group_counts = deep_rbf_group_counts(y, clinical)
    missing_groups = [name for name in FOUR_GROUP_NAMES if group_counts[name] == 0]
    if missing_groups and not args.allow_missing_groups:
        raise ValueError(
            f"Fold {args.fold_id} is missing required DeepRBF training groups: {missing_groups}. "
            f"Observed four-group counts: {group_counts}. "
            "Inspect the current fold manifest and expert/clinical labels before training. "
            "Do not silently train with a changed objective. "
            "Use --allow-missing-groups only for a clearly labelled ablation."
        )

    config = {
        "head": "class_specific_affine_deep_rbf",
        "input_dim": int(source["feature_dim"]),
        "rbf_dim": args.rbf_dim,
        "distance": args.distance,
        "distance_power": args.distance_power,
        "known_margin": args.known_margin,
        "reject_margin": args.reject_margin,
        "beta": args.beta,
        "balance_groups": args.balance_groups,
        "group_sampling": args.group_sampling,
        "augmentation": train_transform.metadata(),
        "require_all_four_groups": not args.allow_missing_groups,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "backbone_policy": "frozen_eval_features_reembedded_each_epoch",
        "batch_policy": "full_epoch_balanced_oversample" if args.group_sampling == "balanced_oversample" else "full_training_fold",
        "feature_batch_size": args.feature_batch_size,
    }
    training_ids = [row["drawing_id"] for row in train_dataset.rows]
    participant_ids = [row["participant_id"] for row in train_dataset.rows]
    assert_no_participant_overlap(
        validation, {"training_participant_ids": sorted(set(participant_ids))}
    )

    diagnostics = {
        "training_images": len(train_dataset.rows),
        "training_participants": len(set(participant_ids)),
        "expert_label_counts": {
            name: int((y == index).sum())
            for index, name in enumerate(CLASS_NAMES)
        },
        "four_group_counts": group_counts,
        "missing_groups": missing_groups,
        "group_protocol": (
            "strict_four_group_training"
            if not args.allow_missing_groups
            else "explicit_missing_group_ablation"
        ),
        "group_sampling": args.group_sampling,
        "augmentation": train_transform.metadata(),
        "baseline_loss": source.get("baseline_loss"),
        "baseline_epoch": source.get("baseline_epoch"),
        "feature_extraction_device": str(device),
        "torch_version": str(torch.__version__),
        "balancing": (
            "replacement_oversampling_to_largest_group_plus_equal_group_loss"
            if args.group_sampling == "balanced_oversample" and args.balance_groups
            else "replacement_oversampling_to_largest_group"
            if args.group_sampling == "balanced_oversample"
            else "equal_mean_per_nonempty_group"
            if args.balance_groups else "sample_mean"
        ),
    }
    if not baseline_is_focal:
        diagnostics["baseline_focal_fidelity_warning"] = (
            "The thesis specifies a Focal-trained WideResNet. The source checkpoint does not identify focal loss. "
            "Treat this run as an ablation unless the checkpoint's training provenance confirms focal loss."
        )
    if missing_groups:
        diagnostics["missing_group_warning"] = (
            "At least one of the four thesis groups is absent. This run is an explicit ablation, "
            "not a full four-group thesis-oriented training run."
        )

    output_dir = args.output_dir or (
        ROOT_DIR / "outputs" / "deep_rbf" / f"fold{args.fold_id:02d}_{args.distance}_{args.distance_power}"
    )
    last_path = output_dir / "last.pt"
    if args.resume and not last_path.is_file():
        raise ValueError(f"Resume checkpoint does not exist: {last_path}")
    if not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory is nonempty; use --resume or choose a new directory")

    model = DeepRBF(
        int(source["feature_dim"]), args.rbf_dim, args.distance, args.distance_power
    ).to(device)
    criterion = DeepRBFLoss(
        args.known_margin,
        args.reject_margin,
        args.beta,
        args.balance_groups,
        require_all_groups=not args.allow_missing_groups,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history: list[dict] = []
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("format_version") != DEEP_RBF_FORMAT_VERSION
            or not _resume_config_is_compatible(
                checkpoint, config, allow_missing_groups=args.allow_missing_groups
            )
            or checkpoint.get("source_baseline", {}).get("sha256") != source["sha256"]
            or checkpoint.get("source_baseline", {}).get("fold_manifest_sha256") != source["fold_manifest_sha256"]
        ):
            raise ValueError(
                "Resume config, v2 training protocol, source baseline or manifest differs. "
                "Use a fresh output directory; v1 checkpoints cannot be resumed by this training protocol."
            )
        if checkpoint.get("training_drawing_ids") != training_ids:
            raise ValueError("Resume training membership differs")
        saved_counts = checkpoint.get("training_diagnostics", {}).get("four_group_counts")
        if saved_counts is not None and saved_counts != group_counts:
            raise ValueError("Resume four-group counts differ from the current training fold")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["epoch"]) + 1
        if args.epochs < int(checkpoint["epoch"]):
            raise ValueError("Epoch budget cannot be less than the resumed epoch")
        _restore_rng(checkpoint.get("rng_state", {}))

    def payload(epoch: int) -> dict:
        return {
            "format_version": DEEP_RBF_FORMAT_VERSION,
            "stage": "class_specific_affine_deep_rbf",
            "config": config,
            "source_baseline": source,
            "class_names": ["control", "parkinson", "unknown"],
            "epoch": epoch,
            "epochs_requested": args.epochs,
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": _rng_payload(),
            "history": history,
            "training_drawing_ids": training_ids,
            "training_participant_ids": sorted(set(participant_ids)),
            "training_diagnostics": diagnostics,
            "fidelity_note": DEEP_RBF_FIDELITY_NOTE,
        }

    print(
        f"DeepRBF | fold={args.fold_id} | train={len(train_dataset.rows)} "
        f"val={len(validation.rows)} | {device}"
    )
    print(json.dumps(diagnostics, sort_keys=True))
    for epoch in range(start_epoch, args.epochs + 1):
        if args.group_sampling == "balanced_oversample":
            epoch_indices, epoch_group_counts = balanced_four_group_indices(
                y, clinical,
                generator=torch.Generator().manual_seed(args.seed + epoch),
            )
        else:
            epoch_indices = torch.arange(len(train_dataset.rows), dtype=torch.long)
            epoch_group_counts = group_counts

        epoch_features = extract_augmented_epoch_features(
            backbone,
            train_dataset,
            epoch_indices,
            device=device,
            batch_size=args.feature_batch_size,
        )
        x_epoch = epoch_features.features.to(device)
        y_epoch = epoch_features.targets.to(device)
        clinical_epoch = epoch_features.clinical_targets.to(device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        distances = model(x_epoch)
        loss = criterion(distances, y_epoch, clinical_epoch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite DeepRBF loss")
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise ValueError("Nonfinite DeepRBF gradient")
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise ValueError("Nonfinite DeepRBF parameter after optimizer step")
        history.append({
            "epoch": epoch,
            "training_loss_before_update": float(loss.detach()),
            "epoch_training_images_after_oversampling": len(epoch_indices),
            "epoch_four_group_counts": epoch_group_counts,
        })
        atomic_checkpoint(last_path, payload(epoch))
        print(
            f"Epoch {epoch:03d}/{args.epochs} | loss={float(loss.detach()):.6f} "
            f"| epoch_images={len(epoch_indices)}"
        )

    checkpoint = payload(args.epochs)
    checkpoint["stage_checkpoint_sha256"] = sha256_file(last_path)
    model.eval()
    with torch.no_grad():
        val_distances = model(validation.features.to(device)).cpu()
    write_distance_table(output_dir, validation, val_distances, checkpoint, "val")
    print(f"DeepRBF checkpoint: {last_path}")
    print("Validation distances exported; tune rejection thresholds on validation only with tune_deep_rbf_thresholds_all_folds.py.")
    print("Held-out test was not loaded or evaluated.")


if __name__ == "__main__":
    main()
