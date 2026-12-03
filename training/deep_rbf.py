"""Train a DeepRBF head on fold-specific frozen WideResNet features."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

from config import CLASS_NAMES, DATA, PreprocessingConfig, ROOT_DIR
from data.dataloader import SpiralDataset
from data.rbf_augmentation import SpiralRBFTrainTransform
from model.rbf import DeepRBF
from utils.io import sha256_file
from utils.loops import select_device
from utils.representation_pipeline import (
    atomic_checkpoint,
    extract_features,
    load_baseline,
)
from utils.reproducibility import seed_everything
from utils.rbf_loss import (
    DeepRBFLoss,
    FOUR_GROUP_NAMES,
    deep_rbf_group_counts,
)
from utils.rbf_pipeline import (
    DEEP_RBF_FIDELITY_NOTE,
    DEEP_RBF_FORMAT_VERSION,
    assert_no_participant_overlap,
    write_distance_table,
)
from utils.rbf_training import (
    balanced_four_group_batches,
    extract_augmented_epoch_features,
    labels_from_dataset_rows,
)


MARGIN_REPORT_FORMAT_VERSION = "deep-rbf-margin-calibration-train-only-v3-fold-specific"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, choices=range(1, 26), required=True)
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Total epoch budget; can be increased on resume.",
    )
    parser.add_argument(
        "--rbf-dim",
        type=int,
        default=64,
        help="Per-class affine output width; 64 is a project default, not specified by the thesis.",
    )
    parser.add_argument("--distance", choices=("l1", "l2"), default="l1")
    parser.add_argument(
        "--distance-power",
        choices=("norm", "p_power"),
        default="norm",
        help="For L1 both forms coincide; norm follows the thesis's printed p.",
    )
    parser.add_argument(
        "--known-margin",
        type=float,
        default=1.0,
        help="Fallback alpha when --margin-report is not supplied.",
    )
    parser.add_argument(
        "--reject-margin",
        type=float,
        default=1.0,
        help="Fallback lambda when --margin-report is not supplied.",
    )
    parser.add_argument(
        "--margin-report",
        type=Path,
        default=None,
        help=(
            "Optional fold-specific TRAIN-only margin report produced by "
            "scripts/diagnose_deep_rbf_margins.py. When supplied, its margins "
            "override --known-margin and --reject-margin."
        ),
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
        help="Relative weight of rejected examples; tune on development data.",
    )
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin-fraction", type=float, default=0.25)
    parser.add_argument(
        "--balance-groups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also average the four group losses equally.",
    )
    parser.add_argument(
        "--group-sampling",
        choices=("balanced_oversample", "none"),
        default="balanced_oversample",
        help="Replacement-oversample each nonempty thesis group to the largest group size.",
    )
    parser.add_argument(
        "--augmentation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply train-only rotation, flips and pixel noise; never applied to validation/test.",
    )
    parser.add_argument(
        "--rotation-degrees",
        type=float,
        default=10.0,
        help="Maximum absolute train rotation; project default, not specified numerically in thesis.",
    )
    parser.add_argument("--horizontal-flip-prob", type=float, default=0.5)
    parser.add_argument("--vertical-flip-prob", type=float, default=0.0)
    parser.add_argument(
        "--noise-std",
        type=float,
        default=0.01,
        help="Gaussian noise standard deviation on [0,1] RGB pixels; project default.",
    )
    parser.add_argument(
        "--allow-missing-groups",
        action="store_true",
        help="Explicitly run a non-thesis ablation if one or more of the four training groups is absent.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--feature-batch-size",
        type=int,
        default=8,
        help="Batch size used only for frozen WideResNet feature extraction.",
    )
    parser.add_argument(
        "--samples-per-group-per-batch",
        type=int,
        default=8,
        help="DeepRBF head mini-batch size per each of the four groups (default total batch=32).",
    )
    parser.add_argument(
        "--allow-non-focal-baseline",
        action="store_true",
        help="Allow a CE/other baseline only as a clearly marked ablation; thesis specifies Focal.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if min(
        args.epochs,
        args.rbf_dim,
        args.feature_batch_size,
        args.samples_per_group_per_batch,
    ) < 1:
        parser.error(
            "epochs, rbf-dim, feature-batch-size and samples-per-group-per-batch must be positive"
        )
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if any(
        not math.isfinite(value) or value <= 0
        for value in (args.known_margin, args.reject_margin)
    ):
        parser.error("known/reject fallback margins must be finite and positive")
    if not math.isfinite(args.ranking_weight) or args.ranking_weight < 0:
        parser.error("ranking-weight must be finite and nonnegative")
    if not math.isfinite(args.ranking_margin_fraction) or not 0 < args.ranking_margin_fraction <= 1:
        parser.error("ranking-margin-fraction must be in (0, 1]")
    if not math.isfinite(args.beta) or args.beta < 0:
        parser.error("beta must be finite and nonnegative")
    if not math.isfinite(args.rotation_degrees) or not 0 <= args.rotation_degrees <= 180:
        parser.error("rotation-degrees must be finite and in [0, 180]")
    if any(
        not math.isfinite(value) or not 0 <= value <= 1
        for value in (args.horizontal_flip_prob, args.vertical_flip_prob)
    ):
        parser.error("flip probabilities must be finite and in [0, 1]")
    if not math.isfinite(args.noise_std) or args.noise_std < 0:
        parser.error("noise-std must be finite and nonnegative")
    if args.margin_report is not None and not args.margin_report.is_file():
        parser.error(f"margin report does not exist: {args.margin_report}")
    return args


def _resolve_margin_values(
    args: argparse.Namespace,
    source: dict[str, Any],
) -> tuple[float, float, dict[str, Any]]:
    """Resolve CLI fallback margins or validate/load the selected fold's margins."""
    if args.margin_report is None:
        return (
            float(args.known_margin),
            float(args.reject_margin),
            {
                "source": "command_line_fallback",
                "report_sha256": None,
                "format_version": None,
                "quantile": None,
            },
        )

    try:
        report = json.loads(args.margin_report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read margin report: {args.margin_report}") from exc

    if report.get("format_version") != MARGIN_REPORT_FORMAT_VERSION:
        raise ValueError(
            "Unsupported margin report format. Expected "
            f"{MARGIN_REPORT_FORMAT_VERSION!r}; got {report.get('format_version')!r}."
        )

    if (report.get("validation_loaded") is not False
            or report.get("heldout_test_loaded_or_evaluated") is not False
            or report.get("method", {}).get("no_cross_fold_pooling") is not True):
        raise ValueError("Margin report must be fold-specific and TRAIN-only")

    current_manifest_sha = sha256_file(args.manifest)
    if report.get("manifest_sha256") != current_manifest_sha:
        raise ValueError(
            "Margin report manifest hash does not match the current fold manifest. "
            "Re-run the TRAIN-only margin calibration."
        )

    expected_rbf_config = {
        "input_dim": int(source["feature_dim"]),
        "rbf_dim": int(args.rbf_dim),
        "distance": args.distance,
        "distance_power": args.distance_power,
        "seed": int(args.seed),
    }
    saved_rbf_config = report.get("rbf_config", {})
    mismatches = {
        key: (saved_rbf_config.get(key), expected)
        for key, expected in expected_rbf_config.items()
        if saved_rbf_config.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            "Margin report RBF configuration differs from this training run: "
            f"{mismatches}. Re-run calibration with matching settings."
        )

    fold_key = str(args.fold_id)
    fold_values = report.get("fold_margins", {}).get(fold_key)
    if not isinstance(fold_values, dict):
        raise ValueError(
            f"Margin report does not contain fold-specific margins for fold {args.fold_id}."
        )

    fold_report = next(
        (
            item
            for item in report.get("folds", [])
            if int(item.get("fold_id", -1)) == args.fold_id
        ),
        None,
    )
    if fold_report is None:
        raise ValueError(
            f"Margin report has no provenance record for fold {args.fold_id}."
        )
    if fold_report.get("baseline_sha256") != source.get("sha256"):
        raise ValueError(
            f"Margin report baseline hash differs for fold {args.fold_id}. "
            "Re-run calibration using the exact baseline checkpoint used for training."
        )

    try:
        known_margin = float(fold_values["known_margin"])
        reject_margin = float(fold_values["reject_margin"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Margin report has invalid margin values for fold {args.fold_id}."
        ) from exc

    if any(
        not math.isfinite(value) or value <= 0
        for value in (known_margin, reject_margin)
    ):
        raise ValueError(
            f"Margin report contains nonpositive or nonfinite margins for fold {args.fold_id}."
        )

    return (
        known_margin,
        reject_margin,
        {
            "source": "fold_specific_train_only_calibration",
            "report_sha256": sha256_file(args.margin_report),
            "format_version": report["format_version"],
            "quantile": report.get("method", {}).get("quantile"),
            "fold_id": int(args.fold_id),
            "report_path": str(args.margin_report),
        },
    )


def _rng_payload() -> dict[str, Any]:
    value: dict[str, Any] = {
        "torch_cpu_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        value["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return value


def _restore_rng(payload: dict[str, Any]) -> None:
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    if "torch_cpu_rng_state" in payload:
        torch.set_rng_state(payload["torch_cpu_rng_state"])
    if torch.cuda.is_available() and payload.get("torch_cuda_rng_state_all"):
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng_state_all"])


def _resume_config_is_compatible(
    checkpoint: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    # Resume is allowed only when all objective, sampling, data and calibration
    # settings are identical to the settings stored in the checkpoint.
    return checkpoint.get("config") == config


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)

    backbone, source = load_baseline(
        args.baseline_checkpoint,
        args.manifest,
        device,
        fold_id=args.fold_id,
    )
    baseline_loss = source.get("baseline_loss")
    baseline_is_focal = (
        isinstance(baseline_loss, dict)
        and baseline_loss.get("name") == "focal"
    )
    if not baseline_is_focal and not args.allow_non_focal_baseline:
        raise ValueError(
            "The thesis specifies a Focal-trained WideResNet. The source checkpoint does not identify "
            "Focal Loss; pass --allow-non-focal-baseline only for an explicitly labelled ablation."
        )

    known_margin, reject_margin, margin_calibration = _resolve_margin_values(
        args,
        source,
    )

    preprocessing = PreprocessingConfig.from_dict(
        source["preprocessing"]["config"]
    )
    effective_augmentation = {
        "enabled": bool(args.augmentation),
        "rotation_degrees": args.rotation_degrees if args.augmentation else 0.0,
        "horizontal_flip_probability": (
            args.horizontal_flip_prob if args.augmentation else 0.0
        ),
        "vertical_flip_probability": (
            args.vertical_flip_prob if args.augmentation else 0.0
        ),
        "noise_std": args.noise_std if args.augmentation else 0.0,
    }
    train_transform = SpiralRBFTrainTransform(
        preprocessing,
        enabled=effective_augmentation["enabled"],
        rotation_degrees=effective_augmentation["rotation_degrees"],
        horizontal_flip_probability=effective_augmentation[
            "horizontal_flip_probability"
        ],
        vertical_flip_probability=effective_augmentation[
            "vertical_flip_probability"
        ],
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
        backbone,
        source,
        manifest=args.manifest,
        root=args.root,
        split="val",
        device=device,
        batch_size=args.feature_batch_size,
    )

    y, clinical = labels_from_dataset_rows(train_dataset.rows)
    if not bool((y == 0).any()) or not bool((y == 1).any()):
        raise ValueError(
            "DeepRBF training requires expert-known Control and Parkinson examples in this fold"
        )

    group_counts = deep_rbf_group_counts(y, clinical)
    missing_groups = [
        name for name in FOUR_GROUP_NAMES if group_counts[name] == 0
    ]
    if missing_groups and not args.allow_missing_groups:
        raise ValueError(
            f"Fold {args.fold_id} is missing required DeepRBF training groups: {missing_groups}. "
            f"Observed four-group counts: {group_counts}. "
            "Inspect the current fold manifest and expert/clinical labels before training. "
            "Do not silently train with a changed objective. "
            "Use --allow-missing-groups only for a clearly labelled ablation."
        )

    strict_batch_groups = (
        args.group_sampling == "balanced_oversample"
        and not missing_groups
    )

    config = {
        "head": "class_specific_affine_deep_rbf",
        "input_dim": int(source["feature_dim"]),
        "rbf_dim": args.rbf_dim,
        "distance": args.distance,
        "distance_power": args.distance_power,
        "known_margin": known_margin,
        "reject_margin": reject_margin,
        "beta": args.beta,
        "balance_groups": args.balance_groups,
        "group_sampling": args.group_sampling,
        "samples_per_group_per_batch": args.samples_per_group_per_batch,
        "augmentation": train_transform.metadata(),
        "require_all_four_groups_in_fold": not bool(missing_groups),
        "require_all_groups_in_each_batch": strict_batch_groups,
        "allow_missing_groups": bool(args.allow_missing_groups),
        "margin_calibration": {
            "source": margin_calibration["source"],
            "report_sha256": margin_calibration["report_sha256"],
            "format_version": margin_calibration["format_version"],
            "quantile": margin_calibration["quantile"],
            "fold_id": margin_calibration.get("fold_id"),
        },
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "backbone_policy": "frozen_eval_features_reembedded_each_epoch",
        "batch_policy": (
            "four_group_balanced_minibatches"
            if strict_batch_groups
            else "random_minibatches_without_group_oversampling"
        ),
        "head_batch_size": 4 * args.samples_per_group_per_batch,
        "feature_batch_size": args.feature_batch_size,
    }

    if args.ranking_weight:
        config["ranking_extension"] = {
            "version": "known-relative-hinge-v1",
            "weight": args.ranking_weight,
            "margin_fraction_of_known_margin": args.ranking_margin_fraction,
        }

    training_ids = [row["drawing_id"] for row in train_dataset.rows]
    participant_ids = [row["participant_id"] for row in train_dataset.rows]
    assert_no_participant_overlap(
        validation,
        {"training_participant_ids": sorted(set(participant_ids))},
    )

    diagnostics: dict[str, Any] = {
        "training_images": len(train_dataset.rows),
        "training_participants": len(set(participant_ids)),
        "expert_label_counts": {
            name: int((y == index).sum().item())
            for index, name in enumerate(CLASS_NAMES)
        },
        "four_group_counts": group_counts,
        "missing_groups": missing_groups,
        "group_protocol": (
            "strict_four_group_training"
            if not missing_groups
            else "explicit_missing_group_ablation"
        ),
        "group_sampling": args.group_sampling,
        "strict_batch_groups": strict_batch_groups,
        "augmentation": train_transform.metadata(),
        "baseline_loss": source.get("baseline_loss"),
        "baseline_epoch": source.get("baseline_epoch"),
        "feature_extraction_device": str(device),
        "torch_version": str(torch.__version__),
        "known_margin": known_margin,
        "reject_margin": reject_margin,
        "beta": args.beta,
        "margin_calibration": margin_calibration,
        "balancing": (
            "replacement_oversampling_into_equal_four_group_minibatches_plus_equal_group_loss"
            if strict_batch_groups and args.balance_groups
            else "replacement_oversampling_into_equal_four_group_minibatches"
            if strict_batch_groups
            else "random_minibatches_with_equal_mean_per_present_group"
            if args.balance_groups
            else "random_minibatches_with_sample_mean"
        ),
    }
    if args.ranking_weight:
        diagnostics["ranking_extension"] = {
            **config["ranking_extension"],
            "effective_margin": args.ranking_margin_fraction * known_margin,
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
        ROOT_DIR
        / "outputs"
        / "deep_rbf"
        / f"fold{args.fold_id:02d}_{args.distance}_{args.distance_power}"
    )
    last_path = output_dir / "last.pt"
    if args.resume and not last_path.is_file():
        raise ValueError(f"Resume checkpoint does not exist: {last_path}")
    if not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(
            "Output directory is nonempty; use --resume or choose a new directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    model = DeepRBF(
        int(source["feature_dim"]),
        args.rbf_dim,
        args.distance,
        args.distance_power,
    ).to(device)
    criterion = DeepRBFLoss(
        known_margin=known_margin,
        reject_margin=reject_margin,
        beta=args.beta,
        ranking_weight=args.ranking_weight,
        ranking_margin_fraction=args.ranking_margin_fraction,
        balance_groups=args.balance_groups,
        require_all_groups=strict_batch_groups,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: list[dict[str, Any]] = []
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(
            last_path,
            map_location="cpu",
            weights_only=True,
        )
        if (
            checkpoint.get("format_version") != DEEP_RBF_FORMAT_VERSION
            or not _resume_config_is_compatible(checkpoint, config)
            or checkpoint.get("source_baseline", {}).get("sha256") != source["sha256"]
            or checkpoint.get("source_baseline", {}).get("fold_manifest_sha256")
            != source["fold_manifest_sha256"]
        ):
            raise ValueError(
                "Resume config, margin calibration, source baseline or manifest differs. "
                "Use a fresh output directory; incompatible older checkpoints cannot be resumed."
            )
        if checkpoint.get("training_drawing_ids") != training_ids:
            raise ValueError("Resume training membership differs")
        if checkpoint.get("training_participant_ids") != sorted(set(participant_ids)):
            raise ValueError("Resume training participant membership differs")
        saved_counts = checkpoint.get("training_diagnostics", {}).get(
            "four_group_counts"
        )
        if saved_counts is not None and saved_counts != group_counts:
            raise ValueError("Resume four-group counts differ from the current training fold")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint["history"]
        start_epoch = int(checkpoint["epoch"]) + 1
        if args.epochs < int(checkpoint["epoch"]):
            raise ValueError("Epoch budget cannot be less than the resumed epoch")
        _restore_rng(checkpoint.get("rng_state", {}))

    def payload(epoch: int) -> dict[str, Any]:
        return {
            "format_version": DEEP_RBF_FORMAT_VERSION,
            "fold_id": int(source["fold_id"]),
            "stage": "class_specific_affine_deep_rbf",
            "config": config,
            "source_baseline": source,
            "class_names": ["control", "parkinson", "unknown"],
            "epoch": epoch,
            "epochs_requested": args.epochs,
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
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
        sampler_generator = torch.Generator(device="cpu").manual_seed(
            args.seed + epoch
        )
        if strict_batch_groups:
            batches, epoch_group_counts = balanced_four_group_batches(
                y,
                clinical,
                samples_per_group_per_batch=args.samples_per_group_per_batch,
                generator=sampler_generator,
            )
        else:
            order = torch.randperm(
                len(train_dataset.rows),
                generator=sampler_generator,
            )
            head_batch_size = 4 * args.samples_per_group_per_batch
            batches = list(order.split(head_batch_size))
            epoch_group_counts = group_counts

        if not batches:
            raise RuntimeError("DeepRBF sampler produced no mini-batches")
        epoch_indices = torch.cat(batches)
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
        component_names = (
            "known_control_loss",
            "known_parkinson_loss",
            "rejected_clinical_control_loss",
            "rejected_clinical_parkinson_loss",
            "known_loss",
            "ranking_loss",
            "reject_loss",
            "total_loss",
        )
        if not args.ranking_weight:
            component_names = tuple(name for name in component_names if name != "ranking_loss")
        component_sums = {name: 0.0 for name in component_names}
        group_names = FOUR_GROUP_NAMES
        group_distance_sums = {
            name: torch.zeros(2, dtype=torch.float64)
            for name in group_names
        }
        group_distance_counts = {name: 0 for name in group_names}
        violation_counts = {
            "known_control_wrong_class_below_margin": 0,
            "known_parkinson_wrong_class_below_margin": 0,
            "rejected_control_distances_below_margin": 0,
            "rejected_parkinson_distances_below_margin": 0,
        }
        violation_denominators = {
            name: 0 for name in violation_counts
        }
        total_weight = 0
        gradient_norm_sum = 0.0
        offset = 0

        for batch_indices in batches:
            batch_count = int(batch_indices.numel())
            end_offset = offset + batch_count
            batch_features = x_epoch[offset:end_offset]
            batch_targets = y_epoch[offset:end_offset]
            batch_clinical = clinical_epoch[offset:end_offset]
            offset = end_offset

            optimizer.zero_grad(set_to_none=True)
            distances = model(batch_features)
            parts = criterion.components(
                distances,
                batch_targets,
                batch_clinical,
            )
            loss = parts["total_loss"]
            if not bool(torch.isfinite(loss)):
                raise ValueError(
                    f"Nonfinite DeepRBF loss in fold {args.fold_id}, epoch {epoch}"
                )
            loss.backward()

            gradient_sq = 0.0
            for parameter in model.parameters():
                if parameter.grad is not None:
                    if not bool(torch.isfinite(parameter.grad).all()):
                        raise ValueError(
                            f"Nonfinite DeepRBF gradient in fold {args.fold_id}, epoch {epoch}"
                        )
                    gradient_sq += float(
                        parameter.grad.detach().double().pow(2).sum().item()
                    )
            gradient_norm_sum += math.sqrt(gradient_sq)

            for name in component_names:
                component_sums[name] += float(parts[name].detach().item()) * batch_count

            masks = {
                "known_control": batch_targets == 0,
                "known_parkinson": batch_targets == 1,
                "rejected_clinical_control": (batch_targets == 2)
                & (batch_clinical == 0),
                "rejected_clinical_parkinson": (batch_targets == 2)
                & (batch_clinical == 1),
            }
            for name, mask in masks.items():
                count = int(mask.sum().item())
                if count:
                    group_distance_sums[name] += (
                        distances[mask].detach().double().sum(dim=0).cpu()
                    )
                    group_distance_counts[name] += count

            known_control_mask = masks["known_control"]
            if bool(known_control_mask.any()):
                wrong = distances[known_control_mask, 1]
                key = "known_control_wrong_class_below_margin"
                violation_counts[key] += int((wrong < known_margin).sum().item())
                violation_denominators[key] += int(wrong.numel())

            known_parkinson_mask = masks["known_parkinson"]
            if bool(known_parkinson_mask.any()):
                wrong = distances[known_parkinson_mask, 0]
                key = "known_parkinson_wrong_class_below_margin"
                violation_counts[key] += int((wrong < known_margin).sum().item())
                violation_denominators[key] += int(wrong.numel())

            rejected_control_mask = masks["rejected_clinical_control"]
            if bool(rejected_control_mask.any()):
                rejected_distances = distances[rejected_control_mask]
                key = "rejected_control_distances_below_margin"
                violation_counts[key] += int(
                    (rejected_distances < reject_margin).sum().item()
                )
                violation_denominators[key] += int(rejected_distances.numel())

            rejected_parkinson_mask = masks["rejected_clinical_parkinson"]
            if bool(rejected_parkinson_mask.any()):
                rejected_distances = distances[rejected_parkinson_mask]
                key = "rejected_parkinson_distances_below_margin"
                violation_counts[key] += int(
                    (rejected_distances < reject_margin).sum().item()
                )
                violation_denominators[key] += int(rejected_distances.numel())

            optimizer.step()
            if any(
                not bool(torch.isfinite(parameter).all())
                for parameter in model.parameters()
            ):
                raise ValueError(
                    f"Nonfinite DeepRBF parameter after optimizer step in fold {args.fold_id}, epoch {epoch}"
                )
            total_weight += batch_count

        if offset != len(epoch_indices):
            raise RuntimeError(
                "DeepRBF mini-batch feature slices do not cover the extracted epoch features"
            )

        mean_components = {
            name: value / max(total_weight, 1)
            for name, value in component_sums.items()
        }
        group_distance_means = {
            name: (
                (group_distance_sums[name] / group_distance_counts[name]).tolist()
                if group_distance_counts[name]
                else None
            )
            for name in group_names
        }
        margin_violation_rates = {
            name: (
                violation_counts[name] / violation_denominators[name]
                if violation_denominators[name]
                else None
            )
            for name in violation_counts
        }
        history.append(
            {
                "epoch": epoch,
                "training_loss_before_update": mean_components["total_loss"],
                "loss_components": mean_components,
                "group_mean_distances_control_parkinson": group_distance_means,
                "margin_violation_rates": margin_violation_rates,
                "known_margin": known_margin,
                "reject_margin": reject_margin,
                "epoch_training_images_after_oversampling": int(len(epoch_indices)),
                "epoch_four_group_counts": epoch_group_counts,
                "optimizer_steps": len(batches),
                "head_batch_size": 4 * args.samples_per_group_per_batch,
                "mean_gradient_norm": gradient_norm_sum / max(len(batches), 1),
            }
        )
        atomic_checkpoint(last_path, payload(epoch))
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss={mean_components['total_loss']:.6f} "
            f"| known={mean_components['known_loss']:.6f} "
            f"| reject={mean_components['reject_loss']:.6f} "
            f"| steps={len(batches)} | samples={len(epoch_indices)}"
        )

    checkpoint = payload(args.epochs)
    checkpoint["stage_checkpoint_sha256"] = sha256_file(last_path)
    model.eval()
    with torch.no_grad():
        val_distances = model(validation.features.to(device)).cpu()
    write_distance_table(
        output_dir,
        validation,
        val_distances,
        checkpoint,
        "val",
    )
    print(f"DeepRBF checkpoint: {last_path}")
    print(
        "Validation distances exported; tune rejection thresholds on validation only "
        "with python -m evaluation.deep_rbf_thresholds."
    )
    print("Held-out test was not loaded or evaluated.")


if __name__ == "__main__":
    main()
