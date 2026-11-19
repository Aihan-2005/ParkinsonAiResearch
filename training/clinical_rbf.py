

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import DATA, ROOT_DIR, PreprocessingConfig
from data.dataloader import SpiralDataset, build_eval_transform
from model.rbf import DeepRBF
from utils.clinical_rbf_loss import ClinicalDeepRBFLoss
from utils.io import sha256_file
from utils.loops import select_device
from utils.representation_pipeline import atomic_checkpoint, load_baseline
from utils.reproducibility import seed_everything


CHECKPOINT_FORMAT = "deep-rbf-clinical-head-v1"
CLASS_NAMES = ("control", "parkinson")


@dataclass
class ClinicalFeatureSet:
    features: torch.Tensor
    clinical_targets: torch.Tensor
    expert_targets: torch.Tensor
    rows: list[dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, choices=range(1, 26), required=True)
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--rbf-dim", type=int, default=64)
    parser.add_argument("--distance", choices=("l1", "l2"), default="l1")
    parser.add_argument("--distance-power", choices=("norm", "p_power"), default="norm")
    parser.add_argument(
        "--margin", type=float, default=20.685104370117188,
        help="Initial controlled-experiment margin, carried over from the prior RBF run.",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument(
        "--balance-classes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.rbf_dim < 1 or args.feature_batch_size < 1:
        parser.error("epochs, rbf-dim and feature-batch-size must be positive")
    if not math.isfinite(args.margin) or args.margin <= 0:
        parser.error("margin must be finite and positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    return args


def _rng_payload() -> dict:
    payload = {"torch_cpu_rng_state": torch.get_rng_state()}
    if torch.cuda.is_available():
        payload["torch_cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return payload


def _restore_rng(payload: dict) -> None:
    if "torch_cpu_rng_state" in payload:
        torch.set_rng_state(payload["torch_cpu_rng_state"])
    if torch.cuda.is_available() and payload.get("torch_cuda_rng_state_all"):
        torch.cuda.set_rng_state_all(payload["torch_cuda_rng_state_all"])


@torch.no_grad()
def extract_clinical_features(
    backbone: torch.nn.Module,
    source: dict,
    *,
    manifest: Path,
    root: Path,
    split: str,
    device: torch.device,
    batch_size: int,
) -> ClinicalFeatureSet:
    """Load by label_source='real', not 'consensus'.

    This is essential: clinical training/evaluation must not silently discard
    a sample merely because its expert label is Unknown or not finalized.
    """
    if split not in {"train", "val"}:
        raise ValueError("Clinical development extraction supports train/val only")
    if sha256_file(manifest) != source["fold_manifest_sha256"]:
        raise ValueError("Baseline/manifest SHA-256 mismatch")

    preprocessing = PreprocessingConfig.from_dict(
        source["preprocessing"]["config"]
    )
    dataset = SpiralDataset(
        manifest_path=manifest,
        root=root,
        fold_id=int(source["fold_id"]),
        split=split,
        image_size=preprocessing.image_size,
        label_source="real",
        transform=build_eval_transform(preprocessing),
        allow_empty=(split == "val"),
        verify_files=True,
    )
    dataset.rows.sort(key=lambda row: row["drawing_id"])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    feature_batches = []
    clinical_batches = []
    expert_batches = []
    rows: list[dict] = []

    backbone.eval()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        features = backbone.forward_features(images)
        if (
            features.ndim != 2
            or features.shape[1] != 2048
            or not torch.isfinite(features).all()
        ):
            raise ValueError("WideResNet returned invalid 2048-D features")

        feature_batches.append(features.cpu())
        clinical_batches.append(batch["label"].to(dtype=torch.long).cpu())
        expert_batches.append(batch["expert_target"].to(dtype=torch.long).cpu())

        count = len(batch["label"])
        for i in range(count):
            rows.append({
                "drawing_id": str(batch["drawing_id"][i]),
                "participant_id": str(batch["participant_id"][i]),
                "clinical_label": str(batch["clinical_label"][i]).strip().casefold(),
                "expert_label": str(batch["expert_label"][i]).strip().casefold(),
            })

    features = (
        torch.cat(feature_batches, dim=0)
        if feature_batches else torch.empty((0, 2048), dtype=torch.float32)
    )
    clinical_targets = (
        torch.cat(clinical_batches, dim=0)
        if clinical_batches else torch.empty((0,), dtype=torch.long)
    )
    expert_targets = (
        torch.cat(expert_batches, dim=0)
        if expert_batches else torch.empty((0,), dtype=torch.long)
    )

    drawing_ids = [row["drawing_id"] for row in rows]
    if len(drawing_ids) != len(set(drawing_ids)):
        raise ValueError(f"Duplicate drawing IDs in {split} clinical feature set")

    if len(rows) != len(clinical_targets) or len(rows) != len(expert_targets):
        raise RuntimeError("Clinical feature/label row counts do not match")

    return ClinicalFeatureSet(
        features=features,
        clinical_targets=clinical_targets,
        expert_targets=expert_targets,
        rows=rows,
    )


def _write_history(path: Path, history: list[dict]) -> None:
    fields = [
        "epoch", "training_loss", "training_accuracy",
        "control_recall", "parkinson_recall",
        "median_control_distance", "median_parkinson_distance",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def _write_clinical_distance_table(
    output_dir: Path,
    features: ClinicalFeatureSet,
    distances: torch.Tensor,
    checkpoint: dict,
    split: str,
) -> Path:
    if distances.shape != (len(features.rows), 2):
        raise ValueError("Distance rows do not match clinical feature rows")
    if not torch.isfinite(distances).all() or (distances < 0).any():
        raise ValueError("Distances must be finite and nonnegative")

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{split}_distances.csv"
    common = {
        "fold_id": checkpoint["source_baseline"]["fold_id"],
        "split": split,
        "stage_checkpoint_sha256": checkpoint.get("stage_checkpoint_sha256", ""),
        "baseline_sha256": checkpoint["source_baseline"]["sha256"],
        "manifest_sha256": checkpoint["source_baseline"]["fold_manifest_sha256"],
    }
    fields = list(common) + [
        "drawing_id", "participant_id", "clinical_label", "expert_label",
        "distance_control", "distance_parkinson",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(features.rows):
            writer.writerow({
                **common,
                "drawing_id": row["drawing_id"],
                "participant_id": row["participant_id"],
                "clinical_label": row["clinical_label"],
                "expert_label": row["expert_label"],
                "distance_control": float(distances[i, 0]),
                "distance_parkinson": float(distances[i, 1]),
            })
    return path


def _training_metrics(
    distances: torch.Tensor,
    targets: torch.Tensor,
) -> dict:
    predictions = distances.argmin(dim=1)
    correct = predictions == targets
    control = targets == 0
    parkinson = targets == 1
    return {
        "training_accuracy": float(correct.float().mean()),
        "control_recall": float((predictions[control] == 0).float().mean()),
        "parkinson_recall": float((predictions[parkinson] == 1).float().mean()),
        "median_control_distance": float(distances[:, 0].median()),
        "median_parkinson_distance": float(distances[:, 1].median()),
    }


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
    if not baseline_is_focal:
        raise ValueError(
            "Expected the fold-specific Focal WideResNet checkpoint. "
            "Do not silently substitute a different baseline."
        )

    train = extract_clinical_features(
        backbone, source,
        manifest=args.manifest, root=args.root,
        split="train", device=device, batch_size=args.feature_batch_size,
    )
    validation = extract_clinical_features(
        backbone, source,
        manifest=args.manifest, root=args.root,
        split="val", device=device, batch_size=args.feature_batch_size,
    )
    del backbone

    if not len(train.rows):
        raise ValueError(f"Fold {args.fold_id} has no clinically labelled training images")

    if not torch.equal(
        train.clinical_targets,
        train.clinical_targets.clamp(min=0, max=1),
    ):
        raise ValueError("Clinical training labels must be binary Control=0/Parkinson=1")

    y = train.clinical_targets.to(device)
    x = train.features.to(device)
    control_count = int((y == 0).sum())
    parkinson_count = int((y == 1).sum())
    if control_count == 0 or parkinson_count == 0:
        raise ValueError(
            f"Fold {args.fold_id} needs both clinical classes; "
            f"Control={control_count}, Parkinson={parkinson_count}"
        )

    training_ids = [row["drawing_id"] for row in train.rows]
    training_participants = sorted({row["participant_id"] for row in train.rows})
    validation_participants = {row["participant_id"] for row in validation.rows}
    overlap = sorted(validation_participants & set(training_participants))
    if overlap:
        raise ValueError(
            "Participant leakage between clinical train/validation sets: "
            + ", ".join(overlap[:10])
        )

    expert_counts = {
        name: int((train.expert_targets == index).sum())
        for index, name in enumerate(("control", "parkinson", "unknown"))
    }
    expert_unavailable = int((train.expert_targets < 0).sum())
    conflict_count = int(
        (
            ((train.expert_targets == 0) & (train.clinical_targets == 1))
            | ((train.expert_targets == 1) & (train.clinical_targets == 0))
        ).sum()
    )

    config = {
        "head": "class_specific_affine_deep_rbf",
        "input_dim": 2048,
        "rbf_dim": args.rbf_dim,
        "distance": args.distance,
        "distance_power": args.distance_power,
        "target_source": "real_clinical_label",
        "target_names": list(CLASS_NAMES),
        "margin": args.margin,
        "balance_classes": args.balance_classes,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "backbone_policy": "frozen_eval_features",
        "batch_policy": "full_training_fold",
        "feature_batch_size": args.feature_batch_size,
        "expert_labels_used_in_loss": False,
    }
    diagnostics = {
        "training_images": len(train.rows),
        "training_participants": len(training_participants),
        "clinical_control": control_count,
        "clinical_parkinson": parkinson_count,
        "expert_label_counts_diagnostic_only": expert_counts,
        "expert_label_unavailable": expert_unavailable,
        "clinical_expert_binary_conflicts_diagnostic_only": conflict_count,
        "validation_images": len(validation.rows),
        "validation_participants": len(validation_participants),
        "training_target": "clinical_label_only",
        "backbone_training_provenance": "focal_wideresnet_trained_on_consensus_expert_labels",
        "test_partition_loaded_or_evaluated": False,
    }

    output_dir = args.output_dir or (
        ROOT_DIR / "outputs" / "deep_rbf_clinical"
        / f"fold{args.fold_id:02d}_{args.distance}_{args.distance_power}"
    )
    output_dir = Path(output_dir)
    last_path = output_dir / "last.pt"
    history_path = output_dir / "training_history.csv"

    if args.resume and not last_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {last_path}")
    if not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is nonempty: {output_dir}. "
            "Use a new output directory or --resume for the same experiment."
        )

    model = DeepRBF(
        input_dim=2048,
        rbf_dim=args.rbf_dim,
        distance=args.distance,
        distance_power=args.distance_power,
    ).to(device)
    criterion = ClinicalDeepRBFLoss(
        margin=args.margin,
        balance_classes=args.balance_classes,
        require_both_classes=True,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history: list[dict] = []
    start_epoch = 1
    if args.resume:
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved.get("format_version") != CHECKPOINT_FORMAT:
            raise ValueError("Not a Clinical DeepRBF checkpoint")
        if saved.get("config") != config:
            raise ValueError("Resume configuration differs from saved checkpoint")
        if saved.get("source_baseline", {}).get("sha256") != source["sha256"]:
            raise ValueError("Resume baseline checkpoint differs")
        if saved.get("source_baseline", {}).get("fold_manifest_sha256") != source["fold_manifest_sha256"]:
            raise ValueError("Resume fold manifest differs")
        if saved.get("training_drawing_ids") != training_ids:
            raise ValueError("Resume clinical training membership differs")
        if saved.get("training_participant_ids") != training_participants:
            raise ValueError("Resume participant membership differs")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = list(saved.get("history", []))
        start_epoch = int(saved["epoch"]) + 1
        if args.epochs < int(saved["epoch"]):
            raise ValueError("Epoch budget cannot be lower than the saved epoch")
        _restore_rng(saved.get("rng_state", {}))

    def checkpoint_payload(epoch: int) -> dict:
        return {
            "format_version": CHECKPOINT_FORMAT,
            "stage": "clinical_binary_deep_rbf",
            "class_names": list(CLASS_NAMES),
            "fold_id": args.fold_id,
            "config": config,
            "source_baseline": source,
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
            "training_participant_ids": training_participants,
            "training_diagnostics": diagnostics,
            "test_partition_loaded_or_evaluated": False,
        }

    print("=" * 72)
    print(f"CLINICAL DEEP RBF | fold={args.fold_id} | device={device}")
    print(json.dumps(diagnostics, indent=2))
    print("=" * 72)

    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        distances = model(x)
        loss = criterion(distances, y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite clinical DeepRBF loss")
        loss.backward()

        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise ValueError("Nonfinite clinical DeepRBF gradient")

        optimizer.step()
        model.eval()
        with torch.no_grad():
            updated_distances = model(x)
            updated_loss = criterion(updated_distances, y)
            metrics = _training_metrics(updated_distances, y)

        history.append({
            "epoch": epoch,
            "training_loss": float(updated_loss),
            **metrics,
        })
        last_epoch = epoch
        atomic_checkpoint(last_path, checkpoint_payload(epoch))
        _write_history(history_path, history)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss={float(updated_loss):.6f} | "
            f"train_acc={metrics['training_accuracy']:.4f} | "
            f"Control_recall={metrics['control_recall']:.4f} | "
            f"Parkinson_recall={metrics['parkinson_recall']:.4f}"
        )

    if last_epoch < 1:
        raise RuntimeError("No checkpoint epoch is available after training/resume")

    final_checkpoint = checkpoint_payload(last_epoch)
    final_checkpoint["stage_checkpoint_sha256"] = sha256_file(last_path)

    model.eval()
    with torch.inference_mode():
        val_distances = model(validation.features.to(device)).cpu()

    _write_clinical_distance_table(
        output_dir, validation, val_distances, final_checkpoint, "val"
    )
    (output_dir / "training_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2),
        encoding="utf-8",
    )

    print("\nCLINICAL DEEP RBF TRAINING COMPLETED")
    print("Checkpoint:", last_path)
    print("History:", history_path)
    print("Validation distances:", output_dir / "val_distances.csv")
    print("Primary decision rule: nearest clinical prototype (Control vs Parkinson)")
    print("No rejection threshold was selected or applied.")
    print("Held-out test partition was not loaded or evaluated.")


if __name__ == "__main__":
    main()
