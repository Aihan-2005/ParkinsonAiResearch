"""Train the OSM projection/score head and classify embeddings with KNN.

Run this script from the ParkinsonAiResearch repository root, after the
fold-specific three-class focal WideResNet baseline has been trained.
"""
from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path

import torch

from config import CLASS_NAMES, DATA, ROOT_DIR
from model.osm import OSMEmbeddingModel
from utils.io import write_json
from utils.loops import select_device
from utils.osm_loss import OSMLoss
from utils.osm_pipeline import (
    OSM_FIDELITY_NOTE,
    OSM_FORMAT_VERSION,
    atomic_checkpoint,
    config_digest,
    predict_osm_stage,
    write_osm_predictions,
)
from utils.representation_pipeline import extract_features, load_baseline
from utils.reproducibility import seed_everything


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, choices=range(1, 26), required=True)
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lambda-min", dest="lambda_min", type=float, default=1.0)
    parser.add_argument("--lambda-max", dest="lambda_max", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--lambda-weight", dest="lambda_weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--distance", choices=("l1", "l2"), default="l2")
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--knn-weighting", choices=("uniform", "distance"), default="uniform")
    parser.add_argument("--allow-non-focal-baseline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if min(args.epochs, args.embedding_dim, args.feature_batch_size, args.knn_k) < 1:
        parser.error("epochs, embedding dimension, feature batch size and k must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and non-negative")
    if not (math.isfinite(args.lambda_min) and math.isfinite(args.lambda_max)
            and math.isfinite(args.alpha) and math.isfinite(args.lambda_weight)):
        parser.error("All OSM parameters must be finite")
    if args.lambda_min < 0 or args.lambda_max <= args.lambda_min:
        parser.error("Require 0 <= lambda-min < lambda-max")
    if args.alpha <= 0 or args.lambda_weight <= 0:
        parser.error("alpha and lambda-weight must be positive")
    return args


def _rng_payload() -> dict:
    payload = {"torch_rng_state": torch.get_rng_state()}
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return payload


def _restore_rng(payload: dict) -> None:
    state = payload.get("torch_rng_state")
    if state is not None:
        torch.set_rng_state(state.cpu())
    cuda_state = payload.get("cuda_rng_state_all")
    if torch.cuda.is_available() and cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)


def main(argv=None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    device = select_device(args.device)

    backbone, source = load_baseline(
        args.baseline_checkpoint, args.manifest, device, fold_id=args.fold_id
    )
    baseline_loss_name = (source.get("baseline_loss") or {}).get("name")
    if baseline_loss_name != "focal" and not args.allow_non_focal_baseline:
        raise ValueError(
            "OSM requires the matching focal baseline by default. "
            "Use --allow-non-focal-baseline only for a clearly recorded ablation."
        )

    train = extract_features(
        backbone, source, manifest=args.manifest, root=args.root,
        split="train", device=device, batch_size=args.feature_batch_size,
    )
    validation = extract_features(
        backbone, source, manifest=args.manifest, root=args.root,
        split="val", device=device, batch_size=args.feature_batch_size,
    )
    del backbone

    if not train.rows:
        raise ValueError("The requested fold has no eligible training drawings")
    if args.knn_k > len(train.rows):
        raise ValueError("knn-k exceeds this fold's training-bank size")

    x = train.features.to(device)
    y = train.targets.to(device).long()
    if x.shape[1] != int(source["feature_dim"]):
        raise ValueError("Extracted feature dimension differs from the baseline metadata")

    training_ids = [row["drawing_id"] for row in train.rows]
    participant_ids = [row["participant_id"] for row in train.rows]
    if len(training_ids) != len(set(training_ids)):
        raise ValueError("Training drawing IDs must be unique")
    overlap = set(participant_ids) & {row["participant_id"] for row in validation.rows}
    if overlap:
        raise ValueError(f"Train/validation participant leakage detected: {sorted(overlap)[:5]}")

    config = {
        "branch": "osm_knn",
        "embedding_dim": args.embedding_dim,
        "normalize": args.normalize,
        "lambda_min": args.lambda_min,
        "lambda_max": args.lambda_max,
        "alpha": args.alpha,
        "lambda_weight": args.lambda_weight,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "backbone_policy": "frozen_eval_features",
        "feature_batch_size": args.feature_batch_size,
        "batch_policy": "full_training_fold_one_update_per_epoch",
        "score_head": "linear_raw_scores_no_softmax",
        "loss": "thesis_one_sided_margin_loss_mean_over_training_examples",
        "distance": args.distance,
        "knn_k": args.knn_k,
        "knn_weighting": args.knn_weighting,
        "allow_non_focal_baseline": args.allow_non_focal_baseline,
    }
    digest = config_digest(config, source)
    output_dir = args.output_dir or (
        ROOT_DIR / "outputs" / "osm_knn" / f"fold{args.fold_id:02d}_{digest}"
    )
    output_dir = Path(output_dir)
    last_path = output_dir / "last.pt"

    if args.resume and not last_path.is_file():
        raise ValueError(f"Resume checkpoint does not exist: {last_path}")
    if not args.resume and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory is nonempty; use --resume or choose a new directory")

    model = OSMEmbeddingModel(
        input_dim=int(source["feature_dim"]),
        embedding_dim=args.embedding_dim,
        num_classes=len(CLASS_NAMES),
        normalize=args.normalize,
    ).to(device)
    criterion = OSMLoss(
        lambda_min=args.lambda_min,
        lambda_max=args.lambda_max,
        alpha=args.alpha,
        lambda_weight=args.lambda_weight,
        reduction="mean",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    history: list[dict] = []
    start_epoch = 1
    if args.resume:
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if saved.get("selection"):
            raise ValueError("A selected inference checkpoint cannot be resumed")
        if (
            saved.get("format_version") != OSM_FORMAT_VERSION
            or saved.get("config") != config
            or saved.get("config_digest") != digest
        ):
            raise ValueError("Resume configuration or source baseline/manifest differs")
        if saved.get("training_drawing_ids") != training_ids:
            raise ValueError("Resume training drawing membership differs")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = list(saved.get("history", []))
        start_epoch = int(saved["epoch"]) + 1
        if args.epochs < int(saved["epoch"]):
            raise ValueError("epochs cannot be lower than the checkpoint epoch")
        _restore_rng(saved.get("rng_state", {}))

    label_counts = Counter(CLASS_NAMES[int(label)] for label in train.targets)
    diagnostics = {
        "training_images": len(train.rows),
        "training_participants": len(set(participant_ids)),
        "expert_class_counts": {name: int(label_counts.get(name, 0)) for name in CLASS_NAMES},
        "missing_expert_classes": [
            name for name in CLASS_NAMES if label_counts.get(name, 0) == 0
        ],
        "validation_images": len(validation.rows),
        "baseline_loss": baseline_loss_name,
        "feature_extraction_device": str(device),
        "torch_version": str(torch.__version__),
        "score_head_prediction_rule": "argmin_raw_OSM_scores_diagnostic_only",
        "final_prediction_rule": "training_only_KNN; vote_ties_become_unknown",
    }

    def checkpoint_payload(epoch: int) -> dict:
        model.eval()
        with torch.no_grad():
            bank_embeddings = model.encode(x).detach().cpu()
        model.train()
        return {
            "format_version": OSM_FORMAT_VERSION,
            "stage": "osm_projection_score_head_knn",
            "config": config,
            "config_digest": digest,
            "source_baseline": source,
            "class_names": list(CLASS_NAMES),
            "epoch": epoch,
            "epochs_requested": args.epochs,
            "model_state_dict": {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": _rng_payload(),
            "history": history,
            "training_drawing_ids": training_ids,
            "training_participant_ids": sorted(set(participant_ids)),
            "training_bank": {
                "embeddings": bank_embeddings,
                "targets": train.targets.detach().cpu(),
                "drawing_ids": training_ids,
                "participant_ids": participant_ids,
            },
            "training_diagnostics": diagnostics,
            "fidelity_note": OSM_FIDELITY_NOTE,
        }

    print(
        f"OSM + KNN | fold={args.fold_id} | train={len(train.rows)} "
        f"val={len(validation.rows)} | device={device}"
    )
    print(f"Classes: {dict(label_counts)}")
    print(
        "OSM parameters: "
        f"lambda_min={args.lambda_min}, lambda_max={args.lambda_max}, "
        f"alpha={args.alpha}, lambda_weight={args.lambda_weight}"
    )
    print("The backbone is frozen. Only the 2048->embedding projection and score head train.")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        _, raw_scores = model(x)
        parts = criterion.components(raw_scores, y)
        loss = parts["total"].mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite OSM loss")
        loss.backward()

        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise ValueError("Non-finite OSM gradient")

        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise ValueError("Non-finite OSM model parameter after optimizer step")

        history.append({
            "epoch": epoch,
            "training_loss_before_update": float(loss.detach()),
            "target_upper_penalty": float(parts["target_upper"].mean().detach()),
            "target_lower_penalty": float(parts["target_lower"].mean().detach()),
            "non_target_penalty": float(parts["non_target"].mean().detach()),
        })
        atomic_checkpoint(last_path, checkpoint_payload(epoch))
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"loss={history[-1]['training_loss_before_update']:.6f} | "
            f"upper={history[-1]['target_upper_penalty']:.5f} | "
            f"lower={history[-1]['target_lower_penalty']:.5f} | "
            f"non_target={history[-1]['non_target_penalty']:.5f}"
        )

    if start_epoch > args.epochs:
        print(f"Checkpoint already reached the requested budget ({args.epochs} epochs).")

    checkpoint = checkpoint_payload(args.epochs)
    checkpoint["stage_checkpoint_sha256"] = sha256_file(last_path)
    rows = predict_osm_stage(model, validation, checkpoint, device)
    report = write_osm_predictions(output_dir, rows, checkpoint, split="val")
    write_json(output_dir / "history.json", {
        "method": "OSM_embedding_plus_KNN",
        "config": config,
        "config_digest": digest,
        "source_baseline": source,
        "training_diagnostics": diagnostics,
        "selection_policy": "fixed_epoch_budget_final_checkpoint_no_validation_based_epoch_selection",
        "history": history,
        "fidelity_note": OSM_FIDELITY_NOTE,
    })

    print(f"Saved checkpoint: {last_path}")
    print(f"Saved validation predictions/report: {output_dir}")
    if report["knn_metrics"] is not None:
        metrics = report["knn_metrics"]
        pd = metrics["per_class"]["parkinson"]
        print(
            f"KNN accuracy={metrics['accuracy']:.4f} | "
            f"Parkinson precision={pd['precision']:.4f} | "
            f"Parkinson F1={pd['f1']:.4f}"
        )
    print("Held-out test data was not loaded or evaluated.")


if __name__ == "__main__":
    main()
