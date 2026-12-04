

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

import torch

from config import CLASS_NAMES, DATA, ROOT_DIR
from config.experiments import OSM
from utils.baseline_checkpoints import discover_baselines
from utils.io import sha256_file, write_json
from utils.loops import select_device
from utils.embedding_projection import PROJECTION_FORMAT_VERSION, EmbeddingProjection
from utils.osm import OSMEmbeddingModel
from utils.osm_loss import OSMLoss
from utils.osm_pipeline import (
    OSM_FIDELITY_NOTE,
    OSM_FORMAT_VERSION,
    config_digest,
    predict_osm_stage,
    write_osm_predictions,
)
from utils.osm_reporting import aggregate_osm_oof
from utils.representation_pipeline import atomic_checkpoint, extract_features, load_baseline
from utils.reproducibility import seed_everything


def _add_training_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--epochs", type=int, default=OSM.epochs,
                        help="Total epoch budget, including completed epochs on resume.")
    parser.add_argument("--embedding-dim", type=int, default=OSM.embedding_dim)
    parser.add_argument("--normalize", action=argparse.BooleanOptionalAction, default=OSM.normalize)
    parser.add_argument("--lambda-min", dest="lambda_min", type=float, default=OSM.lambda_min)
    parser.add_argument("--lambda-max", dest="lambda_max", type=float, default=OSM.lambda_max)
    parser.add_argument("--alpha", type=float, default=OSM.alpha)
    parser.add_argument("--lambda-weight", dest="lambda_weight", type=float, default=OSM.lambda_weight)
    parser.add_argument("--lr", type=float, default=OSM.lr)
    parser.add_argument("--weight-decay", type=float, default=OSM.weight_decay)
    parser.add_argument("--seed", type=int, default=OSM.seed)
    parser.add_argument("--device", default=OSM.device)
    parser.add_argument("--feature-batch-size", type=int, default=OSM.feature_batch_size)
    parser.add_argument("--distance", choices=("l1", "l2"), default=OSM.distance)
    parser.add_argument("--knn-k", type=int, default=OSM.knn_k)
    parser.add_argument("--knn-weighting", choices=("uniform", "distance"), default=OSM.knn_weighting)
    parser.add_argument("--allow-non-focal-baseline", action="store_true")
    parser.add_argument("--resume", action="store_true")


def _validate_training_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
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


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use the folds subcommand for multiple development folds.",
    )
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--fold-id", type=int, choices=range(1, 26), required=True)
    parser.add_argument("--output-dir", type=Path)
    _add_training_options(parser)
    args = parser.parse_args(argv)
    _validate_training_options(parser, args)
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


def _train_fold(argv: list[str]) -> None:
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
        "projection": EmbeddingProjection.build_config(
            input_dim=int(source["feature_dim"]),
            embedding_dim=args.embedding_dim,
            normalize=args.normalize,
        ),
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
            "projection_format_version": PROJECTION_FORMAT_VERSION,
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


def _number_slug(value: float) -> str:
    return format(float(value), ".6g").replace("-", "m").replace(".", "p")


def experiment_name(args: argparse.Namespace) -> str:
    norm = "norm" if args.normalize else "raw"
    return (
        f"osm_dim{args.embedding_dim}_{norm}_"
        f"lmin{_number_slug(args.lambda_min)}_"
        f"lmax{_number_slug(args.lambda_max)}_"
        f"alpha{_number_slug(args.alpha)}_"
        f"lambda{_number_slug(args.lambda_weight)}_"
        f"lr{_number_slug(args.lr)}_wd{_number_slug(args.weight_decay)}_"
        f"{args.distance}_k{args.knn_k}_{args.knn_weighting}_"
        f"bs{args.feature_batch_size}_seed{args.seed}_"
        f"{'nonfocal' if args.allow_non_focal_baseline else 'focal'}"
    )


def _run_folds(argv: list[str]) -> Path:
    parser = argparse.ArgumentParser(
        description="Train OSM and KNN across development folds.",
        prog="python -m training.train_osm_knn folds",
    )
    _add_training_options(parser)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*.pt")
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR / "outputs" / "osm_knn")
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-oof", action="store_true",
                        help="Do not aggregate OOF after this invocation.")
    args = parser.parse_args(argv)

    if not 1 <= args.fold_start <= args.fold_end <= 25:
        parser.error("Fold range must be within development folds 1..25")
    if not args.baseline_dir.is_dir() or not args.manifest.is_file() or not args.root.is_dir():
        parser.error("Baseline directory, manifest and dataset root must exist")
    _validate_training_options(parser, args)

    # Validate all requested baselines before any fold starts; never guess among duplicates.
    baselines = discover_baselines(args, require_comparable=True)
    run_dir = Path(args.output_root) / experiment_name(args)
    plan_rows = []
    for fold_id, baseline in baselines.items():
        output = run_dir / f"fold{fold_id:02d}"
        command = [
            sys.executable, "-u", "-m", "training.train_osm_knn",
            "--baseline-checkpoint", str(baseline),
            "--manifest", str(args.manifest), "--root", str(args.root),
            "--fold-id", str(fold_id), "--output-dir", str(output),
            "--epochs", str(args.epochs), "--embedding-dim", str(args.embedding_dim),
            "--lambda-min", str(args.lambda_min), "--lambda-max", str(args.lambda_max),
            "--alpha", str(args.alpha), "--lambda-weight", str(args.lambda_weight),
            "--lr", str(args.lr), "--weight-decay", str(args.weight_decay),
            "--seed", str(args.seed), "--device", args.device,
            "--feature-batch-size", str(args.feature_batch_size),
            "--distance", args.distance, "--knn-k", str(args.knn_k),
            "--knn-weighting", args.knn_weighting,
            "--normalize" if args.normalize else "--no-normalize",
        ]
        if args.allow_non_focal_baseline:
            command.append("--allow-non-focal-baseline")
        if args.resume and (output / "last.pt").is_file():
            command.append("--resume")
        plan_rows.append({
            "fold_id": fold_id,
            "baseline_checkpoint": str(baseline.resolve()),
            "baseline_sha256": sha256_file(baseline),
            "output_dir": str(output.resolve()),
            "command": command,
        })

    print(f"Experiment: {run_dir}")
    manifest_hash = sha256_file(args.manifest)
    print(f"Manifest SHA-256: {manifest_hash}")
    print(f"Validated baseline folds: {list(baselines)}")
    for item in plan_rows:
        print(f"OSM + KNN | fold {item['fold_id']:02d} | {shlex.join(item['command'])}")

    if args.dry_run:
        print("Dry run only; no checkpoints were created or changed.")
        return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    plan_path = run_dir / "run_plan.json"
    old = {}
    if plan_path.is_file():
        try:
            old_payload = json.loads(plan_path.read_text(encoding="utf-8"))
            if old_payload.get("manifest_sha256") != manifest_hash:
                raise ValueError("Existing run plan belongs to a different manifest")
            old = {int(row["fold_id"]): row for row in old_payload.get("runs", [])}
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Existing run plan is invalid or belongs to another manifest: {plan_path}")
    old.update({int(row["fold_id"]): row for row in plan_rows})
    write_json(plan_path, {
        "method": "OSM_embedding_plus_KNN",
        "manifest_sha256": manifest_hash,
        "requested_folds_this_invocation": list(baselines),
        "training_config": {
            "epochs_total_budget": args.epochs,
            "embedding_dim": args.embedding_dim,
            "normalize": args.normalize,
            "lambda_min": args.lambda_min,
            "lambda_max": args.lambda_max,
            "alpha": args.alpha,
            "lambda_weight": args.lambda_weight,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "distance": args.distance,
            "knn_k": args.knn_k,
            "knn_weighting": args.knn_weighting,
        },
        "test_partition_loaded_or_evaluated": False,
        "runs": [old[key] for key in sorted(old)],
    })

    for item in plan_rows:
        print(f"\nStarting OSM fold {item['fold_id']:02d}", flush=True)
        result = subprocess.run(item["command"], cwd=ROOT_DIR, check=False)
        if result.returncode:
            raise SystemExit(
                f"OSM fold {item['fold_id']:02d} failed (exit={result.returncode}). "
                "Fix the reported issue, then rerun with --resume."
            )

    if not args.skip_oof:
        report = aggregate_osm_oof(
            run_dir, manifest=args.manifest, root=args.root,
            fold_start=args.fold_start, fold_end=args.fold_end,
        )
        print(f"Pooled OOF images: {report['oof_validation_images']}")
        print(f"Complete 25-fold schedule: {report['complete_development_schedule']}")
    print(f"OSM run directory: {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> Path | None:
    options = sys.argv[1:] if argv is None else argv
    if options[:1] == ["folds"]:
        return _run_folds(options[1:])
    _train_fold(options)
    return None


if __name__ == "__main__":
    main()
