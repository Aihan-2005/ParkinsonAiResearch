"""Run the independent OSM + KNN experiment over requested development folds."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shlex
import subprocess
import sys

from config import DATA, ROOT_DIR
from utils.baseline_checkpoints import discover_baselines
from utils.io import sha256_file, write_json
from utils.osm_reporting import aggregate_osm_oof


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


def main(argv=None) -> Path | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*.pt")
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--output-root", type=Path, default=ROOT_DIR / "outputs" / "osm_knn")
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=30,
                        help="Total epoch budget; it may be increased when resuming.")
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
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-oof", action="store_true",
                        help="Do not aggregate OOF after this invocation.")
    args = parser.parse_args(argv)

    if not 1 <= args.fold_start <= args.fold_end <= 25:
        parser.error("Fold range must be within development folds 1..25")
    if not args.baseline_dir.is_dir() or not args.manifest.is_file() or not args.root.is_dir():
        parser.error("Baseline directory, manifest and dataset root must exist")
    if min(args.epochs, args.embedding_dim, args.feature_batch_size, args.knn_k) < 1:
        parser.error("Epochs, embedding dimension, feature batch size and k must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in [0, 2**32)")
    if any(not math.isfinite(v) for v in (args.lambda_min, args.lambda_max, args.alpha,
                                           args.lambda_weight, args.lr, args.weight_decay)):
        parser.error("OSM and optimizer parameters must be finite")
    if args.lambda_min < 0 or args.lambda_max <= args.lambda_min:
        parser.error("Require 0 <= lambda-min < lambda-max")
    if args.alpha <= 0 or args.lambda_weight <= 0 or args.lr <= 0 or args.weight_decay < 0:
        parser.error("alpha, lambda-weight and lr must be positive; weight decay non-negative")

    # Validate all requested baselines before any fold starts; never guess among duplicates.
    baselines = discover_baselines(args)
    run_dir = Path(args.output_root) / experiment_name(args)
    script = Path(__file__).resolve().with_name("train_osm_knn.py")
    plan_rows = []
    for fold_id, baseline in baselines.items():
        output = run_dir / f"fold{fold_id:02d}"
        command = [
            sys.executable, "-u", str(script),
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
    print(f"Manifest SHA-256: {sha256_file(args.manifest)}")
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
            old_payload = __import__("json").loads(plan_path.read_text(encoding="utf-8"))
            if old_payload.get("manifest_sha256") != sha256_file(args.manifest):
                raise ValueError("Existing run plan belongs to a different manifest")
            old = {int(row["fold_id"]): row for row in old_payload.get("runs", [])}
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Existing run plan is invalid or belongs to another manifest: {plan_path}")
    old.update({int(row["fold_id"]): row for row in plan_rows})
    write_json(plan_path, {
        "method": "OSM_embedding_plus_KNN",
        "manifest_sha256": sha256_file(args.manifest),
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
        result = subprocess.run(item["command"], cwd=Path(__file__).resolve().parent, check=False)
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


if __name__ == "__main__":
    main()
