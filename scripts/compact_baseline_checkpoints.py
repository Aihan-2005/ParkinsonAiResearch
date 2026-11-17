
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from utils.io import sha256_file

DROP_KEYS = {
    "optimizer_state_dict",
    "train_loader_generator_state",
    "torch_rng_state",
    "cuda_rng_state_all",
    "history",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if not args.checkpoint_dir.is_dir():
        parser.error(f"checkpoint directory does not exist: {args.checkpoint_dir}")
    if not (1 <= args.fold_start <= args.fold_end <= 25):
        parser.error("fold range must satisfy 1 <= fold-start <= fold-end <= 25")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    return args


def main() -> None:
    args = parse_args()
    compacted = []
    incomplete = []
    already_compact = []



    for fold in range(args.fold_start, args.fold_end + 1):
        fold_paths = sorted(args.checkpoint_dir.glob(f"*fold{fold:02d}*_last.pt"))
        if len(fold_paths) > 1:
            raise ValueError(f"More than one *_last.pt checkpoint found for fold {fold}: {fold_paths}")
        for path in fold_paths:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            saved_fold = payload.get("fold_id")
            if saved_fold != fold:
                raise ValueError(f"Filename/fold metadata mismatch in {path}: {saved_fold}")

            if payload.get("checkpoint_kind") == "completed_weights" and payload.get("optimizer_removed"):
                already_compact.append(fold)
                print(f"Fold {fold:02d}: already compact.")
                continue

            if payload.get("checkpoint_kind") != "last":
                raise ValueError(f"Unexpected checkpoint_kind in {path}: {payload.get('checkpoint_kind')!r}")
            epoch = int(payload.get("epoch", -1))
            if epoch < args.epochs:
                incomplete.append({"fold_id": fold, "epoch": epoch, "path": str(path)})
                print(f"Fold {fold:02d}: still at epoch {epoch}/{args.epochs}; leaving resumable checkpoint unchanged.")
                continue
            if epoch > args.epochs:
                raise ValueError(f"Fold {fold:02d} checkpoint epoch {epoch} exceeds requested {args.epochs}")
            if "model_state_dict" not in payload or "optimizer_state_dict" not in payload:
                raise ValueError(f"Fold {fold:02d} is missing model or optimizer state; refusing to compact.")

            original_checkpoint_sha256 = sha256_file(path)
            compact = {key: value for key, value in payload.items() if key not in DROP_KEYS}
            compact["checkpoint_kind"] = "completed_weights"
            compact["optimizer_removed"] = True
            compact["source_training_checkpoint_sha256"] = original_checkpoint_sha256

            temporary = path.with_name(path.name + ".compact.tmp")
            try:
                torch.save(compact, temporary)
                os.replace(temporary, path)
            finally:
                if temporary.exists():
                    temporary.unlink()

            compacted.append({
                "fold_id": fold,
                "path": str(path),
                "size_mb": round(path.stat().st_size / (1024 ** 2), 2),
            })
            print(f"Fold {fold:02d}: compacted to {path.stat().st_size / (1024 ** 2):.1f} MB.")
            del payload, compact

    print("\nCompaction summary")
    print({
        "compacted": compacted,
        "already_compact_folds": sorted(already_compact),
        "incomplete": incomplete,
    })


if __name__ == "__main__":
    main()
