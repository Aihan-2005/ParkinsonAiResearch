

from __future__ import annotations

import argparse
from pathlib import Path

from config import DATA, ROOT_DIR
from utils.loops import select_device
from utils.osm_pipeline import (
    predict_osm_stage,
    load_osm_stage,
    write_osm_predictions,
)
from utils.representation_pipeline import extract_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path,
                        help="Optional relocated copy; its SHA-256 must match the original baseline.")
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confirm-heldout-test", action="store_true")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.split == "test" and not args.confirm_heldout_test:
        parser.error(
            "Held-out test is locked; pass --confirm-heldout-test only after "
            "the final protocol and hyperparameters are frozen."
        )
    if args.feature_batch_size < 1:
        parser.error("feature-batch-size must be positive")

    device = select_device(args.device)
    backbone, model, checkpoint = load_osm_stage(
        args.checkpoint, args.manifest, args.root, device, args.baseline_checkpoint
    )
    features = extract_features(
        backbone,
        checkpoint["source_baseline"],
        manifest=args.manifest,
        root=args.root,
        split=args.split,
        device=device,
        batch_size=args.feature_batch_size,
        confirm_heldout_test=args.confirm_heldout_test,
    )
    rows = predict_osm_stage(model, features, checkpoint, device)
    output_dir = args.output_dir or args.checkpoint.parent / "evaluation" / args.split
    report = write_osm_predictions(output_dir, rows, checkpoint, split=args.split)

    print(
        f"OSM + KNN | fold={checkpoint['source_baseline']['fold_id']} "
        f"| split={args.split} | images={len(rows)}"
    )
    if report["knn_metrics"] is not None:
        metrics = report["knn_metrics"]
        pd = metrics["per_class"]["parkinson"]
        print(
            f"Accuracy={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | "
            f"Parkinson precision={pd['precision']:.4f} | "
            f"Parkinson F1={pd['f1']:.4f}"
        )
    print(f"Predictions and report: {output_dir}")


if __name__ == "__main__":
    main()
