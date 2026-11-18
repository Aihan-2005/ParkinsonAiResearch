"""Fit and evaluate the thesis-guided focal WideResNet + GMML + KNN comparator."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from config import CLASS_NAMES
from config.experiments import GMML
from utils.cv04_pipeline import expected_validation_rows, score_rows, validate_oof, write_csv
from utils.gmml import fit_gmml, predict_gmml
from utils.io import sha256_file, write_json
from utils.loops import select_device
from utils.representation_pipeline import extract_features, load_baseline


FORMAT = "wideresnet_focal_gmml_knn_v1"
DEFAULT_GMML = asdict(GMML)
FIDELITY_NOTE = (
    "Thesis PDF pp. 94–95 and Table 4.7 describe focal WideResNet features, "
    "a 64-D fully connected representation, an SPD GMML metric and KNN. "
    "This implementation uses training-only PCA to fit the affine projection, "
    "all unordered training pairs labeled by expert consensus, and Algorithm 1 "
    "of Zadeh et al. with an identity prior. The GMML hyperparameters and KNN "
    "vote settings are documented implementation choices."
)


def run_fold(
    *,
    fold: int,
    baseline: Path,
    manifest: Path,
    root: Path,
    output: Path,
    device: torch.device,
    batch_size: int = 8,
    gmml: dict | None = None,
    expected_baseline_sha256: str | None = None,
) -> list[dict]:
    """Fit one fold or return the validation rows from its matching VM checkpoint."""
    if not 1 <= fold <= 25 or batch_size < 1:
        raise ValueError("Use a development fold from 1 through 25 and a positive batch size")
    settings = {**DEFAULT_GMML, **(gmml or {})}
    checkpoint_path = output / "checkpoints" / f"fold{fold:02d}.pt"
    source_hash = expected_baseline_sha256 or sha256_file(baseline)
    identity = {
        "format": FORMAT,
        "fold_id": fold,
        "manifest_sha256": sha256_file(manifest),
        "baseline_sha256": source_hash,
        "gmml": settings,
        "feature_batch_size": batch_size,
    }
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError(f"Inputs or settings changed for {checkpoint_path}. Use a different output directory.")
        rows = checkpoint["validation_predictions"]
        print(f"Fold {fold:02d} · reused GMML checkpoint · {len(rows)} validation drawings", flush=True)
        return rows

    print(f"Fold {fold:02d} · staging the focal WideResNet and extracting features", flush=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".fold{fold:02d}-", dir=checkpoint_path.parent) as staging:
        staged = Path(staging) / baseline.name
        shutil.copyfile(baseline, staged)
        if sha256_file(staged) != source_hash:
            raise ValueError(f"WideResNet checksum mismatch for fold {fold:02d}")
        model, source = load_baseline(staged, manifest, device, fold_id=fold)
        loss = source["baseline_loss"] or {}
        if source["baseline_epoch"] != 15 or loss.get("name") != "focal" or loss.get("gamma") != 2.0:
            raise ValueError("Use the epoch-15 WideResNet checkpoint trained with gamma-2 focal loss")
        source["path"] = str(baseline.resolve())
        staged.unlink()
        extract_args = dict(manifest=manifest, root=root, device=device, batch_size=batch_size)
        train = extract_features(model, source, split="train", **extract_args)
        fitted = fit_gmml(train.features, train.targets, **settings)

        validation = extract_features(model, source, split="val", **extract_args)
        train_participants = sorted({row["participant_id"] for row in train.rows})
        if set(train_participants).intersection(row["participant_id"] for row in validation.rows):
            raise ValueError(f"Training and validation participants overlap in fold {fold:02d}")
        predictions, votes = predict_gmml(validation.features, fitted)
        rows = [
            {
                **row, "fold_id": fold, "split": "val",
                "true_label": CLASS_NAMES[int(validation.targets[i])],
                "predicted_label": CLASS_NAMES[int(predictions[i])],
                **{f"vote_{name}": float(votes[i, c]) for c, name in enumerate(CLASS_NAMES)},
            }
            for i, row in enumerate(validation.rows)
        ]
        validate_oof(rows, expected_validation_rows(manifest, root, [fold]))
        pending = Path(staging) / "gmml.pt"
        torch.save({
            "identity": identity,
            "class_names": list(CLASS_NAMES),
            "source_baseline": source,
            "fitted": fitted,
            "training_participant_ids": train_participants,
            "training_drawing_ids": [row["drawing_id"] for row in train.rows],
            "validation_predictions": rows,
        }, pending)
        pending.replace(checkpoint_path)

    pairs = fitted["similar_pairs"] + fitted["dissimilar_pairs"]
    print(f"Fold {fold:02d} · saved GMML from {pairs} training pairs · {len(rows)} validation drawings", flush=True)
    return rows


def write_gmml_reports(
    output: Path, rows: list[dict], *, manifest: Path, root: Path, folds: list[int],
) -> dict:
    expected = expected_validation_rows(manifest, root, folds)
    validate_oof(rows, expected)
    scores = score_rows(rows)
    participants = scores.pop("participant_predictions")
    write_csv(output / "validation_predictions.csv", rows, [
        "drawing_id", "participant_id", "image_name", "image_path", "clinical_label",
        "fold_id", "split", "true_label", "predicted_label", *[f"vote_{name}" for name in CLASS_NAMES],
    ])
    write_csv(output / "validation_participant_predictions.csv", participants, [
        "participant_id", "num_images", "control_votes", "parkinson_votes", "unknown_votes",
        "true_clinical_label", "predicted_label", "decision_reason",
    ])
    report = {
        "experiment": FORMAT, "fidelity_note": FIDELITY_NOTE,
        "split": "development_validation", "manifest_sha256": sha256_file(manifest),
        "folds": folds, "num_validation_drawings": len(rows), **scores,
    }
    write_json(output / "validation_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-id", type=int, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    for key, default in DEFAULT_GMML.items():
        parser.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    rows = run_fold(
        fold=args.fold_id, baseline=args.baseline_checkpoint, manifest=args.manifest,
        root=args.root, output=args.output_dir, device=select_device(args.device),
        batch_size=args.feature_batch_size, gmml={key: getattr(args, key) for key in DEFAULT_GMML},
    )
    write_gmml_reports(args.output_dir, rows, manifest=args.manifest, root=args.root, folds=[args.fold_id])


if __name__ == "__main__":
    main()
