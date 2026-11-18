
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from config import CLASS_NAMES, DATA, ROOT_DIR, PreprocessingConfig
from data.dataloader import build_eval_transform
from utils.loops import select_device
from utils.osm_pipeline import load_osm_stage, osm_knn_predict


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _collect_images(values: list[Path]) -> list[Path]:
    collected: set[Path] = set()
    for value in values:
        path = Path(value).expanduser()
        if path.is_dir():
            collected.update(
                candidate.resolve()
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES
            )
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            collected.add(path.resolve())
        else:
            raise FileNotFoundError(f"Image file/directory not found or unsupported: {path}")
    result = sorted(collected)
    if not result:
        raise ValueError("No supported images were found")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("batch-size must be positive")

    image_paths = _collect_images(args.images)
    device = select_device(args.device)
    backbone, model, checkpoint = load_osm_stage(
        args.checkpoint, args.manifest, args.root, device, args.baseline_checkpoint
    )
    preprocessing = PreprocessingConfig.from_dict(
        checkpoint["source_baseline"]["preprocessing"]["config"]
    )
    transform = build_eval_transform(preprocessing)

    tensors = []
    for path in image_paths:
        with Image.open(path) as image:
            tensors.append(transform(image.convert("RGBA")))

    bank = checkpoint["training_bank"]
    all_rows = []
    model.eval()
    backbone.eval()
    with torch.no_grad():
        for start in range(0, len(tensors), args.batch_size):
            batch_tensors = torch.stack(tensors[start:start + args.batch_size]).to(device)
            features = backbone.forward_features(batch_tensors)
            embeddings, raw_scores = model(features)
            predicted, votes = osm_knn_predict(
                embeddings,
                bank["embeddings"].to(device),
                bank["targets"].to(device),
                k=int(checkpoint["config"]["knn_k"]),
                distance=checkpoint["config"]["distance"],
                weighting=checkpoint["config"]["knn_weighting"],
            )
            score_predicted = raw_scores.argmin(dim=1)
            for local_index in range(len(batch_tensors)):
                global_index = start + local_index
                row = {
                    "image_path": str(image_paths[global_index]),
                    "predicted_label": CLASS_NAMES[int(predicted[local_index])],
                    "osm_score_head_prediction_diagnostic": CLASS_NAMES[int(score_predicted[local_index])],
                }
                for class_index, class_name in enumerate(CLASS_NAMES):
                    row[f"osm_raw_score_{class_name}"] = float(raw_scores[local_index, class_index])
                    row[f"knn_vote_{class_name}"] = float(votes[local_index, class_index])
                all_rows.append(row)

    output_dir = args.output_dir or args.checkpoint.parent / "new_image_predictions"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.csv"
    with prediction_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Predicted {len(all_rows)} unlabeled image(s).")
    print(f"CSV: {prediction_path}")
    print("Predictions use KNN on the stored training-only embedding bank.")


if __name__ == "__main__":
    main()
