
"""Checkpoint, prediction, and reporting helpers for OSM + KNN."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch

from config import CLASS_NAMES
from config.experiments import OSM
from data.dataloader import SpiralDataset
from utils.io import sha256_file, write_json
from utils.metric_learning import knn_predict
from utils.metrics import classification_metrics
from utils.osm import OSMEmbeddingModel
from utils.osm_reporting import write_participant_reports
from utils.representation_pipeline import load_baseline


OSM_FORMAT_VERSION = "osm-knn-v1"

OSM_FIDELITY_NOTE = (
    "The per-example loss follows the One-Sided Margin Loss equation "
    "on thesis page 56. Mean reduction, the frozen backbone, projection, "
    "optimizer, margins and KNN settings are experiment choices."
)


def config_digest(config: dict, source: dict) -> str:
    payload = {
        "config": config,
        "baseline_sha256": source["sha256"],
        "manifest_sha256": source["fold_manifest_sha256"],
        "format_version": OSM_FORMAT_VERSION,
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()[:12]


def osm_knn_predict(
    queries: torch.Tensor,
    bank: torch.Tensor,
    targets: torch.Tensor,
    *,
    k: int = OSM.knn_k,
    distance: str = OSM.distance,
    weighting: str = OSM.knn_weighting,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return KNN predictions and vote fractions, assigning ties to Unknown."""

    if not all(
        isinstance(value, torch.Tensor)
        for value in (queries, bank, targets)
    ):
        raise TypeError("queries, bank and targets must be tensors")

    if not queries.is_floating_point() or not bank.is_floating_point():
        raise TypeError("queries and bank must be floating-point tensors")

    if queries.device != bank.device:
        raise ValueError("queries and bank must be on the same device")

    if targets.device != bank.device:
        raise ValueError("targets and bank must be on the same device")

    return knn_predict(
        queries,
        bank,
        targets,
        k=k,
        distance=distance,
        weighting=weighting,
    )


def assert_no_participant_overlap(features, checkpoint: dict) -> None:
    training_ids = checkpoint.get("training_participant_ids")

    if not isinstance(training_ids, (list, tuple)) or not training_ids:
        raise ValueError(
            "Checkpoint is missing its training participant IDs"
        )

    training = set(training_ids)

    evaluation = {
        row["participant_id"]
        for row in features.rows
    }

    overlap = sorted(evaluation & training)

    if overlap:
        raise ValueError(
            "Evaluation participants overlap the OSM training fold: "
            + ", ".join(overlap[:5])
        )


@torch.no_grad()
def predict_osm_stage(
    model: OSMEmbeddingModel,
    features,
    checkpoint: dict,
    device: torch.device,
) -> list[dict]:

    if not features.rows:
        return []

    assert_no_participant_overlap(features, checkpoint)

    model.eval()

    embeddings, raw_scores = model(features.features.to(device))

    bank = checkpoint["training_bank"]

    predicted, votes = osm_knn_predict(
        embeddings,
        bank["embeddings"].to(device),
        bank["targets"].to(device),
        k=int(checkpoint["config"]["knn_k"]),
        distance=checkpoint["config"]["distance"],
        weighting=checkpoint["config"]["knn_weighting"],
    )

    # Lower raw OSM scores indicate the preferred class.
    # This prediction is diagnostic; KNN remains the final classifier.
    score_predictions = raw_scores.argmin(dim=1)

    rows = []

    for i, source_row in enumerate(features.rows):
        row = {
            **source_row,
            "true_label": CLASS_NAMES[int(features.targets[i])],
            "predicted_label": CLASS_NAMES[int(predicted[i])],
            "osm_score_head_prediction": CLASS_NAMES[int(score_predictions[i])],
        }

        for class_index, class_name in enumerate(CLASS_NAMES):
            row[f"osm_raw_score_{class_name}"] = float(
                raw_scores[i, class_index]
            )

            row[f"knn_vote_{class_name}"] = float(
                votes[i, class_index]
            )

        rows.append(row)

    return rows


def _metrics_for_rows(
    rows: list[dict],
    prediction_key: str,
) -> dict | None:

    if not rows:
        return None

    targets = [
        CLASS_NAMES.index(row["true_label"])
        for row in rows
    ]

    predictions = [
        CLASS_NAMES.index(row[prediction_key])
        for row in rows
    ]

    return classification_metrics(
        targets,
        predictions,
        CLASS_NAMES,
    )


def write_osm_predictions(
    output_dir: Path,
    rows: list[dict],
    checkpoint: dict,
    *,
    split: str,
) -> dict:

    if split not in {"val", "test"}:
        raise ValueError("split must be 'val' or 'test'")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    common = {
        "fold_id": checkpoint["source_baseline"]["fold_id"],
        "split": split,
        "method": "OSM_embedding_plus_KNN",
        "epoch": checkpoint["epoch"],
        "manifest_sha256": checkpoint["source_baseline"]["fold_manifest_sha256"],
        "baseline_sha256": checkpoint["source_baseline"]["sha256"],
        "config_digest": checkpoint["config_digest"],
        "stage_checkpoint_sha256": checkpoint.get(
            "stage_checkpoint_sha256", ""
        ),
    }

    prediction_path = output_dir / f"{split}_predictions.csv"

    if rows:
        records = [
            {**common, **row}
            for row in rows
        ]

        fields = list(records[0])

    else:
        fields = [
            *common.keys(),
            "drawing_id",
            "participant_id",
            "true_label",
            "predicted_label",
            "osm_score_head_prediction",
            *[
                f"osm_raw_score_{name}"
                for name in CLASS_NAMES
            ],
            *[
                f"knn_vote_{name}"
                for name in CLASS_NAMES
            ],
        ]

        records = []

    with prediction_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as stream:

        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(records)

    report = {
        **common,

        "status": "ok" if rows else f"empty_{split}",

        "sample_count": len(rows),

        "knn_metrics": _metrics_for_rows(
            rows,
            "predicted_label",
        ),

        **write_participant_reports(
            output_dir,
            split,
            rows,
        ),

        "osm_score_head_diagnostic_metrics": _metrics_for_rows(
            rows,
            "osm_score_head_prediction",
        ),

        "config": checkpoint["config"],

        "source_baseline": checkpoint["source_baseline"],

        "training_diagnostics": checkpoint["training_diagnostics"],

        "selection_policy": (
            "fixed_epoch_budget_final_checkpoint_"
            "no_validation_based_epoch_selection"
        ),

        "test_partition_loaded_or_evaluated": split == "test",

        "fidelity_note": checkpoint.get(
            "fidelity_note",
            OSM_FIDELITY_NOTE,
        ),
    }

    write_json(
        output_dir / f"{split}_report.json",
        report,
    )

    return report


def load_osm_stage(
    checkpoint_path: Path,
    manifest: Path,
    root: Path,
    device: torch.device,
    baseline_path: Path | None = None,
):
    """Restore OSM model and its exact frozen baseline/training-only KNN bank."""

    checkpoint_path = Path(checkpoint_path)
    manifest = Path(manifest)
    root = Path(root)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("format_version") != OSM_FORMAT_VERSION:
        raise ValueError("Unsupported OSM checkpoint format")

    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("OSM checkpoint class mapping differs from this project")

    if checkpoint.get("config", {}).get("branch") != "osm_knn":
        raise ValueError("Checkpoint is not an OSM + KNN experiment")

    source = checkpoint["source_baseline"]

    if sha256_file(manifest) != source["fold_manifest_sha256"]:
        raise ValueError("OSM checkpoint/manifest hash mismatch")

    if baseline_path is None:
        baseline_path = Path(source["path"])
    else:
        baseline_path = Path(baseline_path)

    if sha256_file(baseline_path) != source["sha256"]:
        raise ValueError("Source baseline checkpoint hash mismatch")

    backbone, restored_source = load_baseline(
        baseline_path,
        manifest,
        device,
        fold_id=source["fold_id"],
    )

    if restored_source["preprocessing"] != source["preprocessing"]:
        raise ValueError("OSM/source baseline preprocessing mismatch")

    if (
        source.get("baseline_recipe") is not None
        and source["baseline_recipe"]
        != restored_source.get("baseline_recipe")
    ):
        raise ValueError("OSM/source baseline recipe mismatch")

    source["baseline_recipe"] = restored_source.get("baseline_recipe")

    # Rebuild the training metadata without loading training images.
    training = SpiralDataset(
        manifest_path=manifest,
        root=root,
        fold_id=source["fold_id"],
        split="train",
        image_size=source["image_size"],
        label_source="consensus",
        verify_files=False,
    )

    training.rows.sort(
        key=lambda row: row["drawing_id"]
    )

    drawing_ids = [
        row["drawing_id"]
        for row in training.rows
    ]

    participant_ids = sorted({
        row["participant_id"]
        for row in training.rows
    })

    expected_targets = torch.tensor(
        [
            CLASS_NAMES.index(row["_label_name"])
            for row in training.rows
        ],
        dtype=torch.long,
    )

    if checkpoint.get("training_drawing_ids") != drawing_ids:
        raise ValueError(
            "OSM training-only bank drawing membership differs from the manifest"
        )

    if checkpoint.get("training_participant_ids") != participant_ids:
        raise ValueError(
            "OSM training-only bank participant membership differs from the manifest"
        )

    if checkpoint.get("config_digest") != config_digest(
        checkpoint["config"],
        source,
    ):
        raise ValueError("OSM configuration/source digest mismatch")

    bank = checkpoint["training_bank"]

    if not isinstance(bank, dict):
        raise ValueError("Invalid OSM training bank")

    bank_embeddings = bank.get("embeddings")
    bank_targets = bank.get("targets")

    expected_shape = (
        len(drawing_ids),
        int(checkpoint["config"]["embedding_dim"]),
    )

    if (
        not isinstance(bank_embeddings, torch.Tensor)
        or not isinstance(bank_targets, torch.Tensor)
        or not bank_embeddings.is_floating_point()
        or bank_targets.dtype != torch.long
        or bank["drawing_ids"] != drawing_ids
        or bank["participant_ids"] != [
            row["participant_id"]
            for row in training.rows
        ]
        or not torch.equal(bank_targets, expected_targets)
        or tuple(bank_embeddings.shape) != expected_shape
        or not torch.isfinite(bank_embeddings).all()
    ):
        raise ValueError(
            "OSM KNN bank is not the exact training-only bank for this fold"
        )

    config = checkpoint["config"]

    model = OSMEmbeddingModel(
        input_dim=int(source["feature_dim"]),
        embedding_dim=int(config["embedding_dim"]),
        num_classes=len(CLASS_NAMES),
        normalize=bool(config["normalize"]),
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()
    backbone.eval()

    checkpoint["stage_checkpoint_sha256"] = sha256_file(
        checkpoint_path
    )

    return backbone, model, checkpoint
