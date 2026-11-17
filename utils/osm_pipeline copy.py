"""Training/evaluation helpers for the independent OSM + KNN branch."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from config import CLASS_NAMES
from data.dataloader import SpiralDataset
from model.osm import OSMEmbeddingModel
from utils.io import sha256_file, write_json
from utils.metrics import classification_metrics
from utils.representation_pipeline import extract_features, load_baseline

OSM_FORMAT_VERSION = "osm-knn-v1"

OSM_FIDELITY_NOTE = (
    "OSM equation follows the thesis PDF p. 78 (printed p. 56). The workflow "
    "uses the thesis-described focal WideResNet feature extractor and 64-D "
    "feature space, followed by a linear raw-score head and training-only KNN. "
    "The thesis does not specify the exact OSM score-head architecture or "
    "numeric OSM/KNN hyperparameters; the linear score head and CLI defaults "
    "are explicit project implementation choices, not recovered thesis settings."
)


def config_digest(config: dict, source: dict) -> str:
    payload = {
        "config": config,
        "baseline_sha256": source["sha256"],
        "manifest_sha256": source["fold_manifest_sha256"],
        "format_version": OSM_FORMAT_VERSION,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _estimated_tensor_bytes(value) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_estimated_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_estimated_tensor_bytes(item) for item in value)
    return 0


def atomic_checkpoint(path: Path, payload: dict) -> None:
    """Write a checkpoint atomically and preserve the previous valid file on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    required = int(_estimated_tensor_bytes(payload) * 1.05) + 1024 ** 2
    available = shutil.disk_usage(path.parent).free
    if available < required:
        raise RuntimeError(
            f"Insufficient local disk space for checkpoint {path}: "
            f"available={available / 1e9:.2f} GB, estimated_need={required / 1e9:.2f} GB. "
            "Keep the previous checkpoint, free local disk space, and resume."
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def osm_knn_predict(
    queries: torch.Tensor,
    bank: torch.Tensor,
    targets: torch.Tensor,
    *,
    k: int = 3,
    distance: str = "l2",
    weighting: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic three-class KNN; vote ties map to the project's Unknown class."""
    if queries.ndim != 2 or bank.ndim != 2 or queries.shape[1] != bank.shape[1]:
        raise ValueError("queries and bank must be matrices with matching feature dimensions")
    if not queries.is_floating_point() or not bank.is_floating_point():
        raise TypeError("queries and bank must be floating-point tensors")
    if queries.dtype != bank.dtype:
        raise TypeError("queries and bank must use the same floating-point dtype")
    if queries.shape[1] == 0:
        raise ValueError("KNN embedding dimension must be positive")
    if queries.device != bank.device:
        raise ValueError("queries and bank must be on the same device")
    if not torch.isfinite(queries).all() or not torch.isfinite(bank).all():
        raise ValueError("KNN inputs must be finite")
    if bank.shape[0] == 0:
        raise ValueError("KNN bank cannot be empty")
    if not isinstance(targets, torch.Tensor):
        raise TypeError("targets must be a torch.Tensor")
    if targets.shape != (len(bank),) or targets.dtype != torch.long:
        raise ValueError("targets must be int64 with one label per bank row")
    if targets.device != bank.device:
        raise ValueError("targets and bank must be on the same device")
    if ((targets < 0) | (targets >= len(CLASS_NAMES))).any():
        raise ValueError("KNN targets must use the project's Control/Parkinson/Unknown map")
    if type(k) is not int or not 1 <= k <= len(bank):
        raise ValueError("k must be between 1 and the training-bank size")
    if distance not in {"l1", "l2"}:
        raise ValueError("distance must be 'l1' or 'l2'")
    if weighting not in {"uniform", "distance"}:
        raise ValueError("weighting must be 'uniform' or 'distance'")

    distances = torch.linalg.vector_norm(
        queries[:, None, :] - bank[None, :, :],
        ord=1 if distance == "l1" else 2,
        dim=2,
    )
    indices = distances.argsort(dim=1, stable=True)[:, :k]
    nearest = distances.gather(1, indices)
    neighbor_labels = targets[indices]

    weights = torch.ones_like(nearest)
    if weighting == "distance":
        zero = nearest == 0
        inverse = nearest.clamp_min(torch.finfo(nearest.dtype).eps).reciprocal()
        # If any selected neighbor is exactly identical, only exact matches vote.
        weights = torch.where(zero.any(dim=1, keepdim=True), zero.to(inverse.dtype), inverse)

    votes = torch.zeros(
        len(queries), len(CLASS_NAMES), device=queries.device, dtype=queries.dtype
    )
    votes.scatter_add_(1, neighbor_labels, weights)
    votes = votes / votes.sum(dim=1, keepdim=True)

    maximum = votes.max(dim=1, keepdim=True).values
    ties = torch.isclose(votes, maximum, rtol=1e-6, atol=1e-8).sum(dim=1) > 1
    predicted = votes.argmax(dim=1)
    predicted[ties] = CLASS_NAMES.index("unknown")
    return predicted, votes


def assert_no_participant_overlap(features, checkpoint: dict) -> None:
    training = set(checkpoint.get("training_participant_ids", []))
    overlap = sorted({row["participant_id"] for row in features.rows} & training)
    if overlap:
        raise ValueError(
            "Evaluation participants overlap the OSM training fold: "
            + ", ".join(overlap[:5])
        )


@torch.no_grad()
def predict_osm_stage(model: OSMEmbeddingModel, features, checkpoint: dict,
                      device: torch.device) -> list[dict]:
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
    score_predictions = raw_scores.argmin(dim=1)

    rows = []
    for i, source_row in enumerate(features.rows):
        row = {
            **source_row,
            "true_label": CLASS_NAMES[int(features.targets[i])],
            "predicted_label": CLASS_NAMES[int(predicted[i])],
            # Diagnostic only: the thesis comparison is OSM-trained embedding + KNN.
            "osm_score_head_prediction": CLASS_NAMES[int(score_predictions[i])],
        }
        for class_index, class_name in enumerate(CLASS_NAMES):
            row[f"osm_raw_score_{class_name}"] = float(raw_scores[i, class_index])
            row[f"knn_vote_{class_name}"] = float(votes[i, class_index])
        rows.append(row)
    return rows


def _metrics_for_rows(rows: list[dict], prediction_key: str) -> dict | None:
    if not rows:
        return None
    targets = [CLASS_NAMES.index(row["true_label"]) for row in rows]
    predictions = [CLASS_NAMES.index(row[prediction_key]) for row in rows]
    return classification_metrics(targets, predictions, CLASS_NAMES)


def write_osm_predictions(
    output_dir: Path,
    rows: list[dict],
    checkpoint: dict,
    *,
    split: str,
) -> dict:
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
        "stage_checkpoint_sha256": checkpoint.get("stage_checkpoint_sha256", ""),
    }
    prediction_path = output_dir / f"{split}_predictions.csv"
    if rows:
        records = [{**common, **row} for row in rows]
        fields = list(records[0])
    else:
        fields = [
            *common.keys(), "drawing_id", "participant_id", "true_label",
            "predicted_label", "osm_score_head_prediction",
            *[f"osm_raw_score_{name}" for name in CLASS_NAMES],
            *[f"knn_vote_{name}" for name in CLASS_NAMES],
        ]
        records = []
    with prediction_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    report = {
        **common,
        "status": "ok" if rows else "empty_validation",
        "sample_count": len(rows),
        "knn_metrics": _metrics_for_rows(rows, "predicted_label"),
        "osm_score_head_diagnostic_metrics": _metrics_for_rows(
            rows, "osm_score_head_prediction"
        ),
        "config": checkpoint["config"],
        "source_baseline": checkpoint["source_baseline"],
        "training_diagnostics": checkpoint["training_diagnostics"],
        "selection_policy": "fixed_epoch_budget_final_checkpoint_no_validation_based_epoch_selection",
        "test_partition_loaded_or_evaluated": split == "test",
        "fidelity_note": checkpoint.get("fidelity_note", OSM_FIDELITY_NOTE),
    }
    write_json(output_dir / f"{split}_report.json", report)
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
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if checkpoint.get("format_version") != OSM_FORMAT_VERSION:
        raise ValueError("Unsupported OSM checkpoint format")
    if checkpoint.get("class_names") != list(CLASS_NAMES):
        raise ValueError("OSM checkpoint class mapping differs from this project")
    if checkpoint.get("config", {}).get("branch") != "osm_knn":
        raise ValueError("Checkpoint is not an OSM + KNN experiment")
    source = checkpoint["source_baseline"]
    if sha256_file(manifest) != source["fold_manifest_sha256"]:
        raise ValueError("OSM checkpoint/manifest hash mismatch")

    baseline_path = Path(baseline_path or source["path"])
    if sha256_file(baseline_path) != source["sha256"]:
        raise ValueError("Source baseline checkpoint hash mismatch")
    backbone, restored_source = load_baseline(
        baseline_path, manifest, device, fold_id=source["fold_id"]
    )
    if restored_source["preprocessing"] != source["preprocessing"]:
        raise ValueError("OSM/source baseline preprocessing mismatch")

    # Re-derive training membership from the same manifest without opening images.
    training = SpiralDataset(
        manifest_path=manifest,
        root=root,
        fold_id=source["fold_id"],
        split="train",
        image_size=source["image_size"],
        label_source="consensus",
        verify_files=False,
    )
    training.rows.sort(key=lambda row: row["drawing_id"])
    drawing_ids = [row["drawing_id"] for row in training.rows]
    participant_ids = sorted({row["participant_id"] for row in training.rows})
    expected_targets = torch.tensor(
        [CLASS_NAMES.index(row["expert_label"]) for row in training.rows],
        dtype=torch.long,
    )
    if checkpoint.get("training_drawing_ids") != drawing_ids:
        raise ValueError("OSM training drawing membership differs from the manifest")
    if checkpoint.get("training_participant_ids") != participant_ids:
        raise ValueError("OSM training participant membership differs from the manifest")
    if checkpoint.get("config_digest") != config_digest(checkpoint["config"], source):
        raise ValueError("OSM configuration/source digest mismatch")

    bank = checkpoint["training_bank"]
    expected_shape = (len(drawing_ids), int(checkpoint["config"]["embedding_dim"]))
    if (
        not isinstance(bank.get("embeddings"), torch.Tensor)
        or not isinstance(bank.get("targets"), torch.Tensor)
        or bank["targets"].dtype != torch.long
        or bank["drawing_ids"] != drawing_ids
        or bank["participant_ids"] != [row["participant_id"] for row in training.rows]
        or not torch.equal(bank["targets"], expected_targets)
        or tuple(bank["embeddings"].shape) != expected_shape
        or not torch.isfinite(bank["embeddings"]).all()
    ):
        raise ValueError("OSM KNN bank is not the exact training-only bank for this fold")

    config = checkpoint["config"]
    model = OSMEmbeddingModel(
        input_dim=int(source["feature_dim"]),
        embedding_dim=int(config["embedding_dim"]),
        num_classes=len(CLASS_NAMES),
        normalize=bool(config["normalize"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    backbone.eval()
    checkpoint["stage_checkpoint_sha256"] = sha256_file(checkpoint_path)
    return backbone, model, checkpoint
