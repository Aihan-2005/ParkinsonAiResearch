"""Fold-safe pooled OOF reporting for the independent OSM + KNN branch.

Only validation rows are read. The held-out test role is never loaded here.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from config import CLASS_NAMES
from data.dataloader import SpiralDataset
from utils.io import sha256_file, write_json
from utils.metrics import classification_metrics
from utils.rbf_participant import aggregate_expert_reference
from utils.baseline_checkpoints import assert_comparable_baseline_recipes


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv_atomic(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
    temporary.replace(path)


def participant_reports(rows: list[dict]) -> tuple[list[dict], dict | None, dict | None]:
    """Apply the thesis voting rule to KNN predictions and separately to expert labels.

    Expert participant references are derived from drawing labels, not independently
    assigned diagnoses. Clinical labels are evaluated separately; missing/conflicting
    clinical references are excluded and Unknown predictions count as errors.
    """
    predictions, metrics = aggregate_expert_reference(rows, expert_label_key="true_label")
    if not predictions:
        return [], None, None
    valid = [row for row in predictions if row["true_clinical_label"] in {"control", "parkinson"}]
    clinical = None
    if valid:
        clinical = classification_metrics(
            [CLASS_NAMES.index(row["true_clinical_label"]) for row in valid],
            [CLASS_NAMES.index(row["predicted_label"]) for row in valid], CLASS_NAMES,
        )
        clinical.update(sample_unit="participants", reference="clinical_diagnosis_unknown_predictions_count_as_errors",
                        excluded_participants=len(predictions)-len(valid))
    return predictions, metrics, clinical


PARTICIPANT_FIELDS = ["participant_id", "num_images", "control_votes", "parkinson_votes",
                      "unknown_votes", "true_clinical_label", "predicted_label", "decision_reason",
                      "true_expert_label_derived"]


def write_participant_reports(output_dir: Path, stem: str, rows: list[dict]) -> dict:
    participants, expert, clinical = participant_reports(rows)
    _write_csv_atomic(Path(output_dir) / f"{stem}_participant_predictions.csv", participants, PARTICIPANT_FIELDS)
    return {"participant_count": len(participants), "participant_expert_metrics": expert,
            "participant_clinical_metrics": clinical,
            "participant_voting_rule": "all Parkinson => Parkinson; at least half Control => Control; otherwise Unknown"}


def _expected_validation_rows(
    *, manifest: Path, root: Path, fold_id: int, image_size: int
) -> dict[str, tuple[str, str, str]]:
    """Return drawing_id -> (participant_id, expert_label, clinical_label) without opening images."""
    dataset = SpiralDataset(
        manifest_path=manifest,
        root=root,
        fold_id=fold_id,
        split="val",
        image_size=image_size,
        label_source="consensus",
        allow_empty=True,
        verify_files=False,
    )
    dataset.rows.sort(key=lambda row: row["drawing_id"])
    return {
        row["drawing_id"]: (row["participant_id"], row["_label_name"],
                            str(row.get("clinical_label_recorded") or row["cohort"]).strip().casefold())
        for row in dataset.rows
    }


def aggregate_osm_oof(
    runs_dir: Path,
    *,
    manifest: Path,
    root: Path,
    fold_start: int = 1,
    fold_end: int = 25,
    output_dir: Path | None = None,
) -> dict:
    """Validate per-fold OSM validation files and write pooled image- and participant-level OOF.

    ``runs_dir`` is the experiment folder containing ``fold01``, ``fold02``, ...
    Each fold must have a completed ``val_predictions.csv`` and ``val_report.json``.
    Exact validation drawing membership is re-derived from the fold manifest.
    """
    runs_dir = Path(runs_dir)
    manifest = Path(manifest)
    root = Path(root)
    output_dir = Path(output_dir) if output_dir is not None else runs_dir / "oof_reports"
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root not found: {root}")
    if not 1 <= fold_start <= fold_end <= 25:
        raise ValueError("Requested fold range must be within 1..25")

    manifest_hash = sha256_file(manifest)
    pooled: list[dict[str, str]] = []
    fold_summaries: list[dict] = []
    seen_drawings: set[str] = set()
    expected_total = 0
    participant_fold = {}
    recipes = {}
    run_signature = None

    for fold_id in range(fold_start, fold_end + 1):
        fold_dir = runs_dir / f"fold{fold_id:02d}"
        prediction_path = fold_dir / "val_predictions.csv"
        report_path = fold_dir / "val_report.json"
        if not prediction_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(
                f"Fold {fold_id:02d} is incomplete: expected {prediction_path.name} and {report_path.name}"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("fold_id") != fold_id or report.get("split") != "val":
            raise ValueError(f"Fold {fold_id:02d} report metadata does not identify validation for that fold")
        if report.get("manifest_sha256") != manifest_hash:
            raise ValueError(f"Fold {fold_id:02d} report belongs to a different manifest")
        source = report.get("source_baseline") or {}
        if source.get("sha256") != report.get("baseline_sha256"):
            raise ValueError(f"Fold {fold_id:02d} baseline hash differs between report and source metadata")
        recipes[fold_id] = source.get("baseline_recipe")
        signature = (report.get("config"), report.get("epoch"))
        if run_signature is None:
            run_signature = signature
        elif signature != run_signature:
            raise ValueError("OSM configuration or completed epoch differs across folds")
        image_size = int(source.get("image_size", 224))
        expected = _expected_validation_rows(
            manifest=manifest, root=root, fold_id=fold_id, image_size=image_size
        )
        expected_total += len(expected)
        rows = _read_csv(prediction_path)
        actual_ids = [row.get("drawing_id", "") for row in rows]
        if len(actual_ids) != len(set(actual_ids)):
            raise ValueError(f"Fold {fold_id:02d} contains duplicate validation drawing IDs")
        if set(actual_ids) != set(expected):
            missing = sorted(set(expected) - set(actual_ids))
            extra = sorted(set(actual_ids) - set(expected))
            raise ValueError(
                f"Fold {fold_id:02d} OOF coverage mismatch; missing={missing[:5]}, extra={extra[:5]}"
            )
        if int(report.get("sample_count", -1)) != len(expected):
            raise ValueError(f"Fold {fold_id:02d} report sample_count differs from manifest coverage")

        for row in rows:
            drawing_id = row["drawing_id"]
            if drawing_id in seen_drawings:
                raise ValueError(f"Validation drawing {drawing_id!r} appears in more than one requested fold")
            seen_drawings.add(drawing_id)
            expected_participant, expected_label, expected_clinical = expected[drawing_id]
            previous_fold = participant_fold.setdefault(expected_participant, fold_id)
            if previous_fold != fold_id:
                raise ValueError(f"Participant {expected_participant!r} occurs in multiple validation folds")
            if row.get("participant_id") != expected_participant:
                raise ValueError(f"Participant mismatch for validation drawing {drawing_id}")
            if row.get("clinical_label") != expected_clinical:
                raise ValueError(f"Clinical-label mismatch for validation drawing {drawing_id}")
            if row.get("true_label") != expected_label:
                raise ValueError(f"Expert-label mismatch for validation drawing {drawing_id}")
            if row.get("fold_id") != str(fold_id) or row.get("split") != "val":
                raise ValueError(f"Prediction provenance mismatch for validation drawing {drawing_id}")
            if row.get("manifest_sha256") != manifest_hash:
                raise ValueError(f"Prediction manifest hash mismatch for validation drawing {drawing_id}")
            if row.get("baseline_sha256") != report.get("baseline_sha256"):
                raise ValueError(f"Prediction baseline hash mismatch for validation drawing {drawing_id}")
            if row.get("config_digest") != report.get("config_digest"):
                raise ValueError(f"Prediction config digest mismatch for validation drawing {drawing_id}")
            if row.get("stage_checkpoint_sha256") != report.get("stage_checkpoint_sha256"):
                raise ValueError(f"Prediction checkpoint hash mismatch for validation drawing {drawing_id}")
            if row.get("predicted_label") not in CLASS_NAMES:
                raise ValueError(f"Invalid OSM+KNN prediction for validation drawing {drawing_id}")
            if row.get("osm_score_head_prediction") not in CLASS_NAMES:
                raise ValueError(f"Invalid OSM score-head diagnostic for validation drawing {drawing_id}")
            vote_values = []
            for class_name in CLASS_NAMES:
                value = float(row[f"knn_vote_{class_name}"])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid KNN vote for validation drawing {drawing_id}")
                vote_values.append(value)
            if not math.isclose(sum(vote_values), 1.0, rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError(f"KNN vote fractions do not sum to one for validation drawing {drawing_id}")
            for class_name in CLASS_NAMES:
                raw_score = float(row[f"osm_raw_score_{class_name}"])
                if not math.isfinite(raw_score):
                    raise ValueError(f"Non-finite OSM raw score for validation drawing {drawing_id}")
            pooled.append(dict(row))

        metrics = report.get("knn_metrics") or {}
        per_class = metrics.get("per_class") or {}
        pd = per_class.get("parkinson") or {}
        fold_summaries.append({
            "fold_id": fold_id,
            "validation_samples": len(expected),
            "status": report.get("status", "unknown"),
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "parkinson_precision": pd.get("precision"),
            "parkinson_recall": pd.get("recall"),
            "parkinson_f1": pd.get("f1"),
            "baseline_sha256": report.get("baseline_sha256"),
            "stage_checkpoint_sha256": report.get("stage_checkpoint_sha256"),
            "config_digest": report.get("config_digest"),
        })

    assert_comparable_baseline_recipes(recipes)
    pooled.sort(key=lambda row: (int(row["fold_id"]), row["drawing_id"]))
    if pooled:
        targets = [CLASS_NAMES.index(row["true_label"]) for row in pooled]
        predictions = [CLASS_NAMES.index(row["predicted_label"]) for row in pooled]
        pooled_metrics = classification_metrics(targets, predictions, CLASS_NAMES)
        pd_metrics = pooled_metrics["per_class"]["parkinson"]
    else:
        pooled_metrics = None
        pd_metrics = {}

    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(pooled[0]) if pooled else [
        "fold_id", "split", "method", "epoch", "manifest_sha256", "baseline_sha256",
        "config_digest", "stage_checkpoint_sha256", "drawing_id", "participant_id",
        "image_name", "image_path", "clinical_label", "true_label", "predicted_label",
        "osm_score_head_prediction",
        *[f"osm_raw_score_{name}" for name in CLASS_NAMES],
        *[f"knn_vote_{name}" for name in CLASS_NAMES],
    ]
    _write_csv_atomic(output_dir / "oof_predictions.csv", pooled, fields)
    _write_csv_atomic(
        output_dir / "fold_summary.csv",
        fold_summaries,
        [
            "fold_id", "validation_samples", "status", "accuracy", "macro_f1",
            "parkinson_precision", "parkinson_recall", "parkinson_f1",
            "baseline_sha256", "stage_checkpoint_sha256", "config_digest",
        ],
    )

    complete_schedule = fold_start == 1 and fold_end == 25
    result = {
        "method": "OSM_embedding_plus_KNN",
        "fold_start": fold_start,
        "fold_end": fold_end,
        "folds_requested": list(range(fold_start, fold_end + 1)),
        "folds_with_reports": len(fold_summaries),
        "expected_validation_images_from_manifest": expected_total,
        "oof_validation_images": len(pooled),
        "complete_development_schedule": complete_schedule,
        "manifest_sha256": manifest_hash,
        "image_expert_metrics": pooled_metrics,
        **write_participant_reports(output_dir, "oof", pooled),
        "parkinson_precision": pd_metrics.get("precision"),
        "parkinson_recall": pd_metrics.get("recall"),
        "parkinson_f1": pd_metrics.get("f1"),
        "fold_metrics": fold_summaries,
        "selection_policy": "fixed_epoch_budget_final_checkpoint_no_validation_based_epoch_selection",
        "test_partition_loaded_or_evaluated": False,
        "interpretation": (
            "Development OOF validation summary only. It is not an independent held-out test estimate."
        ),
    }
    write_json(output_dir / "oof_report.json", result)
    return result
