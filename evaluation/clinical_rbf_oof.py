

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from config import ROOT_DIR


def _safe_ratio(numerator: int, denominator: int):
    return numerator / denominator if denominator else None


def _auc(targets: np.ndarray, scores: np.ndarray):
    positive = scores[targets == 1]
    negative = scores[targets == 0]
    if len(positive) == 0 or len(negative) == 0:
        return None
    comparisons = positive[:, None] - negative[None, :]
    return float(((comparisons > 0).sum() + 0.5 * (comparisons == 0).sum())
                 / comparisons.size)


def _metrics(targets, predictions, scores) -> dict:
    y = np.asarray(targets, dtype=np.int64)
    p = np.asarray(predictions, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if not (y.shape == p.shape == s.shape) or y.ndim != 1:
        raise ValueError("Metric arrays must be equal-length vectors")
    if len(y) == 0:
        raise ValueError("Cannot evaluate an empty set")
    if not set(np.unique(y)).issubset({0, 1}) or not set(np.unique(p)).issubset({0, 1}):
        raise ValueError("Clinical targets and predictions must be binary")

    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    tp = int(((y == 1) & (p == 1)).sum())
    sensitivity = _safe_ratio(tp, tp + fn)
    specificity = _safe_ratio(tn, tn + fp)
    precision = _safe_ratio(tp, tp + fp)
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if precision is not None and sensitivity is not None
        and (precision + sensitivity) > 0 else
        (0.0 if precision == 0 or sensitivity == 0 else None)
    )
    balanced = (
        (sensitivity + specificity) / 2
        if sensitivity is not None and specificity is not None else None
    )
    return {
        "n": int(len(y)),
        "control_n": int((y == 0).sum()),
        "parkinson_n": int((y == 1).sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": _safe_ratio(tn + tp, len(y)),
        "sensitivity_parkinson": sensitivity,
        "specificity_control": specificity,
        "precision_parkinson": precision,
        "f1_parkinson": f1,
        "balanced_accuracy": balanced,
        "roc_auc": _auc(y, s),
    }


def _bootstrap_ci(targets, predictions, scores, *, repeats=2000, seed=42):
    y = np.asarray(targets, dtype=np.int64)
    p = np.asarray(predictions, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    rng = np.random.default_rng(seed)
    names = [
        "accuracy", "sensitivity_parkinson", "specificity_control",
        "balanced_accuracy", "roc_auc",
    ]
    values = {name: [] for name in names}
    for _ in range(repeats):
        indices = rng.integers(0, len(y), size=len(y))
        sample = _metrics(y[indices], p[indices], s[indices])
        for name in names:
            value = sample[name]
            if value is not None and math.isfinite(value):
                values[name].append(value)
    result = {}
    for name, items in values.items():
        result[name] = {
            "lower_95": float(np.quantile(items, 0.025)) if items else None,
            "upper_95": float(np.quantile(items, 0.975)) if items else None,
            "valid_bootstrap_replicates": len(items),
        }
    return result


def _read_validation_files(input_root: Path):
    paths = sorted(input_root.glob("fold*/val_distances.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No fold*/val_distances.csv files found under {input_root}"
        )

    all_rows = []
    seen_drawings = set()
    participant_fold = {}
    excluded_unknown = 0
    folds = set()

    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            fold = int(row["fold_id"])
            folds.add(fold)
            drawing_id = row["drawing_id"]
            participant_id = row["participant_id"]
            if drawing_id in seen_drawings:
                raise ValueError(f"Duplicate OOF drawing_id: {drawing_id}")
            seen_drawings.add(drawing_id)

            previous_fold = participant_fold.setdefault(participant_id, fold)
            if previous_fold != fold:
                raise ValueError(
                    f"Participant {participant_id} appears in validation folds "
                    f"{previous_fold} and {fold}; participant-level OOF is invalid."
                )

            label = str(row["clinical_label"]).strip().casefold()
            if label not in {"control", "parkinson"}:
                excluded_unknown += 1
                continue

            dc = float(row["distance_control"])
            dp = float(row["distance_parkinson"])
            if not math.isfinite(dc) or not math.isfinite(dp) or dc < 0 or dp < 0:
                raise ValueError(f"Invalid distances for drawing {drawing_id}")

            all_rows.append({
                "fold_id": fold,
                "drawing_id": drawing_id,
                "participant_id": participant_id,
                "clinical_label": label,
                "target": 0 if label == "control" else 1,
                "distance_control": dc,
                "distance_parkinson": dp,
                "score_parkinson": dc - dp,
            })

    if not all_rows:
        raise ValueError("No rows with valid clinical Control/Parkinson labels")
    return all_rows, sorted(folds), excluded_unknown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root", type=Path,
        default=ROOT_DIR / "outputs" / "deep_rbf_clinical",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--require-complete", action="store_true",
        help="Require validation output from all folds 1..25 except empty fold 22.",
    )
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    args = parser.parse_args()

    if args.bootstrap_repeats < 100:
        parser.error("bootstrap-repeats must be at least 100")

    rows, folds, excluded_unknown = _read_validation_files(args.input_root)
    expected_folds = set(range(1, 26)) - {22}
    if args.require_complete and set(folds) != expected_folds:
        missing = sorted(expected_folds - set(folds))
        extra = sorted(set(folds) - expected_folds)
        raise ValueError(
            f"Incomplete OOF fold set. Missing={missing}; unexpected={extra}"
        )

    image_targets = [row["target"] for row in rows]
    image_predictions = [
        1 if row["distance_parkinson"] < row["distance_control"] else 0
        for row in rows
    ]
    image_scores = [row["score_parkinson"] for row in rows]
    image_metrics = _metrics(image_targets, image_predictions, image_scores)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["participant_id"]].append(row)

    participant_rows = []
    for participant_id, participant_images in sorted(grouped.items()):
        labels = {row["clinical_label"] for row in participant_images}
        if len(labels) != 1:
            raise ValueError(
                f"Clinical label changes within participant {participant_id}: {labels}"
            )
        dc = float(np.mean([row["distance_control"] for row in participant_images]))
        dp = float(np.mean([row["distance_parkinson"] for row in participant_images]))
        label = next(iter(labels))
        participant_rows.append({
            "participant_id": participant_id,
            "num_images": len(participant_images),
            "clinical_label": label,
            "distance_control_mean": dc,
            "distance_parkinson_mean": dp,
            "score_parkinson": dc - dp,
            "predicted_label": "parkinson" if dp < dc else "control",
        })

    participant_targets = [
        0 if row["clinical_label"] == "control" else 1
        for row in participant_rows
    ]
    participant_predictions = [
        1 if row["predicted_label"] == "parkinson" else 0
        for row in participant_rows
    ]
    participant_scores = [row["score_parkinson"] for row in participant_rows]
    participant_metrics = _metrics(
        participant_targets, participant_predictions, participant_scores
    )
    participant_ci = _bootstrap_ci(
        participant_targets, participant_predictions, participant_scores,
        repeats=args.bootstrap_repeats,
    )

    fold_summaries = []
    for fold in folds:
        fold_rows = [row for row in rows if row["fold_id"] == fold]
        y = [row["target"] for row in fold_rows]
        p = [
            1 if row["distance_parkinson"] < row["distance_control"] else 0
            for row in fold_rows
        ]
        s = [row["score_parkinson"] for row in fold_rows]
        fold_summaries.append({
            "fold_id": fold,
            **_metrics(y, p, s),
        })

    output_dir = args.output_dir or args.input_root / "oof_clinical_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    image_path = output_dir / "clinical_oof_image_predictions.csv"
    with image_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = [
            "fold_id", "drawing_id", "participant_id", "clinical_label",
            "predicted_label", "distance_control", "distance_parkinson",
            "score_parkinson",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "fold_id": row["fold_id"],
                "drawing_id": row["drawing_id"],
                "participant_id": row["participant_id"],
                "clinical_label": row["clinical_label"],
                "predicted_label": (
                    "parkinson"
                    if row["distance_parkinson"] < row["distance_control"]
                    else "control"
                ),
                "distance_control": row["distance_control"],
                "distance_parkinson": row["distance_parkinson"],
                "score_parkinson": row["score_parkinson"],
            })

    participant_path = output_dir / "clinical_oof_participant_predictions.csv"
    with participant_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(participant_rows[0]))
        writer.writeheader()
        writer.writerows(participant_rows)

    report = {
        "format_version": "clinical-deep-rbf-oof-report-v1",
        "target": "clinical Control vs Parkinson",
        "primary_sample_unit": "participants",
        "participant_aggregation": "mean Control and Parkinson distances across each participant's validation drawings; choose smaller mean distance",
        "image_level_secondary_metrics": image_metrics,
        "participant_level_primary_metrics": participant_metrics,
        "participant_level_bootstrap_95_percent_confidence_intervals": participant_ci,
        "validation_folds_used": folds,
        "validation_images": len(rows),
        "validation_participants": len(participant_rows),
        "clinical_unknown_rows_excluded": excluded_unknown,
        "thresholds_used": False,
        "expert_labels_used_for_training_or_decision": False,
        "test_partition_loaded_or_evaluated": False,
        "interpretation": (
            "Pooled out-of-fold development validation. This is not an independent "
            "held-out test estimate. Freeze all choices before one final test evaluation."
        ),
        "fold_summaries": fold_summaries,
        "image_predictions_csv": str(image_path),
        "participant_predictions_csv": str(participant_path),
    }
    report_path = output_dir / "clinical_oof_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(json.dumps({
        "validation_folds_used": folds,
        "validation_images": len(rows),
        "validation_participants": len(participant_rows),
        "image_level_secondary_metrics": image_metrics,
        "participant_level_primary_metrics": participant_metrics,
        "participant_level_bootstrap_95_percent_confidence_intervals": participant_ci,
        "report": str(report_path),
        "test_partition_loaded_or_evaluated": False,
    }, indent=2))


if __name__ == "__main__":
    main()
