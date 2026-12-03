"""Calibrate DeepRBF rejection thresholds using development validation only.

Pooled OOF validation is the default because individual two-leave-out folds are
small. Local thresholds require a configurable minimum number of distinct
participants in each clinical class. No held-out test images are loaded.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from config import DATA, ROOT_DIR
from utils.io import sha256_file, write_json
from utils.baseline_checkpoints import discover_baselines
from utils.loops import select_device
from utils.rbf_pipeline import assert_no_participant_overlap, load_deep_rbf_checkpoint
from utils.rbf_thresholds import quantile_threshold_grid, threshold_grid_search
from utils.representation_pipeline import extract_features


THRESHOLD_SELECTION_ROLE = (
    "development_validation_for_threshold_selection_only_not_an_unbiased_performance_estimate"
)


def _parse_grid(value: str | None) -> list[float] | None:
    if value is None:
        return None
    try:
        result = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Grid must be comma-separated numbers") from exc
    if not result:
        raise argparse.ArgumentTypeError("Grid cannot be empty")
    return result


def _has_both_clinical_classes(targets: torch.Tensor) -> bool:
    """A fold-local threshold cannot be calibrated on a single-class reference set."""
    return bool((targets == 0).any() and (targets == 1).any())


def _find_baselines(args: argparse.Namespace) -> dict[int, Path]:
    args.allow_non_focal_baseline = False
    return discover_baselines(args, require_comparable=True)


def _eligible_local_validation(local: dict, min_per_class: int) -> bool:
    groups = {0: set(), 1: set()}
    seen = {}
    for participant, label in zip(local["participant_ids"], local["clinical_targets"].tolist()):
        if label not in groups:
            continue
        if participant in seen and seen[participant] != label:
            raise ValueError(f"Conflicting clinical labels for participant {participant}")
        seen[participant] = label
        groups[label].add(participant)
    return all(len(group) >= min_per_class for group in groups.values())


def _comparable_config(config: dict, fold: int) -> dict:
    """Ignore only values intentionally calibrated per training fold."""
    shared = dict(config)
    calibration = shared.get("margin_calibration")
    if not isinstance(calibration, dict) or calibration.get("source") != "fold_specific_train_only_calibration":
        return shared  # Manual / legacy margins still have to match exactly.
    if calibration.get("fold_id") != fold:
        raise ValueError(f"Margin calibration fold does not match checkpoint fold {fold}")
    if calibration.get("format_version") != "deep-rbf-margin-calibration-train-only-v3-fold-specific":
        raise ValueError("Unsupported fold-specific margin calibration")
    if not calibration.get("report_sha256"):
        raise ValueError("Missing margin calibration report hash")
    for name in ("known_margin", "reject_margin"):
        value = shared.pop(name, None)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {name} in fold {fold}")
    shared["margin_calibration"] = {k: v for k, v in calibration.items() if k != "fold_id"}
    return shared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*_last.pt")
    parser.add_argument("--deep-rbf-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DATA.fold_manifest_path)
    parser.add_argument("--root", type=Path, default=ROOT_DIR)
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=25)
    parser.add_argument("--distance", choices=("l1", "l2"), default="l1")
    parser.add_argument("--distance-power", choices=("norm", "p_power"), default="norm")
    parser.add_argument("--distance-grid", type=str)
    parser.add_argument("--gap-grid", type=str)
    parser.add_argument("--grid-size", type=int, default=21)
    parser.add_argument("--threshold-policy", choices=("pooled", "local"), default="pooled")
    parser.add_argument("--min-local-participants-per-class", type=int, default=5)
    parser.add_argument("--max-pd-to-control-rate", type=float, default=0.0)
    parser.add_argument("--min-coverage", type=float, default=0.0)
    parser.add_argument("--selection-unit", choices=("participants", "images"), default="participants")
    parser.add_argument("--feature-batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if not (1 <= args.fold_start <= args.fold_end <= 25):
        parser.error("fold range must satisfy 1 <= fold-start <= fold-end <= 25")
    if args.min_local_participants_per_class < 1:
        parser.error("min-local-participants-per-class must be positive")
    if args.grid_size < 2 or args.feature_batch_size < 1:
        parser.error("grid-size must be >=2 and feature-batch-size positive")
    if not 0 <= args.max_pd_to_control_rate <= 1 or not 0 <= args.min_coverage <= 1:
        parser.error("selection constraints must be in [0,1]")
    if not args.manifest.is_file() or not args.baseline_dir.is_dir():
        parser.error("manifest and baseline directory must exist")

    distance_grid = _parse_grid(args.distance_grid)
    gap_grid = _parse_grid(args.gap_grid)
    baselines = _find_baselines(args)
    device = select_device(args.device)

    all_distances: list[torch.Tensor] = []
    all_clinical: list[torch.Tensor] = []
    all_participants: list[str] = []
    all_drawings: list[str] = []
    validation_folds: list[int] = []
    fold_records: dict[int, dict] = {}
    fold_validation: dict[int, dict] = {}
    common_config: dict | None = None
    common_stage = None
    participant_fold: dict[str, int] = {}
    seen_drawing_ids: set[str] = set()

    for fold in range(args.fold_start, args.fold_end + 1):
        model_dir = args.deep_rbf_root / f"fold{fold:02d}_{args.distance}_{args.distance_power}"
        checkpoint_path = model_dir / "last.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"DeepRBF checkpoint missing for fold {fold}: {checkpoint_path}")

        backbone, head, checkpoint = load_deep_rbf_checkpoint(
            checkpoint_path, args.manifest, args.root, device, baselines[fold]
        )
        stage = (checkpoint.get("format_version"), checkpoint.get("epoch"))
        if common_stage is None:
            common_stage = stage
        elif stage != common_stage:
            raise ValueError("DeepRBF checkpoint versions or completed epochs differ; do not pool them")
        config = checkpoint["config"]
        if (
            config.get("distance") != args.distance
            or config.get("distance_power") != args.distance_power
            or config.get("head") != "class_specific_affine_deep_rbf"
        ):
            raise ValueError(f"Fold {fold} DeepRBF config does not match requested head/distance")
        if checkpoint["source_baseline"]["fold_id"] != fold:
            raise ValueError(f"Checkpoint does not belong to fold {fold}")
        comparable = _comparable_config(config, fold)
        if common_config is None:
            common_config = comparable
        elif comparable != common_config:
            raise ValueError("Fold-specific DeepRBF training configurations differ; do not pool them")

        validation = extract_features(
            backbone, checkpoint["source_baseline"],
            manifest=args.manifest, root=args.root, split="val",
            device=device, batch_size=args.feature_batch_size,
        )
        assert_no_participant_overlap(validation, checkpoint)
        fold_records[fold] = {
            "checkpoint_path": checkpoint_path,
            "baseline_path": baselines[fold],
            "checkpoint": checkpoint,
            "validation_images": len(validation.rows),
        }
        if validation.rows:
            with torch.no_grad():
                distances = head(validation.features.to(device)).cpu()
            fold_validation[fold] = {
                "distances": distances,
                "clinical_targets": validation.clinical_targets.cpu(),
                "participant_ids": [row["participant_id"] for row in validation.rows],
                "drawing_ids": [row["drawing_id"] for row in validation.rows],
            }
            all_distances.append(distances)
            all_clinical.append(validation.clinical_targets.cpu())
            for row in validation.rows:
                participant_id = row["participant_id"]
                drawing_id = row["drawing_id"]
                previous_fold = participant_fold.setdefault(participant_id, fold)
                if previous_fold != fold:
                    raise ValueError(
                        f"Participant {participant_id!r} appears in validation folds "
                        f"{previous_fold} and {fold}"
                    )
                if drawing_id in seen_drawing_ids:
                    raise ValueError(f"Duplicate validation drawing across folds: {drawing_id}")
                seen_drawing_ids.add(drawing_id)
                all_participants.append(participant_id)
                all_drawings.append(drawing_id)
            validation_folds.append(fold)
        else:
            fold_validation[fold] = {
                "distances": torch.empty(0, 2),
                "clinical_targets": torch.empty(0, dtype=torch.long),
                "participant_ids": [],
                "drawing_ids": [],
            }
        print(f"Fold {fold:02d}: validation images={len(validation.rows)}")
        del backbone, head, validation

    if not all_distances:
        raise ValueError("No nonempty validation folds were found; thresholds cannot be selected")

    distances = torch.cat(all_distances)
    clinical_targets = torch.cat(all_clinical)
    if not _has_both_clinical_classes(clinical_targets):
        raise ValueError(
            "Pooled out-of-fold development validation must contain both clinical "
            "Control and Parkinson references before threshold selection."
        )
    if distance_grid is None or gap_grid is None:
        quantile_distances, quantile_gaps = quantile_threshold_grid(
            distances, grid_size=args.grid_size
        )
        distance_grid = distance_grid or quantile_distances
        gap_grid = gap_grid or quantile_gaps

    rows, best = threshold_grid_search(
        distances,
        clinical_targets,
        distance_grid,
        gap_grid,
        max_pd_to_control_rate=args.max_pd_to_control_rate,
        min_coverage=args.min_coverage,
        participant_ids=all_participants,
        drawing_ids=all_drawings,
        selection_unit=args.selection_unit,
    )

    output_dir = args.output_dir or args.deep_rbf_root / "threshold_selection_global"
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "distance_threshold", "gap_threshold", "feasible", "selection_unit",
        "precision_pd", "recall_pd_all_cases", "pd_to_control_rate",
        "coverage", "accepted_accuracy", "accuracy_all_cases",
    ]
    with (output_dir / "threshold_grid.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            metrics = row["metrics"] or {}
            writer.writerow({
                "distance_threshold": row["distance_threshold"],
                "gap_threshold": row["gap_threshold"],
                "feasible": row["feasible"],
                "selection_unit": row["selection_unit"],
                "precision_pd": metrics.get("parkinson_precision"),
                "recall_pd_all_cases": metrics.get("parkinson_recall_all_cases"),
                "pd_to_control_rate": metrics.get("parkinson_to_control_rate"),
                "coverage": metrics.get("coverage"),
                "accepted_accuracy": metrics.get("accepted_accuracy"),
                "accuracy_all_cases": metrics.get("accuracy_all_cases"),
            })

    policy = (
        f"{args.threshold_policy} development OOF calibration; selection unit={args.selection_unit}; "
        f"local calibration requires at least {args.min_local_participants_per_class} distinct participants "
        "per clinical class, with pooled fallback. Enforce Parkinson-to-Control and coverage constraints; "
        "rank by Parkinson precision, all-case recall, accepted accuracy, coverage and all-case accuracy."
    )
    report = {
        "status": "selected" if best is not None else "no_feasible_candidate",
        "selection_policy": policy,
        "threshold_policy": args.threshold_policy,
        "min_local_participants_per_class": args.min_local_participants_per_class,
        "selection_unit": args.selection_unit,
        "threshold_selection_metrics_role": THRESHOLD_SELECTION_ROLE,
        "max_pd_to_control_rate": args.max_pd_to_control_rate,
        "min_coverage": args.min_coverage,
        "candidate_count": len(rows),
        "validation_folds_used": validation_folds,
        "fold_validation_image_counts": {
            str(fold): record["validation_images"] for fold, record in fold_records.items()
        },
        "pooled_validation_images": len(distances),
        "pooled_validation_participants": len(participant_fold),
        "best_candidate": best,
        "distance_grid": distance_grid,
        "gap_grid": gap_grid,
        "deep_rbf_config": common_config,
        "fold_margins": {str(fold): {name: record["checkpoint"]["config"].get(name)
                                     for name in ("known_margin", "reject_margin")}
                         for fold, record in fold_records.items()},
        "stage_format_version": common_stage[0],
        "stage_completed_epoch": common_stage[1],
        "manifest_sha256": sha256_file(args.manifest),
        "test_partition_loaded_or_evaluated": False,
    }
    write_json(output_dir / "threshold_search_report.json", report)
    if best is None:
        raise SystemExit(
            f"No feasible global threshold candidate. Inspect {output_dir / 'threshold_grid.csv'}"
        )

    thresholds_by_fold = {}
    for fold, record in fold_records.items():
        checkpoint = record["checkpoint"]
        source = checkpoint["source_baseline"]
        local = fold_validation[fold]
        local_best = None
        local_fallback_reason = None

        if args.threshold_policy == "pooled":
            local_fallback_reason = "pooled_policy_selected"
        elif len(local["distances"]) == 0:
            local_fallback_reason = "empty_fold_validation"
        elif not _has_both_clinical_classes(local["clinical_targets"]):
            local_fallback_reason = "fold_validation_does_not_contain_both_clinical_classes"
        elif not _eligible_local_validation(local, args.min_local_participants_per_class):
            local_fallback_reason = "insufficient_distinct_participants_per_clinical_class"
        else:
            local_radii, local_gaps = quantile_threshold_grid(
                local["distances"], grid_size=args.grid_size
            )
            _, local_best = threshold_grid_search(
                local["distances"],
                local["clinical_targets"],
                distance_grid if args.distance_grid is not None else local_radii,
                gap_grid if args.gap_grid is not None else local_gaps,
                max_pd_to_control_rate=args.max_pd_to_control_rate,
                min_coverage=args.min_coverage,
                participant_ids=local["participant_ids"],
                drawing_ids=local["drawing_ids"],
                selection_unit=args.selection_unit,
            )
            if local_best is None:
                local_fallback_reason = "no_feasible_fold_local_candidate"

        selected = local_best if local_best is not None else best
        threshold_source = (
            "fold_validation" if local_best is not None
            else "pooled_oof_validation" if args.threshold_policy == "pooled"
            else "pooled_oof_validation_fallback"
        )
        source_folds = [fold] if local_best is not None else validation_folds
        thresholds_by_fold[str(fold)] = {
            "distance_threshold": selected["distance_threshold"],
            "gap_threshold": selected["gap_threshold"],
            "threshold_source": threshold_source,
            "fallback_reason": local_fallback_reason,
        }
        decision = {
            "format_version": "deep-rbf-decision-v1",
            "distance_threshold": selected["distance_threshold"],
            "gap_threshold": selected["gap_threshold"],
            "distance": checkpoint["config"]["distance"],
            "distance_power": checkpoint["config"]["distance_power"],
            "selection_unit": args.selection_unit,
            "gap_scope": "both_inside",
            "stage_checkpoint_sha256": checkpoint["stage_checkpoint_sha256"],
            "manifest_sha256": source["fold_manifest_sha256"],
            "baseline_sha256": source["sha256"],
            "selection_policy": policy,
            "threshold_policy": args.threshold_policy,
            "min_local_participants_per_class": args.min_local_participants_per_class,
            "selection_constraints": {
                "max_pd_to_control_rate": args.max_pd_to_control_rate,
                "min_coverage": args.min_coverage,
            },
            "validation_metrics": selected["metrics"],
            "validation_image_metrics": selected["image_metrics"],
            "validation_participant_metrics": selected["participant_metrics"],
            "threshold_source": threshold_source,
            "threshold_fallback_reason": local_fallback_reason,
            "threshold_selection_metrics_role": THRESHOLD_SELECTION_ROLE,
            "validation_folds_used": source_folds,
        }
        decision_dir = record["checkpoint_path"].parent / "threshold_selection"
        decision_dir.mkdir(parents=True, exist_ok=True)
        write_json(decision_dir / "rbf_decision.json", decision)

    report["thresholds_by_fold"] = thresholds_by_fold
    write_json(output_dir / "threshold_search_report.json", report)
    print(json.dumps({
        "status": report["status"],
        "validation_folds_used": validation_folds,
        "pooled_validation_images": len(distances),
        "pooled_fallback_distance_threshold": best["distance_threshold"],
        "pooled_fallback_gap_threshold": best["gap_threshold"],
        "thresholds_by_fold": thresholds_by_fold,
        "selection_unit": args.selection_unit,
        "decision_files_written": len(fold_records),
    }, indent=2))
    print(f"Global threshold report: {output_dir / 'threshold_search_report.json'}")


if __name__ == "__main__":
    main()
