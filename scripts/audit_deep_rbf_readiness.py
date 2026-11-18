"""Non-destructive preflight audit for the thesis-oriented Deep-RBF workflow.

This combines the baseline-provenance check with development-fold data checks.
It never creates/deletes files, never loads image pixels, and never opens the
held-out test partition.  The baseline-only audit remains reusable on its own.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from data.dataloader import SpiralDataset
from scripts.audit_deep_rbf_baselines import FOLDS, audit_baseline_directory
from utils.rbf_loss import FOUR_GROUP_NAMES, deep_rbf_group_counts
from utils.rbf_training import labels_from_dataset_rows


def _parse_fold_list(value: str | None) -> list[int] | None:
    """Parse comma-separated fold IDs; an empty value disables this assertion."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        folds = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("fold IDs must be comma-separated integers") from exc
    invalid = [fold for fold in folds if fold not in FOLDS]
    if invalid:
        raise argparse.ArgumentTypeError(f"fold IDs must be in 1..25; invalid: {invalid}")
    return folds


def audit_development_data(
    manifest: Path,
    root: Path,
    *,
    expected_empty_validation_folds: Iterable[int] | None = (22,),
) -> dict:
    """Check development partitions, OOF uniqueness, and the four RBF groups."""
    blockers: list[str] = []
    fold_reports: dict[str, dict] = {}
    development_roster: set[str] | None = None
    validation_drawing_to_fold: dict[str, int] = {}
    validation_participant_to_fold: dict[str, int] = {}
    empty_validation_folds: list[int] = []

    for fold in FOLDS:
        try:
            train = SpiralDataset(
                manifest_path=manifest,
                root=root,
                fold_id=fold,
                split="train",
                label_source="consensus",
                verify_files=True,
            )
            validation = SpiralDataset(
                manifest_path=manifest,
                root=root,
                fold_id=fold,
                split="val",
                label_source="consensus",
                allow_empty=True,
                verify_files=True,
            )
        except Exception as exc:  # keep auditing the remaining folds
            blockers.append(f"Fold {fold}: could not load/validate development manifest rows: {exc}")
            continue

        train_drawings = {str(row["drawing_id"]) for row in train.rows}
        val_drawings = {str(row["drawing_id"]) for row in validation.rows}
        train_people = {str(row["participant_id"]) for row in train.rows}
        val_people = {str(row["participant_id"]) for row in validation.rows}

        drawing_overlap = sorted(train_drawings & val_drawings)
        participant_overlap = sorted(train_people & val_people)
        if drawing_overlap:
            blockers.append(f"Fold {fold}: train/validation drawing leakage: {drawing_overlap[:5]}")
        if participant_overlap:
            blockers.append(f"Fold {fold}: train/validation participant leakage: {participant_overlap[:5]}")

        roster = train_drawings | val_drawings
        if development_roster is None:
            development_roster = roster
        elif roster != development_roster:
            blockers.append(f"Fold {fold}: development drawing roster differs from the other folds")

        if not validation.rows:
            empty_validation_folds.append(fold)

        for drawing_id in val_drawings:
            previous = validation_drawing_to_fold.setdefault(drawing_id, fold)
            if previous != fold:
                blockers.append(
                    f"Drawing {drawing_id!r} occurs in validation folds {previous} and {fold}"
                )
        for participant_id in val_people:
            previous = validation_participant_to_fold.setdefault(participant_id, fold)
            if previous != fold:
                blockers.append(
                    f"Participant {participant_id!r} occurs in validation folds {previous} and {fold}"
                )

        try:
            expert_targets, clinical_targets = labels_from_dataset_rows(train.rows)
            counts = deep_rbf_group_counts(expert_targets, clinical_targets)
        except Exception as exc:
            counts = {}
            blockers.append(f"Fold {fold}: invalid expert/clinical training labels: {exc}")

        missing_groups = [name for name in FOUR_GROUP_NAMES if counts.get(name, 0) == 0]
        if missing_groups:
            blockers.append(f"Fold {fold}: missing required Deep-RBF training groups: {missing_groups}")

        fold_reports[str(fold)] = {
            "train_images": len(train.rows),
            "validation_images": len(validation.rows),
            "train_participants": len(train_people),
            "validation_participants": len(val_people),
            "four_group_counts": counts,
            "missing_groups": missing_groups,
            "train_validation_drawing_overlap": len(drawing_overlap),
            "train_validation_participant_overlap": len(participant_overlap),
        }

        del train, validation

    expected_empty = (
        None if expected_empty_validation_folds is None
        else sorted({int(fold) for fold in expected_empty_validation_folds})
    )
    if expected_empty is not None and sorted(empty_validation_folds) != expected_empty:
        blockers.append(
            "Unexpected empty validation-fold set: "
            f"expected {expected_empty}, observed {sorted(empty_validation_folds)}"
        )

    return {
        "status": "ready" if not blockers else "blocked",
        "folds": fold_reports,
        "empty_validation_folds": sorted(empty_validation_folds),
        "expected_empty_validation_folds": expected_empty,
        "validation_manifest_scanned": True,
        "validation_image_pixels_loaded": False,
        "heldout_test_loaded_or_evaluated": False,
        "blockers": blockers,
    }


def build_readiness_report(
    baseline_dir: Path,
    manifest: Path,
    root: Path,
    *,
    baseline_glob: str = "*_last.pt",
    expected_empty_validation_folds: Iterable[int] | None = (22,),
    allow_mixed_baselines: bool = False,
) -> dict:
    baseline_report = audit_baseline_directory(
        baseline_dir=baseline_dir,
        manifest=manifest,
        baseline_glob=baseline_glob,
    )
    data_report = audit_development_data(
        manifest,
        root,
        expected_empty_validation_folds=expected_empty_validation_folds,
    )

    if data_report["status"] != "ready":
        status = "blocked"
    elif baseline_report["status"] == "ready":
        status = "ready"
    elif allow_mixed_baselines:
        # This is an explicitly labelled ablation. The downstream baseline
        # discovery/loader still validates fold, manifest, architecture and loss.
        status = "ablation_ready"
    else:
        status = "blocked"

    return {
        "format_version": "deep-rbf-readiness-v1",
        "status": status,
        "manifest_sha256": baseline_report["manifest_sha256"],
        "baseline_audit": baseline_report,
        "development_data_audit": data_report,
        "allow_mixed_baselines_ablation": bool(allow_mixed_baselines),
        "heldout_test_loaded_or_evaluated": False,
        "interpretation": {
            "ready": "Baseline provenance and development data checks passed.",
            "ablation_ready": (
                "Development data checks passed, but baseline provenance is incomplete or mixed. "
                "This run must be reported as an ablation, not as the primary thesis result."
            ),
            "blocked": "Resolve all blockers before starting the thesis-oriented training run.",
        }[status],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--baseline-glob", default="*_last.pt")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-empty-validation-folds",
        default="22",
        help="Comma-separated empty validation folds; pass an empty string to disable this assertion.",
    )
    parser.add_argument(
        "--allow-mixed-baselines",
        action="store_true",
        help="Allow an explicitly labelled ablation when only baseline provenance/recipe checks fail.",
    )
    args = parser.parse_args()

    if not args.baseline_dir.is_dir():
        parser.error(f"baseline directory does not exist: {args.baseline_dir}")
    if not args.manifest.is_file():
        parser.error(f"manifest does not exist: {args.manifest}")
    if not args.root.is_dir():
        parser.error(f"data root does not exist: {args.root}")
    try:
        expected_empty = _parse_fold_list(args.expected_empty_validation_folds)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    report = build_readiness_report(
        args.baseline_dir,
        args.manifest,
        args.root,
        baseline_glob=args.baseline_glob,
        expected_empty_validation_folds=expected_empty,
        allow_mixed_baselines=args.allow_mixed_baselines,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "baseline_status": report["baseline_audit"]["status"],
        "development_data_status": report["development_data_audit"]["status"],
        "baseline_errors": report["baseline_audit"]["errors"],
        "data_blockers": report["development_data_audit"]["blockers"],
        "report": str(args.output),
        "heldout_test_loaded_or_evaluated": False,
    }, indent=2, ensure_ascii=False))
    if report["status"] == "blocked":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
