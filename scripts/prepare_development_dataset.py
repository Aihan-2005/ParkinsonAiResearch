"""Extract only eligible development images for workbook folds 1..25.

The full manifest is retained for identity/provenance checks, but no held-out
(test workbook folds 26..34), quarantined, or unassigned image bytes are read
or extracted. A development-only fold-assignment file is written for OOF
reporting. This helper deliberately does not call ZipFile.testzip(), because
that would read every image in the archive, including locked test images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

DEVELOPMENT_FOLDS = set(range(1, 26))
LOCKED_TEST_FOLDS = set(range(26, 35))
FINAL_STATUSES = {
    "finalized_by_unanimous_vote",
    "finalized_by_control_majority",
    "finalized_as_unknown",
}
CLASS_NAMES = {"control", "parkinson", "unknown"}
EXPECTED_MANIFEST_SHA256 = "683328420de23adc2815dabe4184fdacc1bb1fef6693da5eecd8c169bd749623"
EXPECTED_DATASET_ZIP_BYTES = 14_496_363


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_true(value: object) -> bool:
    return str(value).strip().casefold() in {"1", "true", "yes", "y"}


def _safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError(f"Unsafe or empty archive path: {value!r}")
    return path


def _metadata(package: dict, path: str) -> dict:
    value = package.get("files", {}).get(path)
    if not isinstance(value, dict) or not value.get("sha256"):
        raise ValueError(f"Dataset package has no SHA-256 metadata for {path}")
    return value


def _read_csv(raw: bytes) -> tuple[list[str], list[dict[str, str]]]:
    text = raw.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV has no header")
    return list(reader.fieldnames), list(reader)


def _selected_development_row(row: dict[str, str]) -> bool:
    return (
        row.get("partition") == "development"
        and row.get("role") in {"train", "validation"}
        and _is_true(row.get("cv_eligible"))
        and row.get("label_status") in FINAL_STATUSES
        and str(row.get("expert_label", "")).strip().casefold() in CLASS_NAMES
    )


def prepare(dataset_zip: Path, data_root: Path, *, clean: bool = False) -> dict:
    dataset_zip = Path(dataset_zip).resolve()
    data_root = Path(data_root).resolve()
    if not dataset_zip.is_file():
        raise FileNotFoundError(dataset_zip)
    if dataset_zip.stat().st_size != EXPECTED_DATASET_ZIP_BYTES:
        raise ValueError(
            f"Unexpected dataset ZIP size: {dataset_zip.stat().st_size}; "
            f"expected {EXPECTED_DATASET_ZIP_BYTES}. Do not continue with a different dataset."
        )
    if clean:
        content_root = Path("/content").resolve()
        drive_root = (content_root / "drive").resolve()
        if (data_root.parent != content_root or data_root.name != "ParkinsonDevelopmentData_v1"
                or data_root == drive_root or drive_root in data_root.parents):
            raise ValueError("--clean is restricted to /content/ParkinsonDevelopmentData_v1; Drive paths are forbidden")
        if data_root.exists():
            shutil.rmtree(data_root)
    data_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(dataset_zip, "r") as archive:
        names = set(archive.namelist())
        package = json.loads(archive.read("dataset_package.json"))
        if package.get("dataset_version") != "parkinson_dataset_v1":
            raise ValueError("Unexpected dataset package version")
        if package.get("images") != 147 or package.get("traces") != 147:
            raise ValueError("Dataset image/trace inventory differs from the reviewed v1 package")
        if package.get("eligible_development_images") != 103:
            raise ValueError("Expected 103 eligible development images")
        if package.get("eligible_locked_test_images") != 36:
            raise ValueError("Expected 36 eligible locked-test images")

        manifest_name = package.get("fold_manifest", "datasets/annotations/fold_manifest.csv")
        if manifest_name not in names:
            raise FileNotFoundError(f"Manifest missing from dataset archive: {manifest_name}")
        manifest_bytes = archive.read(manifest_name)
        manifest_sha = _sha256(manifest_bytes)
        if manifest_sha != EXPECTED_MANIFEST_SHA256:
            raise ValueError(f"Manifest SHA-256 mismatch: {manifest_sha}")
        manifest_fields, rows = _read_csv(manifest_bytes)
        if not rows:
            raise ValueError("Fold manifest is empty")

        model_folds = {int(row["development_model_fold"]) for row in rows}
        if model_folds != DEVELOPMENT_FOLDS:
            raise ValueError(f"Development model folds must be exactly 1..25, got {sorted(model_folds)}")

        workbook_folds = {
            int(row["workbook_fold_id"])
            for row in rows if str(row.get("workbook_fold_id", "")).strip()
        }
        expected_workbook_folds = (set(range(1, 22)) | set(range(23, 35)))
        if workbook_folds != expected_workbook_folds:
            raise ValueError(
                "Expected workbook folds 1..21 and 23..34; fold 22 is intentionally empty, "
                f"got {sorted(workbook_folds)}"
            )

        for row in rows:
            workbook_value = str(row.get("workbook_fold_id", "")).strip()
            workbook_fold = int(workbook_value) if workbook_value else None
            role = row.get("role")
            partition = row.get("partition")
            if role in {"train", "validation"}:
                if partition != "development" or workbook_fold not in DEVELOPMENT_FOLDS:
                    raise ValueError("A train/validation row is outside development workbook folds 1..25")
            if partition == "development" and workbook_fold not in DEVELOPMENT_FOLDS:
                raise ValueError("Every development row must belong to workbook folds 1..25")
            if workbook_fold in LOCKED_TEST_FOLDS:
                if partition != "heldout_test" or role not in {"test_locked", "quarantined"}:
                    raise ValueError("Workbook folds 26..34 must remain heldout_test/quarantined")
            if partition == "heldout_test" and workbook_fold not in LOCKED_TEST_FOLDS:
                raise ValueError("A heldout_test row is not assigned to workbook folds 26..34")
            if role == "test_locked" and partition != "heldout_test":
                raise ValueError("test_locked role is only allowed in heldout_test partition")

        eligible_rows = [row for row in rows if _selected_development_row(row)]
        image_hashes: dict[str, str] = {}
        eligible_folds: dict[str, set[int]] = {}
        validation_occurrences: dict[str, int] = {}
        for row in eligible_rows:
            rel = str(_safe_relative(row["image_path"]))
            digest = str(row.get("image_sha256", "")).strip()
            if len(digest) != 64:
                raise ValueError(f"Missing/invalid image SHA-256 for {rel}")
            previous = image_hashes.setdefault(rel, digest)
            if previous != digest:
                raise ValueError(f"Conflicting image hashes across fold rows for {rel}")
            fold = int(row["development_model_fold"])
            eligible_folds.setdefault(row["drawing_id"], set()).add(fold)
            if row.get("role") == "validation":
                validation_occurrences[row["drawing_id"]] = validation_occurrences.get(row["drawing_id"], 0) + 1

        expected_drawings = {row["drawing_id"] for row in eligible_rows}
        if any(folds != DEVELOPMENT_FOLDS for folds in eligible_folds.values()):
            raise ValueError("Each eligible development drawing must appear in all 25 model-fold manifests")
        missing_validation = sorted(d for d in expected_drawings if validation_occurrences.get(d, 0) != 1)
        if missing_validation:
            raise ValueError(
                "Each eligible development drawing must be validation exactly once across folds 1..25; "
                f"invalid examples: {missing_validation[:5]}"
            )
        if len(image_hashes) != 103:
            raise ValueError(f"Expected 103 unique eligible development image paths, got {len(image_hashes)}")

        all_test_paths = {
            str(_safe_relative(row["image_path"]))
            for row in rows
            if row.get("partition") == "heldout_test" and str(row.get("image_path", "")).strip()
        }
        test_paths = {
            str(_safe_relative(row["image_path"]))
            for row in rows
            if row.get("partition") == "heldout_test"
            and row.get("role") == "test_locked"
            and _is_true(row.get("cv_eligible"))
        }
        if len(test_paths) != 36:
            raise ValueError(f"Expected 36 eligible locked-test image paths, got {len(test_paths)}")
        if set(image_hashes) & all_test_paths:
            raise ValueError("Development and any heldout-test image paths overlap")

        # All 25 folds must have all four Deep-RBF groups in TRAIN.
        group_counts_by_fold = {}
        for fold in sorted(DEVELOPMENT_FOLDS):
            train_rows = [
                row for row in eligible_rows
                if int(row["development_model_fold"]) == fold and row.get("role") == "train"
            ]
            counts = {"known_control": 0, "known_parkinson": 0,
                      "reject_control": 0, "reject_parkinson": 0}
            for row in train_rows:
                expert = str(row.get("expert_label", "")).strip().casefold()
                clinical = str(row.get("clinical_label_recorded") or row.get("cohort") or "").strip().casefold()
                if expert == "control":
                    counts["known_control"] += 1
                elif expert == "parkinson":
                    counts["known_parkinson"] += 1
                elif expert == "unknown" and clinical in {"control", "parkinson"}:
                    counts[f"reject_{clinical}"] += 1
            if any(value == 0 for value in counts.values()):
                raise ValueError(f"Fold {fold} is missing one or more Deep-RBF training groups: {counts}")
            group_counts_by_fold[str(fold)] = counts

        validation_counts = {
            str(fold): sum(
                int(row["development_model_fold"]) == fold and row.get("role") == "validation"
                for row in eligible_rows
            )
            for fold in sorted(DEVELOPMENT_FOLDS)
        }
        empty_validation_folds = [int(fold) for fold, count in validation_counts.items() if count == 0]
        if empty_validation_folds != [22]:
            raise ValueError(f"Expected only fold 22 to have empty validation, got {empty_validation_folds}")

        assignments_name = "datasets/annotations/fold_assignments.csv"
        if assignments_name not in names:
            raise FileNotFoundError(assignments_name)
        assignments_bytes = archive.read(assignments_name)
        assignments_metadata = _metadata(package, assignments_name)
        if (_sha256(assignments_bytes) != assignments_metadata["sha256"]
                or len(assignments_bytes) != assignments_metadata["size_bytes"]):
            raise ValueError("Source fold_assignments.csv checksum mismatch")
        assignment_fields, assignment_rows = _read_csv(assignments_bytes)
        development_assignments = [
            row for row in assignment_rows
            if row.get("workbook_partition") == "development"
            and str(row.get("workbook_fold_id", "")).strip()
            and int(row["workbook_fold_id"]) in DEVELOPMENT_FOLDS
        ]
        if not development_assignments:
            raise ValueError("No development-only participant assignments found")

        # Extract only metadata needed for train/validation and only the 103 dev PNGs.
        metadata_to_write = {
            manifest_name: manifest_bytes,
            "datasets/annotations/fold_assignments_development.csv": None,
        }
        assignments_buffer = io.StringIO()
        writer = csv.DictWriter(assignments_buffer, fieldnames=assignment_fields)
        writer.writeheader()
        writer.writerows(development_assignments)
        metadata_to_write["datasets/annotations/fold_assignments_development.csv"] = assignments_buffer.getvalue().encode("utf-8-sig")

        for rel, raw in metadata_to_write.items():
            expected = _metadata(package, rel) if rel in package.get("files", {}) else None
            if expected and (_sha256(raw) != expected["sha256"] or len(raw) != expected["size_bytes"]):
                raise ValueError(f"Dataset metadata checksum mismatch for {rel}")
            destination = data_root.joinpath(*_safe_relative(rel).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)

        extracted_paths = set()
        for rel, manifest_digest in sorted(image_hashes.items()):
            if rel not in names:
                raise FileNotFoundError(f"Development image missing from ZIP: {rel}")
            raw = archive.read(rel)  # Only development image bytes are read.
            expected = _metadata(package, rel)
            actual = _sha256(raw)
            if actual != manifest_digest or actual != expected["sha256"]:
                raise ValueError(f"Development image checksum mismatch: {rel}")
            destination = data_root.joinpath(*_safe_relative(rel).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(raw)
            extracted_paths.add(rel)

        if extracted_paths != set(image_hashes) or extracted_paths & test_paths:
            raise RuntimeError("Extracted data scope does not exactly match eligible development images")

    audit = {
        "dataset_version": "parkinson_dataset_v1",
        "manifest_sha256": manifest_sha,
        "development_model_folds": sorted(DEVELOPMENT_FOLDS),
        "locked_test_workbook_folds": sorted(LOCKED_TEST_FOLDS),
        "eligible_development_images": len(image_hashes),
        "eligible_locked_test_images_in_archive": len(test_paths),
        "development_images_extracted": len(extracted_paths),
        "locked_test_images_extracted": 0,
        "test_image_bytes_read": 0,
        "unassigned_or_quarantined_images_extracted": 0,
        "validation_images_by_fold": validation_counts,
        "empty_validation_folds": empty_validation_folds,
        "deep_rbf_training_group_counts": group_counts_by_fold,
        "assignments_file": "datasets/annotations/fold_assignments_development.csv",
        "heldout_test_loaded_or_evaluated": False,
    }
    data_root.mkdir(parents=True, exist_ok=True)
    (data_root / "scope_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-zip", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--clean", action="store_true", help="Clear only the dedicated local /content extraction directory")
    args = parser.parse_args()
    report = prepare(args.dataset_zip, args.data_root, clean=args.clean)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
