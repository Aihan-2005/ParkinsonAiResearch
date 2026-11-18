"""Tests for the combined non-destructive Deep-RBF readiness audit."""

from types import SimpleNamespace

from scripts import audit_deep_rbf_readiness as readiness


def _rows():
    rows = []
    groups = [
        ("control", "control"),
        ("control", "control"),
        ("parkinson", "parkinson"),
        ("parkinson", "parkinson"),
        ("unknown", "control"),
        ("unknown", "control"),
        ("unknown", "parkinson"),
        ("unknown", "parkinson"),
    ]
    for index, (expert, clinical) in enumerate(groups):
        rows.append({
            "drawing_id": f"core-d{index}",
            "participant_id": f"core-p{index}",
            "_label_name": expert,
            "clinical_label_recorded": clinical,
        })
    for index in range(25):
        rows.append({
            "drawing_id": f"val-d{index}",
            "participant_id": f"val-p{index}",
            "_label_name": "control" if index % 2 == 0 else "parkinson",
            "clinical_label_recorded": "control" if index % 2 == 0 else "parkinson",
        })
    return rows


def test_development_audit_checks_all_folds_without_touching_test(monkeypatch, tmp_path):
    all_rows = _rows()

    class FakeDataset:
        def __init__(self, *, fold_id, split, **kwargs):
            self.rows = (
                [row for row in all_rows if row["participant_id"] != f"val-p{fold_id - 1}"]
                if split == "train"
                else [row for row in all_rows if row["participant_id"] == f"val-p{fold_id - 1}"]
            )

    monkeypatch.setattr(readiness, "SpiralDataset", FakeDataset)
    report = readiness.audit_development_data(
        tmp_path / "manifest.csv",
        tmp_path,
        expected_empty_validation_folds=[],
    )
    assert report["status"] == "ready"
    assert len(report["folds"]) == 25
    assert report["heldout_test_loaded_or_evaluated"] is False
    assert report["validation_image_pixels_loaded"] is False


def test_ablation_status_does_not_bypass_data_blockers(monkeypatch, tmp_path):
    monkeypatch.setattr(
        readiness,
        "audit_baseline_directory",
        lambda **kwargs: {"status": "blocked", "manifest_sha256": "m", "errors": ["recipe differs"]},
    )
    monkeypatch.setattr(
        readiness,
        "audit_development_data",
        lambda *args, **kwargs: {"status": "blocked", "blockers": ["participant leakage"]},
    )
    report = readiness.build_readiness_report(
        tmp_path,
        tmp_path / "manifest.csv",
        tmp_path,
        allow_mixed_baselines=True,
    )
    assert report["status"] == "blocked"
