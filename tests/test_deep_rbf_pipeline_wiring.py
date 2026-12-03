"""Regression checks for the cleaned Deep-RBF command pipeline."""

import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_only_one_active_training_implementation():
    assert (ROOT / "training" / "deep_rbf.py").is_file()
    assert not (ROOT / "utils" / "deep_rbf.py").exists()
    assert not (ROOT / "utils" / "deep_rbf_thresholds.py").exists()


def test_training_and_margin_calibration_use_the_same_report_version():
    training = _read("training/deep_rbf.py")
    calibration = _read("scripts/diagnose_deep_rbf_margins.py")

    training_match = re.search(
        r'^MARGIN_REPORT_FORMAT_VERSION\s*=\s*["\']([^"\']+)["\']',
        training,
        flags=re.MULTILINE,
    )
    calibration_match = re.search(
        r'^FORMAT_VERSION\s*=\s*["\']([^"\']+)["\']',
        calibration,
        flags=re.MULTILINE,
    )

    assert training_match is not None
    assert calibration_match is not None
    assert training_match.group(1) == calibration_match.group(1)
    assert 'report.get("fold_margins", {}).get(fold_key)' in training


def test_fold_runner_forwards_the_train_only_margin_report():
    folds = _read("training/deep_rbf_folds.py")
    training = _read("training/deep_rbf.py")

    assert '"--margin-report"' in folds
    assert '"--margin-report"' in training
    assert "training.deep_rbf" in folds


def test_canonical_threshold_entrypoint_exists():
    source = _read("evaluation/deep_rbf_thresholds.py")
    ast.parse(source, filename="evaluation/deep_rbf_thresholds.py")
    assert "def main()" in source
