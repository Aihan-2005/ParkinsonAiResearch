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


def test_fold_runner_forwards_the_train_only_margin_report(tmp_path, monkeypatch):
    import json
    import sys
    from training import deep_rbf_folds

    report = tmp_path / "margins.json"
    report.write_text(json.dumps({"format_version": deep_rbf_folds.MARGIN_REPORT_VERSION,
                                  "fold_margins": {"1": {}, "2": {}}}))
    manifest = tmp_path / "manifest.csv"
    manifest.touch()
    monkeypatch.setattr(sys, "argv", ["deep_rbf_folds", "--baseline-dir", str(tmp_path),
        "--manifest", str(manifest), "--root", str(tmp_path), "--margin-report", str(report),
        "--fold-start", "1", "--fold-end", "2"])
    monkeypatch.setattr(deep_rbf_folds, "discover_baselines", lambda *a, **kw: {
        1: tmp_path / "fold01.pt", 2: tmp_path / "fold02.pt"})
    commands = []
    monkeypatch.setattr(deep_rbf_folds.subprocess, "run", lambda command, **kw: commands.append(command))
    deep_rbf_folds.main()
    assert len(commands) == 2
    for fold, command in enumerate(commands, 1):
        assert command[:3] == [sys.executable, "-m", "training.deep_rbf"]
        assert command[command.index("--fold-id") + 1] == str(fold)
        assert command[command.index("--margin-report") + 1] == str(report)


def test_fold_specific_margin_comparability():
    import pytest
    from evaluation.deep_rbf_thresholds import _comparable_config

    def config(fold, alpha, beta=1.0):
        return {"distance": "l1", "beta": beta, "known_margin": alpha, "reject_margin": alpha + 1,
                "margin_calibration": {"source": "fold_specific_train_only_calibration",
                    "format_version": "deep-rbf-margin-calibration-train-only-v3-fold-specific",
                    "report_sha256": "same-report", "quantile": 0.75, "fold_id": fold}}

    assert _comparable_config(config(1, 2.0), 1) == _comparable_config(config(2, 3.0), 2)
    assert _comparable_config(config(1, 2.0), 1) != _comparable_config(config(2, 3.0, 2.0), 2)
    with pytest.raises(ValueError, match="fold"):
        _comparable_config(config(1, 2.0), 2)
    different_report = config(2, 3.0)
    different_report["margin_calibration"]["report_sha256"] = "other-report"
    assert _comparable_config(config(1, 2.0), 1) != _comparable_config(different_report, 2)
    assert _comparable_config({"known_margin": 1}, 1) != _comparable_config({"known_margin": 2}, 2)


def test_canonical_threshold_entrypoint_exists():
    source = _read("evaluation/deep_rbf_thresholds.py")
    ast.parse(source, filename="evaluation/deep_rbf_thresholds.py")
    assert "def main()" in source
