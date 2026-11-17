"""End-to-end OSM+KNN lifecycle checks on synthetic images only."""
from __future__ import annotations

import csv
import json
import sys

from PIL import Image
import pytest
import torch
from torch import nn

import eval_osm_knn
import train_osm_knn
import train_osm_knn_all_folds
from config import CLASS_NAMES, PreprocessingConfig
import utils.representation_pipeline as representation_pipeline
from utils.io import sha256_file
from utils.osm_pipeline import load_osm_stage
from utils.osm_reporting import aggregate_osm_oof


class TinyFrozenBackbone(nn.Module):
    feature_dim = 2048

    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(3, 2048)
        self.classifier = nn.Linear(2048, 3)

    def forward_features(self, images):
        return self.backbone(images.mean(dim=(2, 3)))


@pytest.fixture
def osm_data(tmp_path, monkeypatch):
    monkeypatch.setattr(representation_pipeline, "build_model", lambda **kwargs: TinyFrozenBackbone())
    rows = []
    label_status = [
        "finalized_by_control_majority",
        "finalized_by_unanimous_vote",
        "finalized_as_unknown",
    ]
    for i in range(9):
        role = "train" if i < 6 else "validation" if i < 8 else "test_locked"
        label = i % 3
        cohort = "control" if i % 2 == 0 else "parkinson"
        participant_id = f"{cohort}::subject {i:02d}"
        image_path = tmp_path / f"drawing{i}.png"
        Image.new("RGB", (32, 24), (i * 20, 25 + i * 5, 190 - i * 10)).save(image_path)
        rows.append({
            "development_model_fold": "1",
            "drawing_id": f"drawing{i}",
            "participant_id": participant_id,
            "image_name": image_path.name,
            "image_path": image_path.name,
            "role": role,
            "cv_eligible": "true",
            "expert_label": CLASS_NAMES[label],
            "label_status": label_status[label],
            "clinical_label_recorded": cohort,
            "cohort": cohort,
            "partition": "heldout_test" if i == 8 else "development",
            "workbook_fold_id": "26" if i == 8 else "1" if i >= 6 else "2",
            "image_sha256": sha256_file(image_path),
            "duplicate_group": "",
        })
    manifest = tmp_path / "fold_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    preprocessing = PreprocessingConfig(image_size=32)
    torch.manual_seed(123)
    baseline = tmp_path / "baseline.pt"
    torch.save({
        "architecture": "wide_resnet50_2",
        "label_source": "consensus",
        "class_names": list(CLASS_NAMES),
        "num_classes": 3,
        "feature_dim": 2048,
        "fold_id": 1,
        "fold_manifest_sha256": sha256_file(manifest),
        "preprocessing": {"config": preprocessing.to_dict(), "sha256": preprocessing.fingerprint},
        "image_size": 32,
        "freeze_policy": "all",
        "epoch": 1,
        "loss": {"name": "focal"},
        "model_state_dict": TinyFrozenBackbone().state_dict(),
    }, baseline)
    return {"root": tmp_path, "manifest": manifest, "baseline": baseline, "rows": rows}


def _train(data, output, *, epochs=2, resume=False, extra=()):
    argv = [
        "--baseline-checkpoint", str(data["baseline"]),
        "--fold-id", "1",
        "--manifest", str(data["manifest"]),
        "--root", str(data["root"]),
        "--output-dir", str(output),
        "--epochs", str(epochs),
        "--embedding-dim", "8",
        "--knn-k", "3",
        "--device", "cpu",
        "--seed", "17",
    ]
    train_osm_knn.main(argv + (["--resume"] if resume else []) + list(extra))
    return torch.load(output / "last.pt", map_location="cpu", weights_only=True)


def test_osm_train_resume_reload_oof_and_baseline_preservation(osm_data, monkeypatch):
    data = osm_data
    baseline_hash = sha256_file(data["baseline"])
    manifest_hash = sha256_file(data["manifest"])
    # A missing test image must not affect training, validation, reload or OOF.
    (data["root"] / "drawing8.png").unlink()

    output = data["root"] / "runs" / "fold01"
    first = _train(data, output, epochs=1)
    resumed = _train(data, output, epochs=3, resume=True)
    continuous = _train(data, data["root"] / "runs" / "continuous", epochs=3)

    assert first["epoch"] == 1
    assert resumed["epoch"] == 3
    assert resumed["history"] == continuous["history"]
    for key in resumed["model_state_dict"]:
        torch.testing.assert_close(
            resumed["model_state_dict"][key],
            continuous["model_state_dict"][key],
            rtol=0,
            atol=0,
        )
    assert resumed["training_drawing_ids"] == [f"drawing{i}" for i in range(6)]
    assert resumed["training_bank"]["embeddings"].shape == (6, 8)
    assert sha256_file(data["baseline"]) == baseline_hash
    assert sha256_file(data["manifest"]) == manifest_hash

    monkeypatch.setattr(sys, "argv", [
        "eval_osm_knn.py",
        "--checkpoint", str(output / "last.pt"),
        "--manifest", str(data["manifest"]),
        "--root", str(data["root"]),
        "--device", "cpu",
        "--output-dir", str(output / "reloaded_val"),
    ])
    eval_osm_knn.main()
    original_rows = list(csv.DictReader(
        (output / "val_predictions.csv").open(encoding="utf-8-sig")
    ))
    reloaded_rows = list(csv.DictReader(
        (output / "reloaded_val" / "val_predictions.csv").open(encoding="utf-8-sig")
    ))
    assert original_rows == reloaded_rows
    report = json.loads((output / "reloaded_val" / "val_report.json").read_text())
    assert report["test_partition_loaded_or_evaluated"] is False
    assert report["sample_count"] == 2

    pooled = aggregate_osm_oof(
        output.parent,
        manifest=data["manifest"],
        root=data["root"],
        fold_start=1,
        fold_end=1,
    )
    assert pooled["oof_validation_images"] == 2
    assert pooled["complete_development_schedule"] is False
    assert pooled["test_partition_loaded_or_evaluated"] is False
    assert (output.parent / "oof_reports" / "oof_predictions.csv").is_file()


def test_osm_reload_rejects_modified_training_bank(osm_data):
    data = osm_data
    output = data["root"] / "osm"
    checkpoint = _train(data, output, epochs=1)
    checkpoint["training_bank"]["drawing_ids"][0] = "drawing6"
    tampered = output / "tampered.pt"
    torch.save(checkpoint, tampered)
    with pytest.raises(ValueError, match="training-only bank"):
        load_osm_stage(
            tampered,
            data["manifest"],
            data["root"],
            torch.device("cpu"),
        )


def test_osm_fold_runner_dry_run_validates_baseline_before_launch(osm_data, capsys):
    data = osm_data
    run_dir = train_osm_knn_all_folds.main([
        "--baseline-dir", str(data["root"]),
        "--baseline-glob", "baseline.pt",
        "--manifest", str(data["manifest"]),
        "--root", str(data["root"]),
        "--output-root", str(data["root"] / "outputs"),
        "--fold-start", "1", "--fold-end", "1",
        "--device", "cpu", "--dry-run",
    ])
    assert run_dir is not None
    assert "Dry run only" in capsys.readouterr().out
    assert not run_dir.exists()


def test_osm_oof_rejects_missing_validation_rows(osm_data):
    data = osm_data
    output = data["root"] / "fake_runs" / "fold01"
    output.mkdir(parents=True)
    (output / "val_predictions.csv").write_text(
        "fold_id,split,manifest_sha256,drawing_id,participant_id,true_label,predicted_label,osm_score_head_prediction,knn_vote_control,knn_vote_parkinson,knn_vote_unknown\n",
        encoding="utf-8",
    )
    (output / "val_report.json").write_text(json.dumps({
        "fold_id": 1,
        "split": "val",
        "manifest_sha256": sha256_file(data["manifest"]),
        "sample_count": 0,
        "source_baseline": {"image_size": 32},
        "knn_metrics": None,
    }))
    with pytest.raises(ValueError, match="coverage mismatch"):
        aggregate_osm_oof(
            output.parent,
            manifest=data["manifest"],
            root=data["root"],
            fold_start=1,
            fold_end=1,
        )
