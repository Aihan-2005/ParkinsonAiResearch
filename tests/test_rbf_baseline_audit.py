"""Contract tests for the 25-fold Focal WideResNet baseline audit."""

import hashlib

import torch

from scripts.audit_deep_rbf_baselines import audit_baseline_directory


def _training_config():
    return {
        "architecture": "wide_resnet50_2",
        "pretrained": True,
        "freeze_policy": "early",
        "label_source": "consensus",
        "loss": "focal",
        "focal_gamma": 2.0,
        "focal_alpha_mode": "uniform",
        "alpha": [1.0, 1.0, 1.0],
        "image_size": 224,
        "batch_size": 8,
        "num_workers": 0,
        "lr": 0.001,
        "backbone_lr": 0.00001,
        "weight_decay": 0.0001,
        "seed": 42,
        "training_augmentation": {
            "version": "spiral-conventional-augmentation-v1",
            "rotation_degrees": 10.0,
            "horizontal_flip_probability": 0.5,
            "noise_std": 0.01,
        },
        "sampling": "class_balanced",
    }


def _checkpoint(fold, manifest_sha):
    return {
        "checkpoint_kind": "completed_weights",
        "architecture": "wide_resnet50_2",
        "pretrained_backbone": True,
        "pretrained_weights": "Wide_ResNet50_2_Weights.IMAGENET1K_V2",
        "freeze_policy": "early",
        "feature_dim": 2048,
        "class_names": ["control", "parkinson", "unknown"],
        "num_classes": 3,
        "label_source": "consensus",
        "loss": {
            "name": "focal", "gamma": 2.0, "alpha_mode": "uniform",
            "alpha": [1.0, 1.0, 1.0],
        },
        "image_size": 224,
        "preprocessing": {
            "sha256": "preprocessing-fingerprint",
            "config": {"version": "spiral-full-frame-v1", "image_size": 224},
        },
        "fold_id": fold,
        "fold_manifest_sha256": manifest_sha,
        "epoch": 15,
        "training_config": _training_config(),
        "model_state_dict": {"weight": torch.ones(1)},
    }


def _write_baselines(tmp_path, mutate=None):
    manifest = tmp_path / "fold_manifest.csv"
    manifest.write_text("drawing_id,participant_id\nd1,p1\n", encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    baseline_dir = tmp_path / "baselines"
    baseline_dir.mkdir()
    for fold in range(1, 26):
        payload = _checkpoint(fold, manifest_sha)
        if mutate:
            mutate(fold, payload)
        torch.save(payload, baseline_dir / f"model_fold{fold:02d}_last.pt")
    return manifest, baseline_dir


def test_audit_accepts_25_identical_complete_focal_recipes(tmp_path):
    manifest, baseline_dir = _write_baselines(tmp_path)
    report = audit_baseline_directory(baseline_dir, manifest)
    assert report["status"] == "ready"
    assert report["fold_count"] == 25
    assert report["errors"] == []
    assert report["heldout_test_loaded_or_evaluated"] is False


def test_audit_blocks_mixed_training_recipes(tmp_path):
    def mutate(fold, payload):
        if fold == 25:
            payload["training_config"]["lr"] = 0.0005

    manifest, baseline_dir = _write_baselines(tmp_path, mutate)
    report = audit_baseline_directory(baseline_dir, manifest)
    assert report["status"] == "blocked"
    assert any("recipe differs" in error for error in report["errors"])
