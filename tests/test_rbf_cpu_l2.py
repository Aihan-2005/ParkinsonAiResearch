"""Regression tests for CPU feature extraction and independent L1/L2 modes."""

import torch
from torch import nn
from torch.utils.data import Dataset

from model.rbf import DeepRBF
from utils.rbf_training import extract_augmented_epoch_features


class _TinyDataset(Dataset):
    def __init__(self):
        self.items = [
            (0.1, 0, "control"),
            (0.2, 1, "parkinson"),
            (0.3, 2, "control"),
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        value, label, clinical = self.items[index]
        return {
            "image": torch.full((3, 4, 4), value, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
            "clinical_label": clinical,
            "drawing_id": f"drawing-{index}",
            "participant_id": f"participant-{index}",
            "image_name": f"{index}.png",
            "image_path": f"/tmp/{index}.png",
        }


class _TinyBackbone(nn.Module):
    feature_dim = 3

    def forward_features(self, images):
        return images.mean(dim=(2, 3))


def test_cpu_feature_extraction_returns_regular_tensors_for_rbf_backward():
    features = extract_augmented_epoch_features(
        _TinyBackbone(),
        _TinyDataset(),
        torch.arange(3),
        device=torch.device("cpu"),
        batch_size=2,
    )
    assert features.features.device.type == "cpu"
    assert not torch.is_inference(features.features)

    head = nn.Linear(3, 2)
    head(features.features).square().mean().backward()
    assert head.weight.grad is not None
    assert torch.isfinite(head.weight.grad).all()


def test_l1_and_l2_are_independent_norm_choices_with_euclidean_l2():
    values = torch.tensor([[3.0, 4.0]])
    l1 = DeepRBF(input_dim=2, rbf_dim=2, distance="l1", distance_power="norm")
    l2 = DeepRBF(input_dim=2, rbf_dim=2, distance="l2", distance_power="norm")
    with torch.no_grad():
        for model in (l1, l2):
            model.A.copy_(torch.eye(2).unsqueeze(0).repeat(2, 1, 1))
            model.b.zero_()

    torch.testing.assert_close(l1(values), torch.tensor([[7.0, 7.0]]))
    torch.testing.assert_close(l2(values), torch.tensor([[5.0, 5.0]]))
    assert l1.distance == "l1"
    assert l2.distance == "l2"


def test_l2_head_has_finite_cpu_gradients():
    torch.manual_seed(7)
    model = DeepRBF(input_dim=5, rbf_dim=4, distance="l2", distance_power="norm")
    model(torch.randn(6, 5)).sum().backward()
    assert model.A.grad is not None and torch.isfinite(model.A.grad).all()
    assert model.b.grad is not None and torch.isfinite(model.b.grad).all()
