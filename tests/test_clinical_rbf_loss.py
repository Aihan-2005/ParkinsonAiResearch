import pytest
import torch

from utils.clinical_rbf_loss import ClinicalDeepRBFLoss


def test_clinical_loss_uses_only_clinical_targets_and_has_finite_gradients():
    distances = torch.tensor(
        [[0.2, 22.0], [0.4, 21.0], [24.0, 0.3], [19.0, 0.2]],
        requires_grad=True,
    )
    clinical = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    loss = ClinicalDeepRBFLoss(margin=20.0)(distances, clinical)
    assert torch.isfinite(loss)
    loss.backward()
    assert distances.grad is not None
    assert torch.isfinite(distances.grad).all()


def test_clinical_loss_ignores_unknown_clinical_rows():
    distances = torch.tensor(
        [[0.2, 22.0], [100.0, 0.1], [24.0, 0.3]],
        requires_grad=True,
    )
    clinical = torch.tensor([0, -1, 1], dtype=torch.long)
    loss = ClinicalDeepRBFLoss(margin=20.0)(distances, clinical)
    expected = torch.tensor(
        ((0.2 + 0.0) + (0.3 + 0.0)) / 2
    )
    torch.testing.assert_close(loss, expected)


def test_clinical_loss_requires_both_binary_classes_by_default():
    distances = torch.tensor([[0.2, 22.0], [0.3, 21.0]])
    clinical = torch.tensor([0, 0], dtype=torch.long)
    with pytest.raises(ValueError, match="requires both Control and Parkinson"):
        ClinicalDeepRBFLoss()(distances, clinical)


def test_clinical_loss_balances_class_means():
    distances = torch.tensor([
        [0.2, 10.0],
        [0.4, 10.0],
        [0.6, 10.0],
        [10.0, 0.3],
    ])
    clinical = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    criterion = ClinicalDeepRBFLoss(margin=1.0, balance_classes=True)
    value = criterion(distances, clinical)
    # Control group mean=(.2+.4+.6)/3=.4; Parkinson group mean=.3; balanced mean=.35
    torch.testing.assert_close(value, torch.tensor(0.35))


def test_clinical_loss_rejects_invalid_labels_and_shapes():
    criterion = ClinicalDeepRBFLoss()
    with pytest.raises(ValueError, match="Clinical targets"):
        criterion(torch.tensor([[0.2, 0.8]]), torch.tensor([2]))
    with pytest.raises(ValueError, match="int64"):
        criterion(torch.tensor([[0.2, 0.8]]), torch.tensor([0.0]))
    with pytest.raises(ValueError, match="distances must be"):
        criterion(torch.tensor([[0.2, float("nan")]]), torch.tensor([0]))
