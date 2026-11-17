import pytest
import torch

from model.osm import OSMEmbeddingModel
from utils.osm_loss import OSMLoss
from utils.osm_pipeline import osm_knn_predict


def test_osm_loss_matches_the_thesis_formula_by_hand():
    scores = torch.tensor(
        [[0.5, 1.0, 2.5], [-0.2, 1.5, 0.0]],
        dtype=torch.float64,
    )
    targets = torch.tensor([0, 1], dtype=torch.long)
    criterion = OSMLoss(
        lambda_min=1.0,
        lambda_max=2.0,
        alpha=2.0,
        lambda_weight=0.5,
        reduction="none",
    )

    # Row 1: 0 + 0 + 0.5 * (2 - 1) = 0.5
    # Row 2: 0.5 + 0 + 0.5 * ((2 - -0.2) + (2 - 0)) = 2.6
    result = criterion(scores, targets)
    torch.testing.assert_close(
        result, torch.tensor([0.5, 2.6], dtype=torch.float64)
    )
    torch.testing.assert_close(result.mean(), torch.tensor(1.55, dtype=torch.float64))


def test_osm_loss_penalty_components_are_separated():
    scores = torch.tensor([[1.5, -0.5, 1.0]])
    targets = torch.tensor([0])
    criterion = OSMLoss(
        lambda_min=1.0, lambda_max=2.0, alpha=2.0, lambda_weight=3.0
    )
    parts = criterion.components(scores, targets)
    torch.testing.assert_close(parts["target_upper"], torch.tensor([0.5]))
    torch.testing.assert_close(parts["target_lower"], torch.tensor([0.0]))
    torch.testing.assert_close(parts["non_target"], torch.tensor([10.5]))
    torch.testing.assert_close(parts["total"], torch.tensor([11.0]))


def test_osm_gradients_move_scores_toward_the_correct_sides_of_the_margins():
    # Correct class 0 is too high; classes 1 and 2 are below lambda_max.
    scores = torch.tensor([[1.5, 0.5, 1.0]], requires_grad=True)
    targets = torch.tensor([0])
    loss = OSMLoss(lambda_min=1.0, lambda_max=2.0)(scores, targets)
    loss.backward()

    assert scores.grad[0, 0] > 0  # Gradient descent lowers the target score.
    assert scores.grad[0, 1] < 0  # Gradient descent raises non-target scores.
    assert scores.grad[0, 2] < 0
    assert torch.isfinite(scores.grad).all()


def test_osm_correct_score_negative_is_penalized_upward():
    scores = torch.tensor([[-0.5, 2.5, 2.5]], requires_grad=True)
    targets = torch.tensor([0])
    loss = OSMLoss(lambda_min=1.0, lambda_max=2.0, alpha=2.0)(scores, targets)
    loss.backward()
    assert scores.grad[0, 0] < 0


def test_osm_reductions():
    scores = torch.tensor([[0.5, 2.5], [1.5, 2.5]])
    targets = torch.tensor([0, 0])
    none = OSMLoss(lambda_min=1.0, lambda_max=2.0, reduction="none")(scores, targets)
    mean = OSMLoss(lambda_min=1.0, lambda_max=2.0, reduction="mean")(scores, targets)
    summed = OSMLoss(lambda_min=1.0, lambda_max=2.0, reduction="sum")(scores, targets)
    assert none.shape == (2,)
    torch.testing.assert_close(mean, none.mean())
    torch.testing.assert_close(summed, none.sum())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lambda_min": -1, "lambda_max": 2},
        {"lambda_min": 2, "lambda_max": 2},
        {"lambda_min": 1, "lambda_max": 0.5},
        {"alpha": 0},
        {"lambda_weight": 0},
        {"reduction": "invalid"},
    ],
)
def test_osm_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        OSMLoss(**kwargs)


def test_osm_rejects_invalid_inputs():
    criterion = OSMLoss()
    with pytest.raises(ValueError):
        criterion(torch.ones(2, 3), torch.tensor([0]))
    with pytest.raises(TypeError):
        criterion(torch.ones(2, 3), torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError):
        criterion(torch.ones(2, 3), torch.tensor([0, 3]))
    with pytest.raises(ValueError):
        criterion(torch.tensor([[float("nan"), 1.0, 2.0]]), torch.tensor([0]))


def test_osm_loss_gradcheck():
    scores = torch.tensor(
        [[0.2, 2.4, 2.8], [0.4, 2.5, 2.7]],
        dtype=torch.float64,
        requires_grad=True,
    )
    targets = torch.tensor([0, 1], dtype=torch.long)
    criterion = OSMLoss(
        lambda_min=1.0, lambda_max=2.0, alpha=0.7, lambda_weight=1.3
    )
    assert torch.autograd.gradcheck(lambda value: criterion(value, targets), (scores,))


def test_osm_model_returns_64d_embedding_and_three_raw_scores():
    model = OSMEmbeddingModel(input_dim=2048, embedding_dim=64, num_classes=3)
    embedding, scores = model(torch.randn(5, 2048))
    assert embedding.shape == (5, 64)
    assert scores.shape == (5, 3)

    normalized = OSMEmbeddingModel(
        input_dim=8, embedding_dim=4, num_classes=3, normalize=True
    )
    z, _ = normalized(torch.randn(3, 8))
    torch.testing.assert_close(z.norm(dim=1), torch.ones(3))


def test_osm_model_rejects_wrong_shape_and_nonfinite_features():
    model = OSMEmbeddingModel(input_dim=4, embedding_dim=2, num_classes=3)
    with pytest.raises(ValueError):
        model(torch.randn(2, 5))
    with pytest.raises(ValueError):
        model(torch.tensor([[float("inf"), 0, 0, 0]]))


def test_osm_knn_ties_become_unknown_and_exact_matches_are_handled():
    bank = torch.tensor([[0.0, 0.0], [2.0, 0.0], [10.0, 0.0]])
    labels = torch.tensor([0, 1, 2], dtype=torch.long)

    predicted, votes = osm_knn_predict(
        torch.tensor([[1.0, 0.0]]), bank, labels, k=2
    )
    assert predicted.tolist() == [2]
    torch.testing.assert_close(votes, torch.tensor([[0.5, 0.5, 0.0]]))

    predicted, votes = osm_knn_predict(
        torch.tensor([[0.0, 0.0]]), bank, labels, k=3, weighting="distance"
    )
    assert predicted.tolist() == [0]
    torch.testing.assert_close(votes, torch.tensor([[1.0, 0.0, 0.0]]))


def test_osm_knn_supports_l1_and_l2_and_rejects_invalid_k():
    query = torch.tensor([[0.0, 0.0]])
    bank = torch.tensor([[3.0, 0.0], [2.0, 2.0]])
    labels = torch.tensor([0, 1], dtype=torch.long)
    assert osm_knn_predict(query, bank, labels, k=1, distance="l1")[0].item() == 0
    assert osm_knn_predict(query, bank, labels, k=1, distance="l2")[0].item() == 1
    with pytest.raises(ValueError):
        osm_knn_predict(query, bank, labels, k=3)


def test_osm_training_loss_decreases_on_a_small_synthetic_problem():
    torch.manual_seed(11)
    features = torch.tensor([
        [-2.0, -2.0], [-2.2, -1.8],
        [2.0, -2.0], [2.2, -1.8],
        [0.0, 2.0], [0.2, 2.2],
    ])
    targets = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    model = OSMEmbeddingModel(input_dim=2, embedding_dim=4, num_classes=3)
    criterion = OSMLoss(lambda_min=0.5, lambda_max=1.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    with torch.no_grad():
        initial = criterion(model(features)[1], targets).item()
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        _, scores = model(features)
        loss = criterion(scores, targets)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final = criterion(model(features)[1], targets).item()
    assert final < initial
