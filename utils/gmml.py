"""Geometric Mean Metric Learning for frozen WideResNet features."""
from __future__ import annotations

import math

import torch

from config.experiments import GMML
from utils.metric_learning import knn_predict


def _spd_power(matrix: torch.Tensor, power: float) -> torch.Tensor:
    values, vectors = torch.linalg.eigh((matrix + matrix.T) * 0.5)
    if not torch.isfinite(values).all() or values.min() <= 0:
        raise ValueError("GMML needs positive definite matrices. Increase regularization.")
    return (vectors * values.pow(power)) @ vectors.T


def fit_gmml(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    embedding_dim: int = GMML.embedding_dim,
    regularization: float = GMML.regularization,
    geodesic_weight: float = GMML.geodesic_weight,
    knn_k: int = GMML.knn_k,
) -> dict:
    """Fit a PCA-initialized linear projection, an SPD metric and a KNN bank."""
    features = features.detach().to(device="cpu", dtype=torch.float64)
    targets = targets.detach().cpu()
    if features.ndim != 2 or not torch.isfinite(features).all():
        raise ValueError("Expected a finite feature matrix")
    if (targets.shape != (len(features),) or targets.dtype != torch.long
            or not torch.equal(targets.unique(), torch.arange(3))):
        raise ValueError("Training features must have labels from all three expert classes")
    if type(embedding_dim) is not int or not 1 <= embedding_dim <= min(len(features) - 1, features.shape[1]):
        raise ValueError("Projection dimension exceeds the centered training matrix dimensions")
    if type(knn_k) is not int or not 1 <= knn_k <= len(features):
        raise ValueError("k must be between 1 and the training-bank size")
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("GMML regularization must be positive and finite")
    if not 0 <= geodesic_weight <= 1:
        raise ValueError("GMML geodesic weight must be between 0 and 1")

    mean = features.mean(dim=0)
    centered = features - mean
    _, _, directions = torch.linalg.svd(centered, full_matrices=False)
    projection = directions[:embedding_dim].T.contiguous()
    embeddings = centered @ projection

    # Use each unordered training pair once, including draws by the same person.
    left, right = torch.triu_indices(len(embeddings), len(embeddings), offset=1)
    deltas = embeddings[left] - embeddings[right]
    similar = targets[left] == targets[right]
    same_class = deltas[similar]
    different_class = deltas[~similar]
    if len(same_class) == 0:
        raise ValueError("GMML needs same-class training pairs")
    ridge = regularization * torch.eye(embedding_dim, dtype=embeddings.dtype)
    within = same_class.T @ same_class + ridge
    between = different_class.T @ different_class + ridge

    # Zadeh et al., Algorithm 1, with identity prior.
    # A = (S + λI)^(-1) #_t (D + λI).
    within_half = _spd_power(within, 0.5)
    within_inv_half = _spd_power(within, -0.5)
    middle = _spd_power(within_half @ between @ within_half, geodesic_weight)
    metric = within_inv_half @ middle @ within_inv_half
    metric = (metric + metric.T) * 0.5
    # A = LLᵀ, so Euclidean KNN on row vectors zL uses GMML distances.
    factor = torch.linalg.cholesky(metric)
    return {
        "mean": mean,
        "projection": projection,
        "metric": metric,
        "factor": factor,
        "bank": embeddings @ factor,
        "targets": targets.clone(),
        "knn_k": knn_k,
        "similar_pairs": len(same_class),
        "dissimilar_pairs": len(different_class),
    }


def predict_gmml(features: torch.Tensor, fitted: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict the expert class and uniform KNN vote fractions for each query."""
    features = features.detach().to(fitted["mean"])
    embedded = (features - fitted["mean"]) @ fitted["projection"] @ fitted["factor"]
    return knn_predict(embedded, fitted["bank"], fitted["targets"], k=fitted["knn_k"])
