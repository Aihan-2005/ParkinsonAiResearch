"""Versioned linear projection for metric-learning embeddings.

This module is deliberately separate from the baseline CV classifier.  It maps
frozen-backbone features to a lower-dimensional space used by the OSM stage.
The default behavior (linear projection, bias=True, no L2 normalization) matches
the previous OSM projection mathematically.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


PROJECTION_FORMAT_VERSION = "linear-projection-v2"
NORMALIZATION_EPS = 1e-12


class EmbeddingProjection(nn.Module):
    """Project a 2-D feature tensor into a metric-learning embedding space.

    Args:
        input_dim: Number of input features (2048 for WideResNet50-2).
        embedding_dim: Output embedding dimension (64 in the current study).
        normalize: If True, L2-normalize each projected row.  This changes both
            the OSM score-head input scale and the distances used by KNN, so it
            must be treated as an experimental hyperparameter.

    Notes:
        * The module contains one ``nn.Linear`` layer with a bias, preserving
          the architecture of the previous OSM projection.
        * PyTorch's standard ``nn.Linear`` initialization is retained.
        * The expected input shape is ``[N, input_dim]``.
        * The module does not modify or replace the baseline CV classifier.
    """

    format_version = PROJECTION_FORMAT_VERSION

    def __init__(
        self,
        input_dim: int = 2048,
        embedding_dim: int = 64,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        self._validate_dimensions(input_dim, embedding_dim)
        if type(normalize) is not bool:
            raise TypeError("normalize must be a bool")

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.normalize = normalize
        self.normalization_eps = NORMALIZATION_EPS

        # Keep bias=True and the default PyTorch initialization to match the
        # previous nn.Linear(input_dim, embedding_dim) projection.
        self.linear = nn.Linear(input_dim, embedding_dim, bias=True)

    @staticmethod
    def _validate_dimensions(input_dim: int, embedding_dim: int) -> None:
        # Use exact type checks so bool (a subclass of int) is rejected.
        if type(input_dim) is not int or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ValueError("embedding_dim must be a positive integer")

    @classmethod
    def build_config(
        cls,
        *,
        input_dim: int,
        embedding_dim: int,
        normalize: bool,
    ) -> dict[str, int | float | bool | str]:
        """Return the complete, serializable configuration for this projection."""
        cls._validate_dimensions(input_dim, embedding_dim)
        if type(normalize) is not bool:
            raise TypeError("normalize must be a bool")
        return {
            "format_version": PROJECTION_FORMAT_VERSION,
            "architecture": "linear",
            "input_dim": input_dim,
            "embedding_dim": embedding_dim,
            "bias": True,
            "normalize": normalize,
            "normalization_eps": NORMALIZATION_EPS,
        }

    def get_config(self) -> dict[str, int | float | bool | str]:
        """Return the configuration that describes this exact module instance."""
        return self.build_config(
            input_dim=self.input_dim,
            embedding_dim=self.embedding_dim,
            normalize=self.normalize,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a torch.Tensor")
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected features with shape [N, {self.input_dim}]")
        if not features.is_floating_point():
            raise TypeError("features must be floating-point values")
        if features.device != self.linear.weight.device:
            raise ValueError(
                "features and projection parameters must be on the same device"
            )
        if not torch.isfinite(features).all():
            raise ValueError("features must contain only finite values")

        embedding = self.linear(features)
        if self.normalize:
            embedding = F.normalize(
                embedding,
                p=2,
                dim=1,
                eps=self.normalization_eps,
            )
        return embedding

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, embedding_dim={self.embedding_dim}, "
            f"normalize={self.normalize}, format_version={PROJECTION_FORMAT_VERSION!r}"
        )
