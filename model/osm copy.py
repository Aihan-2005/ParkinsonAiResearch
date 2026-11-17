
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class OSMEmbeddingModel(nn.Module):



    def __init__(
        self,
        input_dim: int = 2048,
        embedding_dim: int = 64,
        num_classes: int = 3,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        if type(input_dim) is not int or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ValueError("embedding_dim must be a positive integer")
        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("num_classes must be an integer >= 2")
        if type(normalize) is not bool:
            raise TypeError("normalize must be a bool")

        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.normalize = normalize

        self.projection = nn.Linear(input_dim, embedding_dim)
        self.score_head = nn.Linear(embedding_dim, num_classes)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Return the learned embedding; this is what KNN consumes."""
        if not isinstance(features, torch.Tensor):
            raise TypeError("features must be a torch.Tensor")
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected features with shape [N, {self.input_dim}]")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("features must be finite floating-point values")

        embedding = self.projection(features)
        if self.normalize:
            embedding = F.normalize(embedding, p=2, dim=1)
        return embedding

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(features)
        scores = self.score_head(embedding)
        return embedding, scores
