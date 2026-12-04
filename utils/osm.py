"""OSM embedding model with a separate metric-learning projection and score head."""
from __future__ import annotations

import torch
from torch import nn

from config import CLASS_NAMES
from config.experiments import OSM
from utils.embedding_projection import EmbeddingProjection


class OSMEmbeddingModel(nn.Module):
    """Project frozen backbone features and score each class.

    The baseline CV model and its classification head are not changed.  This
    module belongs only to the separate OSM metric-learning branch.
    """

    def __init__(
        self,
        input_dim: int = 2048,
        embedding_dim: int = OSM.embedding_dim,
        num_classes: int = len(CLASS_NAMES),
        normalize: bool = OSM.normalize,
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

        self.projection = EmbeddingProjection(
            input_dim=input_dim,
            embedding_dim=embedding_dim,
            normalize=normalize,
        )
        # Keep the OSM score-head architecture unchanged: linear 64 -> classes.
        self.score_head = nn.Linear(embedding_dim, num_classes)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Return the embedding used by KNN."""
        return self.projection(features)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.encode(features)
        scores = self.score_head(embedding)
        return embedding, scores
