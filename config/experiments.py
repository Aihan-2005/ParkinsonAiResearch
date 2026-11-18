"""Default hyperparameters shared by the OSM and GMML experiments."""

from dataclasses import dataclass

from config.settings import TRAIN


@dataclass(frozen=True)
class OSMConfig:
    embedding_dim: int = 64
    normalize: bool = False
    lambda_min: float = 1.0
    lambda_max: float = 2.0
    alpha: float = 1.0
    lambda_weight: float = 1.0
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 0.0
    seed: int = TRAIN.seed
    device: str = TRAIN.device
    feature_batch_size: int = 8
    distance: str = "l2"
    knn_k: int = 3
    knn_weighting: str = "uniform"


@dataclass(frozen=True)
class GMMLConfig:
    embedding_dim: int = 64
    regularization: float = 0.1
    geodesic_weight: float = 0.5
    knn_k: int = 5


OSM = OSMConfig()
GMML = GMMLConfig()
