
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from config.experiments import OSM


class OSMLoss(nn.Module):
    """Penalize target scores outside [0, lambda_min] and other scores below lambda_max."""

    def __init__(
        self,
        *,
        lambda_min: float = OSM.lambda_min,
        lambda_max: float = OSM.lambda_max,
        alpha: float = OSM.alpha,
        lambda_weight: float = OSM.lambda_weight,
        reduction: str = "mean",
    ) -> None:
        super().__init__()

        values = {
            "lambda_min": lambda_min,
            "lambda_max": lambda_max,
            "alpha": alpha,
            "lambda_weight": lambda_weight,
        }

        for name, value in values.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite number")

        if lambda_min < 0:
            raise ValueError("lambda_min must be non-negative")

        if lambda_max <= lambda_min:
            raise ValueError("lambda_max must be greater than lambda_min")

        if alpha <= 0:
            raise ValueError("alpha must be positive")

        if lambda_weight <= 0:
            raise ValueError("lambda_weight must be positive")

        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be 'mean', 'sum' or 'none'")

        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.alpha = float(alpha)
        self.lambda_weight = float(lambda_weight)
        self.reduction = reduction

    def components(
        self,
        scores: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute the three OSM loss terms for each example."""

        if not isinstance(scores, torch.Tensor) or scores.ndim != 2:
            raise ValueError("scores must have shape [batch, classes]")

        if scores.shape[0] == 0 or scores.shape[1] < 2:
            raise ValueError(
                "scores must contain a non-empty batch and at least two classes"
            )

        if not scores.is_floating_point() or not torch.isfinite(scores).all():
            raise ValueError("scores must be finite floating-point values")

        if not isinstance(targets, torch.Tensor) or targets.ndim != 1:
            raise ValueError("targets must have shape [batch]")

        if targets.shape[0] != scores.shape[0]:
            raise ValueError("targets length must equal the score batch size")

        if targets.dtype not in (torch.int32, torch.int64):
            raise TypeError("targets must use torch.int32 or torch.int64")

        if targets.device != scores.device:
            raise ValueError("scores and targets must be on the same device")

        targets = targets.long()

        if ((targets < 0) | (targets >= scores.shape[1])).any():
            raise ValueError("target class index is out of range")

        target_indices = targets.unsqueeze(1)

        # 1. Penalize the correct-class score if it exceeds lambda_min.
        target_scores = scores.gather(1, target_indices).squeeze(1)
        target_upper = F.relu(target_scores - self.lambda_min)

        # 2. Penalize the correct-class score if it becomes negative.
        target_lower = self.alpha * F.relu(-target_scores)

        # 3. Penalize non-target scores that are below lambda_max.
        non_target_mask = torch.ones_like(scores, dtype=torch.bool)
        non_target_mask.scatter_(1, target_indices, False)

        non_target_hinges = F.relu(self.lambda_max - scores).masked_fill(
            ~non_target_mask, 0.0
        )

        non_target = self.lambda_weight * non_target_hinges.sum(dim=1)

        # Total loss for each training example.
        total = target_upper + target_lower + non_target

        return {
            "target_upper": target_upper,
            "target_lower": target_lower,
            "non_target": non_target,
            "total": total,
        }

    def forward(
        self,
        scores: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:

        per_sample = self.components(scores, targets)["total"]

        if self.reduction == "none":
            return per_sample

        if self.reduction == "sum":
            return per_sample.sum()

        return per_sample.mean()

    def extra_repr(self) -> str:
        return (
            f"lambda_min={self.lambda_min}, "
            f"lambda_max={self.lambda_max}, "
            f"alpha={self.alpha}, "
            f"lambda_weight={self.lambda_weight}, "
            f"reduction={self.reduction!r}"
        )
