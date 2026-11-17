"""Binary clinical-target loss for the class-specific affine DeepRBF head.

Clinical labels are the sole optimization target:
    Control   -> 0
    Parkinson -> 1
    Unknown   -> -1 (ignored)

Expert labels must never be passed to this objective.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class ClinicalDeepRBFLoss(nn.Module):
    """Balanced two-class distance-margin objective.

    For each sample:
        d_target + relu(margin - d_other)

    With balance_classes=True, the Control and Parkinson group means are
    averaged equally, so the larger class does not dominate the objective.
    """

    def __init__(
        self,
        margin: float = 20.685104370117188,
        balance_classes: bool = True,
        require_both_classes: bool = True,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(margin)) or float(margin) <= 0:
            raise ValueError("margin must be finite and positive")
        self.margin = float(margin)
        self.balance_classes = bool(balance_classes)
        self.require_both_classes = bool(require_both_classes)

    def forward(
        self,
        distances: torch.Tensor,
        clinical_targets: torch.Tensor,
    ) -> torch.Tensor:
        if (
            distances.ndim != 2
            or distances.shape[1] != 2
            or not distances.is_floating_point()
            or not torch.isfinite(distances).all()
            or (distances < 0).any()
        ):
            raise ValueError(
                "distances must be finite, nonnegative floating-point [N,2]"
            )
        if (
            clinical_targets.ndim != 1
            or clinical_targets.shape[0] != distances.shape[0]
            or clinical_targets.dtype != torch.long
        ):
            raise ValueError("clinical_targets must be int64 [N]")
        if bool(((clinical_targets < -1) | (clinical_targets > 1)).any()):
            raise ValueError(
                "Clinical targets must use Unknown=-1, Control=0, Parkinson=1"
            )

        valid = clinical_targets >= 0
        if not bool(valid.any()):
            raise ValueError("No clinically labelled samples in this batch")

        d = distances[valid]
        y = clinical_targets[valid]
        control_mask = y == 0
        parkinson_mask = y == 1

        if self.require_both_classes and not (
            bool(control_mask.any()) and bool(parkinson_mask.any())
        ):
            raise ValueError(
                "Clinical DeepRBF training requires both Control and Parkinson "
                "samples in the training fold"
            )

        own = d.gather(1, y[:, None]).squeeze(1)
        other_index = 1 - y
        other = d.gather(1, other_index[:, None]).squeeze(1)
        per_sample = own + F.relu(self.margin - other)

        if not self.balance_classes:
            return per_sample.mean()

        group_means = []
        if bool(control_mask.any()):
            group_means.append(per_sample[control_mask].mean())
        if bool(parkinson_mask.any()):
            group_means.append(per_sample[parkinson_mask].mean())

        if not group_means:
            raise ValueError("No nonempty clinical class groups")
        return torch.stack(group_means).mean()
