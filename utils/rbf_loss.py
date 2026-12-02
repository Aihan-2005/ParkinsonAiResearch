from __future__ import annotations

import math

import torch
from torch import nn


FOUR_GROUP_NAMES = (
    "known_control",
    "known_parkinson",
    "rejected_clinical_control",
    "rejected_clinical_parkinson",
)


def deep_rbf_group_counts(targets: torch.Tensor, clinical_targets: torch.Tensor) -> dict[str, int]:
    if targets.ndim != 1 or clinical_targets.shape != targets.shape:
        raise ValueError("Expected one expert and one clinical label per sample")
    if targets.dtype != torch.long or clinical_targets.dtype != torch.long:
        raise ValueError("Labels must use torch.int64")
    if bool(((targets < 0) | (targets > 2)).any()):
        raise ValueError("Expert labels must use Control=0, Parkinson=1, Unknown=2")
    if bool(((clinical_targets < -1) | (clinical_targets > 1)).any()):
        raise ValueError("Clinical labels must use Unknown=-1, Control=0, Parkinson=1")
    unknown = targets == 2
    invalid_origin = ((clinical_targets < 0) | (clinical_targets > 1)) & unknown
    if bool(invalid_origin.any()):
        raise ValueError("Every expert-Unknown training sample needs a valid clinical origin")
    return {
        "known_control": int((targets == 0).sum().item()),
        "known_parkinson": int((targets == 1).sum().item()),
        "rejected_clinical_control": int((unknown & (clinical_targets == 0)).sum().item()),
        "rejected_clinical_parkinson": int((unknown & (clinical_targets == 1)).sum().item()),
    }


class DeepRBFLoss(nn.Module):
    """Four-group DeepRBF objective used by this project.

    Known Control/Parkinson samples are pulled toward their own class distance
    and separated from the other class by ``known_margin``. Expert-Unknown
    samples are pushed outside ``reject_margin`` for both class distances.
    The thesis describes these four groups and their qualitative objective,
    but does not publish the exact numeric margins or beta used here.
    """

    def __init__(
        self,
        known_margin: float = 1.0,
        reject_margin: float = 1.0,
        beta: float = 1.0,
        balance_groups: bool = True,
        require_all_groups: bool = False,
    ) -> None:
        super().__init__()
        if any(not math.isfinite(float(v)) or float(v) <= 0
               for v in (known_margin, reject_margin)):
            raise ValueError("Margins must be finite and positive")
        if not math.isfinite(float(beta)) or float(beta) < 0:
            raise ValueError("beta must be finite and nonnegative")
        self.known_margin = float(known_margin)
        self.reject_margin = float(reject_margin)
        self.beta = float(beta)
        self.balance_groups = bool(balance_groups)
        self.require_all_groups = bool(require_all_groups)

    @staticmethod
    def _mean_nonempty(values: list[torch.Tensor], zero: torch.Tensor) -> torch.Tensor:
        nonempty = [value for value in values if value.numel() > 0]
        return torch.stack([value.mean() for value in nonempty]).mean() if nonempty else zero

    def components(
        self,
        distances: torch.Tensor,
        targets: torch.Tensor,
        clinical_targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return differentiable per-group and combined losses for diagnostics."""
        _validate_inputs(distances, targets, clinical_targets)
        if len(distances) == 0:
            raise ValueError("DeepRBF loss cannot be computed on an empty training batch")

        counts = deep_rbf_group_counts(targets, clinical_targets)
        missing = [name for name in FOUR_GROUP_NAMES if counts[name] == 0]
        if self.require_all_groups and missing:
            raise ValueError(
                "DeepRBF training requires all four thesis groups in the training fold. "
                f"Missing groups: {missing}; observed counts: {counts}. "
                "Check the fold manifest/labels. Do not silently continue with a changed objective."
            )

        known_control_mask = targets == 0
        known_parkinson_mask = targets == 1
        unknown = targets == 2
        rejected_control_mask = unknown & (clinical_targets == 0)
        rejected_parkinson_mask = unknown & (clinical_targets == 1)

        zero = distances.sum() * 0.0
        known_control_values = (
            distances[known_control_mask, 0]
            + torch.relu(self.known_margin - distances[known_control_mask, 1])
        )
        known_parkinson_values = (
            distances[known_parkinson_mask, 1]
            + torch.relu(self.known_margin - distances[known_parkinson_mask, 0])
        )
        rejected_values = torch.relu(self.reject_margin - distances).sum(dim=1)
        rejected_control_values = rejected_values[rejected_control_mask]
        rejected_parkinson_values = rejected_values[rejected_parkinson_mask]

        known_control_loss = known_control_values.mean() if known_control_values.numel() else zero
        known_parkinson_loss = known_parkinson_values.mean() if known_parkinson_values.numel() else zero
        rejected_control_loss = rejected_control_values.mean() if rejected_control_values.numel() else zero
        rejected_parkinson_loss = rejected_parkinson_values.mean() if rejected_parkinson_values.numel() else zero

        if self.balance_groups:
            known_loss = self._mean_nonempty(
                [known_control_values, known_parkinson_values], zero
            )
            reject_loss = self._mean_nonempty(
                [rejected_control_values, rejected_parkinson_values], zero
            )
        else:
            known_values = torch.cat([known_control_values, known_parkinson_values])
            reject_values_nonempty = torch.cat(
                [rejected_control_values, rejected_parkinson_values]
            )
            known_loss = known_values.mean() if known_values.numel() else zero
            reject_loss = reject_values_nonempty.mean() if reject_values_nonempty.numel() else zero

        total_loss = known_loss + self.beta * reject_loss
        return {
            "known_control_loss": known_control_loss,
            "known_parkinson_loss": known_parkinson_loss,
            "rejected_clinical_control_loss": rejected_control_loss,
            "rejected_clinical_parkinson_loss": rejected_parkinson_loss,
            "known_loss": known_loss,
            "reject_loss": reject_loss,
            "total_loss": total_loss,
        }

    def forward(self, distances, targets, clinical_targets):
        return self.components(distances, targets, clinical_targets)["total_loss"]


def _validate_inputs(distances, targets, clinical_targets):
    if distances.ndim != 2 or distances.shape[1] != 2:
        raise ValueError("Expected distances with shape [N, 2]")
    if (not distances.is_floating_point() or not torch.isfinite(distances).all()
            or (distances < 0).any()):
        raise ValueError("Distances must be finite, floating-point and nonnegative")
    if targets.shape != (len(distances),) or clinical_targets.shape != targets.shape:
        raise ValueError("Expected one expert and one clinical label per sample")
    if targets.dtype != torch.long or clinical_targets.dtype != torch.long:
        raise ValueError("Labels must use torch.int64")
    if bool(((targets < 0) | (targets > 2)).any()):
        raise ValueError("Expert labels must use Control=0, Parkinson=1, Unknown=2")
    if bool(((clinical_targets < -1) | (clinical_targets > 1)).any()):
        raise ValueError("Clinical labels must use Unknown=-1, Control=0, Parkinson=1")
