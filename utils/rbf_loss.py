from __future__ import annotations

import math

import torch
from torch import nn


CONTROL = 0
PARKINSON = 1
UNKNOWN = 2
MISSING_CLINICAL = -1

FOUR_GROUP_NAMES = (
    "known_control",
    "known_parkinson",
    "rejected_clinical_control",
    "rejected_clinical_parkinson",
)


def _validate_labels(
    targets: torch.Tensor,
    clinical_targets: torch.Tensor,
) -> None:
    """Validate expert and clinical labels used by the four-group objective."""
    if not isinstance(targets, torch.Tensor) or not isinstance(clinical_targets, torch.Tensor):
        raise TypeError("targets and clinical_targets must be torch.Tensor objects")
    if targets.ndim != 1 or clinical_targets.shape != targets.shape:
        raise ValueError("Expected one expert and one clinical label per sample")
    if targets.dtype != torch.long or clinical_targets.dtype != torch.long:
        raise ValueError("Labels must use torch.int64 (torch.long)")
    if targets.device != clinical_targets.device:
        raise ValueError("Expert and clinical labels must be on the same device")

    invalid_expert = (targets < CONTROL) | (targets > UNKNOWN)
    if bool(invalid_expert.any()):
        raise ValueError("Expert labels must use Control=0, Parkinson=1, Unknown=2")

    invalid_clinical = (
        (clinical_targets < MISSING_CLINICAL)
        | (clinical_targets > PARKINSON)
    )
    if bool(invalid_clinical.any()):
        raise ValueError("Clinical labels must use missing=-1, Control=0, Parkinson=1")

    unknown_without_origin = (
        (targets == UNKNOWN) & (clinical_targets == MISSING_CLINICAL)
    )
    if bool(unknown_without_origin.any()):
        raise ValueError(
            "Every expert-Unknown training sample needs a valid clinical origin "
            "for four-group training"
        )


def _group_masks(
    targets: torch.Tensor,
    clinical_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    unknown = targets == UNKNOWN
    return (
        targets == CONTROL,
        targets == PARKINSON,
        unknown & (clinical_targets == CONTROL),
        unknown & (clinical_targets == PARKINSON),
    )


def deep_rbf_group_counts(
    targets: torch.Tensor,
    clinical_targets: torch.Tensor,
) -> dict[str, int]:
    """Count the four mutually exclusive training groups."""
    _validate_labels(targets, clinical_targets)
    return {
        name: int(mask.sum().item())
        for name, mask in zip(
            FOUR_GROUP_NAMES,
            _group_masks(targets, clinical_targets),
        )
    }


def check_training_groups(
    targets: torch.Tensor,
    clinical_targets: torch.Tensor,
) -> dict[str, int]:
    """Require all four groups in a complete training split/fold."""
    counts = deep_rbf_group_counts(targets, clinical_targets)
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise ValueError(
            f"Training split is missing groups: {missing}. Counts: {counts}"
        )
    return counts


class DeepRBFLoss(nn.Module):
    """Four-group DeepRBF objective.

    Distance columns are [Control, Parkinson].

    Known Control:
        d_control + relu(known_margin - d_parkinson)

    Known Parkinson:
        d_parkinson + relu(known_margin - d_control)

    Expert-Unknown:
        relu(reject_margin - d_control)
        + relu(reject_margin - d_parkinson)

    The two known groups are averaged to form ``known_loss`` and the two
    rejected groups are averaged to form ``reject_loss``. The final objective
    is ``known_loss + beta * reject_loss``.

    The optional ranking term is an experimental extension, not the thesis
    objective. It penalizes known samples when d_wrong - d_correct is
    smaller than ranking_margin_fraction * known_margin. Weight zero
    preserves the original objective.
    """

    def __init__(
        self,
        known_margin: float = 1.0,
        reject_margin: float = 1.0,
        beta: float = 1.0,
        balance_groups: bool = True,
        require_all_groups: bool = False,
        ranking_weight: float = 0.0,
        ranking_margin_fraction: float = 0.25,
    ) -> None:
        super().__init__()

        try:
            known_margin = float(known_margin)
            reject_margin = float(reject_margin)
            beta = float(beta)
            ranking_weight = float(ranking_weight)
            ranking_margin_fraction = float(ranking_margin_fraction)
        except (TypeError, ValueError) as exc:
            raise ValueError("Margins, beta and ranking parameters must be numeric") from exc

        if any(
            not math.isfinite(value) or value <= 0
            for value in (known_margin, reject_margin)
        ):
            raise ValueError("Margins must be finite and positive")
        if not math.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and nonnegative")

        if not math.isfinite(ranking_weight) or ranking_weight < 0:
            raise ValueError("ranking_weight must be finite and nonnegative")
        if not math.isfinite(ranking_margin_fraction) or not 0 < ranking_margin_fraction <= 1:
            raise ValueError("ranking_margin_fraction must be in (0, 1]")
        self.ranking_weight = ranking_weight
        self.ranking_margin_fraction = ranking_margin_fraction
        self.ranking_margin = ranking_margin_fraction * known_margin

        self.known_margin = known_margin
        self.reject_margin = reject_margin
        self.beta = beta
        self.balance_groups = bool(balance_groups)
        self.require_all_groups = bool(require_all_groups)

    @staticmethod
    def _mean_nonempty(
        values: tuple[torch.Tensor, ...],
        zero: torch.Tensor,
    ) -> torch.Tensor:
        nonempty = [value.mean() for value in values if value.numel() > 0]
        return torch.stack(nonempty).mean() if nonempty else zero

    def components(
        self,
        distances: torch.Tensor,
        targets: torch.Tensor,
        clinical_targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return differentiable per-group and combined losses."""
        _validate_inputs(distances, targets, clinical_targets)

        if distances.shape[0] == 0:
            raise ValueError("DeepRBFLoss cannot be computed on an empty batch")

        masks = _group_masks(targets, clinical_targets)
        counts = {
            name: int(mask.sum().item())
            for name, mask in zip(FOUR_GROUP_NAMES, masks)
        }
        missing = [name for name, count in counts.items() if count == 0]
        if self.require_all_groups and missing:
            raise ValueError(
                "DeepRBF loss requires all four groups in this batch. "
                f"Missing groups: {missing}; observed counts: {counts}."
            )

        (
            known_control_mask,
            known_parkinson_mask,
            rejected_control_mask,
            rejected_parkinson_mask,
        ) = masks

        d_control, d_parkinson = distances.unbind(dim=1)

        # A differentiable zero is returned for absent groups in permissive
        # mini-batch mode. It remains connected to the distances graph.
        zero = distances.reshape(-1)[:0].sum()

        known_control_values = (
            d_control[known_control_mask]
            + torch.relu(
                self.known_margin - d_parkinson[known_control_mask]
            )
        )
        known_parkinson_values = (
            d_parkinson[known_parkinson_mask]
            + torch.relu(
                self.known_margin - d_control[known_parkinson_mask]
            )
        )

        # Relative separation: same class membership and absolute hinges as before.
        ranking_control = torch.relu(
            self.ranking_margin + d_control[known_control_mask]
            - d_parkinson[known_control_mask]
        )
        ranking_parkinson = torch.relu(
            self.ranking_margin + d_parkinson[known_parkinson_mask]
            - d_control[known_parkinson_mask]
        )
        if self.ranking_weight:
            known_control_values = known_control_values + self.ranking_weight * ranking_control
            known_parkinson_values = known_parkinson_values + self.ranking_weight * ranking_parkinson
        if self.balance_groups:
            ranking_loss = self._mean_nonempty((ranking_control, ranking_parkinson), zero)
        else:
            ranking_values = torch.cat((ranking_control, ranking_parkinson))
            ranking_loss = ranking_values.mean() if ranking_values.numel() else zero

        rejected_values = torch.relu(
            self.reject_margin - distances
        ).sum(dim=1)
        rejected_control_values = rejected_values[rejected_control_mask]
        rejected_parkinson_values = rejected_values[rejected_parkinson_mask]

        known_control_loss = (
            known_control_values.mean()
            if known_control_values.numel()
            else zero
        )
        known_parkinson_loss = (
            known_parkinson_values.mean()
            if known_parkinson_values.numel()
            else zero
        )
        rejected_control_loss = (
            rejected_control_values.mean()
            if rejected_control_values.numel()
            else zero
        )
        rejected_parkinson_loss = (
            rejected_parkinson_values.mean()
            if rejected_parkinson_values.numel()
            else zero
        )

        if self.balance_groups:
            known_loss = self._mean_nonempty(
                (known_control_values, known_parkinson_values),
                zero,
            )
            reject_loss = self._mean_nonempty(
                (rejected_control_values, rejected_parkinson_values),
                zero,
            )
        else:
            known_values = torch.cat(
                (known_control_values, known_parkinson_values),
                dim=0,
            )
            reject_values = torch.cat(
                (rejected_control_values, rejected_parkinson_values),
                dim=0,
            )
            known_loss = known_values.mean() if known_values.numel() else zero
            reject_loss = reject_values.mean() if reject_values.numel() else zero

        total_loss = known_loss + self.beta * reject_loss

        return {
            "known_control_loss": known_control_loss,
            "known_parkinson_loss": known_parkinson_loss,
            "rejected_clinical_control_loss": rejected_control_loss,
            "rejected_clinical_parkinson_loss": rejected_parkinson_loss,
            "known_loss": known_loss,
            "ranking_loss": ranking_loss,  # unweighted diagnostic (already included in known_loss if enabled)
            "reject_loss": reject_loss,
            "total_loss": total_loss,
        }

    def forward(
        self,
        distances: torch.Tensor,
        targets: torch.Tensor,
        clinical_targets: torch.Tensor,
    ) -> torch.Tensor:
        return self.components(
            distances,
            targets,
            clinical_targets,
        )["total_loss"]


def _validate_inputs(
    distances: torch.Tensor,
    targets: torch.Tensor,
    clinical_targets: torch.Tensor,
) -> None:
    if not isinstance(distances, torch.Tensor):
        raise TypeError("distances must be a torch.Tensor")
    if distances.ndim != 2 or distances.shape[1] != 2:
        raise ValueError("Expected distances with shape [N, 2]")
    if (
        not distances.is_floating_point()
        or not bool(torch.isfinite(distances).all())
        or bool((distances < 0).any())
    ):
        raise ValueError(
            "Distances must be finite, floating-point and nonnegative"
        )

    if not isinstance(targets, torch.Tensor) or not isinstance(
        clinical_targets, torch.Tensor
    ):
        raise TypeError("targets and clinical_targets must be torch.Tensor objects")
    if targets.shape != (distances.shape[0],):
        raise ValueError("Expected one expert label per distance row")
    if clinical_targets.shape != targets.shape:
        raise ValueError("Expected one clinical label per distance row")
    if targets.device != distances.device:
        raise ValueError("Distances and expert labels must be on the same device")
    if clinical_targets.device != distances.device:
        raise ValueError("Distances and clinical labels must be on the same device")

    _validate_labels(targets, clinical_targets)
