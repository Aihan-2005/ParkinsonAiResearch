"""Balanced four-group sampling and per-epoch augmented feature extraction.

The WideResNet is frozen. This module extracts features without building a
backbone autograd graph, then returns ordinary (non-inference) tensors so the
trainable DeepRBF head can save them for its own backward pass.
"""
from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader, Subset

from utils.rbf_loss import FOUR_GROUP_NAMES, deep_rbf_group_counts
from utils.representation_pipeline import FeatureSet


_CLINICAL_TO_INDEX = {"control": 0, "parkinson": 1}


def labels_from_dataset_rows(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Read expert and clinical labels without loading/transforming image pixels."""
    expert_to_index = {"control": 0, "parkinson": 1, "unknown": 2}
    expert_values: list[int] = []
    clinical_values: list[int] = []
    for row in rows:
        expert = str(row.get("_label_name", "")).strip().casefold()
        if expert not in expert_to_index:
            raise ValueError(f"Invalid expert training label in manifest row: {expert!r}")
        clinical_name = str(
            row.get("clinical_label_recorded") or row.get("cohort") or "unknown"
        ).strip().casefold()
        expert_values.append(expert_to_index[expert])
        clinical_values.append(_CLINICAL_TO_INDEX.get(clinical_name, -1))
    targets = torch.tensor(expert_values, dtype=torch.long)
    clinical_targets = torch.tensor(clinical_values, dtype=torch.long)
    deep_rbf_group_counts(targets, clinical_targets)  # validates unknown origins
    return targets, clinical_targets


def balanced_four_group_indices(
    targets: torch.Tensor,
    clinical_targets: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Oversample minority groups with replacement to the largest group size.

    Every original member of each group is retained once. Only the additional
    minority-group members are sampled with replacement. Empty groups remain
    empty; the caller decides whether that is permitted as an ablation.
    """
    counts = deep_rbf_group_counts(targets.cpu(), clinical_targets.cpu())
    target_count = max(counts.values(), default=0)
    if target_count < 1:
        raise ValueError("Cannot oversample an empty four-group training set")

    expert = targets.cpu()
    clinical = clinical_targets.cpu()
    unknown = expert == 2
    masks = {
        "known_control": expert == 0,
        "known_parkinson": expert == 1,
        "rejected_clinical_control": unknown & (clinical == 0),
        "rejected_clinical_parkinson": unknown & (clinical == 1),
    }
    pieces: list[torch.Tensor] = []
    sampled_counts: dict[str, int] = {}
    for name in FOUR_GROUP_NAMES:
        indices = torch.nonzero(masks[name], as_tuple=False).flatten()
        count = int(indices.numel())
        sampled_counts[name] = target_count if count else 0
        if count == 0:
            continue
        if count < target_count:
            extra_positions = torch.randint(
                low=0,
                high=count,
                size=(target_count - count,),
                generator=generator,
            )
            indices = torch.cat((indices, indices[extra_positions]))
        pieces.append(indices)

    combined = torch.cat(pieces)
    permutation = torch.randperm(combined.numel(), generator=generator)
    return combined[permutation], sampled_counts


def balanced_four_group_batches(
    targets: torch.Tensor,
    clinical_targets: torch.Tensor,
    *,
    samples_per_group_per_batch: int = 8,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor], dict[str, int]]:
    """Build mini-batches with the same number of examples from all four groups.

    Every original sample in each group appears at least once per epoch. Smaller
    groups are oversampled with replacement to a multiple of the per-group
    batch size. Each returned batch therefore contains all four groups, allowing
    the four-group loss to be computed consistently at every optimizer step.
    """
    if samples_per_group_per_batch < 1:
        raise ValueError("samples_per_group_per_batch must be positive")

    counts = deep_rbf_group_counts(targets.cpu(), clinical_targets.cpu())
    missing = [name for name in FOUR_GROUP_NAMES if counts[name] == 0]
    if missing:
        raise ValueError(
            "Balanced four-group mini-batches require all four groups; "
            f"missing={missing}, counts={counts}"
        )

    expert = targets.detach().cpu()
    clinical = clinical_targets.detach().cpu()
    unknown = expert == 2
    masks = {
        "known_control": expert == 0,
        "known_parkinson": expert == 1,
        "rejected_clinical_control": unknown & (clinical == 0),
        "rejected_clinical_parkinson": unknown & (clinical == 1),
    }
    largest_group = max(counts.values())
    steps = math.ceil(largest_group / samples_per_group_per_batch)
    target_per_group = steps * samples_per_group_per_batch

    group_epoch_indices: dict[str, torch.Tensor] = {}
    for name in FOUR_GROUP_NAMES:
        indices = torch.nonzero(masks[name], as_tuple=False).flatten()
        permutation = torch.randperm(indices.numel(), generator=generator)
        indices = indices[permutation]
        if indices.numel() < target_per_group:
            extra_positions = torch.randint(
                low=0,
                high=indices.numel(),
                size=(target_per_group - indices.numel(),),
                generator=generator,
            )
            indices = torch.cat([indices, indices[extra_positions]])
        # Mix original and replacement draws across all mini-batches.
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        group_epoch_indices[name] = indices

    batches: list[torch.Tensor] = []
    for step in range(steps):
        start = step * samples_per_group_per_batch
        end = start + samples_per_group_per_batch
        pieces = [group_epoch_indices[name][start:end] for name in FOUR_GROUP_NAMES]
        batch = torch.cat(pieces)
        batch = batch[torch.randperm(batch.numel(), generator=generator)]
        batches.append(batch)

    sampled_counts = {
        name: target_per_group for name in FOUR_GROUP_NAMES
    }
    return batches, sampled_counts


@torch.no_grad()
def extract_augmented_epoch_features(
    backbone: torch.nn.Module,
    dataset,
    indices: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 8,
) -> FeatureSet:
    """Re-embed an oversampled, randomly augmented training view for one epoch.

    IMPORTANT: use ``no_grad`` rather than ``inference_mode``. Tensors created
    inside inference mode cannot be saved by autograd when the trainable RBF
    head computes gradients with respect to its parameters. ``no_grad`` keeps
    feature extraction efficient while returning ordinary tensors that can be
    consumed by the head's backward pass on both CPU and CUDA.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    indices = torch.as_tensor(indices, dtype=torch.long, device="cpu").flatten()
    if indices.numel() == 0:
        raise ValueError("An epoch cannot be built from zero training samples")
    if bool((indices < 0).any()) or bool((indices >= len(dataset)).any()):
        raise ValueError("Oversampling indices fall outside the training dataset")

    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    feature_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    clinical_values: list[int] = []
    rows: list[dict] = []
    feature_dim = int(getattr(backbone, "feature_dim", 2048))
    backbone.eval()

    for batch in loader:
        images = batch["image"].to(device, non_blocking=(device.type == "cuda"))
        features = backbone.forward_features(images).detach().cpu()
        if features.shape != (len(batch["label"]), feature_dim):
            raise ValueError(
                f"Baseline returned {tuple(features.shape)}; expected [N, {feature_dim}]"
            )
        if not torch.isfinite(features).all():
            raise ValueError("Augmented baseline features contain NaN or Inf")
        feature_parts.append(features)
        target_parts.append(batch["label"].cpu())
        for index, clinical_name in enumerate(batch["clinical_label"]):
            clinical_values.append(
                _CLINICAL_TO_INDEX.get(str(clinical_name).strip().casefold(), -1)
            )
            rows.append({
                key: str(batch[key][index])
                for key in (
                    "drawing_id", "participant_id", "image_name", "image_path",
                    "clinical_label",
                )
            })

    result = FeatureSet(
        features=torch.cat(feature_parts),
        targets=torch.cat(target_parts),
        clinical_targets=torch.tensor(clinical_values, dtype=torch.long),
        rows=rows,
    )
    if torch.is_inference(result.features):
        raise RuntimeError("Feature extraction returned inference tensors; expected ordinary tensors")
    return result
