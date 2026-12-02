
from __future__ import annotations

from collections import defaultdict

from config import CLASS_NAMES
from utils.metrics import classification_metrics


def aggregate_participant_votes(image_rows: list[dict]) -> list[dict]:
    """Apply the thesis participant-level prediction rule without using references."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in image_rows:
        participant_id = str(row.get("participant_id", "")).strip()
        if not participant_id:
            raise ValueError("Every image row needs a participant_id")
        prediction = row.get("predicted_label")
        if prediction not in {"control", "parkinson", "unknown"}:
            raise ValueError(f"Invalid image prediction: {prediction!r}")
        grouped[participant_id].append(row)

    result = []
    for participant_id in sorted(grouped):
        rows = sorted(grouped[participant_id], key=lambda r: str(r.get("drawing_id", "")))
        predictions = [r["predicted_label"] for r in rows]
        n = len(predictions)
        n_pd = predictions.count("parkinson")
        n_control = predictions.count("control")
        if n_pd == n:
            predicted = "parkinson"
            reason = "all_images_parkinson"
        elif 2 * n_control >= n:
            predicted = "control"
            reason = "at_least_half_images_control"
        else:
            predicted = "unknown"
            reason = "conflicting_or_uncertain_image_votes"

        clinical = {str(r.get("clinical_label", "unknown")) for r in rows}
        clinical.discard("None")
        clinical.discard("")
        clinical_reference = next(iter(clinical)) if len(clinical) == 1 else "unknown"
        result.append({
            "participant_id": participant_id,
            "num_images": n,
            "control_votes": n_control,
            "parkinson_votes": n_pd,
            "unknown_votes": predictions.count("unknown"),
            "true_clinical_label": clinical_reference,
            "predicted_label": predicted,
            "decision_reason": reason,
        })
    return result


def aggregate_expert_reference(image_rows: list[dict], *, expert_label_key: str) -> tuple[list[dict], dict | None]:
    """Report a derived expert reference using the same voting rule as predictions.

    This is not an independently assigned participant-level clinical diagnosis.
    """
    labels = [str(row.get(expert_label_key, "")).strip().casefold() for row in image_rows]
    if any(label not in CLASS_NAMES for label in labels):
        raise ValueError(f"Every image prediction row must contain a valid {expert_label_key}")
    participants = aggregate_participant_votes(image_rows)
    expert_votes = aggregate_participant_votes([
        {**row, "predicted_label": label} for row, label in zip(image_rows, labels)
    ])
    expert = {row["participant_id"]: row["predicted_label"] for row in expert_votes}
    for row in participants:
        row["true_expert_label_derived"] = expert[row["participant_id"]]
    if not participants:
        return [], None
    metrics = classification_metrics(
        [CLASS_NAMES.index(row["true_expert_label_derived"]) for row in participants],
        [CLASS_NAMES.index(row["predicted_label"]) for row in participants], CLASS_NAMES,
    )
    metrics.update(sample_unit="participants", reference="expert_drawing_labels_aggregated_by_voting_rule")
    return participants, metrics
