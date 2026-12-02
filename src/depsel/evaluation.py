"""Shared validation metrics for predictions in the committed target order."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _average_precision(positive: np.ndarray, predicted_effect: np.ndarray) -> float:
    # Lower effects rank first. Take precision at the end of each tied group.
    order = np.argsort(predicted_effect, kind="stable")
    ranked_effect = predicted_effect[order]
    group_ends = np.r_[np.flatnonzero(ranked_effect[1:] != ranked_effect[:-1]), len(order) - 1]
    true_positives = np.cumsum(positive[order])[group_ends]
    recall_steps = np.diff(true_positives, prepend=0) / true_positives[-1]
    return float(np.dot(recall_steps, true_positives / (group_ends + 1)))


def validation_metrics(
    predictions: pd.DataFrame,
    gene_effect: pd.DataFrame,
    probability: pd.DataFrame,
    selective_targets: pd.Index,
) -> dict[str, float | int | None]:
    """Score aligned validation predictions according to protocol sections 3 and 6."""
    for observed in (gene_effect, probability):
        if not (predictions.index.equals(observed.index) and predictions.columns.equals(observed.columns)):
            raise ValueError("Predictions and labels must have identical rows and columns")
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError("All predictions must be finite")

    errors = predictions - gene_effect
    selective_errors = errors.loc[:, selective_targets].to_numpy()
    scores = predictions.loc[:, selective_targets].to_numpy()
    probabilities = probability.loc[:, selective_targets].to_numpy()
    measured = ~np.isnan(probabilities)
    if not np.array_equal(measured, ~np.isnan(selective_errors)):
        raise ValueError("Effect scores and dependency probabilities have different missing labels")
    if not measured.any():
        raise ValueError("There are no measured labels for the selective targets")

    average_precisions = []
    for line_scores, line_probabilities, observed in zip(scores, probabilities, measured, strict=True):
        positives = line_probabilities[observed] > 0.5
        if positives.any():
            average_precisions.append(_average_precision(positives, line_scores[observed]))

    values = errors.to_numpy()
    return {
        "mean_per_line_ap": float(np.mean(average_precisions)) if average_precisions else None,
        "lines_scored_for_ap": len(average_precisions),
        "lines_excluded_from_ap": len(scores) - len(average_precisions),
        "masked_mse": float(np.nanmean(np.square(values))),
        "masked_mae": float(np.nanmean(np.abs(values))),
        "selective_masked_mse": float(np.nanmean(np.square(selective_errors))),
    }
