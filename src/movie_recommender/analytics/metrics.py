"""Evaluation metrics for recommender models."""

from __future__ import annotations

import numpy as np


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Compute root mean squared error.

    Args:
        actual: Ground-truth ratings.
        predicted: Predicted ratings aligned with `actual`.

    Returns:
        RMSE value as a Python float.

    Raises:
        ValueError: If the input arrays have different shapes or are empty.
    """
    actual_values = np.asarray(actual, dtype=np.float64)
    predicted_values = np.asarray(predicted, dtype=np.float64)

    if actual_values.shape != predicted_values.shape:
        raise ValueError("actual and predicted must have the same shape")
    if actual_values.size == 0:
        raise ValueError("RMSE is undefined for empty arrays")

    return float(np.sqrt(np.mean((actual_values - predicted_values) ** 2)))


def relative_improvement(baseline_rmse: float, candidate_rmse: float) -> float:
    """Compute relative RMSE improvement of a candidate over a baseline.

    Args:
        baseline_rmse: RMSE of the baseline model.
        candidate_rmse: RMSE of the candidate model.

    Returns:
        Relative improvement percentage.

    Raises:
        ValueError: If `baseline_rmse` is not positive.
    """
    if baseline_rmse <= 0:
        raise ValueError("baseline_rmse must be positive")
    return float(((baseline_rmse - candidate_rmse) / baseline_rmse) * 100.0)
