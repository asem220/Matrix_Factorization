"""Reporting helpers for recommender experiments."""

from __future__ import annotations

import json
from pathlib import Path

from movie_recommender.analytics.metrics import relative_improvement


def save_metrics_report(
    svd_rmse: float,
    pmf_rmse: float,
    path: str | Path,
    ndigits: int = 6,
) -> dict[str, float]:
    """Save the required JSON report for SVD and PMF evaluation.

    Args:
        svd_rmse: SVD RMSE on the test set.
        pmf_rmse: PMF RMSE on the test set.
        path: Destination JSON path.
        ndigits: Number of decimal places to keep in the report.

    Returns:
        Report dictionary written to disk.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "SVD_RMSE": round(float(svd_rmse), ndigits),
        "PMF_RMSE": round(float(pmf_rmse), ndigits),
        "PMF_vs_SVD_improvement_%": round(relative_improvement(svd_rmse, pmf_rmse), ndigits),
    }
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return report
