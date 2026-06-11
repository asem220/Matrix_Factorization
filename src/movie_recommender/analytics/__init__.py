"""Analytics utilities for recommender experiments."""

from movie_recommender.analytics.metrics import relative_improvement, rmse
from movie_recommender.analytics.plotting import save_loss_curve_svg
from movie_recommender.analytics.reporting import save_metrics_report

__all__ = [
    "relative_improvement",
    "rmse",
    "save_loss_curve_svg",
    "save_metrics_report",
]
