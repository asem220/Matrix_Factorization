"""Training entry points and dataset adapters."""

from movie_recommender.training.data import RatingData, load_processed_rating_data

__all__ = ["RatingData", "load_processed_rating_data"]
