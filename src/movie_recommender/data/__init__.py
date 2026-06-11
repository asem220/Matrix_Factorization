"""Data loading and preprocessing utilities for MovieLens datasets."""

from movie_recommender.data.loaders import (
    load_movielens_1m,
    load_movies,
    load_ratings,
    load_users,
)
from movie_recommender.data.preprocessing import (
    PreparedData,
    build_interaction_matrix,
    normalize_ratings,
    prepare_movielens_1m,
    split_ratings,
)

__all__ = [
    "PreparedData",
    "build_interaction_matrix",
    "load_movielens_1m",
    "load_movies",
    "load_ratings",
    "load_users",
    "normalize_ratings",
    "prepare_movielens_1m",
    "split_ratings",
]
