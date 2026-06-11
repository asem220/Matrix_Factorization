"""Preprocessing pipeline for MovieLens recommender experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from movie_recommender.data.loaders import load_movielens_1m


RANDOM_STATE = 42
RATING_MIN = 1.0
RATING_MAX = 5.0


@dataclass(frozen=True)
class PreparedData:
    """Container with normalized MovieLens data and aligned interaction matrices.

    Attributes:
        users: Cleaned users table.
        movies: Cleaned movies table.
        ratings: Full normalized ratings table.
        train_ratings: Normalized ratings assigned to the training split.
        test_ratings: Normalized ratings assigned to the test split.
        interaction_matrix: Full user-item matrix with `NaN` for missing ratings.
        train_matrix: Training user-item matrix aligned to `interaction_matrix`.
        test_matrix: Test user-item matrix aligned to `interaction_matrix`.
    """

    users: pd.DataFrame
    movies: pd.DataFrame
    ratings: pd.DataFrame
    train_ratings: pd.DataFrame
    test_ratings: pd.DataFrame
    interaction_matrix: pd.DataFrame
    train_matrix: pd.DataFrame
    test_matrix: pd.DataFrame


def normalize_ratings(
    ratings: pd.DataFrame,
    rating_col: str = "rating",
    target_min: float = RATING_MIN,
    target_max: float = RATING_MAX,
) -> pd.DataFrame:
    """Normalize ratings into the requested numeric interval.

    MovieLens 1M ratings already use the 1-5 scale. This function still performs
    a defensive min-max rescale when an input table uses another range, and clips
    the final values to guarantee model-ready bounds.

    Args:
        ratings: Ratings dataframe.
        rating_col: Name of the rating value column.
        target_min: Lower bound of the normalized scale.
        target_max: Upper bound of the normalized scale.

    Returns:
        Copy of `ratings` with normalized floating-point values.

    Raises:
        ValueError: If `target_min >= target_max` or if the source ratings are
            constant and outside the target interval.
    """
    if target_min >= target_max:
        raise ValueError("target_min must be smaller than target_max")

    normalized = ratings.dropna(subset=[rating_col]).copy()
    normalized[rating_col] = normalized[rating_col].astype(float)

    source_min = float(normalized[rating_col].min())
    source_max = float(normalized[rating_col].max())
    already_in_target_range = source_min >= target_min and source_max <= target_max

    if not already_in_target_range:
        if np.isclose(source_min, source_max):
            raise ValueError("Cannot min-max normalize constant ratings outside target interval")
        normalized[rating_col] = (
            (normalized[rating_col] - source_min)
            / (source_max - source_min)
            * (target_max - target_min)
            + target_min
        )

    normalized[rating_col] = normalized[rating_col].clip(target_min, target_max)
    return normalized.reset_index(drop=True)


def split_ratings(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rating rows into reproducible train and test samples.

    Args:
        ratings: Normalized ratings dataframe.
        test_size: Fraction of ratings to reserve for evaluation.
        random_state: Fixed seed for reproducibility.

    Returns:
        Tuple of `(train_ratings, test_ratings)` dataframes.

    Raises:
        ValueError: If `test_size` is not in the `(0, 1)` interval.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    shuffled_indices = rng.permutation(len(ratings))
    test_count = int(np.ceil(len(ratings) * test_size))
    test_indices = shuffled_indices[:test_count]
    train_indices = shuffled_indices[test_count:]

    train_ratings = ratings.iloc[train_indices]
    test_ratings = ratings.iloc[test_indices]
    return train_ratings.reset_index(drop=True), test_ratings.reset_index(drop=True)


def build_interaction_matrix(
    ratings: pd.DataFrame,
    user_ids: np.ndarray | list[int] | None = None,
    movie_ids: np.ndarray | list[int] | None = None,
    rating_col: str = "rating",
) -> pd.DataFrame:
    """Build a user-item interaction matrix from long-form ratings.

    Args:
        ratings: Dataframe containing `user_id`, `movie_id`, and a rating column.
        user_ids: Optional ordered user axis. When omitted, sorted unique users
            from `ratings` are used.
        movie_ids: Optional ordered item axis. When omitted, sorted unique movies
            from `ratings` are used.
        rating_col: Name of the rating value column.

    Returns:
        Dataframe indexed by `user_id`, with `movie_id` columns and `NaN` for
        missing interactions.
    """
    if user_ids is None:
        user_ids = np.sort(ratings["user_id"].unique())
    if movie_ids is None:
        movie_ids = np.sort(ratings["movie_id"].unique())

    matrix = ratings.pivot_table(
        index="user_id",
        columns="movie_id",
        values=rating_col,
        aggfunc="mean",
    )
    matrix = matrix.reindex(index=user_ids, columns=movie_ids)
    matrix.index.name = "user_id"
    matrix.columns.name = "movie_id"
    return matrix.astype(np.float32)


def save_matrix_npz(matrix: pd.DataFrame, path: str | Path) -> None:
    """Save an interaction matrix and its axes to a compressed binary artifact.

    Args:
        matrix: User-item matrix to persist.
        path: Destination `.npz` path.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        matrix=matrix.to_numpy(dtype=np.float32),
        user_ids=matrix.index.to_numpy(dtype=np.int64),
        movie_ids=matrix.columns.to_numpy(dtype=np.int64),
    )


def save_prepared_data(prepared: PreparedData, output_dir: str | Path, metadata: dict[str, Any]) -> None:
    """Persist normalized ratings, aligned matrices, and preparation metadata.

    Args:
        prepared: Prepared data container returned by the preprocessing pipeline.
        output_dir: Directory where artifacts will be written.
        metadata: JSON-serializable preparation metadata.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    prepared.ratings.to_csv(output_path / "ratings_normalized.csv", index=False)
    prepared.train_ratings.to_csv(output_path / "train_ratings.csv", index=False)
    prepared.test_ratings.to_csv(output_path / "test_ratings.csv", index=False)

    save_matrix_npz(prepared.interaction_matrix, output_path / "interaction_matrix.npz")
    save_matrix_npz(prepared.train_matrix, output_path / "train_matrix.npz")
    save_matrix_npz(prepared.test_matrix, output_path / "test_matrix.npz")

    with (output_path / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)


def prepare_movielens_1m(
    raw_dir: str | Path,
    output_dir: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> PreparedData:
    """Run the MovieLens 1M preprocessing pipeline.

    The pipeline loads raw tables, removes null rows, normalizes ratings to the
    1-5 interval, creates a reproducible train/test split, builds aligned
    interaction matrices, and optionally persists artifacts.

    Args:
        raw_dir: Directory containing the MovieLens 1M raw `.dat` files.
        output_dir: Optional directory for processed artifacts.
        test_size: Fraction of ratings to reserve for the test split.
        random_state: Random seed used by the row-level train/test split.

    Returns:
        Prepared data container.
    """
    users, movies, ratings = load_movielens_1m(raw_dir)
    ratings = normalize_ratings(ratings)
    train_ratings, test_ratings = split_ratings(
        ratings,
        test_size=test_size,
        random_state=random_state,
    )

    user_ids = np.sort(ratings["user_id"].unique())
    movie_ids = np.sort(ratings["movie_id"].unique())

    interaction_matrix = build_interaction_matrix(ratings, user_ids=user_ids, movie_ids=movie_ids)
    train_matrix = build_interaction_matrix(train_ratings, user_ids=user_ids, movie_ids=movie_ids)
    test_matrix = build_interaction_matrix(test_ratings, user_ids=user_ids, movie_ids=movie_ids)

    prepared = PreparedData(
        users=users,
        movies=movies,
        ratings=ratings,
        train_ratings=train_ratings,
        test_ratings=test_ratings,
        interaction_matrix=interaction_matrix,
        train_matrix=train_matrix,
        test_matrix=test_matrix,
    )

    if output_dir is not None:
        metadata = {
            "dataset": "MovieLens 1M",
            "random_state": random_state,
            "test_size": test_size,
            "rating_min": RATING_MIN,
            "rating_max": RATING_MAX,
            "num_users": int(len(user_ids)),
            "num_movies": int(len(movie_ids)),
            "num_ratings": int(len(ratings)),
            "num_train_ratings": int(len(train_ratings)),
            "num_test_ratings": int(len(test_ratings)),
            "matrix_shape": [int(interaction_matrix.shape[0]), int(interaction_matrix.shape[1])],
            "artifacts": {
                "ratings_normalized": "ratings_normalized.csv",
                "train_ratings": "train_ratings.csv",
                "test_ratings": "test_ratings.csv",
                "interaction_matrix": "interaction_matrix.npz",
                "train_matrix": "train_matrix.npz",
                "test_matrix": "test_matrix.npz",
            },
        }
        save_prepared_data(prepared, output_dir, metadata)

    return prepared
