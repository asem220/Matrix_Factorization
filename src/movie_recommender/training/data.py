"""Dataset adapters for model training on processed MovieLens artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RatingData:
    """Sparse train/test ratings with dense axis metadata.

    Attributes:
        train_ratings: Long-form normalized training ratings.
        test_ratings: Long-form normalized test ratings.
        user_ids: Ordered external MovieLens user IDs.
        movie_ids: Ordered external MovieLens movie IDs.
        train_user_indices: Internal zero-based user indices for train rows.
        train_movie_indices: Internal zero-based movie indices for train rows.
        train_values: Normalized train rating values.
        test_user_indices: Internal zero-based user indices for test rows.
        test_movie_indices: Internal zero-based movie indices for test rows.
        test_values: Normalized test rating values.
    """

    train_ratings: pd.DataFrame
    test_ratings: pd.DataFrame
    user_ids: np.ndarray
    movie_ids: np.ndarray
    train_user_indices: np.ndarray
    train_movie_indices: np.ndarray
    train_values: np.ndarray
    test_user_indices: np.ndarray
    test_movie_indices: np.ndarray
    test_values: np.ndarray

    @property
    def num_users(self) -> int:
        """Number of users in the aligned matrix axes."""
        return int(len(self.user_ids))

    @property
    def num_movies(self) -> int:
        """Number of movies in the aligned matrix axes."""
        return int(len(self.movie_ids))


def load_processed_rating_data(processed_dir: str | Path) -> RatingData:
    """Load processed train/test ratings and matrix axes.

    Args:
        processed_dir: Directory produced by `prepare_movielens_1m`.

    Returns:
        Sparse rating data ready for SVD and PMF training.

    Raises:
        FileNotFoundError: If required processed artifacts are missing.
        ValueError: If a rating references a user or movie outside the saved axes.
    """
    processed_path = Path(processed_dir)
    train_path = processed_path / "train_ratings.csv"
    test_path = processed_path / "test_ratings.csv"
    matrix_path = processed_path / "train_matrix.npz"

    for path in [train_path, test_path, matrix_path]:
        if not path.exists():
            raise FileNotFoundError(f"Processed artifact not found: {path}")

    train_ratings = pd.read_csv(train_path)
    test_ratings = pd.read_csv(test_path)

    with np.load(matrix_path) as matrix_data:
        user_ids = matrix_data["user_ids"].astype(np.int64)
        movie_ids = matrix_data["movie_ids"].astype(np.int64)

    user_to_index = {int(user_id): idx for idx, user_id in enumerate(user_ids)}
    movie_to_index = {int(movie_id): idx for idx, movie_id in enumerate(movie_ids)}

    train_user_indices = _map_ids(train_ratings["user_id"], user_to_index, "user_id")
    train_movie_indices = _map_ids(train_ratings["movie_id"], movie_to_index, "movie_id")
    test_user_indices = _map_ids(test_ratings["user_id"], user_to_index, "user_id")
    test_movie_indices = _map_ids(test_ratings["movie_id"], movie_to_index, "movie_id")

    return RatingData(
        train_ratings=train_ratings,
        test_ratings=test_ratings,
        user_ids=user_ids,
        movie_ids=movie_ids,
        train_user_indices=train_user_indices,
        train_movie_indices=train_movie_indices,
        train_values=train_ratings["rating"].to_numpy(dtype=np.float32),
        test_user_indices=test_user_indices,
        test_movie_indices=test_movie_indices,
        test_values=test_ratings["rating"].to_numpy(dtype=np.float32),
    )


def _map_ids(values: pd.Series, mapping: dict[int, int], name: str) -> np.ndarray:
    """Map external IDs to internal indices and validate coverage."""
    mapped = values.map(mapping)
    if mapped.isna().any():
        missing = values[mapped.isna()].drop_duplicates().head(5).tolist()
        raise ValueError(f"Unknown {name} values in ratings: {missing}")
    return mapped.to_numpy(dtype=np.int32)
