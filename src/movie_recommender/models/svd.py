"""Classical matrix factorization with randomized truncated SVD."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from movie_recommender.training.data import RatingData


@dataclass
class SVDRecommender:
    """Bias-aware truncated SVD recommender.

    The model first learns a regularized baseline:

    `rating ~= global_mean + user_bias + item_bias`

    Then it decomposes the sparse observed residual matrix with missing entries
    set to zero. This keeps the SVD step classical and deterministic enough for
    a CPU prototype, while giving a stronger baseline than raw mean imputation.
    """

    n_factors: int = 50
    bias_regularization: float = 30.0
    bias_epochs: int = 2
    n_oversamples: int = 0
    n_power_iterations: int = 1
    random_state: int = 42
    rating_min: float = 1.0
    rating_max: float = 5.0

    global_mean_: float | None = None
    user_bias_: np.ndarray | None = None
    item_bias_: np.ndarray | None = None
    user_factors_: np.ndarray | None = None
    item_factors_: np.ndarray | None = None

    def fit(self, data: RatingData) -> "SVDRecommender":
        """Fit the SVD recommender on sparse training ratings.

        Args:
            data: Processed sparse rating data.

        Returns:
            Fitted model instance.
        """
        if self.n_factors <= 0:
            raise ValueError("n_factors must be positive")

        train_users = data.train_user_indices
        train_movies = data.train_movie_indices
        train_values = data.train_values.astype(np.float32)

        self.global_mean_ = float(train_values.mean())
        self.user_bias_, self.item_bias_ = self._fit_biases(
            train_users,
            train_movies,
            train_values,
            num_users=data.num_users,
            num_movies=data.num_movies,
        )

        residual_matrix = np.zeros((data.num_users, data.num_movies), dtype=np.float32)
        baseline = self._predict_baseline(train_users, train_movies)
        residual_matrix[train_users, train_movies] = train_values - baseline

        max_rank = min(residual_matrix.shape)
        rank = min(self.n_factors, max_rank)
        u_matrix, singular_values, vt_matrix = _randomized_svd(
            residual_matrix,
            n_components=rank,
            n_oversamples=self.n_oversamples,
            n_power_iterations=self.n_power_iterations,
            random_state=self.random_state,
        )

        sqrt_singular_values = np.sqrt(singular_values).astype(np.float32)
        self.user_factors_ = (u_matrix * sqrt_singular_values).astype(np.float32)
        self.item_factors_ = (vt_matrix.T * sqrt_singular_values).astype(np.float32)
        return self

    def predict_pairs(self, user_indices: np.ndarray, movie_indices: np.ndarray) -> np.ndarray:
        """Predict ratings for aligned user/movie index pairs.

        Args:
            user_indices: Internal user indices.
            movie_indices: Internal movie indices.

        Returns:
            Clipped predicted ratings.
        """
        self._ensure_fitted()
        predictions = self._predict_baseline(user_indices, movie_indices)
        interactions = np.sum(
            self.user_factors_[user_indices] * self.item_factors_[movie_indices],
            axis=1,
        )
        predictions = predictions + interactions
        return np.clip(predictions, self.rating_min, self.rating_max).astype(np.float32)

    def full_prediction_matrix(self) -> np.ndarray:
        """Generate the full dense user-item prediction matrix.

        Returns:
            Dense matrix of clipped predictions with shape `(num_users, num_movies)`.
        """
        self._ensure_fitted()
        predictions = self.user_factors_ @ self.item_factors_.T
        predictions = predictions.astype(np.float32, copy=False)
        predictions += np.float32(self.global_mean_)
        predictions += self.user_bias_.astype(np.float32)[:, None]
        predictions += self.item_bias_.astype(np.float32)[None, :]
        np.clip(predictions, self.rating_min, self.rating_max, out=predictions)
        return predictions

    def save_predictions(self, user_ids: np.ndarray, movie_ids: np.ndarray, path: str | Path) -> None:
        """Save the full prediction matrix with aligned MovieLens axes.

        Args:
            user_ids: External user IDs aligned with prediction rows.
            movie_ids: External movie IDs aligned with prediction columns.
            path: Destination `.npz` path.
        """
        predictions = self.full_prediction_matrix()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            predictions=predictions,
            user_ids=user_ids.astype(np.int64),
            movie_ids=movie_ids.astype(np.int64),
        )

    def _fit_biases(
        self,
        user_indices: np.ndarray,
        movie_indices: np.ndarray,
        ratings: np.ndarray,
        num_users: int,
        num_movies: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit regularized user and item biases with alternating updates."""
        user_bias = np.zeros(num_users, dtype=np.float32)
        item_bias = np.zeros(num_movies, dtype=np.float32)
        user_counts = np.bincount(user_indices, minlength=num_users).astype(np.float32)
        item_counts = np.bincount(movie_indices, minlength=num_movies).astype(np.float32)

        for _ in range(self.bias_epochs):
            user_residuals = ratings - self.global_mean_ - item_bias[movie_indices]
            user_sums = np.bincount(
                user_indices,
                weights=user_residuals,
                minlength=num_users,
            ).astype(np.float32)
            user_bias = user_sums / (self.bias_regularization + user_counts)

            item_residuals = ratings - self.global_mean_ - user_bias[user_indices]
            item_sums = np.bincount(
                movie_indices,
                weights=item_residuals,
                minlength=num_movies,
            ).astype(np.float32)
            item_bias = item_sums / (self.bias_regularization + item_counts)

        return user_bias, item_bias

    def _predict_baseline(self, user_indices: np.ndarray, movie_indices: np.ndarray) -> np.ndarray:
        """Predict only the global/user/item bias baseline."""
        return (
            np.float32(self.global_mean_)
            + self.user_bias_[user_indices]
            + self.item_bias_[movie_indices]
        )

    def _ensure_fitted(self) -> None:
        """Raise a clear error when prediction is requested before fitting."""
        if (
            self.global_mean_ is None
            or self.user_bias_ is None
            or self.item_bias_ is None
            or self.user_factors_ is None
            or self.item_factors_ is None
        ):
            raise RuntimeError("SVDRecommender must be fitted before prediction")


def _randomized_svd(
    matrix: np.ndarray,
    n_components: int,
    n_oversamples: int,
    n_power_iterations: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a truncated randomized SVD using NumPy only.

    Args:
        matrix: Dense matrix to decompose.
        n_components: Target rank.
        n_oversamples: Extra random basis vectors for numerical stability.
        n_power_iterations: Number of power iterations.
        random_state: Random seed.

    Returns:
        Tuple `(U, S, Vt)` truncated to `n_components`.
    """
    if n_components <= 0:
        raise ValueError("n_components must be positive")

    rng = np.random.default_rng(random_state)
    num_random = min(n_components + n_oversamples, min(matrix.shape))
    random_projection = rng.normal(size=(matrix.shape[1], num_random)).astype(np.float32)

    sample = matrix @ random_projection
    q_matrix, _ = np.linalg.qr(sample, mode="reduced")

    for _ in range(n_power_iterations):
        z_matrix, _ = np.linalg.qr(matrix.T @ q_matrix, mode="reduced")
        q_matrix, _ = np.linalg.qr(matrix @ z_matrix, mode="reduced")

    small_matrix = q_matrix.T @ matrix
    u_hat, singular_values, vt_matrix = np.linalg.svd(small_matrix, full_matrices=False)
    u_matrix = q_matrix @ u_hat

    return (
        u_matrix[:, :n_components].astype(np.float32),
        singular_values[:n_components].astype(np.float32),
        vt_matrix[:n_components, :].astype(np.float32),
    )
