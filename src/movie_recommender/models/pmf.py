"""Probabilistic Matrix Factorization implemented with NumPy minibatch Adam."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from movie_recommender.training.data import RatingData


@dataclass
class PMFRecommender:
    """Bias-aware Probabilistic Matrix Factorization recommender.

    The model optimizes observed ratings only:

    `rating ~= global_mean + user_bias + item_bias + user_factor dot item_factor`

    Gaussian priors over latent factors are represented by L2 regularization.
    Biases are regularized separately because they should usually be penalized
    less aggressively than high-dimensional latent vectors.
    """

    n_factors: int = 50
    learning_rate: float = 0.003
    latent_regularization: float = 0.05
    bias_regularization: float = 0.01
    epochs: int = 30
    batch_size: int = 65536
    init_std: float = 0.005
    initial_bias_regularization: float = 10.0
    initial_bias_epochs: int = 15
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    random_state: int = 42
    rating_min: float = 1.0
    rating_max: float = 5.0
    verbose: bool = True

    global_mean_: float | None = None
    user_bias_: np.ndarray | None = None
    item_bias_: np.ndarray | None = None
    user_factors_: np.ndarray | None = None
    item_factors_: np.ndarray | None = None
    loss_history_: list[float] = field(default_factory=list)

    def fit(self, data: RatingData) -> "PMFRecommender":
        """Fit PMF parameters on sparse training ratings.

        Args:
            data: Processed sparse rating data.

        Returns:
            Fitted model instance.
        """
        self._validate_hyperparameters()

        rng = np.random.default_rng(self.random_state)
        self.global_mean_ = float(data.train_values.mean())
        self.user_bias_, self.item_bias_ = self._fit_initial_biases(data)
        self.user_factors_ = rng.normal(
            loc=0.0,
            scale=self.init_std,
            size=(data.num_users, self.n_factors),
        ).astype(np.float32)
        self.item_factors_ = rng.normal(
            loc=0.0,
            scale=self.init_std,
            size=(data.num_movies, self.n_factors),
        ).astype(np.float32)

        state = _AdamState.initialize(data.num_users, data.num_movies, self.n_factors)
        sample_count = len(data.train_values)
        batch_step = 0
        self.loss_history_ = []

        for epoch in range(1, self.epochs + 1):
            permutation = rng.permutation(sample_count)
            epoch_losses: list[float] = []

            for start in range(0, sample_count, self.batch_size):
                batch_step += 1
                batch_indices = permutation[start : start + self.batch_size]
                batch_users = data.train_user_indices[batch_indices]
                batch_movies = data.train_movie_indices[batch_indices]
                batch_ratings = data.train_values[batch_indices]

                batch_loss = self._train_batch(
                    batch_users=batch_users,
                    batch_movies=batch_movies,
                    batch_ratings=batch_ratings,
                    state=state,
                    step=batch_step,
                )
                epoch_losses.append(batch_loss)

            epoch_loss = float(np.mean(epoch_losses))
            self.loss_history_.append(epoch_loss)
            if self.verbose:
                print(f"PMF epoch {epoch:03d}/{self.epochs}: loss={epoch_loss:.6f}")

        return self

    def _fit_initial_biases(self, data: RatingData) -> tuple[np.ndarray, np.ndarray]:
        """Warm-start user and item biases with regularized alternating updates."""
        user_bias = np.zeros(data.num_users, dtype=np.float32)
        item_bias = np.zeros(data.num_movies, dtype=np.float32)
        user_counts = np.bincount(
            data.train_user_indices,
            minlength=data.num_users,
        ).astype(np.float32)
        item_counts = np.bincount(
            data.train_movie_indices,
            minlength=data.num_movies,
        ).astype(np.float32)

        for _ in range(self.initial_bias_epochs):
            user_residuals = (
                data.train_values
                - np.float32(self.global_mean_)
                - item_bias[data.train_movie_indices]
            )
            user_sums = np.bincount(
                data.train_user_indices,
                weights=user_residuals,
                minlength=data.num_users,
            ).astype(np.float32)
            user_bias = user_sums / (self.initial_bias_regularization + user_counts)

            item_residuals = (
                data.train_values
                - np.float32(self.global_mean_)
                - user_bias[data.train_user_indices]
            )
            item_sums = np.bincount(
                data.train_movie_indices,
                weights=item_residuals,
                minlength=data.num_movies,
            ).astype(np.float32)
            item_bias = item_sums / (self.initial_bias_regularization + item_counts)

        return user_bias, item_bias

    def predict_pairs(self, user_indices: np.ndarray, movie_indices: np.ndarray) -> np.ndarray:
        """Predict ratings for aligned user/movie index pairs.

        Args:
            user_indices: Internal user indices.
            movie_indices: Internal movie indices.

        Returns:
            Clipped predicted ratings.
        """
        self._ensure_fitted()
        predictions = (
            np.float32(self.global_mean_)
            + self.user_bias_[user_indices]
            + self.item_bias_[movie_indices]
            + np.sum(self.user_factors_[user_indices] * self.item_factors_[movie_indices], axis=1)
        )
        return np.clip(predictions, self.rating_min, self.rating_max).astype(np.float32)

    def save_weights(self, user_ids: np.ndarray, movie_ids: np.ndarray, path: str | Path) -> None:
        """Save learned PMF weights and axes to a compressed binary artifact.

        Args:
            user_ids: External user IDs aligned with user factor rows.
            movie_ids: External movie IDs aligned with item factor rows.
            path: Destination `.npz` path.
        """
        self._ensure_fitted()
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            user_factors=self.user_factors_.astype(np.float32),
            item_factors=self.item_factors_.astype(np.float32),
            user_bias=self.user_bias_.astype(np.float32),
            item_bias=self.item_bias_.astype(np.float32),
            global_mean=np.array([self.global_mean_], dtype=np.float32),
            user_ids=user_ids.astype(np.int64),
            movie_ids=movie_ids.astype(np.int64),
        )

    def _train_batch(
        self,
        batch_users: np.ndarray,
        batch_movies: np.ndarray,
        batch_ratings: np.ndarray,
        state: "_AdamState",
        step: int,
    ) -> float:
        """Run one minibatch Adam update and return the regularized batch loss."""
        user_factors = self.user_factors_[batch_users]
        item_factors = self.item_factors_[batch_movies]
        user_bias = self.user_bias_[batch_users]
        item_bias = self.item_bias_[batch_movies]

        predictions = (
            np.float32(self.global_mean_)
            + user_bias
            + item_bias
            + np.sum(user_factors * item_factors, axis=1)
        )
        errors = predictions - batch_ratings

        user_factor_grads = (
            errors[:, None] * item_factors
            + self.latent_regularization * user_factors
        ).astype(np.float32)
        item_factor_grads = (
            errors[:, None] * user_factors
            + self.latent_regularization * item_factors
        ).astype(np.float32)
        user_bias_grads = (
            errors + self.bias_regularization * user_bias
        ).astype(np.float32)
        item_bias_grads = (
            errors + self.bias_regularization * item_bias
        ).astype(np.float32)

        _adam_update_rows(
            params=self.user_factors_,
            grads=user_factor_grads,
            indices=batch_users,
            first_moment=state.user_factor_m,
            second_moment=state.user_factor_v,
            step=step,
            learning_rate=self.learning_rate,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
        )
        _adam_update_rows(
            params=self.item_factors_,
            grads=item_factor_grads,
            indices=batch_movies,
            first_moment=state.item_factor_m,
            second_moment=state.item_factor_v,
            step=step,
            learning_rate=self.learning_rate,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
        )
        _adam_update_values(
            params=self.user_bias_,
            grads=user_bias_grads,
            indices=batch_users,
            first_moment=state.user_bias_m,
            second_moment=state.user_bias_v,
            step=step,
            learning_rate=self.learning_rate,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
        )
        _adam_update_values(
            params=self.item_bias_,
            grads=item_bias_grads,
            indices=batch_movies,
            first_moment=state.item_bias_m,
            second_moment=state.item_bias_v,
            step=step,
            learning_rate=self.learning_rate,
            beta1=self.beta1,
            beta2=self.beta2,
            epsilon=self.epsilon,
        )

        mse = float(np.mean(errors**2))
        latent_penalty = float(
            self.latent_regularization
            * 0.5
            * (
                np.mean(np.sum(user_factors**2, axis=1))
                + np.mean(np.sum(item_factors**2, axis=1))
            )
        )
        bias_penalty = float(
            self.bias_regularization
            * 0.5
            * (np.mean(user_bias**2) + np.mean(item_bias**2))
        )
        return mse + latent_penalty + bias_penalty

    def _validate_hyperparameters(self) -> None:
        """Validate PMF hyperparameters before training."""
        if self.n_factors <= 0:
            raise ValueError("n_factors must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.latent_regularization < 0 or self.bias_regularization < 0:
            raise ValueError("regularization values must be non-negative")
        if self.initial_bias_regularization < 0:
            raise ValueError("initial_bias_regularization must be non-negative")
        if self.initial_bias_epochs < 0:
            raise ValueError("initial_bias_epochs must be non-negative")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def _ensure_fitted(self) -> None:
        """Raise a clear error when prediction is requested before fitting."""
        if (
            self.global_mean_ is None
            or self.user_bias_ is None
            or self.item_bias_ is None
            or self.user_factors_ is None
            or self.item_factors_ is None
        ):
            raise RuntimeError("PMFRecommender must be fitted before prediction")


@dataclass
class _AdamState:
    """Adam optimizer state for PMF parameters."""

    user_factor_m: np.ndarray
    user_factor_v: np.ndarray
    item_factor_m: np.ndarray
    item_factor_v: np.ndarray
    user_bias_m: np.ndarray
    user_bias_v: np.ndarray
    item_bias_m: np.ndarray
    item_bias_v: np.ndarray

    @classmethod
    def initialize(cls, num_users: int, num_movies: int, n_factors: int) -> "_AdamState":
        """Create zero-initialized Adam moment buffers."""
        return cls(
            user_factor_m=np.zeros((num_users, n_factors), dtype=np.float32),
            user_factor_v=np.zeros((num_users, n_factors), dtype=np.float32),
            item_factor_m=np.zeros((num_movies, n_factors), dtype=np.float32),
            item_factor_v=np.zeros((num_movies, n_factors), dtype=np.float32),
            user_bias_m=np.zeros(num_users, dtype=np.float32),
            user_bias_v=np.zeros(num_users, dtype=np.float32),
            item_bias_m=np.zeros(num_movies, dtype=np.float32),
            item_bias_v=np.zeros(num_movies, dtype=np.float32),
        )


def _adam_update_rows(
    params: np.ndarray,
    grads: np.ndarray,
    indices: np.ndarray,
    first_moment: np.ndarray,
    second_moment: np.ndarray,
    step: int,
    learning_rate: float,
    beta1: float,
    beta2: float,
    epsilon: float,
) -> None:
    """Apply Adam updates to selected rows of a 2D parameter matrix."""
    unique_indices, inverse_indices = np.unique(indices, return_inverse=True)
    aggregated_grads = np.zeros((len(unique_indices), grads.shape[1]), dtype=np.float32)
    np.add.at(aggregated_grads, inverse_indices, grads)
    counts = np.bincount(inverse_indices).astype(np.float32)
    aggregated_grads /= counts[:, None]

    first_moment[unique_indices] = (
        beta1 * first_moment[unique_indices]
        + (1.0 - beta1) * aggregated_grads
    )
    second_moment[unique_indices] = (
        beta2 * second_moment[unique_indices]
        + (1.0 - beta2) * (aggregated_grads**2)
    )
    corrected_first = first_moment[unique_indices] / (1.0 - beta1**step)
    corrected_second = second_moment[unique_indices] / (1.0 - beta2**step)
    params[unique_indices] -= (
        learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
    ).astype(np.float32)


def _adam_update_values(
    params: np.ndarray,
    grads: np.ndarray,
    indices: np.ndarray,
    first_moment: np.ndarray,
    second_moment: np.ndarray,
    step: int,
    learning_rate: float,
    beta1: float,
    beta2: float,
    epsilon: float,
) -> None:
    """Apply Adam updates to selected values of a 1D parameter vector."""
    unique_indices, inverse_indices = np.unique(indices, return_inverse=True)
    aggregated_grads = np.zeros(len(unique_indices), dtype=np.float32)
    np.add.at(aggregated_grads, inverse_indices, grads)
    counts = np.bincount(inverse_indices).astype(np.float32)
    aggregated_grads /= counts

    first_moment[unique_indices] = (
        beta1 * first_moment[unique_indices]
        + (1.0 - beta1) * aggregated_grads
    )
    second_moment[unique_indices] = (
        beta2 * second_moment[unique_indices]
        + (1.0 - beta2) * (aggregated_grads**2)
    )
    corrected_first = first_moment[unique_indices] / (1.0 - beta1**step)
    corrected_second = second_moment[unique_indices] / (1.0 - beta2**step)
    params[unique_indices] -= (
        learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
    ).astype(np.float32)
