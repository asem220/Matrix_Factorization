"""Generate top-N movie recommendations from trained SVD or PMF artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from movie_recommender.data.loaders import load_movies


def recommend_for_user(
    user_id: int,
    model: str,
    artifacts_dir: str | Path = "artifacts",
    processed_dir: str | Path = "data/processed",
    raw_dir: str | Path = "data/raw/ml-1m",
    top_n: int = 10,
    include_rated: bool = False,
) -> pd.DataFrame:
    """Generate top-N recommendations for a MovieLens user.

    Args:
        user_id: External MovieLens user ID.
        model: Model artifact to use: `pmf` or `svd`.
        artifacts_dir: Directory containing trained model artifacts.
        processed_dir: Directory containing processed rating CSV files.
        raw_dir: Directory containing raw MovieLens files.
        top_n: Number of recommendations to return.
        include_rated: Whether to include movies already rated by the user.

    Returns:
        Dataframe with rank, movie ID, title, genres, and predicted score.

    Raises:
        ValueError: If `model` is unsupported or `user_id` is unknown.
        FileNotFoundError: If required artifacts are missing.
    """
    model_name = model.lower()
    if model_name == "pmf":
        movie_ids, scores = _score_with_pmf(user_id, artifacts_dir)
    elif model_name == "svd":
        movie_ids, scores = _score_with_svd(user_id, artifacts_dir)
    else:
        raise ValueError("model must be either 'pmf' or 'svd'")

    if not include_rated:
        rated_movie_ids = _load_rated_movie_ids(user_id, processed_dir)
        unrated_mask = ~np.isin(movie_ids, rated_movie_ids)
        movie_ids = movie_ids[unrated_mask]
        scores = scores[unrated_mask]

    top_indices = np.argsort(scores)[::-1][:top_n]
    top_movie_ids = movie_ids[top_indices]
    top_scores = scores[top_indices]

    movies = load_movies(Path(raw_dir) / "movies.dat")
    movies = movies.set_index("movie_id")

    rows = []
    for rank, (movie_id, score) in enumerate(zip(top_movie_ids, top_scores), start=1):
        movie = movies.loc[int(movie_id)]
        rows.append(
            {
                "rank": rank,
                "movie_id": int(movie_id),
                "title": str(movie["title"]),
                "genres": str(movie["genres"]),
                "predicted_rating": round(float(score), 4),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for recommendation inference."""
    parser = argparse.ArgumentParser(description="Recommend movies for a MovieLens user.")
    parser.add_argument("--user-id", type=int, required=True, help="MovieLens user ID.")
    parser.add_argument(
        "--model",
        choices=["pmf", "svd"],
        default="pmf",
        help="Trained model artifact to use.",
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/ml-1m"))
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--include-rated",
        action="store_true",
        help="Include movies already rated by the user.",
    )
    return parser.parse_args()


def main() -> None:
    """Run recommendation inference from the command line."""
    args = parse_args()
    recommendations = recommend_for_user(
        user_id=args.user_id,
        model=args.model,
        artifacts_dir=args.artifacts_dir,
        processed_dir=args.processed_dir,
        raw_dir=args.raw_dir,
        top_n=args.top_n,
        include_rated=args.include_rated,
    )
    print(recommendations.to_string(index=False))


def _score_with_pmf(user_id: int, artifacts_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Score all movies for a user with saved PMF weights."""
    weights_path = Path(artifacts_dir) / "models" / "pmf_weights.npz"
    if not weights_path.exists():
        raise FileNotFoundError(f"PMF weights not found: {weights_path}")

    with np.load(weights_path) as weights:
        user_ids = weights["user_ids"].astype(np.int64)
        movie_ids = weights["movie_ids"].astype(np.int64)
        user_factors = weights["user_factors"].astype(np.float32)
        item_factors = weights["item_factors"].astype(np.float32)
        user_bias = weights["user_bias"].astype(np.float32)
        item_bias = weights["item_bias"].astype(np.float32)
        global_mean = float(weights["global_mean"][0])

    user_matches = np.where(user_ids == user_id)[0]
    if len(user_matches) == 0:
        raise ValueError(f"Unknown user_id: {user_id}")

    user_index = int(user_matches[0])
    scores = (
        np.float32(global_mean)
        + user_bias[user_index]
        + item_bias
        + item_factors @ user_factors[user_index]
    )
    scores = np.clip(scores, 1.0, 5.0)
    return movie_ids, scores


def _score_with_svd(user_id: int, artifacts_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Score all movies for a user with saved SVD full predictions."""
    predictions_path = Path(artifacts_dir) / "models" / "svd_predictions.npz"
    if not predictions_path.exists():
        raise FileNotFoundError(f"SVD predictions not found: {predictions_path}")

    with np.load(predictions_path) as predictions_data:
        user_ids = predictions_data["user_ids"].astype(np.int64)
        movie_ids = predictions_data["movie_ids"].astype(np.int64)
        predictions = predictions_data["predictions"].astype(np.float32)

    user_matches = np.where(user_ids == user_id)[0]
    if len(user_matches) == 0:
        raise ValueError(f"Unknown user_id: {user_id}")

    user_index = int(user_matches[0])
    return movie_ids, predictions[user_index]


def _load_rated_movie_ids(user_id: int, processed_dir: str | Path) -> np.ndarray:
    """Load movies already rated by the user from processed train/test CSV files."""
    processed_path = Path(processed_dir)
    rated_parts = []
    for filename in ["train_ratings.csv", "test_ratings.csv"]:
        ratings_path = processed_path / filename
        if not ratings_path.exists():
            raise FileNotFoundError(f"Processed ratings not found: {ratings_path}")
        ratings = pd.read_csv(ratings_path, usecols=["user_id", "movie_id"])
        rated_parts.append(ratings.loc[ratings["user_id"] == user_id, "movie_id"])

    if not rated_parts:
        return np.array([], dtype=np.int64)
    return pd.concat(rated_parts).drop_duplicates().to_numpy(dtype=np.int64)


if __name__ == "__main__":
    main()
