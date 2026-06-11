"""Command-line entry point for MovieLens 1M data preparation."""

from __future__ import annotations

import argparse
from pathlib import Path

from movie_recommender.data.preprocessing import RANDOM_STATE, prepare_movielens_1m


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the preprocessing pipeline."""
    parser = argparse.ArgumentParser(description="Prepare MovieLens 1M data artifacts.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/ml-1m"),
        help="Directory containing users.dat, movies.dat, and ratings.dat.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory where processed artifacts will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of ratings to reserve for the test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed for reproducible train/test splitting.",
    )
    return parser.parse_args()


def main() -> None:
    """Run MovieLens 1M preprocessing from the command line."""
    args = parse_args()
    prepared = prepare_movielens_1m(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(
        "Prepared MovieLens 1M data: "
        f"{len(prepared.ratings)} ratings, "
        f"{prepared.interaction_matrix.shape[0]} users, "
        f"{prepared.interaction_matrix.shape[1]} movies."
    )


if __name__ == "__main__":
    main()
