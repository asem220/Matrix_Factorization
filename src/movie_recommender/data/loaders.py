"""Loaders for the MovieLens 1M raw data files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


MOVIELENS_SEPARATOR = "::"
MOVIELENS_ENCODING = "latin-1"

USER_COLUMNS = ["user_id", "gender", "age", "occupation", "zip_code"]
MOVIE_COLUMNS = ["movie_id", "title", "genres"]
RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]


def _read_movielens_dat(path: str | Path, columns: list[str]) -> pd.DataFrame:
    """Read a MovieLens 1M `.dat` file with the canonical separator and encoding.

    Args:
        path: Path to the source `.dat` file.
        columns: Column names to assign to the parsed dataframe.

    Returns:
        Parsed dataframe with null rows removed.

    Raises:
        FileNotFoundError: If the input path does not exist.
    """
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"MovieLens source file not found: {source_path}")

    dataframe = pd.read_csv(
        source_path,
        sep=MOVIELENS_SEPARATOR,
        engine="python",
        encoding=MOVIELENS_ENCODING,
        names=columns,
    )
    return dataframe.dropna().reset_index(drop=True)


def load_users(path: str | Path) -> pd.DataFrame:
    """Load MovieLens 1M users from `users.dat`.

    Args:
        path: Path to `users.dat`.

    Returns:
        Dataframe with columns `user_id`, `gender`, `age`, `occupation`, and
        `zip_code`.
    """
    users = _read_movielens_dat(path, USER_COLUMNS)
    users["user_id"] = users["user_id"].astype(int)
    users["age"] = users["age"].astype(int)
    users["occupation"] = users["occupation"].astype(int)
    return users


def load_movies(path: str | Path) -> pd.DataFrame:
    """Load MovieLens 1M movies from `movies.dat`.

    Args:
        path: Path to `movies.dat`.

    Returns:
        Dataframe with columns `movie_id`, `title`, and `genres`.
    """
    movies = _read_movielens_dat(path, MOVIE_COLUMNS)
    movies["movie_id"] = movies["movie_id"].astype(int)
    return movies


def load_ratings(path: str | Path) -> pd.DataFrame:
    """Load MovieLens 1M ratings from `ratings.dat`.

    Args:
        path: Path to `ratings.dat`.

    Returns:
        Dataframe with columns `user_id`, `movie_id`, `rating`, and `timestamp`.
    """
    ratings = _read_movielens_dat(path, RATING_COLUMNS)
    ratings["user_id"] = ratings["user_id"].astype(int)
    ratings["movie_id"] = ratings["movie_id"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    ratings["timestamp"] = ratings["timestamp"].astype(int)
    return ratings


def load_movielens_1m(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all MovieLens 1M raw tables from a directory.

    Args:
        raw_dir: Directory containing `users.dat`, `movies.dat`, and `ratings.dat`.

    Returns:
        Tuple of `(users, movies, ratings)` dataframes.
    """
    raw_path = Path(raw_dir)
    users = load_users(raw_path / "users.dat")
    movies = load_movies(raw_path / "movies.dat")
    ratings = load_ratings(raw_path / "ratings.dat")
    return users, movies, ratings
