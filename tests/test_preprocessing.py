from pathlib import Path

import numpy as np
import pandas as pd

from movie_recommender.data.loaders import load_movielens_1m
from movie_recommender.data.preprocessing import (
    build_interaction_matrix,
    normalize_ratings,
    prepare_movielens_1m,
    split_ratings,
)


def _write_sample_movielens(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "users.dat").write_text(
        "1::F::1::10::48067\n2::M::56::16::70072\n",
        encoding="latin-1",
    )
    (raw_dir / "movies.dat").write_text(
        "1::Toy Story (1995)::Animation|Children's|Comedy\n"
        "2::Jumanji (1995)::Adventure|Children's|Fantasy\n"
        "3::Heat (1995)::Action|Crime|Thriller\n",
        encoding="latin-1",
    )
    (raw_dir / "ratings.dat").write_text(
        "1::1::5::978824268\n"
        "1::2::3::978824268\n"
        "2::2::4::978824268\n"
        "2::3::2::978824268\n",
        encoding="latin-1",
    )


def test_load_movielens_1m_uses_expected_columns(tmp_path: Path) -> None:
    raw_dir = tmp_path / "ml-1m"
    _write_sample_movielens(raw_dir)

    users, movies, ratings = load_movielens_1m(raw_dir)

    assert list(users.columns) == ["user_id", "gender", "age", "occupation", "zip_code"]
    assert list(movies.columns) == ["movie_id", "title", "genres"]
    assert list(ratings.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    assert ratings["rating"].dtype == float


def test_normalize_ratings_clips_to_one_to_five() -> None:
    ratings = normalize_ratings(
        build_sample_ratings(values=[0, 5, 10]),
        target_min=1.0,
        target_max=5.0,
    )

    assert ratings["rating"].min() == 1.0
    assert ratings["rating"].max() == 5.0


def test_split_ratings_is_reproducible() -> None:
    ratings = build_sample_ratings(values=[1, 2, 3, 4, 5])

    train_a, test_a = split_ratings(ratings, test_size=0.4, random_state=42)
    train_b, test_b = split_ratings(ratings, test_size=0.4, random_state=42)

    assert train_a.equals(train_b)
    assert test_a.equals(test_b)


def test_build_interaction_matrix_aligns_axes() -> None:
    ratings = build_sample_ratings(values=[5, 3, 4])

    matrix = build_interaction_matrix(ratings, user_ids=[1, 2], movie_ids=[1, 2, 3])

    assert matrix.shape == (2, 3)
    assert matrix.loc[1, 1] == 5
    assert np.isnan(matrix.loc[2, 1])


def test_prepare_movielens_1m_saves_artifacts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "ml-1m"
    output_dir = tmp_path / "processed"
    _write_sample_movielens(raw_dir)

    prepared = prepare_movielens_1m(raw_dir=raw_dir, output_dir=output_dir, test_size=0.5)

    assert prepared.interaction_matrix.shape == (2, 3)
    assert (output_dir / "ratings_normalized.csv").exists()
    assert (output_dir / "train_matrix.npz").exists()
    assert (output_dir / "test_matrix.npz").exists()
    assert (output_dir / "metadata.json").exists()


def build_sample_ratings(values: list[int]):
    return pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3][: len(values)],
            "movie_id": [1, 2, 2, 3, 1][: len(values)],
            "rating": values,
            "timestamp": [978824268] * len(values),
        }
    )
