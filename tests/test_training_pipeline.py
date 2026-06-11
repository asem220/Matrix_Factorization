from pathlib import Path

import numpy as np
import pandas as pd

from movie_recommender.analytics import relative_improvement, rmse, save_loss_curve_svg
from movie_recommender.training.run_experiment import run_experiment


def test_rmse_and_relative_improvement() -> None:
    actual = np.array([5.0, 3.0, 1.0])
    predicted = np.array([4.0, 3.0, 2.0])

    assert round(rmse(actual, predicted), 6) == 0.816497
    assert relative_improvement(1.0, 0.9) == 9.999999999999998


def test_save_loss_curve_svg(tmp_path: Path) -> None:
    output_path = tmp_path / "loss.svg"

    save_loss_curve_svg([1.0, 0.8, 0.7], output_path)

    assert output_path.exists()
    assert "<polyline" in output_path.read_text(encoding="utf-8")


def test_run_experiment_on_tiny_processed_data(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    output_dir = tmp_path / "artifacts"
    processed_dir.mkdir()

    user_ids = np.array([1, 2, 3], dtype=np.int64)
    movie_ids = np.array([10, 20, 30], dtype=np.int64)
    matrix = np.array(
        [
            [5.0, 4.0, np.nan],
            [4.0, np.nan, 2.0],
            [np.nan, 2.0, 1.0],
        ],
        dtype=np.float32,
    )
    np.savez_compressed(
        processed_dir / "train_matrix.npz",
        matrix=matrix,
        user_ids=user_ids,
        movie_ids=movie_ids,
    )

    train = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2, 3, 3],
            "movie_id": [10, 20, 10, 30, 20, 30],
            "rating": [5.0, 4.0, 4.0, 2.0, 2.0, 1.0],
            "timestamp": [1, 2, 3, 4, 5, 6],
        }
    )
    test = pd.DataFrame(
        {
            "user_id": [1, 2, 3],
            "movie_id": [30, 20, 10],
            "rating": [3.0, 3.0, 2.0],
            "timestamp": [7, 8, 9],
        }
    )
    train.to_csv(processed_dir / "train_ratings.csv", index=False)
    test.to_csv(processed_dir / "test_ratings.csv", index=False)

    report = run_experiment(
        processed_dir=processed_dir,
        output_dir=output_dir,
        svd_factors=2,
        pmf_factors=2,
        pmf_epochs=2,
        pmf_batch_size=4,
        verbose=False,
    )

    assert set(report) == {"SVD_RMSE", "PMF_RMSE", "PMF_vs_SVD_improvement_%"}
    assert (output_dir / "models" / "svd_predictions.npz").exists()
    assert (output_dir / "models" / "pmf_weights.npz").exists()
    assert (output_dir / "plots" / "pmf_convergence.svg").exists()
    assert (output_dir / "reports" / "metrics.json").exists()
