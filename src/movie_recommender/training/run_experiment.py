"""Command-line training pipeline for SVD and PMF recommender experiments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from movie_recommender.analytics import rmse, save_loss_curve_svg, save_metrics_report
from movie_recommender.models import PMFRecommender, SVDRecommender
from movie_recommender.training import load_processed_rating_data


DEFAULT_FACTORS = 50
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model training."""
    parser = argparse.ArgumentParser(description="Train SVD and PMF recommenders.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory produced by the MovieLens preprocessing pipeline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts"),
        help="Directory where model artifacts and reports will be saved.",
    )
    parser.add_argument("--svd-factors", type=int, default=DEFAULT_FACTORS)
    parser.add_argument("--pmf-factors", type=int, default=DEFAULT_FACTORS)
    parser.add_argument("--pmf-epochs", type=int, default=30)
    parser.add_argument("--pmf-batch-size", type=int, default=65536)
    parser.add_argument("--pmf-learning-rate", type=float, default=0.003)
    parser.add_argument("--pmf-latent-regularization", type=float, default=0.05)
    parser.add_argument("--pmf-bias-regularization", type=float, default=0.01)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable per-epoch PMF logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full SVD/PMF experiment from the command line."""
    args = parse_args()
    report = run_experiment(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        svd_factors=args.svd_factors,
        pmf_factors=args.pmf_factors,
        pmf_epochs=args.pmf_epochs,
        pmf_batch_size=args.pmf_batch_size,
        pmf_learning_rate=args.pmf_learning_rate,
        pmf_latent_regularization=args.pmf_latent_regularization,
        pmf_bias_regularization=args.pmf_bias_regularization,
        random_state=args.random_state,
        verbose=not args.quiet,
    )
    print(
        "Experiment complete: "
        f"SVD_RMSE={report['SVD_RMSE']:.6f}, "
        f"PMF_RMSE={report['PMF_RMSE']:.6f}, "
        f"improvement={report['PMF_vs_SVD_improvement_%']:.2f}%"
    )
    _print_target_status(report)


def run_experiment(
    processed_dir: str | Path,
    output_dir: str | Path,
    svd_factors: int = DEFAULT_FACTORS,
    pmf_factors: int = DEFAULT_FACTORS,
    pmf_epochs: int = 30,
    pmf_batch_size: int = 65536,
    pmf_learning_rate: float = 0.003,
    pmf_latent_regularization: float = 0.05,
    pmf_bias_regularization: float = 0.01,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
) -> dict[str, float]:
    """Train SVD and PMF, evaluate them, and save experiment artifacts.

    Args:
        processed_dir: Directory with processed MovieLens artifacts.
        output_dir: Destination for models and reports.
        svd_factors: Number of SVD latent factors.
        pmf_factors: Number of PMF latent factors.
        pmf_epochs: Number of PMF training epochs.
        pmf_batch_size: PMF minibatch size.
        pmf_learning_rate: PMF Adam learning rate.
        pmf_latent_regularization: PMF factor L2 regularization.
        pmf_bias_regularization: PMF bias L2 regularization.
        random_state: Random seed used by SVD and PMF.
        verbose: Whether to print training progress.

    Returns:
        Metrics report dictionary with the required JSON keys.
    """
    output_path = Path(output_dir)
    models_dir = output_path / "models"
    reports_dir = output_path / "reports"
    plots_dir = output_path / "plots"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    data = load_processed_rating_data(processed_dir)

    if verbose:
        print(
            "Loaded processed ratings: "
            f"{len(data.train_values)} train, {len(data.test_values)} test, "
            f"{data.num_users} users, {data.num_movies} movies."
        )

    if verbose:
        print(f"Training SVD with D={svd_factors}...")
    svd_model = SVDRecommender(
        n_factors=svd_factors,
        random_state=random_state,
    ).fit(data)
    svd_predictions = svd_model.predict_pairs(data.test_user_indices, data.test_movie_indices)
    svd_rmse = rmse(data.test_values, svd_predictions)
    svd_model.save_predictions(
        user_ids=data.user_ids,
        movie_ids=data.movie_ids,
        path=models_dir / "svd_predictions.npz",
    )

    if verbose:
        print(f"SVD test RMSE: {svd_rmse:.6f}")
        print(f"Training PMF with D={pmf_factors}, epochs={pmf_epochs}...")

    pmf_model = PMFRecommender(
        n_factors=pmf_factors,
        learning_rate=pmf_learning_rate,
        latent_regularization=pmf_latent_regularization,
        bias_regularization=pmf_bias_regularization,
        epochs=pmf_epochs,
        batch_size=pmf_batch_size,
        random_state=random_state,
        verbose=verbose,
    ).fit(data)
    pmf_predictions = pmf_model.predict_pairs(data.test_user_indices, data.test_movie_indices)
    pmf_rmse = rmse(data.test_values, pmf_predictions)
    pmf_model.save_weights(
        user_ids=data.user_ids,
        movie_ids=data.movie_ids,
        path=models_dir / "pmf_weights.npz",
    )

    save_loss_history_csv(pmf_model.loss_history_, reports_dir / "pmf_loss_history.csv")
    save_loss_curve_svg(pmf_model.loss_history_, plots_dir / "pmf_convergence.svg")

    report = save_metrics_report(
        svd_rmse=svd_rmse,
        pmf_rmse=pmf_rmse,
        path=reports_dir / "metrics.json",
    )

    if verbose:
        print(f"PMF test RMSE: {pmf_rmse:.6f}")
        print(f"Saved report: {reports_dir / 'metrics.json'}")
        print(f"Saved PMF convergence plot: {plots_dir / 'pmf_convergence.svg'}")

    return report


def save_loss_history_csv(losses: list[float], path: str | Path) -> None:
    """Save per-epoch PMF loss values to CSV.

    Args:
        losses: Loss values ordered by epoch.
        path: Destination CSV path.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss"])
        for epoch, loss in enumerate(losses, start=1):
            writer.writerow([epoch, f"{loss:.8f}"])


def _print_target_status(report: dict[str, float]) -> None:
    """Print target-threshold status without changing the strict JSON report."""
    svd_ok = report["SVD_RMSE"] <= 0.90
    pmf_ok = report["PMF_RMSE"] <= 0.85
    improvement_ok = report["PMF_vs_SVD_improvement_%"] >= 5.0

    if svd_ok and pmf_ok and improvement_ok:
        print("Targets met: SVD <= 0.90, PMF <= 0.85, improvement >= 5%.")
        return

    print("Target check:")
    print(f"  SVD RMSE <= 0.90: {'OK' if svd_ok else 'NOT MET'}")
    print(f"  PMF RMSE <= 0.85: {'OK' if pmf_ok else 'NOT MET'}")
    print(f"  PMF improvement >= 5%: {'OK' if improvement_ok else 'NOT MET'}")


if __name__ == "__main__":
    main()
