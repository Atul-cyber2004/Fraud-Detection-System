"""CLI script to train all models and register with MLflow."""

import argparse
import logging
import sys

from src.models.train import run_training_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="Train fraud detection models")
    parser.add_argument(
        "--data", "-d",
        default="data/fraudTrain.csv",
        help="Path to the training CSV (Sparkov format)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Validation split ratio",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking",
    )
    args = parser.parse_args()

    results = run_training_pipeline(
        data_path=args.data,
        test_size=args.test_size,
        track_mlflow=not args.no_mlflow,
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    for name, res in results.items():
        print(f"\n{name}:")
        for metric in ["auc_roc", "auc_pr", "precision", "recall", "f1"]:
            if metric in res:
                print(f"  {metric:>12s}: {res[metric]:.4f}")
        print(f"  {'artifact':>12s}: {res['model_path']}")
    print()


if __name__ == "__main__":
    main()
