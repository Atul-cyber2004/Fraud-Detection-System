"""Tests for model training and prediction utilities."""

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import FEATURE_COLUMNS, CATEGORY_MAP
from src.models.train import prepare_xy, _compute_metrics, train_logistic, train_xgboost


class TestPrepareXY:
    @pytest.fixture
    def sample_df(self):
        """Create a DataFrame with all feature columns."""
        n = 100
        data = {col: np.random.randn(n) for col in FEATURE_COLUMNS}
        data["is_fraud"] = np.random.choice([0, 1], size=n, p=[0.95, 0.05])
        return pd.DataFrame(data)

    def test_output_shapes(self, sample_df):
        X, y = prepare_xy(sample_df)
        assert X.shape == (100, len(FEATURE_COLUMNS))
        assert y.shape == (100,)

    def test_no_nans(self, sample_df):
        X, y = prepare_xy(sample_df)
        assert not np.isnan(X.values).any()

    def test_missing_columns_filled_with_zero(self):
        df = pd.DataFrame({
            "amount": [100.0, 200.0],
            "is_fraud": [0, 1],
        })
        X, y = prepare_xy(df)
        assert X.shape[1] == len(FEATURE_COLUMNS)
        # Missing columns should be zero
        assert X["hour_of_day"].sum() == 0


class TestComputeMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([0, 0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.1, 0.9, 0.8])
        metrics = _compute_metrics(y_true, y_prob)
        assert metrics["auc_roc"] > 0.9
        assert metrics["precision"] > 0
        assert metrics["recall"] > 0

    def test_all_zeros(self):
        y_true = np.array([0, 0, 0, 0])
        y_prob = np.array([0.1, 0.2, 0.1, 0.3])
        metrics = _compute_metrics(y_true, y_prob)
        assert "precision" in metrics
        assert "recall" in metrics

    def test_metrics_contain_all_keys(self):
        y_true = np.array([0, 1, 0, 1])
        y_prob = np.array([0.2, 0.8, 0.3, 0.7])
        metrics = _compute_metrics(y_true, y_prob)
        expected_keys = ["auc_roc", "auc_pr", "precision", "recall", "f1", "classification_report"]
        for key in expected_keys:
            assert key in metrics


class TestModelTraining:
    """Quick smoke tests for model training (small synthetic data)."""

    @pytest.fixture
    def small_dataset(self):
        np.random.seed(42)
        n = 500
        X = np.random.randn(n, len(FEATURE_COLUMNS))
        # Simple rule: fraud if first feature > 1.5
        y = (X[:, 0] > 1.5).astype(int)
        X_train, X_val = X[:400], X[400:]
        y_train, y_val = y[:400], y[400:]
        return (
            pd.DataFrame(X_train, columns=FEATURE_COLUMNS),
            y_train,
            pd.DataFrame(X_val, columns=FEATURE_COLUMNS),
            y_val,
        )

    def test_logistic_regression_trains(self, small_dataset):
        X_train, y_train, X_val, y_val = small_dataset
        result = train_logistic(X_train, y_train, X_val, y_val)
        assert result["auc_roc"] > 0.5  # Better than random
        assert result["model"] is not None
        assert "lr_" in result["version"]

    def test_xgboost_trains(self, small_dataset):
        X_train, y_train, X_val, y_val = small_dataset
        result = train_xgboost(X_train, y_train, X_val, y_val)
        assert result["auc_roc"] > 0.5
        assert result["model"] is not None
        assert "xgb_" in result["version"]
