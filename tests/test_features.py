"""Tests for the feature engineering module."""

import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import (
    haversine_km,
    engineer_batch_features,
    FEATURE_COLUMNS,
    CATEGORY_MAP,
)


class TestHaversine:
    def test_same_point_returns_zero(self):
        assert haversine_km(40.0, -74.0, 40.0, -74.0) == 0.0

    def test_known_distance(self):
        # NYC to LA ≈ 3,944 km
        dist = haversine_km(40.7128, -74.0060, 34.0522, -118.2437)
        assert 3900 < dist < 4000

    def test_symmetry(self):
        d1 = haversine_km(40.0, -74.0, 34.0, -118.0)
        d2 = haversine_km(34.0, -118.0, 40.0, -74.0)
        assert abs(d1 - d2) < 0.01


class TestBatchFeatureEngineering:
    @pytest.fixture
    def sample_df(self):
        """Create a minimal Sparkov-style DataFrame."""
        base_time = datetime(2024, 6, 15, 14, 30, 0)
        rows = []
        for i in range(20):
            rows.append({
                "trans_date_trans_time": (base_time + pd.Timedelta(minutes=i * 30)).isoformat(),
                "cc_num": "4111111111111111" if i < 15 else "4222222222222222",
                "amt": float(np.random.uniform(5, 500)),
                "category": np.random.choice(list(CATEGORY_MAP.keys())),
                "lat": 40.0 + np.random.uniform(-1, 1),
                "long": -74.0 + np.random.uniform(-1, 1),
                "merch_lat": 40.0 + np.random.uniform(-2, 2),
                "merch_long": -74.0 + np.random.uniform(-2, 2),
                "merchant": f"merchant_{i % 5}",
                "is_fraud": 1 if i in [3, 7, 18] else 0,
            })
        return pd.DataFrame(rows)

    def test_output_has_all_feature_columns(self, sample_df):
        result = engineer_batch_features(sample_df)
        for col in FEATURE_COLUMNS:
            assert col in result.columns, f"Missing column: {col}"

    def test_no_nans_in_key_features(self, sample_df):
        result = engineer_batch_features(sample_df)
        for col in ["hour_of_day", "day_of_week", "is_weekend", "amount"]:
            assert not result[col].isna().any(), f"NaN in {col}"

    def test_hour_range(self, sample_df):
        result = engineer_batch_features(sample_df)
        assert result["hour_of_day"].min() >= 0
        assert result["hour_of_day"].max() <= 23

    def test_weekend_flag(self, sample_df):
        result = engineer_batch_features(sample_df)
        assert set(result["is_weekend"].unique()).issubset({0, 1})

    def test_distance_non_negative(self, sample_df):
        result = engineer_batch_features(sample_df)
        assert (result["distance_km"] >= 0).all()

    def test_rolling_counts_non_negative(self, sample_df):
        result = engineer_batch_features(sample_df)
        for col in ["txn_count_1h", "txn_count_6h", "txn_count_24h"]:
            assert (result[col] >= 0).all(), f"Negative values in {col}"

    def test_category_encoding(self, sample_df):
        result = engineer_batch_features(sample_df)
        # All known categories should map to valid codes
        known_cats = result[result["category"].str.strip().str.lower().isin(CATEGORY_MAP)]
        assert (known_cats["category_encoded"] >= 0).all()

    def test_preserves_fraud_label(self, sample_df):
        result = engineer_batch_features(sample_df)
        assert "is_fraud" in result.columns
        assert result["is_fraud"].sum() == 3  # We set 3 frauds in fixture
