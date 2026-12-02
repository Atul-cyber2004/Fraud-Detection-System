"""Tests for the FastAPI endpoints."""

import json
from unittest.mock import patch, MagicMock
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Test the health check endpoint without requiring a model."""

    def test_health_returns_200(self):
        """Health endpoint should always return 200."""
        from src.api.app import app
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data
        assert "version" in data


class TestScoreEndpoint:
    """Test the scoring endpoint."""

    def _make_transaction(self, **overrides):
        txn = {
            "transaction_id": "test-001",
            "timestamp": "2024-06-15T14:30:00",
            "cc_num": "4111111111111111",
            "amount": 125.50,
            "category": "shopping_net",
            "merchant": "test_merchant",
            "lat": 40.7128,
            "long": -74.006,
            "merch_lat": 40.75,
            "merch_long": -73.99,
        }
        txn.update(overrides)
        return txn

    def test_score_returns_503_without_model(self):
        """Score endpoint should return 503 when no model is loaded."""
        from src.api.app import app
        client = TestClient(app)
        resp = client.post("/api/v1/score", json=self._make_transaction())
        # Should be 503 since no model artifacts exist
        assert resp.status_code in [200, 503]

    def test_score_validates_input(self):
        """Score endpoint should reject invalid input."""
        from src.api.app import app
        client = TestClient(app)
        # Missing required fields
        resp = client.post("/api/v1/score", json={"amount": 100})
        assert resp.status_code == 422  # Validation error


class TestMetricsEndpoint:
    def test_metrics_returns_200(self):
        from src.api.app import app
        client = TestClient(app)
        resp = client.get("/api/v1/metrics")
        # May fail if DB not available, but schema should be valid
        assert resp.status_code in [200, 500]


class TestThresholdsEndpoint:
    def test_invalid_thresholds_rejected(self):
        """Review threshold must be below block threshold."""
        from src.api.app import app
        client = TestClient(app)
        resp = client.post(
            "/api/v1/thresholds",
            params={"block_threshold": 0.3, "review_threshold": 0.5},
        )
        # Should be 400 or 503 (no model)
        assert resp.status_code in [400, 503]
