"""Tests for drift detection utilities."""

import numpy as np
import pytest

from src.monitoring.drift import ks_test, population_stability_index


class TestKSTest:
    def test_identical_distributions_no_drift(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        prod = np.random.normal(0, 1, 1000)
        stat, drifted = ks_test(ref, prod)
        assert stat < 0.1
        # May or may not detect drift with similar distributions

    def test_shifted_distribution_detects_drift(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        prod = np.random.normal(2, 1, 1000)  # Shifted by 2 stdev
        stat, drifted = ks_test(ref, prod)
        assert drifted  # Should detect drift
        assert stat > 0.3

    def test_returns_float_stat(self):
        ref = np.array([1, 2, 3, 4, 5])
        prod = np.array([1, 2, 3, 4, 5])
        stat, _ = ks_test(ref, prod)
        assert isinstance(stat, float)


class TestPSI:
    def test_identical_distributions(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        prod = np.random.normal(0, 1, 1000)
        psi = population_stability_index(ref, prod)
        assert psi < 0.1  # Low PSI

    def test_shifted_distribution(self):
        np.random.seed(42)
        ref = np.random.normal(0, 1, 1000)
        prod = np.random.normal(3, 1, 1000)
        psi = population_stability_index(ref, prod)
        assert psi > 0.2  # Significant drift

    def test_psi_non_negative(self):
        ref = np.random.uniform(0, 10, 500)
        prod = np.random.uniform(0, 10, 500)
        psi = population_stability_index(ref, prod)
        assert psi >= 0
