"""Tests for the synthetic transaction generator."""

from datetime import datetime

import pytest

from src.streaming.synthetic_generator import SyntheticTransactionGenerator


class TestSyntheticGenerator:
    @pytest.fixture
    def generator(self):
        return SyntheticTransactionGenerator(
            n_customers=10,
            n_merchants=20,
            fraud_rate=0.1,  # Higher rate for easier testing
        )

    def test_generates_valid_transactions(self, generator):
        txns = generator.generate_batch(50)
        assert len(txns) == 50

        for txn in txns:
            assert "transaction_id" in txn
            assert "timestamp" in txn
            assert "cc_num" in txn
            assert "amount" in txn
            assert txn["amount"] > 0
            assert "category" in txn
            assert "is_fraud" in txn
            assert txn["is_fraud"] in [0, 1]

    def test_fraud_rate_approximate(self, generator):
        txns = generator.generate_batch(1000)
        fraud_count = sum(t["is_fraud"] for t in txns)
        # With rate=0.1, expect roughly 100 frauds (allow wide margin)
        assert 30 < fraud_count < 200

    def test_timestamps_are_ordered(self, generator):
        txns = generator.generate_batch(100)
        timestamps = [datetime.fromisoformat(t["timestamp"]) for t in txns]
        for i in range(1, len(timestamps)):
            assert timestamps[i] >= timestamps[i - 1]

    def test_fraud_spike(self, generator):
        # Normal
        normal = generator.generate_batch(200)
        normal_fraud = sum(t["is_fraud"] for t in normal)

        # Spike
        generator.set_fraud_spike(True, rate=0.5)
        spiked = generator.generate_batch(200)
        spiked_fraud = sum(t["is_fraud"] for t in spiked)

        assert spiked_fraud > normal_fraud

    def test_stream_yields_transactions(self, generator):
        count = 0
        for txn in generator.stream(10):
            assert isinstance(txn, dict)
            count += 1
        assert count == 10

    def test_location_fields_present(self, generator):
        txns = generator.generate_batch(5)
        for txn in txns:
            assert "lat" in txn
            assert "long" in txn
            assert "merch_lat" in txn
            assert "merch_long" in txn
