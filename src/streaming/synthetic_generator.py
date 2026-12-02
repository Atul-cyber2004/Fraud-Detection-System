"""Synthetic transaction generator for simulating live production traffic.

Generates infinite realistic credit card transactions with configurable
fraud injection, drift scenarios, and burst patterns.
"""

import random
import uuid
from datetime import datetime, timedelta
from typing import Iterator, Optional

from faker import Faker

fake = Faker()
Faker.seed(42)
random.seed(42)

# ---------------------------------------------------------------------------
# Customer and merchant profiles
# ---------------------------------------------------------------------------

CATEGORIES = [
    "grocery_pos", "gas_transport", "home", "shopping_pos", "kids_pets",
    "shopping_net", "entertainment", "food_dining", "personal_care",
    "health_fitness", "misc_pos", "misc_net", "travel",
]

# Spending distributions per category (mean, std)
CATEGORY_SPEND = {
    "grocery_pos": (45.0, 30.0),
    "gas_transport": (40.0, 15.0),
    "home": (120.0, 80.0),
    "shopping_pos": (60.0, 50.0),
    "kids_pets": (35.0, 25.0),
    "shopping_net": (80.0, 60.0),
    "entertainment": (30.0, 20.0),
    "food_dining": (25.0, 15.0),
    "personal_care": (20.0, 12.0),
    "health_fitness": (50.0, 30.0),
    "misc_pos": (40.0, 35.0),
    "misc_net": (55.0, 45.0),
    "travel": (250.0, 200.0),
}


def _generate_customer_profiles(n: int = 100) -> list[dict]:
    """Create a pool of synthetic customer profiles."""
    profiles = []
    for _ in range(n):
        lat = round(random.uniform(25.0, 48.0), 4)
        lon = round(random.uniform(-125.0, -70.0), 4)
        profiles.append({
            "cc_num": fake.credit_card_number(card_type="visa"),
            "first_name": fake.first_name(),
            "last_name": fake.last_name(),
            "lat": lat,
            "long": lon,
            "city": fake.city(),
            "state": fake.state_abbr(),
            "zip_code": fake.zipcode(),
            "city_pop": random.randint(500, 500000),
            "job": fake.job(),
            "dob": fake.date_of_birth(minimum_age=18, maximum_age=85).isoformat(),
            # Behavioral profile
            "_avg_daily_txns": random.randint(1, 8),
            "_preferred_categories": random.sample(CATEGORIES, k=random.randint(2, 6)),
        })
    return profiles


def _generate_merchant_pool(n: int = 200) -> list[dict]:
    """Create a pool of synthetic merchants."""
    merchants = []
    for _ in range(n):
        cat = random.choice(CATEGORIES)
        merchants.append({
            "merchant": f"fraud_merchant_{fake.company().replace(' ', '_').lower()}",
            "category": cat,
            "merch_lat": round(random.uniform(25.0, 48.0), 4),
            "merch_long": round(random.uniform(-125.0, -70.0), 4),
        })
    return merchants


# ---------------------------------------------------------------------------
# Transaction generator
# ---------------------------------------------------------------------------

class SyntheticTransactionGenerator:
    """Generates an infinite stream of synthetic transactions.

    Args:
        n_customers: Number of customer profiles to simulate.
        n_merchants: Number of merchant profiles.
        fraud_rate: Base probability a transaction is fraudulent.
        start_time: Starting timestamp (defaults to now).
        time_step_seconds: Average seconds between events.
    """

    def __init__(
        self,
        n_customers: int = 100,
        n_merchants: int = 200,
        fraud_rate: float = 0.035,
        start_time: Optional[datetime] = None,
        time_step_seconds: float = 1.0,
    ):
        self.customers = _generate_customer_profiles(n_customers)
        self.merchants = _generate_merchant_pool(n_merchants)
        self.fraud_rate = fraud_rate
        self.current_time = start_time or datetime.utcnow()
        self.time_step = time_step_seconds
        self._fraud_spike_active = False
        self._drift_mode = False

    def set_fraud_spike(self, active: bool, rate: float = 0.15):
        """Temporarily boost fraud rate to simulate attack bursts."""
        self._fraud_spike_active = active
        if active:
            self._spike_rate = rate

    def set_drift_mode(self, active: bool):
        """Shift spending distributions to simulate data drift."""
        self._drift_mode = active

    def _generate_one(self) -> dict:
        """Generate a single transaction event."""
        customer = random.choice(self.customers)
        merchant = random.choice(self.merchants)

        effective_fraud_rate = (
            self._spike_rate if self._fraud_spike_active else self.fraud_rate
        )
        is_fraud = int(random.random() < effective_fraud_rate)

        # Category
        if is_fraud:
            # Fraudsters tend to target high-value categories
            category = random.choice(["shopping_net", "misc_net", "travel", "entertainment"])
        else:
            category = random.choice(customer["_preferred_categories"])

        # Amount
        mean_amt, std_amt = CATEGORY_SPEND.get(category, (50.0, 30.0))

        if self._drift_mode:
            mean_amt *= 1.8  # Spending drift
            std_amt *= 1.5

        if is_fraud:
            # Fraudulent transactions tend to be larger
            amount = round(abs(random.gauss(mean_amt * 3, std_amt * 2)), 2)
        else:
            amount = round(max(0.50, random.gauss(mean_amt, std_amt)), 2)

        # Location jitter for fraud (card-not-present or distant location)
        if is_fraud and random.random() > 0.3:
            txn_lat = round(random.uniform(25.0, 48.0), 4)
            txn_lon = round(random.uniform(-125.0, -70.0), 4)
        else:
            txn_lat = customer["lat"] + round(random.gauss(0, 0.05), 4)
            txn_lon = customer["long"] + round(random.gauss(0, 0.05), 4)

        # Advance time
        jitter = random.expovariate(1.0 / self.time_step)
        self.current_time += timedelta(seconds=jitter)

        return {
            "transaction_id": str(uuid.uuid4()),
            "timestamp": self.current_time.isoformat(),
            "cc_num": customer["cc_num"],
            "first_name": customer["first_name"],
            "last_name": customer["last_name"],
            "merchant": merchant["merchant"],
            "category": category,
            "amount": amount,
            "lat": txn_lat,
            "long": txn_lon,
            "merch_lat": merchant["merch_lat"],
            "merch_long": merchant["merch_long"],
            "city": customer["city"],
            "state": customer["state"],
            "zip_code": customer["zip_code"],
            "city_pop": customer["city_pop"],
            "job": customer["job"],
            "dob": customer["dob"],
            "is_fraud": is_fraud,
        }

    def stream(self, n: Optional[int] = None) -> Iterator[dict]:
        """Yield transactions. If n is None, stream forever."""
        count = 0
        while n is None or count < n:
            yield self._generate_one()
            count += 1

    def generate_batch(self, n: int) -> list[dict]:
        """Generate n transactions as a list."""
        return list(self.stream(n))


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    gen = SyntheticTransactionGenerator()
    for txn in gen.stream(n):
        print(json.dumps(txn))
