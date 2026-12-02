"""Feature engineering for transaction fraud detection.

Computes rolling velocity, spend-ratio, distance, and time-delta features
from the Sparkov-style schema. Works in both batch (Pandas) and real-time
(single-row + in-memory history cache) modes.
"""

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ROLLING_WINDOWS = [1, 6, 24]  # hours

FEATURE_COLUMNS = [
    "amount",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "category_encoded",
    "distance_km",
    "amount_to_median_ratio",
    "txn_count_1h",
    "txn_count_6h",
    "txn_count_24h",
    "total_spend_1h",
    "total_spend_6h",
    "total_spend_24h",
    "avg_spend_24h",
    "time_since_last_txn_seconds",
    "amt_zscore_24h",
    "unique_merchants_24h",
    "unique_categories_24h",
]

CATEGORY_MAP = {
    "grocery_pos": 0,
    "gas_transport": 1,
    "home": 2,
    "shopping_pos": 3,
    "kids_pets": 4,
    "shopping_net": 5,
    "entertainment": 6,
    "food_dining": 7,
    "personal_care": 8,
    "health_fitness": 9,
    "misc_pos": 10,
    "misc_net": 11,
    "travel": 12,
}


# ---------------------------------------------------------------------------
# Geo distance (Haversine)
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return distance in km between two lat/lon points."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Helper: rolling nunique for string columns
# ---------------------------------------------------------------------------

def _rolling_nunique(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    value_col: str,
    window: str,
) -> pd.Series:
    """Compute rolling nunique for a string column within a time window."""
    window_td = pd.Timedelta(window)
    result = np.zeros(len(df), dtype=float)

    for _card, grp in df.groupby(group_col):
        timestamps = grp[time_col].values
        values = grp[value_col].values
        indices = grp.index.values

        for i in range(len(grp)):
            cutoff = timestamps[i] - window_td
            mask = timestamps[:i + 1] >= cutoff
            result[indices[i]] = len(set(values[:i + 1][mask]))

    return pd.Series(result, index=df.index)


# ---------------------------------------------------------------------------
# Batch feature engineering (Pandas)
# ---------------------------------------------------------------------------

def engineer_batch_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a DataFrame of Sparkov-style transactions.

    Expects columns: timestamp (or trans_date_trans_time), cc_num, amount,
    category, lat, long, merch_lat, merch_long, merchant.
    """
    df = df.copy()

    # Normalize column names from Sparkov CSVs
    col_rename = {
        "trans_date_trans_time": "timestamp",
        "amt": "amount",
    }
    df.rename(columns={k: v for k, v in col_rename.items() if k in df.columns}, inplace=True)

    # Parse timestamp
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    df.sort_values(["cc_num", "timestamp"], inplace=True)

    # --- Temporal features ---
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # --- Category encoding ---
    df["category_encoded"] = (
        df["category"].str.strip().str.lower().map(CATEGORY_MAP).fillna(-1).astype(int)
    )

    # --- Distance between customer and merchant ---
    df["distance_km"] = df.apply(
        lambda r: haversine_km(r["lat"], r["long"], r["merch_lat"], r["merch_long"])
        if pd.notna(r["lat"]) and pd.notna(r["merch_lat"])
        else 0.0,
        axis=1,
    )

    # --- Rolling window aggregations per card ---
    for window_h in ROLLING_WINDOWS:
        win = f"{window_h}h"
        grp = df.set_index("timestamp").groupby("cc_num")["amount"]

        rolling_sum = grp.rolling(f"{window_h}h").sum().reset_index(level=0, drop=True)
        rolling_count = grp.rolling(f"{window_h}h").count().reset_index(level=0, drop=True)

        df[f"total_spend_{win}"] = rolling_sum.values
        df[f"txn_count_{win}"] = rolling_count.values

    # Average spend 24h
    df["avg_spend_24h"] = df["total_spend_24h"] / df["txn_count_24h"].replace(0, 1)

    # Amount z-score over 24h window
    grp_24h = df.set_index("timestamp").groupby("cc_num")["amount"]
    rolling_std = grp_24h.rolling("24h").std().reset_index(level=0, drop=True).fillna(1)
    rolling_mean = grp_24h.rolling("24h").mean().reset_index(level=0, drop=True)
    df["amt_zscore_24h"] = (
        (df["amount"].values - rolling_mean.values) / rolling_std.values.clip(min=0.01)
    )

    # Amount to median ratio
    median_amt = df["amount"].median()
    df["amount_to_median_ratio"] = df["amount"] / max(median_amt, 0.01)

    # Time since last transaction (per card)
    df["time_since_last_txn_seconds"] = (
        df.groupby("cc_num")["timestamp"].diff().dt.total_seconds().fillna(0)
    )

    # Unique merchants and categories in 24h
    df["unique_merchants_24h"] = _rolling_nunique(df, "cc_num", "timestamp", "merchant", "24h")
    df["unique_categories_24h"] = _rolling_nunique(df, "cc_num", "timestamp", "category", "24h")

    return df


# ---------------------------------------------------------------------------
# Real-time feature computation (single transaction + in-memory history)
# ---------------------------------------------------------------------------

class RealtimeFeatureEngine:
    """Computes features for a single incoming transaction using an
    in-memory per-card transaction history (no Redis required)."""

    def __init__(self):
        # {cc_num: [(unix_ts, amount, merchant, category), ...]}
        self._history: dict[str, list[tuple]] = defaultdict(list)
        self._history_ttl = 86400 * 2  # keep 48h of history

    def _prune(self, cc_num: str, now_ts: float) -> None:
        """Remove entries older than 48h."""
        cutoff = now_ts - self._history_ttl
        self._history[cc_num] = [
            e for e in self._history[cc_num] if e[0] >= cutoff
        ]

    def compute(self, txn: dict) -> dict:
        """Compute all features for a single transaction dict."""
        ts = txn["timestamp"]
        if isinstance(ts, str):
            ts = pd.Timestamp(ts)
        elif not isinstance(ts, datetime):
            ts = pd.Timestamp(ts)

        ts_unix = ts.timestamp()
        cc_num = str(txn["cc_num"])
        amount = float(txn["amount"])

        # Temporal
        hour_of_day = ts.hour
        day_of_week = ts.weekday()
        is_weekend = int(day_of_week >= 5)

        # Category
        cat = str(txn.get("category", "")).strip().lower()
        category_encoded = CATEGORY_MAP.get(cat, -1)

        # Distance
        try:
            distance_km = haversine_km(
                float(txn["lat"]), float(txn["long"]),
                float(txn["merch_lat"]), float(txn["merch_long"]),
            )
        except (KeyError, TypeError, ValueError):
            distance_km = 0.0

        # Prune old history
        self._prune(cc_num, ts_unix)
        history = self._history[cc_num]

        # Window filters
        h_24h = [e for e in history if e[0] >= ts_unix - 86400]
        h_6h = [e for e in h_24h if e[0] >= ts_unix - 21600]
        h_1h = [e for e in h_24h if e[0] >= ts_unix - 3600]

        amounts_24h = [e[1] for e in h_24h]
        amounts_6h = [e[1] for e in h_6h]
        amounts_1h = [e[1] for e in h_1h]

        txn_count_1h = len(amounts_1h)
        txn_count_6h = len(amounts_6h)
        txn_count_24h = len(amounts_24h)

        total_spend_1h = sum(amounts_1h)
        total_spend_6h = sum(amounts_6h)
        total_spend_24h = sum(amounts_24h)

        avg_spend_24h = total_spend_24h / max(txn_count_24h, 1)

        # Z-score
        if len(amounts_24h) > 1:
            std_24h = max(float(np.std(amounts_24h)), 0.01)
            mean_24h = float(np.mean(amounts_24h))
            amt_zscore_24h = (amount - mean_24h) / std_24h
        else:
            amt_zscore_24h = 0.0

        # Median ratio
        median_24h = float(np.median(amounts_24h)) if amounts_24h else amount
        amount_to_median_ratio = amount / max(median_24h, 0.01)

        # Time since last
        if history:
            last_ts = max(e[0] for e in history)
            time_since_last_txn_seconds = ts_unix - last_ts
        else:
            time_since_last_txn_seconds = 0.0

        # Unique merchants / categories in 24h
        unique_merchants_24h = len({e[2] for e in h_24h})
        unique_categories_24h = len({e[3] for e in h_24h})

        # Store this transaction for future lookups
        merchant = str(txn.get("merchant", ""))
        self._history[cc_num].append((ts_unix, amount, merchant, cat))

        return {
            "amount": amount,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "category_encoded": category_encoded,
            "distance_km": distance_km,
            "amount_to_median_ratio": amount_to_median_ratio,
            "txn_count_1h": txn_count_1h,
            "txn_count_6h": txn_count_6h,
            "txn_count_24h": txn_count_24h,
            "total_spend_1h": total_spend_1h,
            "total_spend_6h": total_spend_6h,
            "total_spend_24h": total_spend_24h,
            "avg_spend_24h": avg_spend_24h,
            "time_since_last_txn_seconds": time_since_last_txn_seconds,
            "amt_zscore_24h": amt_zscore_24h,
            "unique_merchants_24h": unique_merchants_24h,
            "unique_categories_24h": unique_categories_24h,
        }
