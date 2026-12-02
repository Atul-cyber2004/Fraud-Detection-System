"""Data drift and model performance monitoring.

Computes statistical drift metrics (KS test, PSI) between reference
and production feature distributions, and tracks alert-rate shifts.
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import text

from src.database.connection import get_db_session
from src.database.models import DriftLog, Prediction
from src.features.engineering import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def ks_test(reference: np.ndarray, production: np.ndarray) -> tuple[float, bool]:
    """Two-sample Kolmogorov-Smirnov test. Returns (statistic, drift_detected)."""
    stat, p_value = stats.ks_2samp(reference, production)
    return float(stat), bool(p_value < 0.01)


def population_stability_index(
    reference: np.ndarray, production: np.ndarray, bins: int = 10
) -> float:
    """Population Stability Index. PSI > 0.2 is typically significant drift."""
    breakpoints = np.linspace(
        min(reference.min(), production.min()) - 1e-6,
        max(reference.max(), production.max()) + 1e-6,
        bins + 1,
    )
    ref_counts = np.histogram(reference, bins=breakpoints)[0] + 1
    prod_counts = np.histogram(production, bins=breakpoints)[0] + 1
    ref_pct = ref_counts / ref_counts.sum()
    prod_pct = prod_counts / prod_counts.sum()
    psi = np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct))
    return float(psi)


class DriftMonitor:
    """Monitors feature drift and alert-rate shifts."""

    def __init__(self, reference_data: Optional[pd.DataFrame] = None):
        self.reference = reference_data

    def set_reference(self, df: pd.DataFrame) -> None:
        self.reference = df

    def check_feature_drift(
        self, production_data: pd.DataFrame, features: Optional[list[str]] = None,
    ) -> list[dict]:
        if self.reference is None:
            raise ValueError("Reference data not set.")

        if features is None:
            features = [
                c for c in FEATURE_COLUMNS
                if c in production_data.columns and c in self.reference.columns
            ]

        results = []
        for feat in features:
            ref_vals = self.reference[feat].dropna().values
            prod_vals = production_data[feat].dropna().values
            if len(ref_vals) < 10 or len(prod_vals) < 10:
                continue

            ks_stat, ks_drifted = ks_test(ref_vals, prod_vals)
            psi = population_stability_index(ref_vals, prod_vals)

            results.append({
                "feature_name": feat,
                "ks_statistic": round(ks_stat, 6),
                "ks_drift_detected": ks_drifted,
                "psi": round(psi, 6),
                "psi_drift_detected": psi > 0.2,
                "drift_detected": ks_drifted or psi > 0.2,
                "timestamp": datetime.utcnow().isoformat(),
            })
        return results

    def check_alert_rate_shift(self, window_hours: int = 1, baseline_rate: Optional[float] = None) -> dict:
        try:
            with get_db_session() as session:
                cutoff = datetime.utcnow() - timedelta(hours=window_hours)
                query = text("""
                    SELECT decision, COUNT(*) as cnt
                    FROM predictions
                    WHERE timestamp >= :cutoff
                    GROUP BY decision
                """)
                rows = session.execute(query, {"cutoff": str(cutoff)}).fetchall()
        except Exception:
            return {"alert_rate": 0.0, "shift_detected": False, "total_predictions": 0}

        if not rows:
            return {"alert_rate": 0.0, "shift_detected": False, "total_predictions": 0}

        counts = {r[0]: r[1] for r in rows}
        total = sum(counts.values())
        alert_count = counts.get("BLOCK", 0) + counts.get("REVIEW", 0)
        alert_rate = alert_count / total if total > 0 else 0.0

        if baseline_rate is None:
            baseline_rate = 0.01  # ~1% is normal for a precise fraud model

        return {
            "alert_rate": round(alert_rate, 4),
            "block_rate": round(counts.get("BLOCK", 0) / max(total, 1), 4),
            "review_rate": round(counts.get("REVIEW", 0) / max(total, 1), 4),
            "total_predictions": total,
            "shift_detected": abs(alert_rate - baseline_rate) > 0.03,
            "baseline_rate": baseline_rate,
        }

    def log_drift_to_db(self, drift_results: list[dict]) -> None:
        with get_db_session() as session:
            for result in drift_results:
                log_entry = DriftLog(
                    feature_name=result["feature_name"],
                    drift_score=result["ks_statistic"],
                    drift_detected=result["drift_detected"],
                    metric_type="ks",
                    details=json.dumps(result),
                )
                session.add(log_entry)

    def get_drift_summary(self) -> dict:
        try:
            with get_db_session() as session:
                query = text("""
                    SELECT feature_name, drift_score, drift_detected, details, timestamp
                    FROM drift_logs
                    WHERE id IN (
                        SELECT MAX(id) FROM drift_logs GROUP BY feature_name
                    )
                    ORDER BY timestamp DESC
                """)
                rows = session.execute(query).fetchall()
        except Exception:
            return {"total_features_monitored": 0, "features_drifted": [], "drift_detected": False, "details": []}

        features_drifted = []
        all_features = []
        for r in rows:
            ts = r[4]
            if ts is not None and hasattr(ts, "isoformat"):
                ts = ts.isoformat()
            entry = {
                "feature_name": r[0],
                "drift_score": r[1],
                "drift_detected": r[2],
                "details": json.loads(r[3]) if r[3] else {},
                "timestamp": str(ts) if ts else None,
            }
            all_features.append(entry)
            if r[2]:
                features_drifted.append(r[0])

        return {
            "total_features_monitored": len(all_features),
            "features_drifted": features_drifted,
            "drift_detected": len(features_drifted) > 0,
            "details": all_features,
        }
