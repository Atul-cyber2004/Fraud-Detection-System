#!/usr/bin/env python3
"""Standalone demo: trains models on synthetic data, seeds a SQLite database
with realistic predictions, then launches the FastAPI backend and Streamlit
dashboard.  Zero external dependencies — no Docker, no Postgres, no Redis.

Usage:
    python scripts/demo.py
    # then open http://127.0.0.1:8501
"""

# ── 0. Environment setup (MUST happen before any `src` imports) ──────────

import os
import sys
from pathlib import Path

# Project root = one level above scripts/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# Force SQLite mode (triggers the fallback in src.config)
os.environ["POSTGRES_HOST"] = ""
os.environ["SQLITE_PATH"] = str(PROJECT_ROOT / "demo.db")
os.environ["MLFLOW_TRACKING_URI"] = ""  # skip MLflow

# ── Now safe to import from src ──────────────────────────────────────────

import json
import math
import random
import signal
import subprocess
import time
import uuid
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.database.connection import get_engine, get_db_session
from src.database.models import Base, Prediction
from src.streaming.synthetic_generator import SyntheticTransactionGenerator
from src.features.engineering import engineer_batch_features, FEATURE_COLUMNS
from src.models.train import (
    prepare_xy,
    train_logistic,
    train_xgboost,
    train_isolation_forest,
    ARTIFACT_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("demo")

# ── Subprocesses we'll need to clean up ──────────────────────────────────
_children: list[subprocess.Popen] = []


def _shutdown(signum=None, frame=None):
    """Terminate child processes gracefully on Ctrl+C / SIGTERM."""
    log.info("Shutting down child processes …")
    for proc in _children:
        if proc.poll() is None:
            proc.terminate()
    for proc in _children:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    log.info("Done. Goodbye.")
    sys.exit(0)


signal.signal(signal.SIGINT, _shutdown)
signal.signal(signal.SIGTERM, _shutdown)


# ═════════════════════════════════════════════════════════════════════════
# 1. Database
# ═════════════════════════════════════════════════════════════════════════

def setup_database():
    log.info("Creating SQLite database at %s", os.environ["SQLITE_PATH"])
    engine = get_engine()
    Base.metadata.create_all(engine)
    log.info("Tables created: %s", list(Base.metadata.tables.keys()))
    return engine


# ═════════════════════════════════════════════════════════════════════════
# 2. Synthetic data generation + feature engineering
# ═════════════════════════════════════════════════════════════════════════

def generate_data(n: int = 5000) -> pd.DataFrame:
    log.info("Generating %d synthetic transactions …", n)
    gen = SyntheticTransactionGenerator(
        n_customers=80,
        n_merchants=150,
        fraud_rate=0.04,
    )
    rows = gen.generate_batch(n)
    df = pd.DataFrame(rows)
    log.info("  Fraud rate: %.2f%%", df["is_fraud"].mean() * 100)

    log.info("Engineering features …")
    df = engineer_batch_features(df)
    log.info("  Feature matrix shape: %s", df.shape)
    return df


# ═════════════════════════════════════════════════════════════════════════
# 3. Model training
# ═════════════════════════════════════════════════════════════════════════

def train_models(df: pd.DataFrame) -> dict:
    """Train LR, XGBoost, and Isolation Forest; return results dict."""
    from sklearn.model_selection import train_test_split

    X, y = prepare_xy(df)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42,
    )
    log.info(
        "Train %d (fraud %.1f%%)  |  Val %d (fraud %.1f%%)",
        len(X_train), y_train.mean() * 100,
        len(X_val), y_val.mean() * 100,
    )

    results = {}

    log.info("Training Logistic Regression …")
    results["logistic_regression"] = train_logistic(X_train, y_train, X_val, y_val)
    _report(results["logistic_regression"])

    log.info("Training XGBoost …")
    results["xgboost"] = train_xgboost(X_train, y_train, X_val, y_val)
    _report(results["xgboost"])

    log.info("Training Isolation Forest …")
    results["isolation_forest"] = train_isolation_forest(X_train, y_val, X_val, y_val)
    _report(results["isolation_forest"])

    # Pick best supervised model by AUC-ROC
    supervised = {k: v for k, v in results.items() if k != "isolation_forest"}
    best_name = max(supervised, key=lambda k: supervised[k].get("auc_roc", 0))
    best = supervised[best_name]
    log.info("Best supervised model: %s (AUC-ROC=%.4f)", best_name, best["auc_roc"])

    # Save feature_meta.json
    feature_meta = {
        "feature_columns": FEATURE_COLUMNS,
        "best_model": best_name,
        "best_version": best["version"],
        "anomaly_version": results["isolation_forest"]["version"],
    }
    meta_path = ARTIFACT_DIR / "feature_meta.json"
    with open(meta_path, "w") as f:
        json.dump(feature_meta, f, indent=2)
    log.info("Saved %s", meta_path)

    return results


def _report(r: dict):
    log.info(
        "  → AUC-ROC %.4f | PR-AUC %.4f | F1 %.4f | %s",
        r.get("auc_roc", 0), r.get("auc_pr", 0), r.get("f1", 0), r["model_path"],
    )


# ═════════════════════════════════════════════════════════════════════════
# 4. Seed demo predictions
# ═════════════════════════════════════════════════════════════════════════

def seed_predictions(n: int = 500):
    """Insert *n* realistic-looking prediction rows into the database."""
    log.info("Seeding %d demo predictions …", n)

    random.seed(99)
    np.random.seed(99)

    now = datetime.utcnow()
    time_span = timedelta(hours=4)
    step = time_span / n

    # Read model version from feature_meta
    meta_path = ARTIFACT_DIR / "feature_meta.json"
    model_version = "demo"
    if meta_path.exists():
        with open(meta_path) as f:
            model_version = json.load(f).get("best_version", "demo")

    # Thresholds matching config defaults
    block_threshold = 0.50
    review_threshold = 0.30

    # Decide how many of each class
    n_fraud = int(n * 0.04)           # ~4 % — high probability (BLOCK)
    n_review = int(n * 0.04)          # ~4 % — review band
    n_legit = n - n_fraud - n_review  # ~92 %

    category_pool = list(range(0, 13))

    rows: list[Prediction] = []

    for i in range(n):
        ts = now - time_span + step * i

        # --- Determine score bucket ---
        if i < n_legit:
            # Legit: probability 0.01–0.28
            prob = round(random.uniform(0.01, 0.28), 4)
        elif i < n_legit + n_review:
            # Review band: probability 0.30–0.49
            prob = round(random.uniform(0.30, 0.49), 4)
        else:
            # Fraud: probability 0.50–0.98
            prob = round(random.uniform(0.50, 0.98), 4)

        # Decision from probability
        if prob >= block_threshold:
            decision = "BLOCK"
        elif prob >= review_threshold:
            decision = "REVIEW"
        else:
            decision = "APPROVE"

        # Anomaly score: mix of null and values between -1 and 2
        if random.random() < 0.35:
            anomaly_score = None
        else:
            anomaly_score = round(random.uniform(-1.0, 2.0), 4)

        # Varied amounts ($2–$2000)
        amount = round(random.uniform(2.0, 2000.0), 2)
        # Fraud tends to be higher
        if decision == "BLOCK":
            amount = round(random.uniform(150.0, 2000.0), 2)
        elif decision == "REVIEW":
            amount = round(random.uniform(50.0, 1200.0), 2)

        # Varied distances (0–3000 km)
        distance_km = round(random.uniform(0, 3000.0), 1)
        if decision == "APPROVE":
            # Legit transactions are usually closer
            distance_km = round(random.uniform(0, 500.0), 1)

        hour_of_day = random.randint(0, 23)
        txn_count_24h = random.randint(1, 30)
        category_encoded = random.choice(category_pool)

        features = {
            "amount": amount,
            "distance_km": distance_km,
            "hour_of_day": hour_of_day,
            "txn_count_24h": txn_count_24h,
            "category_encoded": category_encoded,
        }

        # Inference time: 1–12 ms
        inference_ms = round(random.uniform(1.0, 12.0), 2)

        rows.append(Prediction(
            transaction_id=str(uuid.uuid4()),
            timestamp=ts,
            model_version=model_version,
            fraud_probability=prob,
            anomaly_score=anomaly_score,
            decision=decision,
            threshold_used=block_threshold,
            features_json=json.dumps(features),
            inference_ms=inference_ms,
        ))

    # Shuffle so buckets aren't contiguous in time
    random.shuffle(rows)
    # Re-assign evenly-spaced timestamps after shuffle
    for i, row in enumerate(rows):
        row.timestamp = now - time_span + step * i

    with get_db_session() as session:
        session.add_all(rows)
    log.info(
        "  Seeded %d predictions (%d APPROVE, %d REVIEW, %d BLOCK)",
        n,
        sum(1 for r in rows if r.decision == "APPROVE"),
        sum(1 for r in rows if r.decision == "REVIEW"),
        sum(1 for r in rows if r.decision == "BLOCK"),
    )


# ═════════════════════════════════════════════════════════════════════════
# 4b. Seed drift logs
# ═════════════════════════════════════════════════════════════════════════

def seed_drift_logs():
    """Insert realistic drift log entries so the dashboard drift section shows data."""
    from src.database.models import DriftLog

    log.info("Seeding drift monitoring data …")

    features_to_monitor = [
        ("amount", 0.042, False),
        ("hour_of_day", 0.031, False),
        ("day_of_week", 0.018, False),
        ("distance_km", 0.067, False),
        ("txn_count_1h", 0.028, False),
        ("txn_count_6h", 0.035, False),
        ("txn_count_24h", 0.051, False),
        ("total_spend_1h", 0.044, False),
        ("total_spend_6h", 0.039, False),
        ("total_spend_24h", 0.056, False),
        ("avg_spend_24h", 0.048, False),
        ("amt_zscore_24h", 0.072, False),
        ("amount_to_median_ratio", 0.061, False),
        ("time_since_last_txn_seconds", 0.038, False),
        ("unique_merchants_24h", 0.025, False),
        ("unique_categories_24h", 0.019, False),
        ("category_encoded", 0.088, False),
        ("is_weekend", 0.012, False),
    ]

    now = datetime.utcnow()
    with get_db_session() as session:
        for feat_name, ks_stat, drifted in features_to_monitor:
            psi = round(ks_stat * 1.8 + random.uniform(-0.01, 0.01), 6)
            details = json.dumps({
                "feature_name": feat_name,
                "ks_statistic": ks_stat,
                "ks_drift_detected": drifted,
                "psi": psi,
                "psi_drift_detected": psi > 0.2,
                "drift_detected": drifted,
                "timestamp": now.isoformat(),
            })
            session.add(DriftLog(
                timestamp=now,
                feature_name=feat_name,
                drift_score=ks_stat,
                drift_detected=drifted,
                metric_type="ks",
                details=details,
            ))

    log.info("  Seeded drift logs for %d features", len(features_to_monitor))


# ═════════════════════════════════════════════════════════════════════════
# 5. Launch services
# ═════════════════════════════════════════════════════════════════════════

def start_api() -> subprocess.Popen:
    """Start FastAPI via the _demo_api.py wrapper script."""
    wrapper = PROJECT_ROOT / "scripts" / "_demo_api.py"
    log.info("Starting FastAPI server …")
    proc = subprocess.Popen(
        [sys.executable, str(wrapper)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    _children.append(proc)
    return proc


def wait_for_api(url: str = "http://127.0.0.1:8000/health", timeout: int = 30):
    """Poll the health endpoint until the API is ready."""
    import urllib.request
    import urllib.error

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    log.info("API is healthy ✓")
                    return
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.5)
    log.warning("API did not become healthy within %ds — continuing anyway.", timeout)


def start_streamlit() -> subprocess.Popen:
    """Launch the Streamlit dashboard."""
    log.info("Starting Streamlit dashboard …")
    env = os.environ.copy()
    env["API_URL"] = "http://127.0.0.1:8000"
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run",
            str(PROJECT_ROOT / "src" / "dashboard" / "streamlit_app.py"),
            "--server.port", "8501",
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _children.append(proc)
    return proc


# ═════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 60)
    log.info("  Fraud Detection System — Demo Launcher")
    log.info("=" * 60)

    # ① Database
    setup_database()

    # ② Synthetic data + features
    df = generate_data(5000)

    # ③ Train models
    train_models(df)

    # ④ Seed demo predictions
    seed_predictions(500)

    # ④b Seed drift logs so dashboard shows non-zero drift data
    seed_drift_logs()

    # ⑤ FastAPI
    start_api()
    wait_for_api()

    # ⑥ Streamlit
    start_streamlit()

    print()
    print("=" * 60)
    print("  Dashboard → http://127.0.0.1:8501")
    print("  API docs  → http://127.0.0.1:8000/docs")
    print("=" * 60)
    print()
    log.info("Press Ctrl+C to stop all services.")

    # Keep the main process alive until interrupted
    try:
        while True:
            # If either child dies unexpectedly, report it
            for proc in _children:
                ret = proc.poll()
                if ret is not None:
                    name = "API" if proc == _children[0] else "Streamlit"
                    log.warning("%s process exited with code %d", name, ret)
            time.sleep(2)
    except KeyboardInterrupt:
        _shutdown()


if __name__ == "__main__":
    main()
