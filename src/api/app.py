"""FastAPI application for real-time fraud scoring, monitoring, and management."""

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.config import get_settings
from src.database.connection import get_engine, get_db_session
from src.database.models import Base, Transaction, Prediction, ModelRegistry
from src.models.predict import FraudPredictor
from src.monitoring.drift import DriftMonitor

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class TransactionRequest(BaseModel):
    """Incoming transaction payload."""
    transaction_id: str = Field(..., max_length=64)
    timestamp: str
    cc_num: str
    amount: float
    category: str = ""
    merchant: str = ""
    lat: Optional[float] = None
    long: Optional[float] = None
    merch_lat: Optional[float] = None
    merch_long: Optional[float] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    zip_code: Optional[str] = None
    city_pop: Optional[int] = None
    job: Optional[str] = None
    dob: Optional[str] = None
    is_fraud: Optional[int] = None


class ScoreResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    anomaly_score: Optional[float] = None
    decision: str
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class MetricsResponse(BaseModel):
    total_predictions: int
    block_count: int
    review_count: int
    approve_count: int
    avg_inference_ms: float
    block_rate: float
    review_rate: float


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

predictor: Optional[FraudPredictor] = None
drift_monitor: Optional[DriftMonitor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, drift_monitor

    engine = get_engine()
    Base.metadata.create_all(engine)
    logger.info("Database tables created/verified.")

    artifact_dir = Path("model_artifacts")
    if (artifact_dir / "feature_meta.json").exists():
        try:
            predictor = FraudPredictor()
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.warning("Could not load model: %s", e)
            predictor = None
    else:
        logger.warning("No model artifacts found. Train a model first.")
        predictor = None

    drift_monitor = DriftMonitor()
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring with drift monitoring",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    """Redirect root to API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
async def health():
    meta_path = Path("model_artifacts/feature_meta.json")
    version = "none"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        version = meta.get("best_version", "unknown")
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None,
        version=version,
    )


@app.post("/api/v1/score", response_model=ScoreResponse)
async def score_transaction(txn: TransactionRequest, background_tasks: BackgroundTasks):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train a model first.")

    txn_dict = txn.model_dump()
    result = predictor.score(txn_dict)

    background_tasks.add_task(_log_prediction, txn_dict, result)
    if txn.is_fraud is not None:
        background_tasks.add_task(_store_transaction, txn_dict)

    return ScoreResponse(
        transaction_id=txn.transaction_id,
        fraud_probability=result["fraud_probability"],
        anomaly_score=result["anomaly_score"],
        decision=result["decision"],
        inference_ms=result["inference_ms"],
    )


@app.post("/api/v1/score/batch")
async def score_batch(transactions: list[TransactionRequest], background_tasks: BackgroundTasks):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    results = []
    for txn in transactions:
        txn_dict = txn.model_dump()
        result = predictor.score(txn_dict)
        results.append(ScoreResponse(
            transaction_id=txn.transaction_id,
            fraud_probability=result["fraud_probability"],
            anomaly_score=result["anomaly_score"],
            decision=result["decision"],
            inference_ms=result["inference_ms"],
        ))
        background_tasks.add_task(_log_prediction, txn_dict, result)
    return results


@app.get("/api/v1/metrics", response_model=MetricsResponse)
async def get_metrics():
    from sqlalchemy import text
    with get_db_session() as session:
        row = session.execute(text("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END) as blocks,
                SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END) as reviews,
                SUM(CASE WHEN decision = 'APPROVE' THEN 1 ELSE 0 END) as approves,
                COALESCE(AVG(inference_ms), 0) as avg_ms
            FROM predictions
        """)).fetchone()

    total = row[0] or 0
    return MetricsResponse(
        total_predictions=total,
        block_count=row[1] or 0,
        review_count=row[2] or 0,
        approve_count=row[3] or 0,
        avg_inference_ms=round(row[4] or 0.0, 2),
        block_rate=round((row[1] or 0) / max(total, 1), 4),
        review_rate=round((row[2] or 0) / max(total, 1), 4),
    )


@app.get("/api/v1/drift")
async def get_drift_status():
    if drift_monitor is None:
        raise HTTPException(status_code=503, detail="Drift monitor not initialized.")
    try:
        summary = drift_monitor.get_drift_summary()
        alert_rate = drift_monitor.check_alert_rate_shift()
        summary["alert_rate"] = alert_rate
        return summary
    except Exception as e:
        logger.error("Drift check failed: %s", e)
        return {
            "total_features_monitored": 0,
            "features_drifted": [],
            "drift_detected": False,
            "alert_rate": {"alert_rate": 0, "shift_detected": False, "total_predictions": 0},
        }


@app.get("/api/v1/predictions/recent")
async def get_recent_predictions(limit: int = 50, offset: int = 0):
    from sqlalchemy import text
    with get_db_session() as session:
        # Get total count
        total = session.execute(text("SELECT COUNT(*) FROM predictions")).fetchone()[0]

        rows = session.execute(
            text("""
                SELECT transaction_id, timestamp, fraud_probability,
                       anomaly_score, decision, inference_ms, features_json
                FROM predictions
                ORDER BY timestamp DESC
                LIMIT :limit OFFSET :offset
            """),
            {"limit": limit, "offset": offset},
        ).fetchall()

    results = []
    for r in rows:
        ts = r[1]
        if ts is not None and hasattr(ts, "isoformat"):
            ts = ts.isoformat()
        elif ts is None:
            ts = ""

        results.append({
            "transaction_id": r[0],
            "timestamp": str(ts),
            "fraud_probability": r[2],
            "anomaly_score": r[3],
            "decision": r[4],
            "inference_ms": r[5],
            "features": json.loads(r[6]) if r[6] else None,
        })
    return {"total": total, "predictions": results}


@app.post("/api/v1/thresholds")
async def update_thresholds(block_threshold: float, review_threshold: float):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    if not (0 < review_threshold < block_threshold <= 1):
        raise HTTPException(status_code=400, detail="Must have 0 < review_threshold < block_threshold <= 1")

    predictor.block_threshold = block_threshold
    predictor.review_threshold = review_threshold
    return {
        "block_threshold": block_threshold,
        "review_threshold": review_threshold,
        "message": "Thresholds updated.",
    }


# ---------------------------------------------------------------------------
# Background tasks
# ---------------------------------------------------------------------------

def _log_prediction(txn: dict, result: dict) -> None:
    try:
        meta_path = Path("model_artifacts/feature_meta.json")
        version = "unknown"
        if meta_path.exists():
            with open(meta_path) as f:
                version = json.load(f).get("best_version", "unknown")

        with get_db_session() as session:
            pred = Prediction(
                transaction_id=txn["transaction_id"],
                model_version=version,
                fraud_probability=result["fraud_probability"],
                anomaly_score=result.get("anomaly_score"),
                decision=result["decision"],
                threshold_used=result.get("threshold_used"),
                features_json=json.dumps(result.get("features", {})),
                inference_ms=result["inference_ms"],
            )
            session.add(pred)
    except Exception as e:
        logger.error("Failed to log prediction: %s", e)


def _store_transaction(txn: dict) -> None:
    try:
        with get_db_session() as session:
            record = Transaction(
                transaction_id=txn["transaction_id"],
                timestamp=datetime.fromisoformat(txn["timestamp"]),
                cc_num=txn["cc_num"],
                amount=txn["amount"],
                merchant=txn.get("merchant"),
                category=txn.get("category"),
                lat=txn.get("lat"),
                long=txn.get("long"),
                merch_lat=txn.get("merch_lat"),
                merch_long=txn.get("merch_long"),
                first_name=txn.get("first_name"),
                last_name=txn.get("last_name"),
                city=txn.get("city"),
                state=txn.get("state"),
                zip_code=txn.get("zip_code"),
                city_pop=txn.get("city_pop"),
                job=txn.get("job"),
                dob=txn.get("dob"),
                is_fraud=txn.get("is_fraud"),
            )
            session.add(record)
    except Exception as e:
        logger.error("Failed to store transaction: %s", e)
