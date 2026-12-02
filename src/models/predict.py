"""Model inference: load trained artifacts and score transactions."""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from src.features.engineering import FEATURE_COLUMNS, RealtimeFeatureEngine
from src.config import get_settings

logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path("model_artifacts")


class FraudPredictor:
    """Loads the best supervised model + isolation forest and scores transactions."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
        anomaly_path: Optional[str] = None,
        feature_engine: Optional[RealtimeFeatureEngine] = None,
    ):
        settings = get_settings()
        self.block_threshold = settings.model_threshold
        self.review_threshold = settings.review_threshold

        # Load feature metadata
        meta_path = ARTIFACT_DIR / "feature_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            self.feature_columns = meta.get("feature_columns", FEATURE_COLUMNS)
            if model_path is None:
                best_version = meta["best_version"]
                model_path = str(ARTIFACT_DIR / f"{best_version}_model.joblib")
                scaler_candidate = ARTIFACT_DIR / f"{best_version}_scaler.joblib"
                if scaler_candidate.exists():
                    scaler_path = str(scaler_candidate)
            if anomaly_path is None:
                anomaly_version = meta.get("anomaly_version")
                if anomaly_version:
                    anomaly_path = str(ARTIFACT_DIR / f"{anomaly_version}_model.joblib")
        else:
            self.feature_columns = FEATURE_COLUMNS

        self.model = joblib.load(model_path) if model_path and Path(model_path).exists() else None
        self.scaler = joblib.load(scaler_path) if scaler_path and Path(scaler_path).exists() else None
        self.anomaly_model = joblib.load(anomaly_path) if anomaly_path and Path(anomaly_path).exists() else None

        if self.model is None:
            raise FileNotFoundError(f"No model found at {model_path}. Run training first.")

        # Feature engine (in-memory, no Redis needed)
        self.feature_engine = feature_engine or RealtimeFeatureEngine()

        logger.info("FraudPredictor loaded. Model=%s, Anomaly=%s", model_path, anomaly_path or "none")

    def score(self, transaction: dict) -> dict:
        """Score a single transaction and return decision + probabilities."""
        start = time.perf_counter()

        features = self.feature_engine.compute(transaction)

        feature_vector = np.array(
            [[features.get(col, 0.0) for col in self.feature_columns]]
        )
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

        if self.scaler is not None:
            feature_vector_scaled = self.scaler.transform(feature_vector)
        else:
            feature_vector_scaled = feature_vector

        fraud_prob = float(self.model.predict_proba(feature_vector_scaled)[:, 1][0])

        anomaly_score = None
        if self.anomaly_model is not None:
            raw = self.anomaly_model.decision_function(feature_vector)
            anomaly_score = float(-raw[0])

        if fraud_prob >= self.block_threshold:
            decision = "BLOCK"
        elif fraud_prob >= self.review_threshold:
            decision = "REVIEW"
        else:
            decision = "APPROVE"

        inference_ms = (time.perf_counter() - start) * 1000

        return {
            "fraud_probability": round(fraud_prob, 6),
            "anomaly_score": round(anomaly_score, 6) if anomaly_score is not None else None,
            "decision": decision,
            "features": features,
            "inference_ms": round(inference_ms, 2),
        }
