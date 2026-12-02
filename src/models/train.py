"""Model training pipeline with MLflow tracking.

Trains three model types:
  1. Logistic Regression (baseline)
  2. XGBoost (gradient-boosted tree)
  3. Isolation Forest (unsupervised anomaly detector)

Handles class imbalance via SMOTE and class-weight adjustments.
"""

import os
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    average_precision_score,
)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from src.features.engineering import FEATURE_COLUMNS, engineer_batch_features
from src.config import get_settings

logger = logging.getLogger(__name__)

ARTIFACT_DIR = Path("model_artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_sparkov_csv(path: str) -> pd.DataFrame:
    """Load a Sparkov-format CSV and engineer features."""
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)

    # Sparkov CSVs often have an unnamed index column
    if "Unnamed: 0" in df.columns:
        df.drop(columns=["Unnamed: 0"], inplace=True)

    df = engineer_batch_features(df)
    logger.info("Engineered features. Shape: %s, Fraud rate: %.4f", df.shape, df["is_fraud"].mean())
    return df


def prepare_xy(df: pd.DataFrame, feature_cols: Optional[list] = None):
    """Split into X (features) and y (label) arrays."""
    if feature_cols is None:
        feature_cols = FEATURE_COLUMNS

    # Only keep columns that exist
    available = [c for c in feature_cols if c in df.columns]
    missing = set(feature_cols) - set(available)
    if missing:
        logger.warning("Missing feature columns (filled with 0): %s", missing)

    X = df[available].copy()
    for col in missing:
        X[col] = 0.0

    # Reorder
    X = X[feature_cols]
    X = X.fillna(0).replace([np.inf, -np.inf], 0)

    y = df["is_fraud"].values
    return X, y


# ---------------------------------------------------------------------------
# Training functions
# ---------------------------------------------------------------------------

def train_logistic(X_train, y_train, X_val, y_val) -> dict:
    """Train a logistic regression baseline."""
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)

    # SMOTE on training set
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_sc, y_train)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_res, y_res)

    y_prob = model.predict_proba(X_val_sc)[:, 1]
    metrics = _compute_metrics(y_val, y_prob)

    version = f"lr_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    model_path = ARTIFACT_DIR / f"{version}_model.joblib"
    scaler_path = ARTIFACT_DIR / f"{version}_scaler.joblib"
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    return {
        "model": model,
        "scaler": scaler,
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "version": version,
        "model_name": "logistic_regression",
        **metrics,
    }


def train_xgboost(X_train, y_train, X_val, y_val) -> dict:
    """Train an XGBoost classifier with scale_pos_weight."""
    neg, pos = np.bincount(y_train.astype(int))
    scale_pos = neg / max(pos, 1)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        early_stopping_rounds=20,
        random_state=42,
        use_label_encoder=False,
        tree_method="hist",
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    y_prob = model.predict_proba(X_val)[:, 1]
    metrics = _compute_metrics(y_val, y_prob)

    version = f"xgb_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    model_path = ARTIFACT_DIR / f"{version}_model.joblib"
    joblib.dump(model, model_path)

    return {
        "model": model,
        "scaler": None,
        "model_path": str(model_path),
        "scaler_path": None,
        "version": version,
        "model_name": "xgboost",
        **metrics,
    }


def train_isolation_forest(X_train, y_val_for_tuning=None, X_val=None, y_val=None) -> dict:
    """Train an Isolation Forest anomaly detector."""
    model = IsolationForest(
        n_estimators=200,
        contamination=0.035,  # approximate fraud rate
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train)

    # Score on validation set if available
    metrics = {}
    if X_val is not None and y_val is not None:
        raw_scores = model.decision_function(X_val)
        # Convert to [0, 1] where higher = more anomalous
        anomaly_scores = -raw_scores
        anomaly_scores = (anomaly_scores - anomaly_scores.min()) / (
            anomaly_scores.max() - anomaly_scores.min() + 1e-8
        )
        metrics = _compute_metrics(y_val, anomaly_scores)

    version = f"iforest_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    model_path = ARTIFACT_DIR / f"{version}_model.joblib"
    joblib.dump(model, model_path)

    return {
        "model": model,
        "scaler": None,
        "model_path": str(model_path),
        "scaler_path": None,
        "version": version,
        "model_name": "isolation_forest",
        **metrics,
    }


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------

def _compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Compute common binary classification metrics."""
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "auc_pr": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }


# ---------------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------------

def run_training_pipeline(
    data_path: str,
    test_size: float = 0.2,
    track_mlflow: bool = True,
) -> dict:
    """End-to-end training: load data, engineer features, train all models,
    log to MLflow, return the best supervised model info."""

    settings = get_settings()

    df = load_sparkov_csv(data_path)
    X, y = prepare_xy(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    logger.info(
        "Train: %d (fraud=%.3f%%), Val: %d (fraud=%.3f%%)",
        len(X_train), y_train.mean() * 100,
        len(X_val), y_val.mean() * 100,
    )

    results = {}

    # --- MLflow experiment ---
    if track_mlflow:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("fraud_detection")

    # Train each model
    for train_fn, name in [
        (lambda: train_logistic(X_train, y_train, X_val, y_val), "logistic_regression"),
        (lambda: train_xgboost(X_train, y_train, X_val, y_val), "xgboost"),
        (lambda: train_isolation_forest(X_train, y_val, X_val, y_val), "isolation_forest"),
    ]:
        logger.info("Training %s...", name)
        result = train_fn()
        results[name] = result

        if track_mlflow:
            with mlflow.start_run(run_name=result["version"]):
                mlflow.log_params({
                    "model_name": result["model_name"],
                    "version": result["version"],
                    "train_size": len(X_train),
                    "val_size": len(X_val),
                    "fraud_rate": float(y.mean()),
                })
                for m in ["auc_roc", "auc_pr", "precision", "recall", "f1"]:
                    if m in result:
                        mlflow.log_metric(m, result[m])
                mlflow.log_artifact(result["model_path"])
                if result.get("scaler_path"):
                    mlflow.log_artifact(result["scaler_path"])

        logger.info(
            "%s — AUC-ROC: %.4f, PR-AUC: %.4f, F1: %.4f",
            name,
            result.get("auc_roc", 0),
            result.get("auc_pr", 0),
            result.get("f1", 0),
        )

    # Pick best supervised model by AUC-ROC
    supervised = {k: v for k, v in results.items() if k != "isolation_forest"}
    best_name = max(supervised, key=lambda k: supervised[k].get("auc_roc", 0))
    best = supervised[best_name]

    logger.info("Best supervised model: %s (AUC-ROC=%.4f)", best_name, best["auc_roc"])

    # Save feature column order
    feature_meta = {
        "feature_columns": FEATURE_COLUMNS,
        "best_model": best_name,
        "best_version": best["version"],
        "anomaly_version": results["isolation_forest"]["version"],
    }
    meta_path = ARTIFACT_DIR / "feature_meta.json"
    with open(meta_path, "w") as f:
        json.dump(feature_meta, f, indent=2)

    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/fraudTrain.csv"
    track = "--no-mlflow" not in sys.argv

    results = run_training_pipeline(data_path, track_mlflow=track)

    print("\n=== Training Results ===")
    for name, res in results.items():
        print(f"\n{name}:")
        for k in ["auc_roc", "auc_pr", "precision", "recall", "f1"]:
            if k in res:
                print(f"  {k}: {res[k]:.4f}")
        print(f"  artifact: {res['model_path']}")
