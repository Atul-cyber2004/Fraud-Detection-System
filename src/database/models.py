"""SQLAlchemy ORM models for the fraud detection system."""

from datetime import datetime
from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    DateTime,
    Boolean,
    Text,
    Index,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Transaction(Base):
    """Raw transaction events ingested from the stream or CSV."""

    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(64), unique=True, nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)

    # Card / customer
    cc_num = Column(String(32), nullable=False, index=True)
    first_name = Column(String(128))
    last_name = Column(String(128))

    # Merchant
    merchant = Column(String(256))
    category = Column(String(64), index=True)

    # Amounts
    amount = Column(Float, nullable=False)

    # Location
    lat = Column(Float)
    long = Column(Float)
    merch_lat = Column(Float)
    merch_long = Column(Float)

    # Demographics
    city = Column(String(128))
    state = Column(String(64))
    zip_code = Column(String(16))
    city_pop = Column(Integer)
    job = Column(String(256))
    dob = Column(String(16))

    # Ground truth (1 = fraud, 0 = legit, NULL = unlabelled)
    is_fraud = Column(Integer, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_txn_cc_ts", "cc_num", "timestamp"),
    )


class Prediction(Base):
    """Model predictions and decisions logged for every scored transaction."""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(64), nullable=False, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

    # Model outputs
    model_version = Column(String(64))
    fraud_probability = Column(Float, nullable=False)
    anomaly_score = Column(Float)

    # Decision
    decision = Column(String(16), nullable=False)  # APPROVE, REVIEW, BLOCK
    threshold_used = Column(Float)

    # Features snapshot (JSON blob for auditing)
    features_json = Column(Text)

    # Latency
    inference_ms = Column(Float)


class DriftLog(Base):
    """Periodic drift measurement snapshots."""

    __tablename__ = "drift_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    feature_name = Column(String(128))
    drift_score = Column(Float)  # e.g., KS statistic or PSI
    drift_detected = Column(Boolean, default=False)
    metric_type = Column(String(32))  # "ks", "psi", "js_divergence"
    details = Column(Text)  # JSON blob with extra info


class ModelRegistry(Base):
    """Track trained model versions and their performance."""

    __tablename__ = "model_registry"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(128), nullable=False)
    version = Column(String(64), nullable=False, unique=True)
    trained_at = Column(DateTime, default=datetime.utcnow)
    mlflow_run_id = Column(String(64))

    # Performance on validation set
    auc_roc = Column(Float)
    precision_at_threshold = Column(Float)
    recall_at_threshold = Column(Float)
    f1_score = Column(Float)

    # Status
    is_active = Column(Boolean, default=False)
    artifact_path = Column(String(512))
    notes = Column(Text)
