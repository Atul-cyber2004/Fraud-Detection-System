# Real-Time Transaction Fraud & Anomaly Detection System

Production-grade fraud detection system with automated retraining, drift monitoring, and a low-latency scoring API.

## Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌───────────────┐
│  CSV Replay /   │────▶│   Redis      │────▶│  Feature      │
│  Synthetic Gen  │     │   Stream     │     │  Engine       │
└─────────────────┘     └──────────────┘     └───────┬───────┘
                                                      │
                              ┌────────────────────────▼──────┐
                              │         FastAPI Service        │
                              │  ┌──────────┐  ┌───────────┐  │
                              │  │ XGBoost/ │  │ Isolation  │  │
                              │  │ LogReg   │  │ Forest     │  │
                              │  └──────────┘  └───────────┘  │
                              └────────┬──────────────────────┘
                                       │
                    ┌──────────────────┐│┌──────────────────┐
                    │   PostgreSQL     │││   MLflow         │
                    │   (txns, preds,  │││   (experiments,  │
                    │    drift logs)   │││    artifacts)    │
                    └──────────────────┘│└──────────────────┘
                                       │
                              ┌────────▼──────────┐
                              │  Streamlit        │
                              │  Dashboard        │
                              └───────────────────┘
```

## Stack

| Layer | Technology |
|-------|-----------|
| Data Pipeline | Pandas, Redis Streams, Sparkov CSV replay |
| Feature Engineering | Rolling velocity, spend ratios, haversine distance, z-scores |
| Models | Logistic Regression, XGBoost, Isolation Forest |
| Experiment Tracking | MLflow |
| Serving | FastAPI (< 10ms inference) |
| Storage | PostgreSQL |
| Monitoring | KS test, PSI drift detection, alert-rate tracking |
| Dashboard | Streamlit + Plotly |
| Orchestration | Docker Compose |
| CI/CD | GitHub Actions (scheduled retraining) |

## Quick Start

### 1. Download Data

```bash
# Install kaggle CLI first: pip install kaggle
python data/download_datasets.py --dataset sparkov
```

This downloads the Sparkov dataset (~1.8M transactions) to `data/`.

### 2. Start Infrastructure

```bash
cp .env.example .env
docker compose up -d postgres redis mlflow
```

### 3. Train Models

```bash
pip install -r requirements.txt
python -m scripts.train_models --data data/fraudTrain.csv
```

This trains three models (Logistic Regression, XGBoost, Isolation Forest), logs metrics to MLflow, and saves artifacts to `model_artifacts/`.

### 4. Start the API

```bash
# Local
uvicorn src.api.app:app --reload

# Or via Docker
docker compose up -d api
```

### 5. Score a Transaction

```bash
curl -X POST http://localhost:8000/api/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn-001",
    "timestamp": "2024-06-15T14:30:00",
    "cc_num": "4111111111111111",
    "amount": 985.50,
    "category": "shopping_net",
    "merchant": "online_store_xyz",
    "lat": 40.7128,
    "long": -74.006,
    "merch_lat": 34.0522,
    "merch_long": -118.2437
  }'
```

Response:
```json
{
  "transaction_id": "txn-001",
  "fraud_probability": 0.847,
  "anomaly_score": 0.72,
  "decision": "BLOCK",
  "inference_ms": 3.21
}
```

### 6. Stream Live Traffic

```bash
# Replay historical CSV
python -m scripts.replay_stream --mode csv --data data/fraudTrain.csv --limit 1000

# Synthetic stream with fraud spike
python -m scripts.replay_stream --mode synthetic --fraud-rate 0.035 --spike-after 500

# Infinite synthetic stream
python -m scripts.replay_stream --mode synthetic
```

### 7. Launch Dashboard

```bash
streamlit run src/dashboard/streamlit_app.py

# Or via Docker
docker compose up -d dashboard
```

Open http://localhost:8501 for live alerts, drift metrics, and threshold tuning.

## Full Docker Compose

```bash
docker compose up -d                          # Core services
docker compose --profile streaming up -d      # With stream producer
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check with model status |
| POST | `/api/v1/score` | Score a single transaction |
| POST | `/api/v1/score/batch` | Score multiple transactions |
| GET | `/api/v1/metrics` | Prediction metrics summary |
| GET | `/api/v1/drift` | Drift detection status |
| GET | `/api/v1/predictions/recent` | Recent predictions |
| POST | `/api/v1/thresholds` | Update decision thresholds |

## Feature Engineering

Features computed for each transaction:

| Feature | Description |
|---------|-------------|
| `amount` | Transaction amount |
| `hour_of_day` | Hour (0–23) |
| `day_of_week` | Day (0=Mon, 6=Sun) |
| `is_weekend` | Weekend flag |
| `category_encoded` | Merchant category code |
| `distance_km` | Haversine distance: cardholder ↔ merchant |
| `txn_count_{1,6,24}h` | Rolling transaction count per card |
| `total_spend_{1,6,24}h` | Rolling spend per card |
| `avg_spend_24h` | 24h average spend |
| `amt_zscore_24h` | Amount z-score over 24h window |
| `amount_to_median_ratio` | Amount / median ratio |
| `time_since_last_txn_seconds` | Seconds since last transaction |
| `unique_merchants_24h` | Distinct merchants in 24h |
| `unique_categories_24h` | Distinct categories in 24h |

## Decision Logic

```
fraud_probability >= 0.5  →  BLOCK   (auto-decline)
fraud_probability >= 0.3  →  REVIEW  (manual review queue)
fraud_probability <  0.3  →  APPROVE
```

Thresholds are adjustable at runtime via the API or dashboard.

## Testing

```bash
pytest tests/ -v
```

## Datasets

| Dataset | Size | Best For |
|---------|------|----------|
| Sparkov Simulated | ~1.8M txns | End-to-end feature engineering |
| IEEE-CIS Fraud | ~590K txns | Complex tabular + identity modeling |
| PaySim | ~6.3M txns | Mobile wallet / P2P transfers |
| ULB Credit Card | ~284K txns | Quick baseline (PCA features) |
