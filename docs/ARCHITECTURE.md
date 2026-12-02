# Architecture & Design — Real-Time Fraud Detection System

> **End-to-end MLOps pipeline** for credit card fraud detection: real-time scoring API, three ML models, automated drift monitoring, scheduled retraining, and a live operations dashboard.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Data Pipeline](#3-data-pipeline)
4. [Feature Engineering](#4-feature-engineering)
5. [Models](#5-models)
6. [Scoring & Decision Logic](#6-scoring--decision-logic)
7. [Monitoring & Drift Detection](#7-monitoring--drift-detection)
8. [Dashboard](#8-dashboard)
9. [Infrastructure & Deployment](#9-infrastructure--deployment)
10. [File Structure](#10-file-structure)
11. [Key Design Decisions](#11-key-design-decisions)

---

## 1. Project Overview

### What It Does

A production-grade system that scores credit card transactions in real time and decides — in under 10 ms — whether to **APPROVE**, send to human **REVIEW**, or **BLOCK** the transaction outright. It combines three ML models (Logistic Regression, XGBoost, Isolation Forest), 18 hand-crafted behavioral features, statistical drift monitoring, and a Streamlit operations dashboard into a single deployable stack.

### Why It Matters

Financial fraud demands a specific set of engineering constraints that generic ML projects don't address:

- **Speed**: Payment gateways expect sub-50 ms end-to-end latency. A slow model means a slow checkout.
- **Class imbalance**: Only ~0.58% of transactions are fraudulent. A naive model that always predicts "legitimate" would be 99.4% accurate — and completely useless.
- **Explainability**: Regulators and fraud analysts need to understand *why* a transaction was blocked. Black-box scores aren't enough.
- **Silent degradation**: Fraud patterns evolve. A model that was 95% accurate last month can silently drop to 70% if nobody is watching the data distributions.

This system addresses all four.

### Stack Summary

| Layer              | Technology                                      | Purpose                                     |
|--------------------|------------------------------------------------|---------------------------------------------|
| **API**            | FastAPI + Uvicorn                               | REST endpoint for real-time scoring          |
| **ML Models**      | XGBoost, Scikit-learn (LogReg + IsolationForest)| Supervised + unsupervised fraud detection    |
| **Feature Engine** | Pandas (batch) + in-memory cache (real-time)    | 18 behavioral features per transaction       |
| **Imbalance**      | imbalanced-learn (SMOTE) + class weights        | Oversample minority class during training    |
| **Experiment Tracking** | MLflow                                     | Log metrics, parameters, and model artifacts |
| **Database**       | PostgreSQL (prod) / SQLite (local)              | Store transactions, predictions, drift logs  |
| **ORM**            | SQLAlchemy 2.0                                  | Database abstraction with ORM models         |
| **Dashboard**      | Streamlit + Plotly                              | Live monitoring, threshold tuning, charts    |
| **Streaming**      | Synthetic generator + CSV replay + httpx        | Simulate production traffic for demos        |
| **Containers**     | Docker + Docker Compose                         | Multi-service orchestration                  |
| **CI/CD**          | GitHub Actions                                  | Scheduled drift-check + retraining           |
| **Language**       | Python 3.11                                     |                                              |

---

## 2. System Architecture

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           TRANSACTION SOURCES                               │
│                                                                             │
│   ┌──────────────┐   ┌──────────────────┐   ┌────────────────────┐         │
│   │  Sparkov CSV  │   │    Synthetic     │   │  External System   │         │
│   │  Replay       │   │    Generator     │   │  (webhook / API)   │         │
│   └──────┬───────┘   └───────┬──────────┘   └────────┬───────────┘         │
│          │                   │                        │                     │
│          └───────────────────┼────────────────────────┘                     │
│                              │  HTTP POST                                   │
│                              ▼                                              │
│  ┌───────────────────────────────────────────────────────────────────────┐  │
│  │                      FastAPI Scoring Service                          │  │
│  │                      (src/api/app.py)                                 │  │
│  │                                                                       │  │
│  │  ┌─────────────────┐   ┌─────────────────┐   ┌───────────────────┐   │  │
│  │  │  Feature Engine  │──▶│  Model Inference │──▶│ Decision Engine   │   │  │
│  │  │  (18 features)   │   │  XGB + IForest   │   │ BLOCK/REVIEW/     │   │  │
│  │  │                  │   │                   │   │ APPROVE            │   │  │
│  │  └─────────────────┘   └─────────────────┘   └───────┬───────────┘   │  │
│  │         ▲                                             │               │  │
│  │         │ Per-card                                    │               │  │
│  │         │ history                                     ▼               │  │
│  │  ┌──────┴──────┐                            ┌─────────────────────┐  │  │
│  │  │  In-Memory   │                            │  Background Tasks   │  │  │
│  │  │  Txn Cache   │                            │  (log to database)  │  │  │
│  │  └─────────────┘                            └────────┬────────────┘  │  │
│  │                                                       │               │  │
│  └───────────────────────────────────────────────────────┼───────────────┘  │
│                                                          │                  │
│                              ┌────────────────────────────┘                  │
│                              ▼                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                        Database Layer                                  │ │
│  │               PostgreSQL (prod) / SQLite (local)                       │ │
│  │                                                                        │ │
│  │  ┌──────────────┐ ┌──────────────┐ ┌────────────┐ ┌────────────────┐  │ │
│  │  │ transactions │ │ predictions  │ │ drift_logs │ │ model_registry │  │ │
│  │  └──────────────┘ └──────────────┘ └────────────┘ └────────────────┘  │ │
│  └───────────────────────────────┬────────────────────────────────────────┘ │
│                                  │                                          │
│                                  ▼                                          │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                   Streamlit Dashboard (:8501)                          │ │
│  │                                                                        │ │
│  │  Health │ Metrics │ Live Predictions │ Drift │ Thresholds │ Finance    │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                       MLflow Tracking (:5000)                          │ │
│  │             Experiment runs • Metrics • Model artifacts                 │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                     GitHub Actions (CI/CD)                             │ │
│  │          Weekly drift check → retrain → validate → upload              │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Component Descriptions

| Component | File(s) | Responsibility |
|-----------|---------|----------------|
| **FastAPI Scoring Service** | `src/api/app.py` | Accepts JSON transaction payloads, orchestrates feature computation + inference, returns decision in a single HTTP round-trip. Also exposes endpoints for metrics, drift status, threshold tuning, and recent predictions. |
| **Feature Engine** | `src/features/engineering.py` | Computes 18 behavioral features. Two modes: batch (Pandas rolling windows over full DataFrames) and real-time (single transaction + per-card in-memory history). |
| **Model Inference** | `src/models/predict.py` | Loads the best supervised model (XGBoost or LR) and the Isolation Forest from disk. Scores feature vectors and applies three-tier decision thresholds. |
| **Training Pipeline** | `src/models/train.py` | End-to-end: loads CSV → engineers features → stratified split → trains LR + XGB + IForest → logs to MLflow → saves artifacts + `feature_meta.json`. |
| **Drift Monitor** | `src/monitoring/drift.py` | KS test and PSI per feature, plus alert-rate shift tracking. Results are logged to the `drift_logs` database table. |
| **Stream Producer** | `src/streaming/producer.py` | Pushes transaction events to the scoring API. Supports CSV replay and infinite synthetic generation. |
| **Synthetic Generator** | `src/streaming/synthetic_generator.py` | Generates realistic transactions with 100 customer profiles, 200 merchants, configurable fraud rate, fraud-spike injection, and drift-mode simulation. |
| **Dashboard** | `src/dashboard/streamlit_app.py` | 9-section operations dashboard: health, metrics, live predictions, drift, threshold tuning, financial impact, model performance, architecture, and usage guide. |
| **Database Layer** | `src/database/connection.py`, `src/database/models.py` | SQLAlchemy ORM with four tables. Auto-detects PostgreSQL or falls back to SQLite based on config. |
| **Configuration** | `src/config.py` | Pydantic settings loaded from environment variables / `.env` file. |

### Request Lifecycle (Happy Path)

```
1. POST /api/v1/score  ←  JSON transaction payload
2. Pydantic validation (TransactionRequest schema)
3. Feature Engine: compute 18 features from transaction + in-memory card history
4. Model Inference: XGBoost predict_proba → fraud_probability
5. Isolation Forest: decision_function → anomaly_score
6. Decision: compare fraud_probability against thresholds → BLOCK / REVIEW / APPROVE
7. Response returned (< 10 ms typical)
8. Background task: log prediction + features snapshot to database
```

---

## 3. Data Pipeline

### Source Dataset: Sparkov

The system is trained on the **Sparkov** synthetic credit card fraud dataset, a widely used benchmark for fraud detection research.

| Property | Training Set (`fraudTrain.csv`) | Test Set (`fraudTest.csv`) |
|----------|-------------------------------|---------------------------|
| **Rows** | ~1,296,675 transactions | ~555,719 transactions |
| **Fraud Rate** | ~0.58% | ~0.58% |
| **Time Span** | Jan 2019 – Dec 2020 | Jan 2019 – Dec 2020 |

**Schema** (Sparkov CSV columns):

| Column | Type | Description |
|--------|------|-------------|
| `trans_date_trans_time` | datetime | Transaction timestamp |
| `cc_num` | string | Credit card number (cardholder identifier) |
| `merchant` | string | Merchant name |
| `category` | string | Merchant category (13 types: grocery_pos, gas_transport, etc.) |
| `amt` | float | Transaction amount in USD |
| `first`/`last` | string | Cardholder first/last name |
| `gender` | string | Cardholder gender |
| `street`/`city`/`state`/`zip` | string | Cardholder address |
| `lat`/`long` | float | Cardholder home coordinates |
| `city_pop` | int | City population |
| `job` | string | Cardholder occupation |
| `dob` | date | Date of birth |
| `trans_num` | string | Transaction ID |
| `unix_time` | int | Unix timestamp |
| `merch_lat`/`merch_long` | float | Merchant coordinates |
| `is_fraud` | int | Ground truth label (0 = legitimate, 1 = fraud) |

### Data Ingestion Modes

The system supports three ingestion modes, all funneling transactions through the same scoring API:

**1. CSV Replay (Backtesting)**
```bash
python -m scripts.replay_stream --mode csv --data data/fraudTrain.csv --limit 1000
```
Reads historical CSV data row-by-row, sorts by timestamp, and POSTs each transaction to the API as if it were arriving in real time. Useful for validating model performance on known data with ground-truth labels.

**2. Synthetic Generator (Infinite Stream)**
```bash
python -m scripts.replay_stream --mode synthetic --fraud-rate 0.035
```
Generates realistic transactions using 100 synthetic customer profiles and 200 merchant profiles via Faker. Each customer has behavioral attributes (preferred categories, average daily transactions). Fraud transactions exhibit realistic patterns: larger amounts, distant locations, high-value categories (shopping_net, travel). Supports:
- Configurable fraud rate (default 3.5%)
- **Fraud spike injection**: `--spike-after 500` raises the fraud rate to 15% after N events, simulating a sudden attack wave
- **Drift mode**: shifts spending distributions by 1.8× to test drift detection

**3. External Integration**
Any system can POST a JSON payload to `/api/v1/score` and receive a decision in real time.

### How the Stream Producer Works

The `StreamProducer` class (`src/streaming/producer.py`) uses `httpx` to POST transactions to the scoring API over HTTP. It operates in a simple loop:

```
for each transaction:
    1. Format as JSON matching the TransactionRequest schema
    2. POST to http://<api>/api/v1/score
    3. Log decision + fraud_probability periodically
    4. Sleep for stream_replay_speed seconds (default 0.01s = 100 txns/sec)
```

In Docker Compose, the stream producer runs as a separate container (`stream-producer` service under the `streaming` profile) so it can be started/stopped independently.

---

## 4. Feature Engineering

Feature engineering is the most impactful part of this system. Raw transaction fields (amount, timestamp, location) are transformed into 18 behavioral signals that capture *how this transaction fits into the cardholder's pattern*.

All features are defined in `src/features/engineering.py` and stored in the `FEATURE_COLUMNS` list to guarantee consistent ordering between training and inference.

### The 18 Features

#### Transaction Features

| # | Feature | Type | Description | Why It Matters for Fraud |
|---|---------|------|-------------|--------------------------|
| 1 | `amount` | float | Raw transaction amount in USD | Fraudsters often make unusually large purchases to maximize value before the card is cancelled. |
| 2 | `hour_of_day` | int (0–23) | Hour extracted from timestamp | Fraud peaks between 11 PM – 4 AM when cardholders are asleep and less likely to notice alerts. |
| 3 | `day_of_week` | int (0–6) | Day extracted from timestamp (Mon=0) | Weekend transactions have different patterns; some fraud rings operate on specific days. |
| 4 | `is_weekend` | binary (0/1) | 1 if Saturday or Sunday | Simplified weekend flag for models that benefit from explicit binary features. |

#### Merchant Features

| # | Feature | Type | Description | Why It Matters for Fraud |
|---|---------|------|-------------|--------------------------|
| 5 | `category_encoded` | int (0–12) | Integer-encoded merchant category | Certain categories (online shopping, travel) have higher fraud rates than others (groceries). 13 categories: grocery_pos, gas_transport, home, shopping_pos, kids_pets, shopping_net, entertainment, food_dining, personal_care, health_fitness, misc_pos, misc_net, travel. |

#### Geographic Features

| # | Feature | Type | Description | Why It Matters for Fraud |
|---|---------|------|-------------|--------------------------|
| 6 | `distance_km` | float | Haversine distance between cardholder home coordinates and merchant location | A card being used 3,000 km from the cardholder's home address is highly suspicious. Physical cards can't teleport. Card-not-present fraud often originates from distant regions. |

The haversine formula computes great-circle distance between two lat/lon points on Earth:

```python
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth's radius in km
    # ... spherical trigonometry
    return R * 2 * asin(sqrt(a))
```

#### Velocity Features (Rolling Windows)

These features capture *how fast* a card is being used. They are computed over three time windows (1 hour, 6 hours, 24 hours) per card number.

| # | Feature | Type | Description | Why It Matters for Fraud |
|---|---------|------|-------------|--------------------------|
| 7 | `txn_count_1h` | int | Number of transactions in the last 1 hour | Rapid-fire transactions (10+ in an hour) are a hallmark of automated card-testing attacks. Bots try small amounts to verify a stolen card is live, then escalate. |
| 8 | `txn_count_6h` | int | Transaction count, 6-hour window | Captures medium-term velocity. Legitimate users rarely make more than 5–10 transactions in 6 hours. |
| 9 | `txn_count_24h` | int | Transaction count, 24-hour window | Establishes the daily baseline. A card averaging 3 txns/day that suddenly sees 50 is anomalous. |
| 10 | `total_spend_1h` | float | Total USD spent in the last 1 hour | Spending bursts: $500 in an hour from a card that normally spends $50/day. |
| 11 | `total_spend_6h` | float | Total USD spent, 6-hour window | Catches sustained spending sprees that wouldn't trigger the 1-hour feature. |
| 12 | `total_spend_24h` | float | Total USD spent, 24-hour window | Full daily spending context. Combined with txn_count_24h, it reveals average transaction size. |

#### Statistical Features

| # | Feature | Type | Description | Why It Matters for Fraud |
|---|---------|------|-------------|--------------------------|
| 13 | `avg_spend_24h` | float | `total_spend_24h / txn_count_24h` | Baseline spending context. If a cardholder's average is $20 and this transaction is $800, something is off. |
| 14 | `amt_zscore_24h` | float | `(amount - mean_24h) / std_24h` | How many standard deviations this amount is from the card's recent mean. A z-score > 3 means this transaction is statistically extreme for this card. |
| 15 | `amount_to_median_ratio` | float | `amount / median_amount` | Ratio of current amount to the global median transaction. Values > 3× are unusual. Complements z-score by providing a population-level reference. |

#### Temporal Features

| # | Feature | Type | Description | Why It Matters for Fraud |
|---|---------|------|-------------|--------------------------|
| 16 | `time_since_last_txn_seconds` | float | Seconds elapsed since the card's previous transaction | Very short gaps (< 30 seconds) between transactions suggest automated/bot activity. Humans need time to complete a purchase. |

#### Diversity Features

| # | Feature | Type | Description | Why It Matters for Fraud |
|---|---------|------|-------------|--------------------------|
| 17 | `unique_merchants_24h` | int | Distinct merchant names in 24-hour window | Card testing: fraudsters try a stolen card at many different merchants to find one that approves. A legitimate user typically visits 2–5 distinct merchants per day. |
| 18 | `unique_categories_24h` | int | Distinct merchant categories in 24-hour window | Diversified spending across many categories in a short window is unusual. Legitimate spending tends to cluster in 1–3 categories per day. |

### Batch Mode vs. Real-Time Mode

The same 18 features are computed in two contexts:

#### Batch Mode (`engineer_batch_features`)

Used during **training**. Operates on a full Pandas DataFrame:
- Sorts by `(cc_num, timestamp)` to establish per-card chronological order
- Uses `pandas.DataFrame.groupby().rolling()` for time-window aggregations
- Computes `unique_merchants_24h` and `unique_categories_24h` via a custom `_rolling_nunique` function (Pandas doesn't natively support rolling nunique on string columns)
- Processes the entire dataset at once — slow but correct for training data

#### Real-Time Mode (`RealtimeFeatureEngine`)

Used during **inference**. Operates on a single transaction + in-memory history:

```python
class RealtimeFeatureEngine:
    def __init__(self):
        # {cc_num: [(unix_ts, amount, merchant, category), ...]}
        self._history: dict[str, list[tuple]] = defaultdict(list)
        self._history_ttl = 86400 * 2  # keep 48h of history
```

- Maintains a dictionary of per-card transaction histories in memory
- When a new transaction arrives, filters history into 1h/6h/24h windows and computes aggregates
- Prunes entries older than 48 hours to bound memory usage
- After computing features, appends the current transaction to the card's history
- No Redis or external store required — single-process, zero-dependency

---

## 5. Models

Three models are trained on every pipeline run, each serving a different purpose:

### 5.1 Logistic Regression — The Interpretable Baseline

**Purpose**: Establish a performance floor and provide fully explainable decisions.

```python
LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
```

**Imbalance handling**: Two layers:
1. **SMOTE** (Synthetic Minority Over-sampling Technique) on the training set before fitting — generates synthetic fraud examples by interpolating between existing fraud samples
2. `class_weight="balanced"` — adjusts the loss function to penalize misclassifying the minority class proportionally

**Preprocessing**: `StandardScaler` applied to features before training (LR is sensitive to feature scale). The scaler is saved alongside the model and reapplied at inference.

**Why include it**: In regulated industries (banking, insurance), auditors often ask "why was this transaction blocked?" Logistic regression coefficients directly answer that: *"The top contributors to this score were distance_km (coefficient: 0.82) and amt_zscore_24h (coefficient: 0.74)."* No other model type offers this level of transparency.

### 5.2 XGBoost — The Primary Scorer

**Purpose**: Maximum predictive accuracy. This is the model that serves production traffic.

```python
XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=neg/pos,     # ~172:1 ratio
    eval_metric="aucpr",          # Optimize for precision-recall
    early_stopping_rounds=20,
    tree_method="hist",           # Fast histogram-based training
)
```

**Imbalance handling**: `scale_pos_weight` set to the ratio of negative to positive samples (~172:1). This tells XGBoost that each fraud sample is worth ~172 legitimate samples in the loss function.

**Why AUC-PR over AUC-ROC**: With 0.58% fraud rate, AUC-ROC can be misleadingly high (a model can get 0.95 AUC-ROC while catching only 60% of fraud). AUC-PR (area under the Precision-Recall curve) is a stricter metric that directly measures performance on the minority class.

**Early stopping**: Training halts if AUC-PR doesn't improve for 20 rounds on the validation set. This prevents overfitting and reduces model size.

**Why XGBoost over deep learning**: Tabular data. Gradient-boosted trees consistently outperform neural networks on structured tabular data ([Grinsztajn et al., 2022](https://arxiv.org/abs/2207.08815)). XGBoost also offers:
- Sub-millisecond inference (critical for payment latency)
- Small model files (MBs, not GBs)
- Native feature importance via split counts and gain
- No GPU required for training or inference

### 5.3 Isolation Forest — The Anomaly Detector

**Purpose**: Catch novel fraud patterns that the supervised models have never seen.

```python
IsolationForest(
    n_estimators=200,
    contamination=0.035,   # Expected anomaly rate
    random_state=42,
    n_jobs=-1,
)
```

**How it works**: Isolation Forest isolates observations by randomly selecting a feature and a split value. Anomalies (outliers) require fewer splits to isolate — they're "easy to separate" from the rest of the data. The algorithm doesn't need fraud labels; it only needs to know what "normal" looks like.

**Why include it**: Supervised models only catch fraud patterns present in the training data. If a completely new attack vector emerges (e.g., a new type of card skimming), the supervised models have no reference for it. Isolation Forest will still flag it as anomalous because the transaction's feature vector deviates from the learned distribution of "normal."

The anomaly score is returned alongside the supervised probability in every API response, giving analysts a second opinion.

### Training Pipeline

The full training pipeline (`src/models/train.py → run_training_pipeline`) executes these steps:

```
1. Load Sparkov CSV
2. Engineer all 18 batch features (Pandas rolling windows)
3. Extract X (feature matrix) and y (is_fraud labels)
4. Stratified train/val split (80/20, preserving fraud ratio)
5. Train Logistic Regression (SMOTE + StandardScaler)
6. Train XGBoost (scale_pos_weight + early stopping)
7. Train Isolation Forest (unsupervised)
8. Compute metrics: AUC-ROC, AUC-PR, Precision, Recall, F1
9. Log all runs to MLflow (parameters, metrics, artifacts)
10. Select best supervised model by AUC-ROC
11. Write feature_meta.json (column order, best model version, anomaly version)
12. Save .joblib artifacts to model_artifacts/
```

**Output**: `model_artifacts/feature_meta.json`:
```json
{
  "feature_columns": ["amount", "hour_of_day", ...],
  "best_model": "xgboost",
  "best_version": "xgb_20261202_122311",
  "anomaly_version": "iforest_20261202_122311"
}
```

---

## 6. Scoring & Decision Logic

### API Endpoint

```
POST /api/v1/score
Content-Type: application/json

{
  "transaction_id": "txn_12345",
  "timestamp": "2024-01-15T14:30:00",
  "cc_num": "4532015112830366",
  "amount": 847.50,
  "category": "shopping_net",
  "merchant": "fraud_merchant_amazon",
  "lat": 40.7128,
  "long": -74.0060,
  "merch_lat": 37.7749,
  "merch_long": -122.4194
}
```

### Inference Pipeline

```python
# 1. Compute features from transaction + in-memory history
features = self.feature_engine.compute(transaction)

# 2. Build feature vector in correct column order
feature_vector = np.array([[features[col] for col in self.feature_columns]])

# 3. Scale if model requires it (Logistic Regression)
if self.scaler is not None:
    feature_vector = self.scaler.transform(feature_vector)

# 4. Supervised model prediction
fraud_prob = self.model.predict_proba(feature_vector)[:, 1][0]

# 5. Anomaly score (Isolation Forest)
anomaly_score = -self.anomaly_model.decision_function(feature_vector)[0]

# 6. Apply decision thresholds
```

### Three-Tier Decision System

| Decision | Condition | Action |
|----------|-----------|--------|
| **BLOCK** | `fraud_probability ≥ 0.50` | Transaction auto-declined. Card frozen. Alert sent. |
| **REVIEW** | `0.30 ≤ fraud_probability < 0.50` | Transaction held. Sent to human analyst queue. |
| **APPROVE** | `fraud_probability < 0.30` | Transaction processed normally. |

**Runtime threshold adjustment**: Thresholds can be changed without restarting the service:

```
POST /api/v1/thresholds?block_threshold=0.45&review_threshold=0.25
```

This allows fraud operations teams to tighten or loosen controls in real time — for example, lowering the block threshold during a detected fraud spike.

### Latency Budget

| Stage | Typical Time |
|-------|-------------|
| Pydantic validation | < 0.1 ms |
| Feature computation (in-memory) | 0.5–2 ms |
| XGBoost inference | 0.5–1 ms |
| Isolation Forest inference | 0.5–1 ms |
| Decision logic | < 0.1 ms |
| **Total** | **< 5 ms typical** |

Background database logging happens asynchronously via FastAPI's `BackgroundTasks` and does not add to the response latency.

### Audit Trail

Every prediction is logged to the `predictions` table with:
- Transaction ID, timestamp, model version
- `fraud_probability`, `anomaly_score`, `decision`
- **Full features snapshot** (`features_json`) — the exact 18-feature vector used to make the decision, stored as a JSON blob

This means every decision can be reproduced and explained after the fact, which is critical for regulatory compliance and dispute resolution.

---

## 7. Monitoring & Drift Detection

### Why Drift Monitoring Matters

A fraud detection model trained on January 2024 data assumes the world looks like January 2024. But:
- Consumer spending patterns shift (holidays, inflation, new trends)
- Fraudsters adapt their tactics in response to blocks
- New merchant categories or payment methods emerge
- Macroeconomic changes alter average transaction amounts

Without monitoring, model accuracy degrades silently. The system still returns scores — they're just increasingly wrong.

### Three Drift Detection Methods

All implemented in `src/monitoring/drift.py`:

#### 1. KS Test (Kolmogorov-Smirnov)

```python
def ks_test(reference, production):
    stat, p_value = stats.ks_2samp(reference, production)
    return float(stat), bool(p_value < 0.01)
```

**What it does**: Compares the cumulative distribution functions (CDFs) of a feature between reference (training) and production data. The KS statistic is the maximum vertical distance between the two CDFs.

**Interpretation**:
- KS < 0.05 → Distributions are essentially identical
- KS 0.05–0.1 → Minor shift, monitor
- KS > 0.1 → Significant drift, investigate
- p-value < 0.01 → Drift is statistically significant (not random noise)

**Example**: If the `amount` feature had a mean of $45 during training but production data shows a mean of $78, the KS test would detect the shifted distribution.

#### 2. PSI (Population Stability Index)

```python
def population_stability_index(reference, production, bins=10):
    # Bin both distributions, compare frequencies
    psi = sum((prod_pct - ref_pct) * log(prod_pct / ref_pct))
    return psi
```

**What it does**: Bins the feature values into 10 buckets, computes the percentage of data in each bucket for both reference and production, then measures the divergence.

**Interpretation**:
- PSI < 0.1 → No significant population change
- PSI 0.1–0.2 → Moderate shift, investigate
- PSI > 0.2 → Significant population change, retrain

PSI is widely used in banking for regulatory model monitoring — it's a standard metric that auditors understand.

#### 3. Alert Rate Shift

```python
def check_alert_rate_shift(self, window_hours=1, baseline_rate=0.05):
    # Query recent predictions from database
    # Calculate (BLOCK + REVIEW) / total
    # Compare to baseline rate (default 5%)
    shift_detected = abs(alert_rate - baseline_rate) > 0.03
```

**What it does**: Tracks the percentage of transactions being flagged (BLOCK + REVIEW) over a rolling window and compares it to a baseline. If the alert rate deviates by more than 3 percentage points, a shift is flagged.

**Why it's useful**: Even if individual feature distributions look stable, a sudden jump in flagged transactions is a strong signal that something has changed — either real fraud increased, or the model is misbehaving.

### Drift Data Flow

```
1. Drift check triggered (via /api/v1/drift endpoint or scheduled job)
2. Load reference data (training feature distributions)
3. Load recent production data (from predictions table, features_json)
4. For each of the 18 features:
   a. Compute KS statistic + p-value
   b. Compute PSI
   c. Flag if either exceeds threshold
5. Check alert rate shift
6. Log results to drift_logs table
7. Return summary via API → Dashboard
```

---

## 8. Dashboard

The Streamlit dashboard (`src/dashboard/streamlit_app.py`) serves as the primary operations interface. It polls the FastAPI backend every 5 seconds and presents 9 sections:

### Dashboard Sections

| # | Section | What It Shows | Who Uses It |
|---|---------|---------------|-------------|
| 1 | **System Health** | API status, model loaded (yes/no), active model version | On-call engineer |
| 2 | **Key Metrics** | Total predictions, block rate, review rate, approved count, avg latency | Operations manager |
| 3 | **Live Predictions** | Decision pie chart, fraud probability scatter plot over time, score distribution histogram, inference latency histogram, flagged transactions table | Fraud analyst |
| 4 | **Data Drift** | Features monitored, features drifted, KS/PSI per feature, alert rate shift | ML engineer |
| 5 | **Threshold Config** | Real-time sliders for block/review thresholds | Fraud operations lead |
| 6 | **Financial Impact** | Estimated $ saved (blocked), $ at risk (review), approved volume | Business stakeholder |
| 7 | **Model Performance** | Feature importance, feature list with categories | ML engineer |
| 8 | **Architecture** | System diagram and component descriptions | Anyone (educational) |
| 9 | **Usage Guide** | Step-by-step instructions for common tasks | New team members |

### Key Visualizations

- **Decision Donut Chart**: APPROVE (green) / REVIEW (orange) / BLOCK (red) split. In a healthy system, green dominates at >90%.
- **Fraud Probability Scatter**: Each dot is a transaction; y-axis is fraud probability. Horizontal dashed lines show the BLOCK (0.50) and REVIEW (0.30) thresholds.
- **Score Distribution Histogram**: A well-calibrated model produces a bimodal distribution — most scores near 0, a small bump near 1. Scores piling up in the 0.3–0.6 range indicate model uncertainty.
- **Latency Histogram**: With p50 and p99 annotated. Target: p99 < 10 ms.
- **Financial Impact Cards**: Dollar values of blocked, in-review, and approved transactions.

### Design Choices

- **Dark theme** with custom CSS for metric cards, info boxes, and financial displays
- Color-coded alert boxes: blue (info), green (healthy), orange (warning), red (danger)
- Every section includes a plain-English explanation so non-technical stakeholders understand what they're looking at
- **Auto-refresh toggle**: enables 5-second page reloads for live monitoring
- Sidebar shows active model version, quick navigation links, and summary stats

---

## 9. Infrastructure & Deployment

### Docker Compose (Full Stack)

```yaml
services:
  postgres:       # PostgreSQL 16 — persistent storage
  mlflow:         # MLflow 2.19 — experiment tracking UI on :5000
  api:            # FastAPI scoring service on :8000
  dashboard:      # Streamlit dashboard on :8501
  stream-producer: # CSV replay or synthetic traffic (optional profile)
```

**Start everything**:
```bash
docker compose up -d
```

**Start with streaming**:
```bash
docker compose --profile streaming up -d
```

**Service dependencies**:
- `api` waits for `postgres` (healthcheck: `pg_isready`)
- `dashboard` depends on `api` and `postgres`
- `stream-producer` depends on `api`

### SQLite Fallback (Zero-Dependency Local Mode)

For demos, interviews, or quick testing without Docker:

```bash
# Just set POSTGRES_HOST to empty
export POSTGRES_HOST=""

# Everything uses SQLite automatically
python -m scripts.train_models --data data/fraudTrain.csv --no-mlflow
uvicorn src.api.app:app --port 8000
streamlit run src/dashboard/streamlit_app.py
```

The `config.py` auto-detects the database backend:

```python
@property
def database_url(self) -> str:
    if not self.postgres_host:
        return f"sqlite:///{self.sqlite_path}"
    return f"postgresql://..."
```

### GitHub Actions — Automated Retraining

The workflow (`.github/workflows/retrain.yml`) runs:

| Trigger | Schedule |
|---------|----------|
| **Automatic** | Every Sunday at 02:00 UTC |
| **Manual** | `workflow_dispatch` with optional data path and force flag |

**Pipeline**:
```
1. check-drift job:
   - Checks whether drift has been detected
   - Outputs drift_detected flag

2. retrain job (if drift detected):
   - Spins up PostgreSQL service container
   - Installs Python 3.11 + dependencies
   - Runs: python -m scripts.train_models
   - Runs: pytest tests/
   - Uploads model artifacts (retained 30 days)

3. validate job:
   - Downloads artifacts from retrain
   - Verifies feature_meta.json is valid
   - Confirms best model selection
```

### Production Deployment Options

| Platform | Configuration |
|----------|--------------|
| **AWS ECS** | Each service as a Fargate task. RDS PostgreSQL. S3 for model artifacts. ALB for API routing. |
| **GCP Cloud Run** | API and dashboard as Cloud Run services. Cloud SQL for Postgres. GCS for artifacts. |
| **Bare VM** | Docker Compose on an EC2/GCE instance. Suitable for small-scale or demo deployments. |
| **Kubernetes** | Helm chart with deployments for each service. HPA on the API based on latency/CPU. |

---

## 10. File Structure

```
fraud-detection-system/
│
├── .env.example                        # Environment variable template
├── .github/
│   └── workflows/
│       └── retrain.yml                 # Scheduled retraining CI/CD pipeline
│
├── Dockerfile                          # API service container (Python 3.11-slim)
├── Dockerfile.streamlit                # Dashboard container
├── docker-compose.yml                  # Full stack: Postgres, MLflow, API, Dashboard, Stream
│
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Quick-start guide
│
├── data/
│   ├── download_datasets.py            # Script to fetch Sparkov CSVs
│   ├── fraudTrain.csv                  # Training data (~1.3M transactions)
│   └── fraudTest.csv                   # Test data (~555K transactions)
│
├── model_artifacts/                    # Saved model files (auto-created by training)
│   ├── feature_meta.json              # Feature columns, best model version, anomaly version
│   ├── xgb_*_model.joblib            # XGBoost model checkpoints
│   ├── lr_*_model.joblib             # Logistic Regression model checkpoints
│   ├── lr_*_scaler.joblib            # StandardScaler for LR models
│   └── iforest_*_model.joblib        # Isolation Forest checkpoints
│
├── scripts/
│   ├── __init__.py
│   ├── train_models.py                # CLI: train all models with args (data path, mlflow toggle)
│   ├── replay_stream.py               # CLI: stream CSV or synthetic traffic to API
│   ├── setup_db.py                    # Initialize database tables
│   ├── demo.py                        # End-to-end demo runner
│   └── _demo_api.py                   # Demo helper for API interaction
│
├── src/
│   ├── __init__.py
│   │
│   ├── config.py                      # Pydantic settings (env vars, DB URL, thresholds)
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   └── app.py                     # FastAPI application: endpoints, lifecycle, schemas
│   │
│   ├── database/
│   │   ├── __init__.py
│   │   ├── connection.py              # SQLAlchemy engine + session context manager
│   │   └── models.py                  # ORM: Transaction, Prediction, DriftLog, ModelRegistry
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineering.py             # Feature computation: batch (Pandas) + real-time (in-memory)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py                   # Training pipeline: LR + XGB + IForest + MLflow logging
│   │   └── predict.py                 # FraudPredictor: load model, score, decide
│   │
│   ├── monitoring/
│   │   ├── __init__.py
│   │   └── drift.py                   # DriftMonitor: KS test, PSI, alert rate shift
│   │
│   ├── streaming/
│   │   ├── __init__.py
│   │   ├── producer.py                # StreamProducer: replay CSV or synthetic → API
│   │   └── synthetic_generator.py     # SyntheticTransactionGenerator: infinite realistic txns
│   │
│   └── dashboard/
│       ├── __init__.py
│       └── streamlit_app.py           # Streamlit ops dashboard (9 sections, Plotly charts)
│
├── tests/                             # pytest + pytest-asyncio test suite
│
└── docs/
    └── ARCHITECTURE.md                # ← You are here
```

---

## 11. Key Design Decisions

### Why SQLite Fallback?

**Problem**: PostgreSQL requires Docker or a managed database service. Many interviewers and reviewers want to `git clone` and run the project immediately.

**Decision**: The config layer auto-detects the database backend. If `POSTGRES_HOST` is empty, the system falls back to SQLite — zero external dependencies. The same SQLAlchemy ORM models work with both backends.

**Trade-off**: SQLite doesn't support concurrent writers, so the stream producer and API can't run at full throughput simultaneously in SQLite mode. For demos, this is fine. For production, use PostgreSQL.

### Why In-Memory Feature Cache Instead of Redis?

**Problem**: Real-time features (velocity, spending windows) need per-card transaction history. The standard industry approach is Redis.

**Decision**: An in-memory Python dictionary (`defaultdict(list)`) stores per-card history with a 48-hour TTL.

**Rationale**:
- No extra infrastructure to install, configure, or fail
- For a single-process API (which covers most interview demos and small deployments), memory is sufficient
- The 48-hour TTL keeps memory bounded — even with 100K unique cards at 10 txns/card, that's ~10 MB
- If this were a multi-instance production deployment, Redis (or DynamoDB) would be the right choice — the `RealtimeFeatureEngine` interface is designed to be swappable

### Why XGBoost Over Deep Learning?

**Problem**: "Why not use a neural network?"

**Answer**: Published benchmarks consistently show that gradient-boosted trees match or outperform deep learning on tabular data:

| Factor | XGBoost | Deep Learning (MLP/Transformer) |
|--------|---------|-------------------------------|
| Tabular data performance | State-of-the-art | Comparable, sometimes worse |
| Inference latency | < 1 ms | 5–50 ms |
| Model size | 2–10 MB | 50–500 MB |
| Training time | Minutes | Hours (needs GPU) |
| Interpretability | Feature importance built-in | Requires SHAP/LIME |
| Infrastructure | CPU only | Often needs GPU |

For a payment-latency-sensitive system processing tabular features, XGBoost is the pragmatic choice.

### Why Three Models Instead of One?

Each model serves a distinct role:

| Model | Role | Failure Mode It Covers |
|-------|------|----------------------|
| **Logistic Regression** | Interpretable baseline | "Why was this blocked?" — coefficients are directly auditable |
| **XGBoost** | Maximum accuracy | Captures non-linear feature interactions the LR misses |
| **Isolation Forest** | Novel anomaly detection | Catches fraud patterns absent from training data |

The training pipeline automatically selects the best supervised model (by AUC-ROC) for production serving. The Isolation Forest runs alongside as a secondary signal — its anomaly score is included in every API response, giving analysts a "second opinion."

### Why SMOTE + scale_pos_weight?

**Problem**: Fraud is ~0.58% of transactions. Without imbalance handling, models learn to predict "not fraud" for everything and achieve 99.4% accuracy while catching zero fraud.

**Solution**: Two complementary techniques:

1. **SMOTE** (used for Logistic Regression): Generates synthetic fraud examples by interpolating between existing fraud samples in feature space. This physically balances the training set before the model sees it.

2. **`scale_pos_weight`** (used for XGBoost): Tells the loss function to weight each fraud sample ~172× more than a legitimate sample. The model learns that missing a fraud transaction is 172× more costly than a false positive.

Why both? SMOTE works better with linear models (which struggle with severe imbalance even with class weights). XGBoost handles `scale_pos_weight` natively and doesn't benefit from SMOTE — in fact, SMOTE can degrade tree-based model performance by introducing interpolated samples that blur decision boundaries.

### Why Thresholds Are Separated from Model Output?

The model outputs a probability (0.0 – 1.0). The *decision* (BLOCK/REVIEW/APPROVE) is a business choice layered on top.

**Why this matters**:
- Different businesses have different risk appetites. A luxury retailer might set BLOCK at 0.70 (fewer false positives). A prepaid card issuer might set it at 0.30 (more aggressive blocking).
- Thresholds can be adjusted at runtime via API without retraining the model
- During a fraud spike, operations can tighten thresholds immediately — no deployment needed
- The probability and the decision are both logged, so analysts can retroactively evaluate what would have happened with different thresholds

---

## Appendix: API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health check (status, model loaded, version) |
| `POST` | `/api/v1/score` | Score a single transaction → decision + probability |
| `POST` | `/api/v1/score/batch` | Score multiple transactions in one call |
| `GET` | `/api/v1/metrics` | Aggregate prediction statistics |
| `GET` | `/api/v1/predictions/recent?limit=50` | Last N predictions with features |
| `GET` | `/api/v1/drift` | Current drift status (KS, PSI, alert rate) |
| `POST` | `/api/v1/thresholds?block_threshold=0.5&review_threshold=0.3` | Update decision thresholds |

---

*This document reflects the system as implemented in the codebase. Last updated based on source analysis of all modules in `src/`, `scripts/`, and infrastructure files.*
