# Windows Setup Guide

Complete step-by-step instructions to run the Fraud Detection System on a Windows laptop.

## Prerequisites

| Software | Version | Download |
|----------|---------|----------|
| Python | 3.10 or 3.11 | https://www.python.org/downloads/ |
| Git | Latest | https://git-scm.com/download/win |
| Docker Desktop | (optional) | https://www.docker.com/products/docker-desktop/ |

> **Important:** When installing Python, check **"Add Python to PATH"** on the first screen.

---

## Option A: Quick Demo (No Credentials Needed)

This runs entirely on synthetic data + SQLite. No Postgres, no Kaggle, no Docker.

```powershell
# 1. Open PowerShell and navigate to the project
cd fraud-detection-system

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the demo (trains models, seeds data, starts everything)
python scripts\demo.py
```

Open http://127.0.0.1:8501 in your browser. Done.

Press `Ctrl+C` in the terminal to stop.

---

## Option B: Real Data Training (Uses Sparkov Dataset)

If the `data\fraudTrain.csv` file is included in the folder:

```powershell
# 1. Activate venv
cd fraud-detection-system
venv\Scripts\activate

# 2. Train on real Sparkov data (1.3M transactions — takes 2-5 minutes)
python -m scripts.train_models --data data\fraudTrain.csv --no-mlflow

# 3. Start the API
start cmd /k "venv\Scripts\activate && uvicorn src.api.app:app --host 127.0.0.1 --port 8000"

# 4. Start the dashboard (new terminal)
set API_URL=http://127.0.0.1:8000
start cmd /k "venv\Scripts\activate && streamlit run src\dashboard\streamlit_app.py"

# 5. Stream synthetic traffic to populate the dashboard
python -m scripts.replay_stream --mode synthetic --limit 500
```

---

## Option C: Full Docker Setup (Postgres + MLflow)

```powershell
# 1. Copy env file and set a real password
copy .env.example .env
# Edit .env — change POSTGRES_PASSWORD

# 2. Start infrastructure
docker compose up -d postgres mlflow

# 3. Train models
python -m scripts.train_models --data data\fraudTrain.csv

# 4. Start API + Dashboard
docker compose up -d api dashboard

# 5. Stream traffic
docker compose --profile streaming up -d
```

---

## Troubleshooting

### "pip is not recognized"
Python wasn't added to PATH. Reinstall Python and check the PATH checkbox.

### XGBoost fails with "DLL load failed"
Install Visual C++ Redistributable:
https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist

### "ModuleNotFoundError: No module named 'src'"
Make sure you're running from the project root directory:
```powershell
cd fraud-detection-system
python -m scripts.train_models --data data\fraudTrain.csv --no-mlflow
```

### Port 8000 or 8501 already in use
```powershell
# Find and kill the process using the port
netstat -ano | findstr :8000
taskkill /PID <pid> /F
```

### psycopg2 fails to install
This is only needed for Postgres. For SQLite mode, it's not required. You can remove it from requirements.txt if you only use SQLite:
```powershell
pip install -r requirements.txt --ignore-installed psycopg2-binary
# OR just install everything except psycopg2:
pip install fastapi uvicorn pydantic pydantic-settings pandas numpy scikit-learn xgboost lightgbm imbalanced-learn scipy mlflow sqlalchemy streamlit plotly httpx faker tqdm joblib pytest
```

---

## Verifying It Works

After starting the API:
```powershell
# Health check
curl http://127.0.0.1:8000/health

# Score a transaction
curl -X POST http://127.0.0.1:8000/api/v1/score ^
  -H "Content-Type: application/json" ^
  -d "{\"transaction_id\":\"test-001\",\"timestamp\":\"2024-06-15T14:30:00\",\"cc_num\":\"4111111111111111\",\"amount\":985.50,\"category\":\"shopping_net\",\"merchant\":\"test_store\",\"lat\":40.71,\"long\":-74.00,\"merch_lat\":34.05,\"merch_long\":-118.24}"
```

Expected response:
```json
{
  "transaction_id": "test-001",
  "fraud_probability": 0.847,
  "anomaly_score": 0.72,
  "decision": "BLOCK",
  "inference_ms": 3.21
}
```

---

## File Structure Quick Reference

```
fraud-detection-system\
├── scripts\demo.py          ← One-command demo launcher
├── scripts\train_models.py  ← Train on real data
├── scripts\replay_stream.py ← Stream synthetic traffic
├── src\api\app.py           ← FastAPI scoring service
├── src\dashboard\           ← Streamlit dashboard
├── src\features\            ← Feature engineering
├── src\models\              ← Training & inference
├── src\monitoring\          ← Drift detection
├── data\fraudTrain.csv      ← Sparkov training data (1.3M rows)
├── data\fraudTest.csv       ← Sparkov test data (555K rows)
├── model_artifacts\         ← Saved models (created by training)
└── docs\                    ← Architecture & interview prep docs
```
