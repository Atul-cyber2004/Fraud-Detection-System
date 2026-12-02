import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ["POSTGRES_HOST"] = ""
os.environ["SQLITE_PATH"] = str(ROOT / "real.db")
os.environ["MLFLOW_TRACKING_URI"] = ""
from src.api.app import app
import uvicorn
uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
