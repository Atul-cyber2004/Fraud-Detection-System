"""Stream producer: replays historical CSV data or synthetic events
as a live stream to the FastAPI scoring endpoint."""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd

from src.config import get_settings
from src.streaming.synthetic_generator import SyntheticTransactionGenerator

logger = logging.getLogger(__name__)


class StreamProducer:
    """Pushes transaction events to the scoring API."""

    def __init__(self, api_url: Optional[str] = None):
        settings = get_settings()
        self.api_url = api_url or f"http://{settings.api_host}:{settings.api_port}"
        self.replay_speed = settings.stream_replay_speed
        self.http_client = httpx.Client(timeout=10.0)

    def _score_via_api(self, txn: dict) -> Optional[dict]:
        try:
            resp = self.http_client.post(f"{self.api_url}/api/v1/score", json=txn)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            logger.error("API scoring failed: %s", e)
            return None

    def replay_csv(self, csv_path: str, limit: Optional[int] = None, score: bool = True) -> None:
        logger.info("Replaying %s (limit=%s)", csv_path, limit)
        df = pd.read_csv(csv_path)
        col_map = {"trans_date_trans_time": "timestamp", "amt": "amount"}
        df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}, inplace=True)
        if "Unnamed: 0" in df.columns:
            df.drop(columns=["Unnamed: 0"], inplace=True)
        if "timestamp" in df.columns:
            df.sort_values("timestamp", inplace=True)
        if limit:
            df = df.head(limit)

        total = len(df)
        for i, (_, row) in enumerate(df.iterrows()):
            txn = row.to_dict()
            if "transaction_id" not in txn:
                txn["transaction_id"] = txn.pop("trans_num", f"replay_{i}")

            # Normalize Sparkov CSV fields to match the API schema
            txn["cc_num"] = str(txn.get("cc_num", ""))
            if "first_name" not in txn and "first" in txn:
                txn["first_name"] = txn.pop("first", None)
            if "last_name" not in txn and "last" in txn:
                txn["last_name"] = txn.pop("last", None)
            if "zip_code" not in txn and "zip" in txn:
                txn["zip_code"] = str(txn.pop("zip", ""))

            # Drop columns the API doesn't accept
            for extra in ["gender", "street", "unix_time"]:
                txn.pop(extra, None)

            # Convert numpy/pandas types to plain Python for JSON
            txn = {k: (int(v) if hasattr(v, 'item') and isinstance(v.item(), int) else
                        float(v) if hasattr(v, 'item') and isinstance(v.item(), float) else
                        str(v) if hasattr(v, 'item') else v)
                   for k, v in txn.items()}

            # Replace NaN with None (JSON doesn't support NaN)
            import math
            txn = {k: (None if isinstance(v, float) and math.isnan(v) else v)
                   for k, v in txn.items()}

            if score:
                result = self._score_via_api(txn)
                if result and i % 100 == 0:
                    logger.info("[%d/%d] decision=%s prob=%.4f", i + 1, total, result.get("decision"), result.get("fraud_probability", 0))
            time.sleep(self.replay_speed)

        logger.info("Replay complete: %d events", total)

    def stream_synthetic(self, n: Optional[int] = None, fraud_rate: float = 0.035, score: bool = True) -> None:
        gen = SyntheticTransactionGenerator(fraud_rate=fraud_rate)
        logger.info("Streaming synthetic transactions (n=%s, fraud_rate=%.3f)", n, fraud_rate)

        for i, txn in enumerate(gen.stream(n)):
            if score:
                result = self._score_via_api(txn)
                if result and i % 100 == 0:
                    logger.info("[%d] decision=%s prob=%.4f", i + 1, result.get("decision"), result.get("fraud_probability", 0))
            time.sleep(self.replay_speed)

    def close(self):
        self.http_client.close()
