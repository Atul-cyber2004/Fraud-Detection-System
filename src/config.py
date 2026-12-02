"""Centralized configuration loaded from environment variables."""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Database — supports both PostgreSQL and SQLite
    # For SQLite: set POSTGRES_HOST="" and DB_URL will fall back to SQLite
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "fraud_detection"
    postgres_user: str = "fraud_user"
    postgres_password: str = "changeme_in_production"

    # SQLite fallback path (used when postgres_host is empty)
    sqlite_path: str = "fraud_detection.db"

    # MLflow (optional — leave empty to skip tracking)
    mlflow_tracking_uri: str = "http://localhost:5000"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Decision thresholds
    model_threshold: float = 0.5   # above this → BLOCK
    review_threshold: float = 0.3  # between review and model → REVIEW

    # Streaming
    stream_replay_speed: float = 0.01  # seconds between events

    @property
    def database_url(self) -> str:
        if not self.postgres_host:
            return f"sqlite:///{self.sqlite_path}"
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
