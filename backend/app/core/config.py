"""Centralized application settings and YAML config loader.

Secrets are read strictly from environment variables (never hardcoded or logged).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "EvalAI API"
    api_prefix: str = "/api/v1"

    # Hosted grading LLM (GroqCloud OpenAI-compatible API)
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"

    # Database & local file storage
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'evalai.db').as_posix()}"
    storage_dir: Path = PROJECT_ROOT / "data" / "storage"

    # Operator auth token for Kaggle batch export/import endpoints
    operator_api_token: str | None = None

    # Optional local GPU/CPU TrOCR inference (fast zero-queue mode for RTX GPUs)
    local_trocr_enabled: bool = False
    local_trocr_model_id: str = "microsoft/trocr-base-handwritten"
    local_trocr_batch_size: int = 16

    # Optional Kaggle CLI auto-triggering
    kaggle_api_token: str | None = None
    kaggle_auto_trigger: bool = False
    kaggle_dataset_ref: str | None = None
    kaggle_kernel_ref: str | None = None
    kaggle_poll_interval_seconds: int = 20
    kaggle_timeout_seconds: int = 900

    # CORS origins for local React dev server
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    return settings


@lru_cache
def load_models_config() -> dict[str, Any]:
    path = PROJECT_ROOT / "config" / "models.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache
def load_thresholds_config() -> dict[str, Any]:
    path = PROJECT_ROOT / "config" / "thresholds.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
