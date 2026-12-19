"""Environment helpers: project .env loading and MLflow settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_MLFLOW_TRACKING_URI = (
    "http://localhost:5000"  # mlflow service from docker-compose
)


def load_project_env(env_file: str | Path | None = None) -> Path:
    """Load the project .env file without overriding already-set environment vars."""
    env_path = Path(env_file) if env_file is not None else DEFAULT_ENV_PATH
    if not env_path.is_absolute():
        env_path = PROJECT_ROOT / env_path
    env_path = env_path.resolve()
    load_dotenv(env_path, override=False)
    return env_path


def get_env(name: str, default: str | None = None) -> str | None:
    """Get an environment variable after loading the project-local .env."""
    load_project_env()
    return os.getenv(name, default)


def get_mlflow_tracking_uri() -> str:
    """Resolve the MLflow tracking URI, defaulting to the local MLflow server."""
    tracking_uri = get_env("MLFLOW_TRACKING_URI")
    if tracking_uri:
        return tracking_uri
    return DEFAULT_MLFLOW_TRACKING_URI


def get_mlflow_experiment_name() -> str:
    """Return the configured MLflow experiment name."""
    exp_name = get_env("MLFLOW_EXPERIMENT_NAME", "weed-detector")
    if exp_name:
        return exp_name
    return "weed-detector"
