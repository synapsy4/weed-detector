"""Unit tests for the environment and MLflow settings helpers."""

from pathlib import Path

from weed_detector.utils.env import (
    get_mlflow_experiment_name,
    get_mlflow_tracking_uri,
    load_project_env,
)


def test_load_project_env_uses_repo_root():
    """The project-level .env should resolve from the repository root, not src/."""
    expected = (Path(__file__).resolve().parents[1] / ".env").resolve()
    assert load_project_env().resolve() == expected


def test_get_mlflow_tracking_uri_defaults_to_local_server(monkeypatch):
    """Without configuration the local MLflow server from docker-compose is used."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert get_mlflow_tracking_uri() == "http://localhost:5000"


def test_get_mlflow_tracking_uri_uses_override(monkeypatch):
    """A configured tracking URI should take precedence over the default."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://example.com/mlflow")
    assert get_mlflow_tracking_uri() == "https://example.com/mlflow"


def test_get_mlflow_experiment_name_override(monkeypatch):
    """Experiment names should be configurable through environment variables."""
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "custom-exp")
    assert get_mlflow_experiment_name() == "custom-exp"
