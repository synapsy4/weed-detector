"""Unit tests for the MLflow logging helper."""

import mlflow
import pytest
from mlflow import MlflowClient

from weed_detector.utils.mlflow import training_run


@pytest.fixture
def sqlite_tracking(monkeypatch, tmp_path):
    """A real, throwaway MLflow backend (MLflow 3 rejects plain file stores)."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    yield MlflowClient(tracking_uri=uri)
    mlflow.set_tracking_uri(None)  # don't leak the global URI into other tests


def _train_config():
    return {
        "model": {"model_name": "m", "pretrained_weights": "yolov8n.pt"},
        "train": {"resume_blocking": False},
    }


def test_training_run_is_active_during_training_and_tagged(
    sqlite_tracking, monkeypatch
):
    """Ultralytics logs into the active run; ours carries the project tags/params."""
    monkeypatch.setattr(
        "weed_detector.utils.mlflow.get_data_version", lambda: "hash.dir"
    )

    with training_run(_train_config(), continued_from="run-old") as run_id:
        assert mlflow.active_run().info.run_id == run_id

    assert mlflow.active_run() is None
    run = sqlite_tracking.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["continued_from"] == "run-old"
    assert run.data.tags["data_version"] == "hash.dir"
    assert run.data.params["model_name"] == "m"


def test_training_run_marks_crashed_training_as_failed(sqlite_tracking):
    with pytest.raises(RuntimeError), training_run(_train_config()) as run_id:
        raise RuntimeError("training crashed")

    assert sqlite_tracking.get_run(run_id).info.status == "FAILED"


def test_training_run_yields_none_when_mlflow_is_unavailable(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr("weed_detector.utils.mlflow.mlflow.set_experiment", boom)

    with training_run(_train_config()) as run_id:
        assert run_id is None


def test_run_id_roundtrip_and_removal(tmp_path):
    """The run id is stored next to the model and removed when logging failed."""
    from weed_detector.utils.mlflow import load_run_id, save_run_id

    assert load_run_id(tmp_path) is None

    save_run_id(tmp_path, "run-1")
    assert load_run_id(tmp_path) == "run-1"

    save_run_id(tmp_path, None)
    assert load_run_id(tmp_path) is None


def test_get_data_version_reads_processed_data_hash(tmp_path):
    """The DVC hash of data/processed is read from dvc.lock."""
    from weed_detector.utils.mlflow import get_data_version

    lock = tmp_path / "dvc.lock"
    lock.write_text(
        "stages:\n"
        "  preprocess:\n"
        "    outs:\n"
        "    - path: data/processed\n"
        "      md5: abc123.dir\n"
        "    - path: configs/yolo.yaml\n"
        "      md5: other\n"
    )

    assert get_data_version(lock) == "abc123.dir"
    assert get_data_version(tmp_path / "missing.lock") is None


def test_log_eval_metrics_prefixes_metrics_and_reuses_run(monkeypatch):
    """Eval metrics are logged to the existing run with a 'test_' prefix."""
    from weed_detector.utils.mlflow import log_eval_metrics

    calls = {}

    class DummyRun:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        "weed_detector.utils.mlflow.get_data_version", lambda: "hash.dir"
    )
    monkeypatch.setattr(
        "weed_detector.utils.mlflow.mlflow.set_tracking_uri", lambda u: None
    )
    monkeypatch.setattr(
        "weed_detector.utils.mlflow.mlflow.start_run",
        lambda run_id: calls.setdefault("run_id", run_id) and DummyRun(),
    )
    monkeypatch.setattr(
        "weed_detector.utils.mlflow.mlflow.log_metrics",
        lambda m: calls.setdefault("metrics", m),
    )
    monkeypatch.setattr(
        "weed_detector.utils.mlflow.mlflow.set_tag",
        lambda k, v: calls.setdefault("tag", (k, v)),
    )

    assert log_eval_metrics("run-1", {"weed_recall": 0.6}) is True
    assert calls["run_id"] == "run-1"
    assert calls["metrics"] == {"test_weed_recall": 0.6}
    assert calls["tag"] == ("eval_data_version", "hash.dir")


def test_get_model_version_by_alias_returns_none_when_alias_missing():
    """A missing alias is a normal state, other registry errors must propagate."""
    import pytest
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import (
        INTERNAL_ERROR,
        INVALID_PARAMETER_VALUE,
        RESOURCE_DOES_NOT_EXIST,
    )

    from weed_detector.utils.mlflow import get_model_version_by_alias

    class Client:
        def __init__(self, error_code):
            self.error_code = error_code

        def get_model_version_by_alias(self, name, alias):
            raise MlflowException("boom", error_code=self.error_code)

    assert (
        get_model_version_by_alias(Client(RESOURCE_DOES_NOT_EXIST), "m", "production")
        is None
    )
    # MLflow reports an unset alias as INVALID_PARAMETER_VALUE
    assert (
        get_model_version_by_alias(Client(INVALID_PARAMETER_VALUE), "m", "production")
        is None
    )
    with pytest.raises(MlflowException):
        get_model_version_by_alias(Client(INTERNAL_ERROR), "m", "production")


def test_download_model_weights_returns_file_or_best_pt_in_directory(
    monkeypatch, tmp_path
):
    """Single-file artifacts are returned as is; directories are searched for best.pt."""
    from weed_detector.utils.mlflow import download_model_weights

    class Client:
        def get_model_version_download_uri(self, name, version):
            return f"runs:/abc/weights/{version}"

    single = tmp_path / "best.pt"
    single.write_bytes(b"x")
    monkeypatch.setattr(
        "weed_detector.utils.mlflow.mlflow.artifacts.download_artifacts",
        lambda artifact_uri, dst_path: str(single),
    )
    assert download_model_weights(Client(), "m", "1", tmp_path) == single

    folder = tmp_path / "weights"
    folder.mkdir()
    (folder / "last.pt").write_bytes(b"x")
    (folder / "best.pt").write_bytes(b"x")
    monkeypatch.setattr(
        "weed_detector.utils.mlflow.mlflow.artifacts.download_artifacts",
        lambda artifact_uri, dst_path: str(folder),
    )
    assert download_model_weights(Client(), "m", "1", tmp_path) == folder / "best.pt"


def test_register_model_version_creates_model_once_and_uses_artifact_source():
    """Registration goes through the client API and tolerates an existing model."""
    from types import SimpleNamespace

    import pytest
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_ALREADY_EXISTS

    from weed_detector.utils.mlflow import register_model_version

    class Client:
        def __init__(self, create_error=None):
            self.create_error = create_error
            self.created = []

        def create_registered_model(self, name):
            if self.create_error:
                raise MlflowException("x", error_code=self.create_error)

        def create_model_version(self, name, source, run_id, tags):
            self.created.append((name, source, run_id, tags))
            return SimpleNamespace(version="1")

    client = Client()
    register_model_version(client, "run-1", "weed-detector", {"imgsz": "64"})
    assert client.created == [
        ("weed-detector", "runs:/run-1/weights/best.pt", "run-1", {"imgsz": "64"})
    ]

    # Model already registered: just add a version
    client = Client(RESOURCE_ALREADY_EXISTS)
    register_model_version(client, "run-2", "weed-detector", {})
    assert len(client.created) == 1

    with pytest.raises(MlflowException):
        register_model_version(Client(INTERNAL_ERROR), "run-3", "weed-detector", {})
