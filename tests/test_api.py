"""
Unit tests for the FastAPI prediction API.
"""

import io

import pytest

from weed_detector.api.schemas import (
    BBox,
    HealthResponse,
    Prediction,
    PredictionResponse,
)
from weed_detector.api.service import PredictionService

# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------


def test_bbox_validation():
    """BBox should reject negative coordinates."""
    with pytest.raises(ValueError):
        BBox(x1=-1.0, y1=0.0, x2=10.0, y2=10.0)

    bbox = BBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0)
    assert bbox.x1 == 0.0


def test_prediction_confidence_range():
    """Confidence must be between 0 and 1."""
    with pytest.raises(ValueError):
        Prediction(
            bbox=BBox(x1=0, y1=0, x2=10, y2=10),
            class_id=0,
            class_name="crop",
            confidence=1.5,
        )

    pred = Prediction(
        bbox=BBox(x1=0, y1=0, x2=10, y2=10),
        class_id=0,
        class_name="crop",
        confidence=0.5,
    )
    assert pred.confidence == 0.5


def test_prediction_response_serialization():
    """PredictionResponse should serialize to JSON correctly."""
    response = PredictionResponse(
        predictions=[
            Prediction(
                bbox=BBox(x1=1.0, y1=2.0, x2=3.0, y2=4.0),
                class_id=1,
                class_name="weed",
                confidence=0.85,
            )
        ],
        image_size=[512, 512],
        model_name="modelv0",
        model_version="4",
    )
    data = response.model_dump()
    assert data["image_size"] == [512, 512]
    assert data["model_name"] == "modelv0"
    assert data["model_version"] == "4"
    assert len(data["predictions"]) == 1
    assert data["predictions"][0]["class_name"] == "weed"


def test_health_response():
    """HealthResponse should have expected fields."""
    health = HealthResponse(status="ok", model_loaded=True)
    assert health.status == "ok"
    assert health.model_loaded is True


# ---------------------------------------------------------------------------
# Service validation tests
# ---------------------------------------------------------------------------


def test_validate_image_unsupported_mime():
    """Reject non-image MIME types."""
    service = PredictionService.__new__(PredictionService)
    service.config = {}
    with pytest.raises(ValueError, match="Unsupported image type"):
        service.validate_image(b"fake", "text/plain")


def test_validate_image_file_too_large():
    """Reject images larger than MAX_FILE_SIZE_MB."""
    service = PredictionService.__new__(PredictionService)
    service.config = {}
    oversized = b"\x00" * (11 * 1024 * 1024)  # 11 MB
    with pytest.raises(ValueError, match="File too large"):
        service.validate_image(oversized, "image/jpeg")


def test_validate_image_invalid_content():
    """Reject bytes that are not a valid image."""
    service = PredictionService.__new__(PredictionService)
    service.config = {}
    with pytest.raises(ValueError, match="Invalid image file"):
        service.validate_image(b"not an image", "image/png")


def test_validate_image_valid_jpeg(sample_jpeg_bytes):
    """Accept valid JPEG bytes."""
    service = PredictionService.__new__(PredictionService)
    service.config = {}
    # Should not raise
    service.validate_image(sample_jpeg_bytes, "image/jpeg")


def test_validate_image_valid_png(sample_png_bytes):
    """Accept valid PNG bytes."""
    service = PredictionService.__new__(PredictionService)
    service.config = {}
    # Should not raise
    service.validate_image(sample_png_bytes, "image/png")


# ---------------------------------------------------------------------------
# App / route tests
# ---------------------------------------------------------------------------


def test_create_app_has_routes(app):
    """The FastAPI app should expose /predict, /health, /metrics."""
    paths = {route.path for route in app.routes if hasattr(route, "path")}
    assert "/predict" in paths
    assert "/health" in paths
    assert "/ready" in paths
    assert "/metrics" in paths


def test_health_endpoint(client, mock_service):
    """GET /health should return ok with model_loaded=True."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "3"
    assert data["model_alias"] == "production"


def test_health_stays_ok_without_model(client, mock_service):
    """Liveness must not fail just because no model is available."""
    mock_service.loaded = None
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is False


def test_ready_endpoint_with_model(client, mock_service):
    """GET /ready should be 200 and name the served version."""
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {
        "ready": True,
        "model_name": "test-model",
        "model_version": "3",
        "model_alias": "production",
    }


def test_ready_endpoint_without_model_is_503(client, mock_service):
    """GET /ready should be 503 and explain why when no model is loaded."""
    mock_service.loaded = None
    mock_service.provider.last_error = "Model registry unavailable: boom"
    response = client.get("/ready")
    assert response.status_code == 503
    assert "boom" in response.json()["detail"]


def test_predict_without_model_is_503(client, mock_service):
    """POST /predict should answer 503, not 500, when no model is available."""
    from weed_detector.api.service import ModelNotAvailableError

    mock_service.predict_from_bytes.side_effect = ModelNotAvailableError("no model")
    files = {"file": ("test.jpg", io.BytesIO(b"\xff\xd8\xff\xd9"), "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 503
    assert "No model available" in response.json()["detail"]


def test_predict_endpoint(client, mock_service):
    """POST /predict should return predictions from the mocked service."""
    files = {"file": ("test.jpg", io.BytesIO(b"\xff\xd8\xff\xd9"), "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "predictions" in data
    assert len(data["predictions"]) == 1
    assert data["predictions"][0]["class_name"] == "weed"
    assert data["image_size"] == [512, 512]
    assert data["model_version"] == "3"


def test_predict_endpoint_missing_file(client):
    """POST /predict without a file should return 422."""
    response = client.post("/predict")
    assert response.status_code == 422


def test_metrics_endpoint(client):
    """GET /metrics should return Prometheus text format."""
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "weed_detector_predictions_total" in response.text
    assert response.headers["content-type"].startswith("text/plain")


# ---------------------------------------------------------------------------
# Admin reload
# ---------------------------------------------------------------------------


def test_admin_reload_disabled_without_token(client, mock_service, monkeypatch):
    """Without ADMIN_TOKEN the endpoint behaves as if it does not exist."""
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    response = client.post("/admin/reload", headers={"X-Admin-Token": "x"})
    assert response.status_code == 404


def test_admin_reload_rejects_wrong_token(client, mock_service, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.post("/admin/reload").status_code == 401
    response = client.post("/admin/reload", headers={"X-Admin-Token": "wrong"})
    assert response.status_code == 401
    mock_service.provider.load.assert_not_called()


def test_admin_reload_triggers_provider_load(client, mock_service, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    mock_service.provider.load.return_value = mock_service.loaded

    response = client.post("/admin/reload", headers={"X-Admin-Token": "secret"})

    assert response.status_code == 200
    assert response.json()["model_version"] == "3"
    mock_service.provider.load.assert_called_once()


# ---------------------------------------------------------------------------
# Service with real provider semantics
# ---------------------------------------------------------------------------


def test_service_predict_without_model_raises_not_available(sample_jpeg_bytes):
    """No loaded model must raise ModelNotAvailableError carrying the reason."""
    from unittest.mock import MagicMock

    from weed_detector.api.service import ModelNotAvailableError

    provider = MagicMock()
    provider.current = None
    provider.last_error = "registry down"
    service = PredictionService(config={"model": {"imgsz": 64}}, provider=provider)

    with pytest.raises(ModelNotAvailableError, match="registry down"):
        service.predict_from_bytes(sample_jpeg_bytes, "image/jpeg")


def test_service_uses_image_size_of_served_model(sample_jpeg_bytes):
    """Prediction must use the imgsz stored with the model version, not the config."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    loaded = SimpleNamespace(
        model=MagicMock(),
        registry_name="weed-detector",
        version="2",
        alias="production",
        imgsz=96,
    )
    provider = MagicMock()
    provider.current = loaded
    service = PredictionService(config={"model": {"imgsz": 64}}, provider=provider)

    empty = {"bbxs": [], "classes": [], "class_names": [], "scores": []}
    with patch("weed_detector.api.service.predict", return_value=empty) as mock_predict:
        response = service.predict_from_bytes(sample_jpeg_bytes, "image/jpeg")

    assert mock_predict.call_args.kwargs["config"]["model"]["imgsz"] == 96
    assert mock_predict.call_args.kwargs["model"] is loaded.model
    assert response.model_version == "2"
    assert response.model_name == "weed-detector"


# ---------------------------------------------------------------------------
# HTTP metrics middleware
# ---------------------------------------------------------------------------


def _counter(endpoint: str, status_code: str, method: str = "GET") -> float:
    """Current value of the request counter (0.0 if the series does not exist yet)."""
    from prometheus_client import REGISTRY

    value = REGISTRY.get_sample_value(
        "weed_detector_http_requests_total",
        {"method": method, "endpoint": endpoint, "status_code": status_code},
    )
    return value or 0.0


def _duration_count(endpoint: str, method: str = "GET") -> float:
    from prometheus_client import REGISTRY

    value = REGISTRY.get_sample_value(
        "weed_detector_http_request_duration_seconds_count",
        {"method": method, "endpoint": endpoint},
    )
    return value or 0.0


def test_http_metrics_count_requests(client, mock_service):
    """A request increments the counter and observes the duration histogram."""
    before = _counter("/health", "200")
    before_duration = _duration_count("/health")

    assert client.get("/health").status_code == 200

    assert _counter("/health", "200") == before + 1
    assert _duration_count("/health") == before_duration + 1


def test_http_metrics_record_error_status(client, mock_service):
    """Error responses are counted under their own status code."""
    mock_service.loaded = None
    before = _counter("/ready", "503")

    assert client.get("/ready").status_code == 503

    assert _counter("/ready", "503") == before + 1


def test_http_metrics_use_route_template_for_unknown_paths(client):
    """Unknown URLs share one label value, so scanners cannot create endless series."""
    before = _counter("unmatched", "404")

    assert client.get("/no/such/path-1").status_code == 404
    assert client.get("/no/such/path-2").status_code == 404

    assert _counter("unmatched", "404") == before + 2
    assert _counter("/no/such/path-1", "404") == 0.0


def test_http_metrics_do_not_track_metrics_endpoint(client):
    """Prometheus scrapes of /metrics must not show up in the HTTP metrics."""
    before = _counter("/metrics", "200")

    assert client.get("/metrics").status_code == 200
    assert client.get("/metrics").status_code == 200

    assert _counter("/metrics", "200") == before
    assert 'endpoint="/metrics"' not in client.get("/metrics").text


def test_http_metrics_count_unhandled_exceptions_as_500(app, mock_service):
    """If a handler raises, the request is still recorded (as a 500)."""
    from fastapi.testclient import TestClient

    @app.get("/boom")
    async def boom():
        raise RuntimeError("boom")

    before = _counter("/boom", "500")

    # raise_server_exceptions=False returns the 500 instead of re-raising in the test
    failing_client = TestClient(app, raise_server_exceptions=False)
    assert failing_client.get("/boom").status_code == 500

    assert _counter("/boom", "500") == before + 1
