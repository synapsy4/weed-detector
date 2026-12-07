"""
FastAPI application factory.

Creates the app, starts the model refresh loop in lifespan, and mounts routes.
"""

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from starlette.responses import Response

from weed_detector.api.model_provider import ModelProvider, run_refresh_loop
from weed_detector.api.routes.admin import router as admin_router
from weed_detector.api.routes.predict import (
    HTTP_REQUEST_DURATION,
    HTTP_REQUESTS_TOTAL,
    router,
    update_model_metrics,
)
from weed_detector.api.service import PredictionService
from weed_detector.config import load_config
from weed_detector.utils import get_env, get_logger, setup_logger

logger = get_logger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "weed-detector" / "models"
DEFAULT_REFRESH_SECONDS = 300.0
DEFAULT_RETRY_SECONDS = 30.0


def _env_float(name: str, default: float) -> float:
    """Read a positive number of seconds from the environment."""
    raw = get_env(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        logger.warning(f"Invalid {name}='{raw}', using default {default}")
        return default
    return value if value > 0 else default


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load config and model on startup; clean up on shutdown."""
    setup_logger(level="INFO")
    config = load_config()
    logger.info("Starting weed detector API service")

    update_model_metrics(None)
    provider = ModelProvider(
        config=config,
        cache_dir=Path(get_env("MODEL_CACHE_DIR") or DEFAULT_CACHE_DIR),
        on_change=update_model_metrics,
    )
    app.state.service = PredictionService(config=config, provider=provider)

    # The API starts even without a model (it then answers 503 on /predict and
    # /ready) and keeps retrying in the background.
    refresh_task = asyncio.create_task(
        run_refresh_loop(
            provider,
            refresh_seconds=_env_float(
                "MODEL_REFRESH_SECONDS", DEFAULT_REFRESH_SECONDS
            ),
            retry_seconds=_env_float("MODEL_RETRY_SECONDS", DEFAULT_RETRY_SECONDS),
        )
    )

    yield

    logger.info("Shutting down weed detector API service")
    refresh_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await refresh_task


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Weed Detector API",
        description="YOLO-based crop vs. weed detection service",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def prometheus_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Record request count and latency per route template and status code."""
        if request.url.path == "/metrics":
            return await call_next(request)

        start = time.perf_counter()
        status_code = 500  # assume failure unless call_next succeeds
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration = time.perf_counter() - start
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")
            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                endpoint=endpoint,
                status_code=str(status_code),
            ).inc()
            HTTP_REQUEST_DURATION.labels(
                method=request.method, endpoint=endpoint
            ).observe(duration)

    app.include_router(router, prefix="")
    app.include_router(admin_router)

    return app


app = create_app()
