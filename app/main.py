from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import config
from app.model_loader import LoadedModel, ModelLoadError, load_approved_model
from app.monitoring import record_prediction_event
from app.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    VersionResponse,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)

logger = logging.getLogger("helpdesk_api")


class AppState:
    loaded_model: LoadedModel | None = None
    model_error: str | None = None


app_state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app_state.loaded_model = load_approved_model()
        app_state.model_error = None

        logger.info(
            "model_loaded model_name=%s model_version=%s",
            app_state.loaded_model.model_name,
            app_state.loaded_model.model_version,
        )

    except ModelLoadError as exc:
        app_state.loaded_model = None
        app_state.model_error = str(exc)

        logger.warning(
            "model_not_ready reason=%s",
            app_state.model_error,
        )

    yield

    app_state.loaded_model = None


app = FastAPI(
    title=config.APP_NAME,
    version=config.APP_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    errors = [
        {
            "type": error["type"],
            "loc": error["loc"],
            "msg": error["msg"],
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={"detail": errors},
    )


@app.get("/health", response_model=HealthResponse)
def health():
    if app_state.loaded_model is None:
        return HealthResponse(status="not_ready")

    return HealthResponse(status="healthy")


@app.get("/version", response_model=VersionResponse)
def version():
    loaded = app_state.loaded_model

    return VersionResponse(
        app_name=config.APP_NAME,
        app_version=config.APP_VERSION,
        model_name=loaded.model_name if loaded else None,
        model_version=loaded.model_version if loaded else None,
        model_status="ready" if loaded else "not_ready",
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    request_id = str(uuid.uuid4())
    started_at = time.perf_counter()

    loaded = app_state.loaded_model

    if loaded is None:
        elapsed_ms = (time.perf_counter() - started_at) * 1000

        record_prediction_event(
            events_path=config.MONITORING_EVENTS_PATH,
            request_id=request_id,
            model_version=None,
            status="not_ready",
            latency_ms=elapsed_ms,
            environment=config.MONITORING_ENV,
        )

        logger.warning(
            "prediction_rejected request_id=%s status=not_ready",
            request_id,
        )

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "model_not_ready",
                "request_id": request_id,
            },
        )

    try:
        prediction = str(loaded.model.predict([payload.text])[0])
        probabilities = loaded.model.predict_proba([payload.text])[0]
        confidence = float(max(probabilities))

        elapsed_ms = (time.perf_counter() - started_at) * 1000

        record_prediction_event(
            events_path=config.MONITORING_EVENTS_PATH,
            request_id=request_id,
            model_version=loaded.model_version,
            status="success",
            prediction=prediction,
            confidence=confidence,
            latency_ms=elapsed_ms,
            environment=config.MONITORING_ENV,
        )

        logger.info(
            "prediction_completed request_id=%s "
            "status=success model_version=%s latency_ms=%.2f",
            request_id,
            loaded.model_version,
            elapsed_ms,
        )

        return PredictResponse(
            prediction=prediction,
            confidence=confidence,
            model_version=loaded.model_version,
            request_id=request_id,
        )

    except Exception:
        elapsed_ms = (time.perf_counter() - started_at) * 1000

        record_prediction_event(
            events_path=config.MONITORING_EVENTS_PATH,
            request_id=request_id,
            model_version=loaded.model_version,
            status="error",
            latency_ms=elapsed_ms,
            environment=config.MONITORING_ENV,
        )

        logger.exception(
            "prediction_failed request_id=%s "
            "status=error latency_ms=%.2f",
            request_id,
            elapsed_ms,
        )

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "prediction_failed",
                "request_id": request_id,
            },
        )
