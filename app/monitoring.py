from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any


logger = logging.getLogger("helpdesk_api.monitoring")

_write_lock = Lock()


def record_prediction_event(
    *,
    events_path: Path,
    request_id: str,
    model_version: str | None,
    status: str,
    environment: str,
    prediction: str | None = None,
    confidence: float | None = None,
    latency_ms: float | None = None,
) -> None:
    event: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "model_version": model_version,
        "status": status,
        "environment": environment,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": (
            round(latency_ms, 2)
            if latency_ms is not None
            else None
        ),
    }

    try:
        events_path.parent.mkdir(parents=True, exist_ok=True)

        serialized_event = json.dumps(
            event,
            ensure_ascii=False,
            allow_nan=False,
        )

        with _write_lock:
            with events_path.open("a", encoding="utf-8") as file:
                file.write(serialized_event + "\n")

    except (OSError, TypeError, ValueError):
        logger.exception(
            "monitoring_event_write_failed request_id=%s",
            request_id,
        )
