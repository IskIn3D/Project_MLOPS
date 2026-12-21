import json

from app.monitoring import record_prediction_event


def test_record_prediction_event_creates_jsonl_file(tmp_path):
    events_path = tmp_path / "events" / "predictions.jsonl"

    record_prediction_event(
        events_path=events_path,
        request_id="test-request-001",
        model_version="test-version-001",
        status="success",
        prediction="Hardware & Peripherals",
        confidence=0.80,
        latency_ms=12.345,
        environment="test",
    )

    assert events_path.exists()

    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1

    event = json.loads(lines[0])

    assert event["request_id"] == "test-request-001"
    assert event["model_version"] == "test-version-001"
    assert event["status"] == "success"
    assert event["prediction"] == "Hardware & Peripherals"
    assert event["confidence"] == 0.80
    assert event["latency_ms"] == 12.35
    assert event["timestamp"]


def test_record_prediction_event_does_not_store_input_text(tmp_path):
    events_path = tmp_path / "predictions.jsonl"

    record_prediction_event(
        events_path=events_path,
        request_id="test-request-002",
        model_version="test-version-001",
        status="success",
        prediction="Software",
        confidence=0.95,
        latency_ms=8.5,
        environment="test",
    )

    event = json.loads(
        events_path.read_text(encoding="utf-8")
    )

    assert "text" not in event
    assert "user_id" not in event
    assert set(event) == {
        "timestamp",
        "request_id",
        "model_version",
        "status",
        "environment",
        "prediction",
        "confidence",
        "latency_ms",
    }


def test_record_prediction_event_supports_not_ready(tmp_path):
    events_path = tmp_path / "predictions.jsonl"

    record_prediction_event(
        events_path=events_path,
        request_id="test-request-003",
        model_version=None,
        status="not_ready",
        latency_ms=1.25,
        environment="test",
    )

    event = json.loads(events_path.read_text(encoding="utf-8"))

    assert event["status"] == "not_ready"
    assert event["model_version"] is None
    assert event["prediction"] is None
    assert event["confidence"] is None


def test_record_prediction_event_appends_events(tmp_path):
    events_path = tmp_path / "predictions.jsonl"

    for index in range(2):
        record_prediction_event(
            events_path=events_path,
            request_id=f"test-request-{index}",
            model_version="test-version-001",
            status="success",
            prediction="Software",
            confidence=0.90,
            latency_ms=10.0,
            environment="test",
        )

    lines = events_path.read_text(encoding="utf-8").splitlines()

    assert len(lines) == 2
    assert json.loads(lines[0])["request_id"] == "test-request-0"
    assert json.loads(lines[1])["request_id"] == "test-request-1"
