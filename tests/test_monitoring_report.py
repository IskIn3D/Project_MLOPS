from __future__ import annotations

import json

from monitoring.generate_report import generate_report


def write_events(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for event in events:
            file.write(
                json.dumps(event, ensure_ascii=False) + "\n"
            )


def make_event(
    *,
    environment="production",
    status="success",
    prediction="Hardware & Peripherals",
    confidence=0.8,
    latency_ms=12.5,
):
    return {
        "timestamp": "2026-12-21T01:00:00+00:00",
        "request_id": "test-request",
        "model_version": "test-model",
        "status": status,
        "environment": environment,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": latency_ms,
    }


def test_report_excludes_test_events(tmp_path):
    events_path = tmp_path / "events.jsonl"

    write_events(
        events_path,
        [
            make_event(environment="production"),
            make_event(environment="test"),
        ],
    )

    report = generate_report(
        events_path=events_path,
        reports_dir=tmp_path / "reports",
    )

    assert report["event_counts"]["all_events"] == 2
    assert report["event_counts"]["production_events"] == 1
    assert report["event_counts"]["test_events"] == 1
    assert report["summary"]["successful_predictions"] == 1


def test_report_excludes_unknown_environment(tmp_path):
    events_path = tmp_path / "events.jsonl"

    write_events(
        events_path,
        [
            make_event(environment="production"),
            make_event(environment="unknown"),
            {
                "timestamp": "2026-12-21T01:00:00+00:00",
                "status": "success",
            },
        ],
    )

    report = generate_report(
        events_path=events_path,
        reports_dir=tmp_path / "reports",
    )

    assert report["event_counts"]["production_events"] == 1
    assert report["event_counts"]["unknown_environment_events"] == 2
    assert report["summary"]["successful_predictions"] == 1


def test_report_calculates_production_metrics(tmp_path):
    events_path = tmp_path / "events.jsonl"

    write_events(
        events_path,
        [
            make_event(
                prediction="Hardware & Peripherals",
                confidence=0.8,
                latency_ms=10.0,
            ),
            make_event(
                prediction="Billing & Payments",
                confidence=0.6,
                latency_ms=20.0,
            ),
            make_event(
                status="not_ready",
                prediction=None,
                confidence=None,
                latency_ms=5.0,
            ),
        ],
    )

    report = generate_report(
        events_path=events_path,
        reports_dir=tmp_path / "reports",
    )

    assert report["summary"]["total_events"] == 3
    assert report["summary"]["successful_predictions"] == 2
    assert report["summary"]["model_not_ready"] == 1
    assert report["summary"]["success_rate"] == 0.6667

    assert report["prediction_distribution"] == {
        "Hardware & Peripherals": 1,
        "Billing & Payments": 1,
    }

    assert report["confidence"]["count"] == 2
    assert report["confidence"]["mean"] == 0.7
    assert report["latency_ms"]["count"] == 2
    assert report["latency_ms"]["mean"] == 15.0


def test_report_handles_empty_journal(tmp_path):
    events_path = tmp_path / "empty.jsonl"
    events_path.write_text("", encoding="utf-8")

    report = generate_report(
        events_path=events_path,
        reports_dir=tmp_path / "reports",
    )

    assert report["event_counts"]["all_events"] == 0
    assert report["summary"]["success_rate"] is None
    assert report["summary"]["successful_predictions"] == 0
    assert report["confidence"]["count"] == 0
    assert report["latency_ms"]["count"] == 0
    assert report["status_message"] == (
        "Реальных успешных предсказаний пока нет."
    )


def test_report_counts_invalid_lines(tmp_path):
    events_path = tmp_path / "events.jsonl"

    events_path.write_text(
        '{"status": "success", "environment": "production"}\n'
        'invalid json\n'
        '[]\n',
        encoding="utf-8",
    )

    report = generate_report(
        events_path=events_path,
        reports_dir=tmp_path / "reports",
    )

    assert report["event_counts"]["all_events"] == 1
    assert report["event_counts"]["invalid_lines"] == 2
    assert report["summary"]["successful_predictions"] == 1


def test_report_creates_json_and_markdown_files(tmp_path):
    events_path = tmp_path / "events.jsonl"
    reports_dir = tmp_path / "reports"

    write_events(
        events_path,
        [make_event()],
    )

    generate_report(
        events_path=events_path,
        reports_dir=reports_dir,
    )

    json_path = reports_dir / "monitoring_report.json"
    markdown_path = reports_dir / "monitoring_report.md"

    assert json_path.is_file()
    assert markdown_path.is_file()

    report_data = json.loads(
        json_path.read_text(encoding="utf-8")
    )

    markdown = markdown_path.read_text(encoding="utf-8")

    assert report_data["summary"]["successful_predictions"] == 1
    assert "# Отчёт эксплуатационного мониторинга" in markdown
