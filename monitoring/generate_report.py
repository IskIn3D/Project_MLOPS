from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]

def format_metric(value: Any) -> str:
    if value is None:
        return "Недостаточно данных"

    return str(value)

EVENTS_PATH = (
    ROOT_DIR
    / "artifacts"
    / "monitoring"
    / "events"
    / "predictions.jsonl"
)

REPORTS_DIR = (
    ROOT_DIR
    / "artifacts"
    / "monitoring"
    / "reports"
)


def percentile(
    values: list[float],
    percentile_value: float,
) -> float | None:
    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return round(ordered[0], 4)

    position = (len(ordered) - 1) * percentile_value
    lower = math.floor(position)
    upper = math.ceil(position)

    result = (
        ordered[lower]
        + (ordered[upper] - ordered[lower])
        * (position - lower)
    )

    return round(result, 4)


def load_events(
    path: Path,
) -> tuple[list[dict[str, Any]], int]:
    events = []
    invalid_lines = 0

    if not path.exists():
        return events, invalid_lines

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            try:
                event = json.loads(line)

                if not isinstance(event, dict):
                    raise ValueError("Event must be a JSON object")

                events.append(event)

            except (json.JSONDecodeError, ValueError):
                invalid_lines += 1

    return events, invalid_lines


def calculate_metrics(
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    statuses = Counter(
        str(event.get("status", "unknown"))
        for event in events
    )

    successful_events = [
        event
        for event in events
        if event.get("status") == "success"
    ]

    predictions = Counter(
        event["prediction"]
        for event in successful_events
        if isinstance(event.get("prediction"), str)
    )

    confidences = [
        float(event["confidence"])
        for event in successful_events
        if isinstance(event.get("confidence"), (int, float))
        and math.isfinite(float(event["confidence"]))
        and 0 <= float(event["confidence"]) <= 1
    ]

    latencies = [
        float(event["latency_ms"])
        for event in successful_events
        if isinstance(event.get("latency_ms"), (int, float))
        and math.isfinite(float(event["latency_ms"]))
        and float(event["latency_ms"]) >= 0
    ]

    total_events = len(events)
    successful = statuses.get("success", 0)

    return {
        "summary": {
            "total_events": total_events,
            "successful_predictions": successful,
            "failed_predictions": statuses.get("error", 0),
            "model_not_ready": statuses.get("not_ready", 0),
            "success_rate": (
                round(successful / total_events, 4)
                if total_events
                else None
            ),
        },
        "status_distribution": dict(statuses),
        "prediction_distribution": dict(predictions),
        "confidence": {
            "count": len(confidences),
            "mean": (
                round(statistics.mean(confidences), 4)
                if confidences
                else None
            ),
            "median": (
                round(statistics.median(confidences), 4)
                if confidences
                else None
            ),
        },
        "latency_ms": {
            "count": len(latencies),
            "mean": (
                round(statistics.mean(latencies), 4)
                if latencies
                else None
            ),
            "median": (
                round(statistics.median(latencies), 4)
                if latencies
                else None
            ),
            "p95": percentile(latencies, 0.95),
            "max": round(max(latencies), 4) if latencies else None,
        },
    }


def generate_report(
    events_path: Path = EVENTS_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    events, invalid_lines = load_events(events_path)

    production_events = [
        event
        for event in events
        if event.get("environment") == "production"
    ]

    test_events = [
        event
        for event in events
        if event.get("environment") == "test"
    ]

    unknown_environment_events = [
        event
        for event in events
        if event.get("environment") not in {"production", "test"}
    ]

    production_metrics = calculate_metrics(production_events)

    timestamps = []

    for event in production_events:
        timestamp = event.get("timestamp")

        if not isinstance(timestamp, str):
            continue

        try:
            parsed = datetime.fromisoformat(timestamp)

            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)

            timestamps.append(parsed)

        except ValueError:
            continue

    summary = production_metrics["summary"]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": (
            str(events_path.relative_to(ROOT_DIR))
            if events_path.is_relative_to(ROOT_DIR)
            else str(events_path)
        ),
        "event_counts": {
            "all_events": len(events),
            "production_events": len(production_events),
            "test_events": len(test_events),
            "unknown_environment_events": len(
                unknown_environment_events
            ),
            "invalid_lines": invalid_lines,
        },
        **production_metrics,
        "observation_period": {
            "first_event": (
                min(timestamps).isoformat()
                if timestamps
                else None
            ),
            "last_event": (
                max(timestamps).isoformat()
                if timestamps
                else None
            ),
        },
        "limitations": [
            "Тестовые события исключены из эксплуатационных метрик.",
            "Confidence не является оценкой фактической точности модели.",
            "Для мониторинга качества необходимы истинные метки.",
            "Распределение предсказаний само по себе не доказывает дрейф данных.",
            "События без корректного environment не включаются в эксплуатационные метрики.",
            "Задержка измеряется внутри обработчика, а не по полному HTTP-запросу.",
        ],
        "status_message": (
            "Реальных успешных предсказаний пока нет."
            if summary["successful_predictions"] == 0
            else "Эксплуатационные успешные предсказания зарегистрированы."
        ),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)

    json_path = reports_dir / "monitoring_report.json"
    markdown_path = reports_dir / "monitoring_report.md"

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    markdown = [
        "# Отчёт эксплуатационного мониторинга",
        "",
        f"Дата формирования: {report['generated_at']}",
        "",
        "## Состав журнала событий",
        "",
        f"- Всего корректных событий: {len(events)}",
        f"- Эксплуатационных событий: {len(production_events)}",
        f"- Тестовых событий: {len(test_events)}",
        f"- Событий с неизвестной средой: {len(unknown_environment_events)}",
        f"- Некорректных строк журнала: {invalid_lines}",
        "",
        "## Эксплуатационные показатели",
        "",
        f"- Успешных предсказаний: {summary['successful_predictions']}",
        f"- Ошибок: {summary['failed_predictions']}",
        f"- Модель не готова: {summary['model_not_ready']}",
        f"- Доля успешных событий: {format_metric(summary['success_rate'])}",
        "",
        f"**Состояние:** {report['status_message']}",
        "",
        "## Распределение предсказаний",
        "",
    ]

    if report["prediction_distribution"]:
        for label, count in sorted(
            report["prediction_distribution"].items()
        ):
            markdown.append(f"- {label}: {count}")
    else:
        markdown.append("Эксплуатационных предсказаний пока нет.")

    markdown.extend([
        "",
        "## Уверенность модели",
        "",
        f"- Количество: {report['confidence']['count']}",
        f"- Среднее: {format_metric(report['confidence']['mean'])}",
        f"- Медиана: {format_metric(report['confidence']['median'])}",
        "",
        "## Задержка обработки успешных запросов, мс",
        "",
        f"- Количество: {report['latency_ms']['count']}",
        f"- Среднее: {format_metric(report['latency_ms']['mean'])}",
        f"- Медиана: {format_metric(report['latency_ms']['median'])}",
        f"- P95: {format_metric(report['latency_ms']['p95'])}",
        f"- Максимум: {format_metric(report['latency_ms']['max'])}",
        "",
        "## Ограничения интерпретации",
        "",
    ])

    for limitation in report["limitations"]:
        markdown.append(f"- {limitation}")

    markdown_path.write_text(
        "\n".join(markdown) + "\n",
        encoding="utf-8",
    )

    return report


if __name__ == "__main__":
    result = generate_report()

    print(
        json.dumps(
            result["event_counts"],
            ensure_ascii=False,
            indent=2,
        )
    )

    print(
        json.dumps(
            result["summary"],
            ensure_ascii=False,
            indent=2,
        )
    )
