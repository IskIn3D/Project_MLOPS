from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile

from pathlib import Path
from typing import Any


DEFAULT_THRESHOLD = 0.70
METRIC_NAME = "macro_f1"

EXIT_PASSED = 0
EXIT_ERROR = 1
EXIT_BLOCKED = 2


class QualityGateError(Exception):
    """Ошибка проверки входных данных Quality Gate."""


def calculate_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(file_path: Path) -> dict[str, Any]:
    if not file_path.exists():
        raise QualityGateError(
            f"Файл с метриками не найден: {file_path}"
        )

    if not file_path.is_file():
        raise QualityGateError(
            f"Указанный путь не является файлом: {file_path}"
        )

    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise QualityGateError(
            f"Некорректный JSON: {error}"
        ) from error
    except OSError as error:
        raise QualityGateError(
            f"Не удалось прочитать файл: {error}"
        ) from error

    if not isinstance(data, dict):
        raise QualityGateError(
            "Корневой объект JSON должен быть словарём."
        )

    return data


def get_nested_value(
    data: dict[str, Any],
    metric_path: str,
) -> Any:
    if not metric_path.strip():
        raise QualityGateError(
            "Путь к метрике не может быть пустым."
        )

    value: Any = data

    for key in metric_path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise QualityGateError(
                f"Метрика не найдена по пути: {metric_path}"
            )

        value = value[key]

    return value


def validate_metric(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise QualityGateError(
            "Macro F1 должна быть числом."
        )

    metric = float(value)

    if not math.isfinite(metric):
        raise QualityGateError(
            "Macro F1 должна быть конечным числом."
        )

    if not 0.0 <= metric <= 1.0:
        raise QualityGateError(
            "Macro F1 должна находиться в диапазоне [0, 1]."
        )

    return metric


def validate_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float)
    ):
        raise QualityGateError(
            "Порог должен быть числом."
        )

    threshold = float(value)

    if not math.isfinite(threshold):
        raise QualityGateError(
            "Порог должен быть конечным числом."
        )

    if not 0.0 <= threshold <= 1.0:
        raise QualityGateError(
            "Порог должен находиться в диапазоне [0, 1]."
        )

    return threshold


def build_report(
    metric: float,
    threshold: float,
    model_name: str,
    metric_path: str,
    metrics_file: Path,
    metrics_sha256: str,
) -> dict[str, Any]:
    passed = metric >= threshold

    return {
        "model_name": model_name,
        "metric_name": METRIC_NAME,
        "metric_path": metric_path,
        "metric_value": metric,
        "threshold": threshold,
        "comparison": ">=",
        "decision": "PASSED" if passed else "BLOCKED",
        "publish_allowed": passed,
        "source_file": str(metrics_file),
        "source_sha256": metrics_sha256,
    }


def save_report(
    report: dict[str, Any],
    output_file: Path,
) -> None:
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            dir=output_file.parent,
            delete=False,
        ) as file:
            temporary_path = Path(file.name)

            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False,
            )
            file.write("\n")

        os.replace(temporary_path, output_file)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Проверка допуска модели к публикации "
            "по метрике Macro F1."
        )
    )

    parser.add_argument(
        "--metrics-file",
        type=Path,
        required=True,
        help="JSON-файл с результатами оценки модели.",
    )

    parser.add_argument(
        "--metric-path",
        type=str,
        required=True,
        help=(
            "Путь к Macro F1 внутри JSON. "
            "Например: candidate.macro_f1."
        ),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Порог Macro F1 (по умолчанию 0.70).",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="candidate",
        help="Название проверяемой модели.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/quality_gate/quality_gate_report.json"
        ),
        help="Путь для сохранения отчёта.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    try:
        if not args.model_name.strip():
            raise QualityGateError(
                "Название модели не может быть пустым."
            )

        threshold = validate_threshold(args.threshold)

        metrics_file = args.metrics_file.resolve()
        output_file = args.output.resolve()

        if metrics_file == output_file:
            raise QualityGateError(
                "Нельзя перезаписывать исходный файл метрик."
            )

        data = read_json(metrics_file)

        raw_metric = get_nested_value(
            data,
            args.metric_path,
        )

        metric = validate_metric(raw_metric)

        report = build_report(
            metric=metric,
            threshold=threshold,
            model_name=args.model_name,
            metric_path=args.metric_path,
            metrics_file=metrics_file,
            metrics_sha256=calculate_sha256(metrics_file),
        )

        save_report(report, output_file)

        print("=" * 55)
        print("РЕЗУЛЬТАТ QUALITY GATE")
        print("=" * 55)
        print(f"Модель:       {args.model_name}")
        print(f"Метрика:      {METRIC_NAME}")
        print(f"Значение:     {metric:.6f}")
        print(f"Порог:        {threshold:.6f}")
        print(f"Решение:      {report['decision']}")
        print(f"Публикация:   {report['publish_allowed']}")
        print(f"Отчёт:        {output_file}")
        print("=" * 55)

        if report["decision"] == "PASSED":
            return EXIT_PASSED

        return EXIT_BLOCKED

    except (QualityGateError, OSError) as error:
        print(
            f"ОШИБКА QUALITY GATE: {error}",
            file=sys.stderr,
        )
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
