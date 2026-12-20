from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import sklearn

from app import config


class ModelLoadError(Exception):
    """Ошибка проверки или загрузки ML-модели."""


@dataclass
class LoadedModel:
    model: Any
    model_name: str
    model_version: str
    classes: list[str]
    macro_f1: float
    threshold: float


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise ModelLoadError(f"Файл не найден: {path}")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(
            f"Не удалось прочитать JSON {path.name}: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise ModelLoadError(f"Некорректная структура JSON: {path.name}")

    return data


def load_approved_model() -> LoadedModel:
    # Не разрешаем выбирать неизвестные имена моделей.
    if config.MODEL_NAME not in {"candidate", "baseline"}:
        raise ModelLoadError("Недопустимое имя модели.")

    report = read_json(config.QUALITY_GATE_PATH)
    metrics = read_json(config.METRICS_PATH)
    lineage = read_json(config.LINEAGE_PATH)

    # 1. Проверка решения Quality Gate.
    if report.get("decision") != "PASSED":
        raise ModelLoadError("Quality Gate не разрешил публикацию модели.")

    if report.get("publish_allowed") is not True:
        raise ModelLoadError("Публикация модели запрещена.")

    if report.get("comparison") != ">=":
        raise ModelLoadError("Неизвестное правило сравнения Quality Gate.")

    # 2. Проверка имени модели.
    expected_report_name = f"{config.MODEL_NAME}_v1"

    if report.get("model_name") != expected_report_name:
        raise ModelLoadError("Отчёт Quality Gate относится к другой модели.")

    # 3. Проверка метрики и порога.
    gate_config = metrics.get("quality_gate_config", {})
    model_metrics = metrics.get("models", {}).get(config.MODEL_NAME)

    if not isinstance(model_metrics, dict):
        raise ModelLoadError("Метрики выбранной модели отсутствуют.")

    metric = model_metrics.get("macro_f1")
    threshold = report.get("threshold")

    if report.get("metric_name") != "macro_f1":
        raise ModelLoadError("Quality Gate использует неожиданную метрику.")

    if report.get("metric_path") != "models.candidate.macro_f1":
        raise ModelLoadError("Неожиданный путь к метрике Quality Gate.")

    if not isinstance(metric, (int, float)) or isinstance(metric, bool):
        raise ModelLoadError("Некорректное значение Macro F1.")

    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ModelLoadError("Некорректный порог Quality Gate.")

    if float(threshold) != config.EXPECTED_QUALITY_GATE_THRESHOLD:
        raise ModelLoadError("Порог Quality Gate не соответствует конфигурации API.")

    if gate_config.get("threshold") != threshold:
        raise ModelLoadError("Порог в метриках и отчёте Quality Gate различается.")

    if gate_config.get("metric") != "macro_f1":
        raise ModelLoadError("Конфигурация метрик не соответствует Quality Gate.")

    if report.get("metric_value") != metric:
        raise ModelLoadError("Значение Macro F1 в отчёте и метриках различается.")

    if float(metric) < float(threshold):
        raise ModelLoadError("Модель не достигла порога качества.")

    # 4. Проверка целостности файла метрик.
    actual_metrics_hash = sha256_file(config.METRICS_PATH)

    if report.get("source_sha256") != actual_metrics_hash:
        raise ModelLoadError("SHA-256 файла метрик не совпадает с Quality Gate.")

    # 5. Проверка lineage.
    project = lineage.get("project", {})
    experiment = lineage.get("experiment", {})
    lineage_models = experiment.get("models", {})
    model_info = lineage_models.get(config.MODEL_NAME)

    if not isinstance(model_info, dict):
        raise ModelLoadError("Модель отсутствует в lineage.")

    if project.get("name") != "helpdesk-ticket-classifier":
        raise ModelLoadError("Неизвестный проект в lineage.")

    if project.get("primary_metric") != "macro_f1":
        raise ModelLoadError("Неожиданная основная метрика в lineage.")

    if project.get("quality_gate_threshold") != threshold:
        raise ModelLoadError("Порог lineage не совпадает с Quality Gate.")

    metrics_info = experiment.get("metrics_file", {})

    if metrics_info.get("sha256") != actual_metrics_hash:
        raise ModelLoadError("Lineage содержит другую версию файла метрик.")

    # 6. Проверка файла модели и его SHA-256.
    model_path = config.ROOT_DIR / model_info.get("path", "")

    if model_path.resolve() != config.MODEL_PATH.resolve():
        raise ModelLoadError("Путь к модели не совпадает с lineage.")

    actual_model_hash = sha256_file(model_path)

    if model_info.get("sha256") != actual_model_hash:
        raise ModelLoadError("SHA-256 модели не совпадает с lineage.")

    # 7. Проверка версии scikit-learn.
    expected_sklearn = (
        lineage.get("runtime", {})
        .get("packages", {})
        .get("scikit-learn")
    )

    if not expected_sklearn or expected_sklearn != sklearn.__version__:
        raise ModelLoadError("Версия scikit-learn не совпадает с lineage.")

    # 8. Только после всех проверок загружаем модель.
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise ModelLoadError("Не удалось загрузить модель.") from exc

    if not callable(getattr(model, "predict", None)):
        raise ModelLoadError("Модель не поддерживает predict().")

    if not callable(getattr(model, "predict_proba", None)):
        raise ModelLoadError("Модель не поддерживает predict_proba().")

    classes = [str(value) for value in getattr(model, "classes_", [])]

    expected_classes = metrics.get("classes", [])

    if not classes or classes != expected_classes:
        raise ModelLoadError("Классы модели не совпадают с метаданными.")

    return LoadedModel(
        model=model,
        model_name=config.MODEL_NAME,
        model_version=lineage.get("git", {}).get("commit", "unknown"),
        classes=classes,
        macro_f1=float(metric),
        threshold=float(threshold),
    )
