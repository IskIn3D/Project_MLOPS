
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


def _release_file(root: Path, relative_path: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ModelLoadError("В манифесте релиза отсутствует путь к файлу.")

    path = (root / relative_path).resolve()

    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ModelLoadError(
            "Путь к артефакту выходит за пределы проекта."
        ) from exc

    return path


def load_approved_model() -> LoadedModel:
    # API загружает только кандидатную модель из активного релиза.
    if config.MODEL_NAME != "candidate":
        raise ModelLoadError(
            "API разрешено загружать только модель candidate."
        )

    # Получаем и проверяем активный релиз.
    try:
        from pipeline.release_management import (
            ReleaseError,
            get_active_release,
            validate_release,
        )

        release_id = get_active_release()

        if not release_id:
            raise ModelLoadError("Активный релиз не настроен.")

        manifest = validate_release(release_id)

    except ModelLoadError:
        raise
    except ReleaseError as exc:
        raise ModelLoadError(
            f"Проверка активного релиза не пройдена: {exc}"
        ) from exc
    except Exception as exc:
        raise ModelLoadError(
            "Не удалось получить или проверить активный релиз."
        ) from exc

    if manifest.get("release_id") != release_id:
        raise ModelLoadError("Идентификатор релиза не совпадает с манифестом.")

    if manifest.get("model_name") != "candidate":
        raise ModelLoadError("Релиз содержит неожиданную модель.")

    # Все артефакты загружаются из каталога одного релиза.
    model_path = _release_file(
        config.ROOT_DIR,
        manifest.get("model_path"),
    )
    metrics_path = _release_file(
        config.ROOT_DIR,
        manifest.get("metrics_path"),
    )
    report_path = _release_file(
        config.ROOT_DIR,
        manifest.get("quality_gate_report_path"),
    )
    lineage_path = _release_file(
        config.ROOT_DIR,
        manifest.get("lineage_path"),
    )

    report = read_json(report_path)
    metrics = read_json(metrics_path)
    lineage = read_json(lineage_path)

    # 1. Проверка решения Quality Gate.
    if report.get("decision") != "PASSED":
        raise ModelLoadError("Quality Gate не разрешил публикацию модели.")

    if report.get("publish_allowed") is not True:
        raise ModelLoadError("Публикация модели запрещена.")

    if report.get("comparison") != ">=":
        raise ModelLoadError("Неизвестное правило сравнения Quality Gate.")

    if report.get("model_name") != "candidate_v1":
        raise ModelLoadError("Отчёт Quality Gate относится к другой модели.")

    # 2. Проверка метрики и порога.
    gate_config = metrics.get("quality_gate_config", {})
    model_metrics = metrics.get("models", {}).get("candidate")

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

    if manifest.get("threshold") != threshold:
        raise ModelLoadError("Порог манифеста релиза не совпадает с Quality Gate.")

    if manifest.get("macro_f1") != metric:
        raise ModelLoadError("Macro F1 манифеста релиза не совпадает с метриками.")

    # 3. Проверка целостности файла метрик.
    actual_metrics_hash = sha256_file(metrics_path)

    if report.get("source_sha256") != actual_metrics_hash:
        raise ModelLoadError("SHA-256 файла метрик не совпадает с Quality Gate.")

    # 4. Проверка lineage.
    project = lineage.get("project", {})
    experiment = lineage.get("experiment", {})
    lineage_models = experiment.get("models", {})
    model_info = lineage_models.get("candidate")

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

    # 5. Проверка SHA-256 модели.
    actual_model_hash = sha256_file(model_path)

    if manifest.get("model_sha256") != actual_model_hash:
        raise ModelLoadError("SHA-256 модели не совпадает с манифестом релиза.")

    if model_info.get("sha256") != actual_model_hash:
        raise ModelLoadError("SHA-256 модели не совпадает с lineage.")

    # 6. Проверка версии scikit-learn.
    expected_sklearn = (
        lineage.get("runtime", {})
        .get("packages", {})
        .get("scikit-learn")
    )

    if not expected_sklearn or expected_sklearn != sklearn.__version__:
        raise ModelLoadError("Версия scikit-learn не совпадает с lineage.")

    # 7. Загружаем модель только после всех проверок.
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
        model_name="candidate",
        model_version=release_id,
        classes=classes,
        macro_f1=float(metric),
        threshold=float(threshold),
    )
