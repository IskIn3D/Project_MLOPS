
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import config


ROOT = config.ROOT_DIR
RELEASES_DIR = ROOT / "artifacts" / "releases"
ACTIVE_RELEASE_PATH = RELEASES_DIR / "active_release.json"


class ReleaseError(Exception):
    """Ошибка управления релизами."""


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise ReleaseError("Файл модели релиза не найден.")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseError(f"Не удалось прочитать {path.name}.") from exc

    if not isinstance(data, dict):
        raise ReleaseError(f"Некорректный JSON: {path.name}")

    return data


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

    os.replace(temporary, path)


def validate_release(release_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", release_id):
        raise ReleaseError("Недопустимый идентификатор релиза.")

    release_dir = RELEASES_DIR / release_id
    manifest = read_json(release_dir / "release_manifest.json")

    if manifest.get("release_id") != release_id:
        raise ReleaseError("Идентификатор релиза не совпадает с манифестом.")

    expected_paths = {
        "model_path": f"artifacts/releases/{release_id}/candidate.joblib",
        "metrics_path": f"artifacts/releases/{release_id}/eval_metrics.json",
        "quality_gate_report_path": (
            f"artifacts/releases/{release_id}/quality_gate_report.json"
        ),
        "lineage_path": (
            f"artifacts/releases/{release_id}/run_manifest.json"
        ),
    }

    if "holdout" in manifest:
        expected_paths["holdout_metrics_path"] = (
            f"artifacts/releases/{release_id}/holdout_metrics.json"
        )

    for key, expected_path in expected_paths.items():
        if manifest.get(key) != expected_path:
            raise ReleaseError(f"Некорректный путь артефакта: {key}.")

    if manifest.get("quality_gate") != "PASSED":
        raise ReleaseError("Релиз не прошёл Quality Gate.")

    threshold = manifest.get("threshold")
    macro_f1 = manifest.get("macro_f1")

    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or float(threshold) != config.EXPECTED_QUALITY_GATE_THRESHOLD
    ):
        raise ReleaseError("Некорректный порог Quality Gate.")

    if (
        not isinstance(macro_f1, (int, float))
        or isinstance(macro_f1, bool)
        or float(macro_f1) < float(threshold)
    ):
        raise ReleaseError("Релиз не достиг требуемого Macro F1.")

    model_path = release_dir / "candidate.joblib"
    metrics_path = release_dir / "eval_metrics.json"
    report_path = release_dir / "quality_gate_report.json"

    if sha256_file(model_path) != manifest.get("model_sha256"):
        raise ReleaseError("SHA-256 модели релиза не совпадает.")

    if sha256_file(metrics_path) != manifest.get("metrics_sha256"):
        raise ReleaseError("SHA-256 метрик релиза не совпадает.")

    if (
        sha256_file(report_path)
        != manifest.get("quality_gate_report_sha256")
    ):
        raise ReleaseError("SHA-256 отчёта Quality Gate не совпадает.")

    lineage_path = release_dir / "run_manifest.json"

    if sha256_file(lineage_path) != manifest.get("lineage_sha256"):
        raise ReleaseError("SHA-256 lineage релиза не совпадает.")

    holdout_info = manifest.get("holdout")

    if holdout_info is not None:
        if not isinstance(holdout_info, dict):
            raise ReleaseError("Некорректная структура holdout в манифесте.")

        holdout_path = release_dir / "holdout_metrics.json"

        if not holdout_path.is_file():
            raise ReleaseError("Holdout-отчёт релиза отсутствует.")

        holdout_hash = sha256_file(holdout_path)

        if holdout_hash != manifest.get("holdout_metrics_sha256"):
            raise ReleaseError("SHA-256 holdout-отчёта не совпадает.")

        if holdout_hash != holdout_info.get("metrics_sha256"):
            raise ReleaseError("SHA-256 holdout в манифесте не совпадает.")

        if holdout_info.get("model_sha256") != manifest.get("model_sha256"):
            raise ReleaseError("Holdout относится к другой версии модели.")

        holdout = read_json(holdout_path)

        if not isinstance(holdout, dict):
            raise ReleaseError("Некорректная структура holdout-отчёта.")

        holdout_leakage = holdout.get("leakage_check")
        holdout_gate = holdout.get("quality_gate")
        holdout_models = holdout.get("models")

        if (
            not isinstance(holdout_leakage, dict)
            or not isinstance(holdout_gate, dict)
            or not isinstance(holdout_models, dict)
            or not isinstance(holdout_models.get("candidate"), dict)
        ):
            raise ReleaseError("В holdout-отчёте отсутствуют обязательные разделы.")

        holdout_model = holdout_models["candidate"]

        if (
            holdout.get("holdout_version") != holdout_info.get("version")
            or holdout.get("holdout_rows") != holdout_info.get("rows")
        ):
            raise ReleaseError("Версия или размер holdout не совпадает с манифестом.")

        if (
            not isinstance(holdout_leakage, dict)
            or holdout_leakage.get("status") != "PASSED"
            or holdout_leakage.get("holdout_train_normalized_text_overlap") != 0
            or holdout_leakage.get("holdout_eval_normalized_text_overlap") != 0
            or holdout_info.get("leakage_check") != "PASSED"
        ):
            raise ReleaseError("Проверка утечки данных в holdout не пройдена.")

        if (
            not isinstance(holdout_gate, dict)
            or holdout_gate.get("status") != "PASSED"
            or holdout_gate.get("metric") != "macro_f1"
            or holdout_gate.get("threshold") != float(threshold)
        ):
            raise ReleaseError("Holdout Quality Gate не пройден.")

        holdout_f1 = holdout_model.get("macro_f1")
        holdout_accuracy = holdout_model.get("accuracy")
        holdout_gate_f1 = holdout_gate.get("candidate_value")

        for value in (holdout_f1, holdout_accuracy, holdout_gate_f1):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ReleaseError("Некорректные метрики holdout.")

        if (
            abs(float(holdout_f1) - float(holdout_gate_f1)) > 1e-9
            or abs(float(holdout_f1) - float(holdout_info.get("macro_f1"))) > 1e-9
            or abs(float(holdout_accuracy) - float(holdout_info.get("accuracy"))) > 1e-9
        ):
            raise ReleaseError("Метрики holdout не совпадают с манифестом.")

        if holdout_model.get("model_sha256") != manifest.get("model_sha256"):
            raise ReleaseError("Holdout рассчитан для другой версии модели.")

        if float(holdout_gate_f1) < float(threshold):
            raise ReleaseError("Holdout не достиг порога качества.")

    lineage = read_json(lineage_path)

    if lineage.get("manifest_version") != "1.0":
        raise ReleaseError("Некорректная версия lineage.")

    if lineage.get("release_id") != release_id:
        raise ReleaseError("Идентификатор lineage не совпадает с релизом.")

    git_info = lineage.get("git")
    runtime_info = lineage.get("runtime")
    artifacts_info = lineage.get("artifacts")

    if not isinstance(git_info, dict) or not git_info.get("commit"):
        raise ReleaseError("В lineage отсутствует Git commit.")

    if (
        not isinstance(runtime_info, dict)
        or not runtime_info.get("python_version")
    ):
        raise ReleaseError("В lineage отсутствует информация о Python.")

    if (
        not isinstance(runtime_info.get("packages"), dict)
        or not runtime_info["packages"].get("scikit-learn")
    ):
        raise ReleaseError("В lineage отсутствует версия scikit-learn.")

    if not isinstance(artifacts_info, dict):
        raise ReleaseError("В lineage отсутствуют сведения об артефактах.")

    if artifacts_info.get("model_sha256") != manifest.get("model_sha256"):
        raise ReleaseError("SHA-256 модели в lineage не совпадает.")

    if artifacts_info.get("metrics_sha256") != manifest.get("metrics_sha256"):
        raise ReleaseError("SHA-256 метрик в lineage не совпадает.")


    metrics = read_json(metrics_path)
    report = read_json(report_path)

    try:
        metrics_f1 = metrics["models"]["candidate"]["macro_f1"]
    except (KeyError, TypeError):
        raise ReleaseError("В метриках отсутствует Macro F1 модели candidate.")

    if (
        not isinstance(metrics_f1, (int, float))
        or isinstance(metrics_f1, bool)
        or float(metrics_f1) != float(macro_f1)
    ):
        raise ReleaseError("Macro F1 в метриках не совпадает с манифестом.")

    if report.get("decision") != "PASSED":
        raise ReleaseError("Отчёт Quality Gate не подтверждает прохождение.")

    if report.get("publish_allowed") is not True:
        raise ReleaseError("Публикация модели запрещена.")

    if report.get("comparison") != ">=":
        raise ReleaseError("Неизвестное правило сравнения Quality Gate.")

    if report.get("source_sha256") != manifest.get("metrics_sha256"):
        raise ReleaseError("Отчёт Quality Gate относится к другим метрикам.")

    report_metric = report.get("metric_value")
    report_threshold = report.get("threshold")

    if (
        not isinstance(report_metric, (int, float))
        or isinstance(report_metric, bool)
        or float(report_metric) != float(macro_f1)
    ):
        raise ReleaseError("Macro F1 в отчёте не совпадает с манифестом.")

    if (
        not isinstance(report_threshold, (int, float))
        or isinstance(report_threshold, bool)
        or float(report_threshold) != float(threshold)
    ):
        raise ReleaseError("Порог в отчёте не совпадает с манифестом.")

    return manifest

def get_active_release() -> str | None:
    if not ACTIVE_RELEASE_PATH.is_file():
        return None

    state = read_json(ACTIVE_RELEASE_PATH)
    return state.get("active_release_id")


def activate_release(release_id: str) -> dict[str, Any]:
    validate_release(release_id)

    previous = get_active_release()

    if previous == release_id:
        return read_json(ACTIVE_RELEASE_PATH)

    state = {
        "active_release_id": release_id,
        "previous_release_id": previous,
    }

    write_json_atomic(ACTIVE_RELEASE_PATH, state)

    return state


def rollback_release() -> dict[str, Any]:
    if not ACTIVE_RELEASE_PATH.is_file():
        raise ReleaseError("Нет активного релиза для отката.")

    state = read_json(ACTIVE_RELEASE_PATH)

    current = state.get("active_release_id")
    previous = state.get("previous_release_id")

    if not previous:
        raise ReleaseError("Нет предыдущего релиза для отката.")

    validate_release(previous)

    new_state = {
        "active_release_id": previous,
        "previous_release_id": current,
    }

    write_json_atomic(ACTIVE_RELEASE_PATH, new_state)

    return new_state


def create_release(
    release_id: str | None = None,
    source_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    source_paths = source_paths or {
        "model": config.MODEL_PATH,
        "metrics": config.METRICS_PATH,
        "quality_gate": config.QUALITY_GATE_PATH,
        "lineage": config.LINEAGE_PATH,
        "holdout": config.HOLDOUT_METRICS_PATH,
    }

    report = read_json(source_paths["quality_gate"])
    metrics = read_json(source_paths["metrics"])
    lineage = read_json(source_paths["lineage"])

    if report.get("decision") != "PASSED":
        raise ReleaseError("Quality Gate не разрешил публикацию.")

    if report.get("publish_allowed") is not True:
        raise ReleaseError("Публикация модели запрещена.")

    if report.get("comparison") != ">=":
        raise ReleaseError("Неизвестное правило сравнения Quality Gate.")

    threshold = report.get("threshold")
    expected_threshold = config.EXPECTED_QUALITY_GATE_THRESHOLD

    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or float(threshold) != expected_threshold
    ):
        raise ReleaseError("Некорректный порог Quality Gate.")

    gate_config = metrics.get("quality_gate_config", {})

    if gate_config.get("threshold") != threshold:
        raise ReleaseError("Порог в метриках и отчёте различается.")

    model_metrics = metrics.get("models", {}).get(config.MODEL_NAME)

    if not isinstance(model_metrics, dict):
        raise ReleaseError("Метрики модели отсутствуют.")

    macro_f1 = model_metrics.get("macro_f1")

    if (
        not isinstance(macro_f1, (int, float))
        or isinstance(macro_f1, bool)
        or float(macro_f1) < float(threshold)
    ):
        raise ReleaseError("Модель не достигла порога качества.")

    if report.get("metric_name") != "macro_f1":
        raise ReleaseError("Quality Gate использует неожиданную метрику.")

    if report.get("metric_value") != macro_f1:
        raise ReleaseError("Macro F1 в отчёте и метриках различается.")

    source_hashes = {
        name: sha256_file(path)
        for name, path in source_paths.items()
    }

    if report.get("source_sha256") != source_hashes["metrics"]:
        raise ReleaseError("SHA-256 метрик не совпадает с Quality Gate.")

    experiment = lineage.get("experiment", {})
    lineage_model = (
        experiment.get("models", {}).get(config.MODEL_NAME, {})
    )

    if lineage_model.get("sha256") != source_hashes["model"]:
        raise ReleaseError("SHA-256 модели не совпадает с lineage.")

    if (
        experiment.get("metrics_file", {}).get("sha256")
        != source_hashes["metrics"]
    ):
        raise ReleaseError("SHA-256 метрик не совпадает с lineage.")

    holdout = read_json(source_paths["holdout"])

    holdout_version = holdout.get("holdout_version")
    holdout_rows = holdout.get("holdout_rows")
    leakage = holdout.get("leakage_check", {})
    holdout_gate = holdout.get("quality_gate", {})
    holdout_model = holdout.get("models", {}).get(config.MODEL_NAME)

    if not isinstance(holdout_version, str) or not holdout_version:
        raise ReleaseError("Некорректная версия holdout.")

    if (
        not isinstance(holdout_rows, int)
        or isinstance(holdout_rows, bool)
        or holdout_rows <= 0
    ):
        raise ReleaseError("Некорректный размер holdout.")

    if (
        not isinstance(leakage, dict)
        or leakage.get("status") != "PASSED"
        or leakage.get("holdout_train_normalized_text_overlap") != 0
        or leakage.get("holdout_eval_normalized_text_overlap") != 0
    ):
        raise ReleaseError("Проверка утечки данных в holdout не пройдена.")

    if (
        not isinstance(holdout_gate, dict)
        or holdout_gate.get("metric") != "macro_f1"
        or holdout_gate.get("status") != "PASSED"
        or holdout_gate.get("threshold") != float(threshold)
    ):
        raise ReleaseError("Holdout Quality Gate не пройден.")

    holdout_macro_f1 = holdout_gate.get("candidate_value")

    if (
        not isinstance(holdout_macro_f1, (int, float))
        or isinstance(holdout_macro_f1, bool)
        or not float(threshold) <= float(holdout_macro_f1) <= 1.0
    ):
        raise ReleaseError("Некорректный Macro F1 на holdout.")

    if not isinstance(holdout_model, dict):
        raise ReleaseError("Метрики модели на holdout отсутствуют.")

    holdout_accuracy = holdout_model.get("accuracy")
    holdout_model_f1 = holdout_model.get("macro_f1")

    if (
        not isinstance(holdout_accuracy, (int, float))
        or isinstance(holdout_accuracy, bool)
        or not 0.0 <= float(holdout_accuracy) <= 1.0
    ):
        raise ReleaseError("Некорректная accuracy на holdout.")

    if (
        not isinstance(holdout_model_f1, (int, float))
        or isinstance(holdout_model_f1, bool)
        or abs(float(holdout_model_f1) - float(holdout_macro_f1)) > 1e-9
    ):
        raise ReleaseError("Macro F1 в holdout-отчёте различается.")

    if holdout_model.get("model_sha256") != source_hashes["model"]:
        raise ReleaseError("Holdout рассчитан для другой версии модели.")

    if report.get("source_sha256") != source_hashes["metrics"]:
        raise ReleaseError("SHA-256 метрик не совпадает с Quality Gate.")

    experiment = lineage.get("experiment", {})
    lineage_model = (
        experiment.get("models", {}).get(config.MODEL_NAME, {})
    )

    if lineage_model.get("sha256") != source_hashes["model"]:
        raise ReleaseError("SHA-256 модели не совпадает с lineage.")

    if (
        experiment.get("metrics_file", {}).get("sha256")
        != source_hashes["metrics"]
    ):
        raise ReleaseError("SHA-256 метрик не совпадает с lineage.")

    if release_id is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        release_id = f"release-{timestamp}-{uuid.uuid4().hex[:8]}"

    if not isinstance(release_id, str) or not re.fullmatch(
        r"[a-zA-Z0-9_-]+", release_id
    ):
        raise ReleaseError("Некорректный идентификатор релиза.")

    release_dir = RELEASES_DIR / release_id

    if release_dir.exists():
        raise ReleaseError("Релиз с таким идентификатором уже существует.")

    try:
        release_dir.mkdir(parents=True, exist_ok=False)

        release_paths = {
            "model": release_dir / "candidate.joblib",
            "metrics": release_dir / "eval_metrics.json",
            "quality_gate": release_dir / "quality_gate_report.json",
            "lineage": release_dir / "run_manifest.json",
            "holdout": release_dir / "holdout_metrics.json",
        }

        for name in ("model", "metrics", "quality_gate", "holdout"):
            shutil.copy2(source_paths[name], release_paths[name])

        release_lineage = json.loads(json.dumps(lineage))
        release_lineage["release_id"] = release_id
        release_lineage["artifacts"] = {
            "model_sha256": source_hashes["model"],
            "metrics_sha256": source_hashes["metrics"],
        }

        write_json_atomic(release_paths["lineage"], release_lineage)

        manifest = {
            "release_id": release_id,
            "status": "EXPERIMENTAL",
            "quality_gate": "PASSED",
            "threshold": float(threshold),
            "macro_f1": float(macro_f1),
            "model_name": config.MODEL_NAME,
            "model_path": f"artifacts/releases/{release_id}/candidate.joblib",
            "metrics_path": f"artifacts/releases/{release_id}/eval_metrics.json",
            "quality_gate_report_path": (
                f"artifacts/releases/{release_id}/quality_gate_report.json"
            ),
            "lineage_path": f"artifacts/releases/{release_id}/run_manifest.json",
            "model_sha256": sha256_file(release_paths["model"]),
            "metrics_sha256": sha256_file(release_paths["metrics"]),
            "quality_gate_report_sha256": sha256_file(
                release_paths["quality_gate"]
            ),
            "lineage_sha256": sha256_file(release_paths["lineage"]),
            "dataset_version": metrics.get("dataset_version"),
            "eval_version": metrics.get("eval_version"),
            "holdout_metrics_path": (
                f"artifacts/releases/{release_id}/holdout_metrics.json"
            ),
            "holdout_metrics_sha256": sha256_file(release_paths["holdout"]),
            "holdout": {
                "version": holdout_version,
                "rows": holdout_rows,
                "macro_f1": float(holdout_macro_f1),
                "accuracy": float(holdout_accuracy),
                "leakage_check": "PASSED",
                "model_sha256": source_hashes["model"],
                "metrics_sha256": sha256_file(release_paths["holdout"]),
            },
            "git_commit": lineage.get("git", {}).get("commit"),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        write_json_atomic(
            release_dir / "release_manifest.json",
            manifest,
        )

        return validate_release(release_id)

    except Exception:
        shutil.rmtree(release_dir, ignore_errors=True)
        raise