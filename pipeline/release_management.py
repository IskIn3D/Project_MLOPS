
from __future__ import annotations

import hashlib
import json
import os
import re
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
