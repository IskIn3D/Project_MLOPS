"""Безопасные задачи Airflow для Helpdesk ML pipeline.

Подготовленные train/test/eval-файлы не пересоздаются. Каждый запуск
обучения изолирован в artifacts/airflow/runs/<run_id>/workspace.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "artifacts/airflow/runs"
REPORTS_DIR = ROOT / "artifacts/airflow/reports"
RELEASES_DIR = ROOT / "artifacts/releases"
TRAIN_DATA = ROOT / "data/processed/train.csv"
TEST_DATA = ROOT / "data/processed/test.csv"
EVAL_DATA = ROOT / "data/eval/eval_v1.csv"
EXPECTED_ROWS = {"train": 918, "test": 537, "eval": 15}
THRESHOLD = 0.70
logger = logging.getLogger(__name__)


def _slug(run_id: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run_id).strip("._")
    if not value:
        raise ValueError("Airflow run_id не может быть пустым.")
    return value[:120]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_write_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", suffix=".tmp", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def _normalize(value: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


def prepare(run_id: str) -> dict[str, Any]:
    """Проверяет существующие подготовленные данные, ничего в них не меняя."""
    paths = {"train": TRAIN_DATA, "test": TEST_DATA, "eval": EVAL_DATA}
    frames: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Не найден обязательный файл {name}: {path}")
        frame = pd.read_csv(path)
        frames[name] = frame
        if len(frame) != EXPECTED_ROWS[name]:
            raise ValueError(
                f"Неверное количество строк в {path.name}: {len(frame)}; "
                f"ожидалось {EXPECTED_ROWS[name]}. Повторная подготовка запрещена."
            )
        hashes[name] = _sha256(path)

    required = {
        "train": {"text", "target_category"},
        "test": {"text", "target_category"},
        "eval": {"eval_id", "text", "expected_category"},
    }
    for name, frame in frames.items():
        missing = required[name] - set(frame.columns)
        if missing:
            raise ValueError(f"В {paths[name].name} отсутствуют столбцы: {sorted(missing)}")
        if frame[list(required[name])].isna().any().any():
            raise ValueError(f"В {paths[name].name} найдены пустые обязательные значения.")

    train_texts = {_normalize(value) for value in frames["train"]["text"]}
    test_texts = {_normalize(value) for value in frames["test"]["text"]}
    eval_texts = {_normalize(value) for value in frames["eval"]["text"]}
    if train_texts & test_texts:
        raise ValueError("Обнаружено пересечение train/test по нормализованному тексту.")
    if train_texts & eval_texts:
        raise ValueError("Обнаружено пересечение train/eval по нормализованному тексту.")
    if test_texts & eval_texts:
        raise ValueError("Обнаружено пересечение test/eval по нормализованному тексту.")
    if frames["eval"]["eval_id"].duplicated().any():
        raise ValueError("eval_id в eval_v1.csv должны быть уникальными.")

    run_dir = RUNS_DIR / _slug(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PREPARED",
        "run_id": run_id,
        "row_counts": {name: len(frame) for name, frame in frames.items()},
        "input_sha256": hashes,
        "data_unchanged": True,
    }
    _json_write_atomic(run_dir / "prepare_manifest.json", result)
    logger.info("Проверка подготовленных данных завершена: %s", result)
    return result


def evaluate(run_id: str) -> dict[str, Any]:
    """Обучает модели в изолированной копии, не перезаписывая общие артефакты."""
    run_dir = RUNS_DIR / _slug(run_id)
    prepare_manifest_path = run_dir / "prepare_manifest.json"
    if not prepare_manifest_path.is_file():
        raise RuntimeError("Перед evaluate должна успешно завершиться задача prepare.")
    with prepare_manifest_path.open(encoding="utf-8") as stream:
        prepared = json.load(stream)

    results_dir = run_dir / "results"
    metrics_path = results_dir / "eval_metrics.json"
    model_path = results_dir / "candidate.joblib"
    if metrics_path.is_file() and model_path.is_file():
        with metrics_path.open(encoding="utf-8") as stream:
            cached = json.load(stream)

        if (
            cached.get("input_sha256", {}).get("train.csv")
            == prepared["input_sha256"]["train"]
            and cached.get("input_sha256", {}).get("eval_v1.csv")
            == prepared["input_sha256"]["eval"]
        ):
            _build_run_lineage(
                run_id,
                run_dir,
                metrics_path,
                model_path,
            )
            return _evaluation_result(
                run_id,
                run_dir,
                cached,
                metrics_path,
                model_path,
            )

    workspace = run_dir / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    (workspace / "pipeline").mkdir(parents=True)
    (workspace / "data/processed").mkdir(parents=True)
    (workspace / "data/eval").mkdir(parents=True)
    (workspace / "artifacts/models").mkdir(parents=True)
    (workspace / "artifacts/evaluation").mkdir(parents=True)
    (workspace / "artifacts/quality_gate").mkdir(parents=True)

    for filename in ("train_models.py", "quality_gate.py"):
        shutil.copy2(ROOT / "pipeline" / filename, workspace / "pipeline" / filename)
    shutil.copy2(TRAIN_DATA, workspace / "data/processed/train.csv")
    shutil.copy2(EVAL_DATA, workspace / "data/eval/eval_v1.csv")

    command = [sys.executable, str(workspace / "pipeline/train_models.py")]
    logger.info("Запуск изолированного обучения: %s", command)
    completed = subprocess.run(
        command, cwd=workspace, text=True, encoding="utf-8", errors="replace", check=False
    )
    if completed.returncode not in (0, 2):
        raise RuntimeError(f"Обучение завершилось с кодом {completed.returncode}.")

    generated_metrics = workspace / "artifacts/evaluation/eval_metrics.json"
    generated_model = workspace / "artifacts/models/candidate.joblib"
    if not generated_metrics.is_file() or not generated_model.is_file():
        raise FileNotFoundError("Обучение не создало метрики или candidate.joblib.")
    with generated_metrics.open(encoding="utf-8") as stream:
        metrics = json.load(stream)
    if metrics.get("input_sha256", {}).get("train.csv") != prepared["input_sha256"]["train"]:
        raise RuntimeError("SHA-256 train.csv изменился между prepare и evaluate.")
    if metrics.get("input_sha256", {}).get("eval_v1.csv") != prepared["input_sha256"]["eval"]:
        raise RuntimeError("SHA-256 eval_v1.csv изменился между prepare и evaluate.")

    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(generated_metrics, metrics_path)
    shutil.copy2(generated_model, model_path)
    for filename in ("eval_predictions.csv", "error_analysis.csv"):
        source = workspace / "artifacts/evaluation" / filename
        if source.is_file():
            shutil.copy2(source, results_dir / filename)
    _build_run_lineage(
        run_id,
        run_dir,
        metrics_path,
        model_path,
    )

    return _evaluation_result(
        run_id,
        run_dir,
        metrics,
        metrics_path,
        model_path,
    )


def _build_run_lineage(
    run_id: str,
    run_dir: Path,
    metrics_path: Path,
    model_path: Path,
) -> Path:
    """Создаёт lineage для конкретного запуска Airflow."""

    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Не удалось определить Git commit.") from exc

    try:
        import sklearn
    except ImportError as exc:
        raise RuntimeError("Не удалось определить версию scikit-learn.") from exc

    lineage = {
        "manifest_version": "1.0",
        "release_id": _slug(run_id),
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "commit": git_commit,
        },
        "runtime": {
            "python_version": sys.version.split()[0],
            "packages": {
                "scikit-learn": sklearn.__version__,
            },
        },
        "data": {
            "train_sha256": _sha256(TRAIN_DATA),
            "eval_sha256": _sha256(EVAL_DATA),
        },
        "artifacts": {
            "model_sha256": _sha256(model_path),
            "metrics_sha256": _sha256(metrics_path),
        },
    }

    lineage_path = run_dir / "results" / "run_manifest.json"
    _json_write_atomic(lineage_path, lineage)

    return lineage_path


def _evaluation_result(
    run_id: str, run_dir: Path, metrics: dict[str, Any], metrics_path: Path, model_path: Path
) -> dict[str, Any]:
    candidate = metrics["models"]["candidate"]
    return {
        "status": "EVALUATED",
        "run_id": run_id,
        "macro_f1": float(candidate["macro_f1"]),
        "accuracy": float(candidate["accuracy"]),
        "metrics_path": str(metrics_path.relative_to(ROOT)),
        "model_path": str(model_path.relative_to(ROOT)),
        "metrics_sha256": _sha256(metrics_path),
        "model_sha256": _sha256(model_path),
    }


def validate(run_id: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    if evaluation.get("run_id") != run_id:
        raise ValueError("Результат evaluate относится к другому Airflow run_id.")
    metrics_path = ROOT / evaluation["metrics_path"]
    if not metrics_path.is_file() or _sha256(metrics_path) != evaluation.get("metrics_sha256"):
        raise RuntimeError("Метрики отсутствуют или изменились после evaluate.")
    report_path = REPORTS_DIR / _slug(run_id) / "quality_gate_report.json"
    command = [
        sys.executable, str(ROOT / "pipeline/quality_gate.py"),
        "--metrics-file", str(metrics_path),
        "--metric-path", "models.candidate.macro_f1",
        "--threshold", str(THRESHOLD),
        "--model-name", "candidate_v1",
        "--output", str(report_path),
    ]
    completed = subprocess.run(
        command, cwd=ROOT, text=True, encoding="utf-8", errors="replace", check=False
    )
    if completed.returncode not in (0, 2):
        raise RuntimeError(f"Quality Gate завершился с ошибкой, код {completed.returncode}.")
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    with report_path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    expected = "PASSED" if completed.returncode == 0 else "BLOCKED"
    if report.get("decision") != expected or report.get("source_sha256") != evaluation["metrics_sha256"]:
        raise RuntimeError("Отчёт Quality Gate не соответствует метрикам текущего запуска.")
    validation = {
        "status": expected,
        "run_id": run_id,
        "threshold": THRESHOLD,
        "metric_value": report["metric_value"],
        "metrics_path": evaluation["metrics_path"],
        "metrics_sha256": evaluation["metrics_sha256"],
        "model_path": evaluation["model_path"],
        "model_sha256": evaluation["model_sha256"],
        "report_path": str(report_path.relative_to(ROOT)),
    }
    _json_write_atomic(RUNS_DIR / _slug(run_id) / "validation_manifest.json", validation)
    logger.info("Quality Gate: %s", validation)
    return validation



def publish(run_id: str, validation: dict[str, Any]) -> dict[str, Any]:
    if validation.get("run_id") != run_id or validation.get("status") != "PASSED":
        raise RuntimeError(
            "Публикация запрещена: Quality Gate не пройден или run_id не совпадает."
        )

    model_path = ROOT / validation["model_path"]
    metrics_path = ROOT / validation["metrics_path"]
    report_path = ROOT / validation["report_path"]

    if not model_path.is_file() or _sha256(model_path) != validation.get("model_sha256"):
        raise RuntimeError("Модель отсутствует или изменилась после проверки.")

    if not metrics_path.is_file() or _sha256(metrics_path) != validation.get("metrics_sha256"):
        raise RuntimeError("Метрики отсутствуют или изменились после проверки.")

    if not report_path.is_file():
        raise RuntimeError("Отчёт Quality Gate отсутствует.")

    with report_path.open(encoding="utf-8") as stream:
        report = json.load(stream)

    if (
        report.get("decision") != "PASSED"
        or report.get("source_sha256") != validation["metrics_sha256"]
    ):
        raise RuntimeError("Отчёт Quality Gate не соответствует метрикам релиза.")

    lineage_path = RUNS_DIR / _slug(run_id) / "results" / "run_manifest.json"

    if not lineage_path.is_file():
        raise RuntimeError("Lineage запуска отсутствует.")

    with lineage_path.open(encoding="utf-8") as stream:
        lineage = json.load(stream)

    if (
        lineage.get("manifest_version") != "1.0"
        or lineage.get("run_id") != run_id
        or lineage.get("release_id") != _slug(run_id)
        or not isinstance(lineage.get("git"), dict)
        or not lineage["git"].get("commit")
        or not isinstance(lineage.get("runtime"), dict)
        or not lineage["runtime"].get("python_version")
        or not isinstance(lineage["runtime"].get("packages"), dict)
        or not lineage["runtime"]["packages"].get("scikit-learn")
        or lineage.get("artifacts", {}).get("model_sha256")
        != validation["model_sha256"]
        or lineage.get("artifacts", {}).get("metrics_sha256")
        != validation["metrics_sha256"]
    ):
        raise RuntimeError("Lineage отсутствует, повреждён или не соответствует артефактам.")

    release_id = _slug(run_id)
    release_dir = RELEASES_DIR / release_id
    manifest_path = release_dir / "release_manifest.json"

    expected_paths = {
        "model_path": f"artifacts/releases/{release_id}/candidate.joblib",
        "metrics_path": f"artifacts/releases/{release_id}/eval_metrics.json",
        "quality_gate_report_path": (
            f"artifacts/releases/{release_id}/quality_gate_report.json"
        ),
        "lineage_path": f"artifacts/releases/{release_id}/run_manifest.json",
    }

    source_hashes = {
        "model_sha256": validation["model_sha256"],
        "metrics_sha256": validation["metrics_sha256"],
        "quality_gate_report_sha256": _sha256(report_path),
        "lineage_sha256": _sha256(lineage_path),
    }

    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8") as stream:
            existing = json.load(stream)

        if (
            all(existing.get(key) == value for key, value in expected_paths.items())
            and all(existing.get(key) == value for key, value in source_hashes.items())
        ):
            for key, filename in (
                ("model_sha256", "candidate.joblib"),
                ("metrics_sha256", "eval_metrics.json"),
                ("quality_gate_report_sha256", "quality_gate_report.json"),
                ("lineage_sha256", "run_manifest.json"),
            ):
                artifact = release_dir / filename
                if not artifact.is_file() or _sha256(artifact) != existing[key]:
                    raise RuntimeError(
                        f"Артефакт существующего релиза повреждён: {filename}"
                    )

            return existing

        raise FileExistsError(
            f"Для {release_id} уже существует выпуск с другими контрольными суммами."
        )

    RELEASES_DIR.mkdir(parents=True, exist_ok=True)
    staging = RELEASES_DIR / f".{release_id}.staging"

    if staging.exists():
        shutil.rmtree(staging)

    staging.mkdir()

    try:
        shutil.copy2(model_path, staging / "candidate.joblib")
        shutil.copy2(metrics_path, staging / "eval_metrics.json")
        shutil.copy2(report_path, staging / "quality_gate_report.json")
        shutil.copy2(lineage_path, staging / "run_manifest.json")

        manifest = {
            "release_id": release_id,
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": "candidate",
            **expected_paths,
            **source_hashes,
            "macro_f1": validation["metric_value"],
            "quality_gate": "PASSED",
            "threshold": validation["threshold"],
            "release_status": "VALIDATED_EXPERIMENTAL",
        }

        _json_write_atomic(staging / "release_manifest.json", manifest)
        os.replace(staging, release_dir)

    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    logger.info("Создан экспериментальный выпуск: %s", release_dir)
    return manifest
