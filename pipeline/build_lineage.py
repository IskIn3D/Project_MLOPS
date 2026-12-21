
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUT = ROOT_DIR / "artifacts" / "lineage" / "run_manifest.json"
METRICS_PATH = ROOT_DIR / "artifacts" / "evaluation" / "eval_metrics.json"

DATA_FILES = {
    "train": ROOT_DIR / "data" / "processed" / "train.csv",
    "eval": ROOT_DIR / "data" / "eval" / "eval_v1.csv",
}

MODEL_FILES = {
    "baseline": ROOT_DIR / "artifacts" / "models" / "baseline.joblib",
    "candidate": ROOT_DIR / "artifacts" / "models" / "candidate.joblib",
}

PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "pytest",
    "mlflow",
    "apache-airflow",
]


class LineageError(Exception):
    """Ошибка формирования манифеста."""


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LineageError(f"Не удалось прочитать JSON {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise LineageError(f"Ожидался JSON-объект: {path}")

    return data


def run_git(*args: str, required: bool = True) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        if required:
            raise LineageError(f"Не удалось запустить Git: {exc}") from exc
        return None

    if result.returncode != 0:
        if required:
            message = result.stderr.strip() or "неизвестная ошибка Git"
            raise LineageError(f"Команда git {' '.join(args)} завершилась ошибкой: {message}")
        return None

    return result.stdout.strip()


def get_package_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}

    for package in PACKAGES:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None

    return result


def describe_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise LineageError(f"Не найден обязательный файл: {path}")

    return {
        "path": path.relative_to(ROOT_DIR).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path),
    }


def extract_model_parameters(
    metrics: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    model_info = metrics.get("models", {}).get(model_name, {})

    if not isinstance(model_info, dict):
        return {}

    for key in ("parameters", "params", "hyperparameters"):
        value = model_info.get(key)
        if isinstance(value, dict):
            return value

    return {}


def build_manifest() -> dict[str, Any]:
    metrics = read_json(METRICS_PATH)

    git_commit = run_git("rev-parse", "HEAD")
    git_branch = run_git("branch", "--show-current", required=False)
    git_tag = run_git("describe", "--tags", "--exact-match", required=False)
    git_status = run_git("status", "--porcelain")

    data = {
        name: describe_file(path)
        for name, path in DATA_FILES.items()
    }

    models = {
        name: {
            **describe_file(path),
            "parameters": extract_model_parameters(metrics, name),
        }
        for name, path in MODEL_FILES.items()
    }

    return {
        "manifest_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "name": "helpdesk-ticket-classifier",
            "task": "multiclass_text_classification",
            "primary_metric": "macro_f1",
            "quality_gate_threshold": 0.70,
        },
        "git": {
            "commit": git_commit,
            "branch": git_branch,
            "tag": git_tag,
            "working_tree_clean": not bool(git_status),
            "status_porcelain": git_status,
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "packages": get_package_versions(),
        },
        "experiment": {
            "training_command": "python pipeline/train_models.py",
            "seed": 17,
            "dataset_version": metrics.get("dataset_version", "unknown"),
            "eval_version": metrics.get("eval_version", "unknown"),
            "metrics_file": describe_file(METRICS_PATH),
            "models": models,
            "evaluation_metrics": metrics.get("models", {}),
            "quality_gate": {
                **metrics.get("quality_gate_config", {}),
                "threshold": 0.70,
            }
        },
        "data": data,
        "limitations": [
            (
                "eval_v1 содержит 15 примеров и используется как небольшой "
                "проверочный бенчмарк, а не как достаточная независимая "
                "оценка качества для окончательного выпуска."
            ),
            (
                "Манифест фиксирует состояние файлов и окружения на момент "
                "создания, но сам по себе не гарантирует побитовую "
                "воспроизводимость обучения."
            ),
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Формирование манифеста Model Lineage."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Путь сохранения манифеста.",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Разрешить перезапись существующего манифеста.",
    )
    args = parser.parse_args()

    output_path = args.output
    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path

    if output_path.exists() and not args.allow_overwrite:
        print(
            "Ошибка: манифест уже существует. "
            "Для осознанной перезаписи используйте --allow-overwrite.",
            file=sys.stderr,
        )
        return 1

    try:
        manifest = build_manifest()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=4) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(output_path)

    except (LineageError, OSError) as exc:
        print(f"Ошибка формирования Model Lineage: {exc}", file=sys.stderr)
        return 1

    print("МАНИФЕСТ MODEL LINEAGE СОЗДАН")
    print(f"Файл: {output_path}")
    print(f"Git commit: {manifest['git']['commit']}")
    print(f"Git tag: {manifest['git']['tag'] or 'не установлен'}")
    print(
        "Рабочее дерево чистое: "
        f"{manifest['git']['working_tree_clean']}"
    )
    print(f"SHA-256 train: {manifest['data']['train']['sha256']}")
    print(f"SHA-256 eval: {manifest['data']['eval']['sha256']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
