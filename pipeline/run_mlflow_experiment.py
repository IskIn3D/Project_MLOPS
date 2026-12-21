from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]

METRICS_PATH = ROOT / "artifacts/evaluation/eval_metrics.json"
MANIFEST_PATH = ROOT / "artifacts/lineage/run_manifest.json"
MODEL_DIR = ROOT / "artifacts/models"
EVALUATION_DIR = ROOT / "artifacts/evaluation"
GATE_REPORT_PATH = ROOT / "artifacts/quality_gate/quality_gate_report.json"

DATABASE_PATH = ROOT / "mlflow.db"
EXPERIMENT_NAME = "helpdesk_ticket_classification"

MODEL_CONFIG = {
    "baseline": {
        "file": "baseline.joblib",
        "registered_name": "helpdesk_baseline",
    },
    "candidate": {
        "file": "candidate.joblib",
        "registered_name": "helpdesk_candidate",
    },
}

ARTIFACT_FILES = [
    EVALUATION_DIR / "eval_metrics.json",
    EVALUATION_DIR / "eval_predictions.csv",
    EVALUATION_DIR / "error_analysis.csv",
    EVALUATION_DIR / "REPORT.md",
    MANIFEST_PATH,
    GATE_REPORT_PATH,
]


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def calculate_sha256(path: Path) -> str:
    """Вычисляет SHA-256 файла."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Читает JSON-файл."""
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def flatten_parameters(
    parameters: dict[str, Any],
    prefix: str = "",
) -> dict[str, str]:
    result = {}

    for key, value in parameters.items():
        full_key = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            result.update(flatten_parameters(value, full_key))
        elif isinstance(value, (list, tuple)):
            result[full_key] = json.dumps(
                value,
                ensure_ascii=False,
            )
        elif value is None:
            result[full_key] = "null"
        else:
            result[full_key] = str(value)

    return result


def configure_mlflow() -> MlflowClient:
    tracking_uri = f"sqlite:///{DATABASE_PATH.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    logger.info("Tracking URI: %s", mlflow.get_tracking_uri())
    logger.info("Experiment: %s (ID: %s)", experiment.name, experiment.experiment_id)

    return MlflowClient()


def find_existing_run(
    client: MlflowClient,
    experiment_id: str,
    model_role: str,
    metrics_sha256: str,
):
    filter_string = (
        f"tags.model_role = '{model_role}' "
        f"and tags.source_metrics_sha256 = '{metrics_sha256}'"
    )

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filter_string,
        max_results=1,
    )

    return runs[0] if runs else None


def log_model_run(
    client: MlflowClient,
    experiment_id: str,
    model_role: str,
    model_data: dict[str, Any],
    metrics_sha256: str,
    manifest: dict[str, Any],
    threshold: float,
    force: bool = False,
) -> dict[str, str]:
    config = MODEL_CONFIG[model_role]
    model_path = MODEL_DIR / config["file"]

    if not model_path.is_file():
        raise FileNotFoundError(f"Модель не найдена: {model_path}")

    existing_run = find_existing_run(
        client,
        experiment_id,
        model_role,
        metrics_sha256,
    )

    if existing_run and not force:
        logger.info(
            "Run для %s уже существует: %s. Пропускаем.",
            model_role,
            existing_run.info.run_id,
        )
        return {
            "status": "SKIPPED",
            "run_id": existing_run.info.run_id,
            "registered_model": config["registered_name"],
        }

    model = joblib.load(model_path)

    macro_f1 = float(model_data["macro_f1"])
    accuracy = float(model_data["accuracy"])

    gate_passed = macro_f1 >= threshold

    git_commit = manifest.get("git", {}).get("commit", "unknown")

    tags = {
        "model_role": model_role,
        "model_type": model_data["parameters"]["classifier"],
        "model_architecture": model_data["parameters"].get(
            "architecture",
            "tfidf_baseline",
        ),
        "dataset_version": "cleaned_v1",
        "eval_version": "eval_v1",
        "git_commit": str(git_commit),
        "seed": "17",
        "quality_gate": "PASSED" if gate_passed else "BLOCKED",
        "release_status": "EXPERIMENTAL",
        "source_metrics_sha256": metrics_sha256,
        "registered_model_name": config["registered_name"],
    }

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=model_role,
        tags=tags,
    ) as run:

        params = flatten_parameters(model_data["parameters"])

        params.update({
            "dataset_version": "cleaned_v1",
            "eval_version": "eval_v1",
            "seed": "17",
            "train_rows": "918",
            "eval_rows": str(model_data["total"]),
            "quality_gate_threshold": str(threshold),
        })

        mlflow.log_params(params)

        mlflow.log_metrics({
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "correct": float(model_data["correct"]),
            "errors": float(
                model_data["total"] - model_data["correct"]
            ),
            "total": float(model_data["total"]),
            "quality_gate_threshold": threshold,
            "quality_gate_passed": float(gate_passed),
        })

        mlflow.set_tags({
            "python_version": manifest.get(
                "environment", {}
            ).get("python_version", "unknown"),
            "scikit_learn_version": manifest.get(
                "environment", {}
            ).get("packages", {}).get("scikit-learn", "unknown"),
            "git_branch": manifest.get(
                "git", {}
            ).get("branch", "unknown"),
        })

        for artifact_path in ARTIFACT_FILES:
            if artifact_path.is_file():
                mlflow.log_artifact(
                    str(artifact_path),
                    artifact_path="evaluation",
                )

        mlflow.log_artifact(
            str(model_path),
            artifact_path="original_model",
        )

        input_example = np.array(
            ["Example helpdesk support ticket"],
            dtype=object,
        )

        output_example = model.predict(input_example)

        signature = infer_signature(
            input_example,
            output_example,
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=config["registered_name"],
            serialization_format="cloudpickle",
            signature=signature,
        )

        logger.info(
            "Модель %s зарегистрирована. Run ID: %s",
            model_role,
            run.info.run_id,
        )

        return {
            "status": "CREATED",
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "registered_model": config["registered_name"],
            "macro_f1": str(macro_f1),
            "quality_gate": "PASSED" if gate_passed else "BLOCKED",
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Логирование Helpdesk-моделей в MLflow."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Создать новые Runs и версии моделей, даже если они уже существуют.",
    )
    args = parser.parse_args()

    try:
        metrics = read_json(METRICS_PATH)
        manifest = read_json(MANIFEST_PATH)

        metrics_sha256 = calculate_sha256(METRICS_PATH)

        threshold = float(
            metrics["quality_gate_config"]["threshold"]
        )

        client = configure_mlflow()

        experiment = client.get_experiment_by_name(
            EXPERIMENT_NAME
        )

        if experiment is None:
            raise RuntimeError("Не удалось создать MLflow experiment.")

        results = {}

        for model_role in ("baseline", "candidate"):
            logger.info("Обработка модели: %s", model_role)

            results[model_role] = log_model_run(
                client=client,
                experiment_id=experiment.experiment_id,
                model_role=model_role,
                model_data=metrics["models"][model_role],
                metrics_sha256=metrics_sha256,
                manifest=manifest,
                threshold=threshold,
                force=args.force,
            )

        output_path = ROOT / "artifacts/mlflow"
        output_path.mkdir(parents=True, exist_ok=True)

        report_path = output_path / "mlflow_runs.json"

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "experiment_name": EXPERIMENT_NAME,
                    "tracking_uri": mlflow.get_tracking_uri(),
                    "metrics_sha256": metrics_sha256,
                    "quality_gate_threshold": threshold,
                    "results": results,
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

        logger.info("Отчёт сохранён: %s", report_path)

        print("\nРезультаты MLflow:")
        print(json.dumps(results, ensure_ascii=False, indent=2))

        return 0

    except Exception:
        logger.exception("Ошибка выполнения MLflow experiment.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

#Тяжелооо =(