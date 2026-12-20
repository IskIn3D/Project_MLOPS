"""DAG жизненного цикла Helpdesk ML: prepare → evaluate → validate → publish."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.exceptions import AirflowSkipException
from airflow.sdk import dag, get_current_context, task

PROJECT_ROOT = Path("/opt/airflow/project")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.airflow_tasks import evaluate, prepare, publish, validate  # noqa: E402


@dag(
    dag_id="helpdesk_ml_pipeline",
    description="Безопасная подготовка, оценка, проверка и экспериментальная публикация Helpdesk ML",
    schedule=None,
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    default_args={
        "owner": "helpdesk-ml",
        "retries": 1,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["helpdesk", "ml", "lifecycle"],
)
def helpdesk_ml_pipeline():
    @task(task_id="prepare")
    def prepare_task():
        return prepare(get_current_context()["run_id"])

    @task(task_id="evaluate")
    def evaluate_task():
        return evaluate(get_current_context()["run_id"])

    @task(task_id="validate")
    def validate_task(evaluation_result: dict):
        return validate(get_current_context()["run_id"], evaluation_result)

    @task(task_id="publish")
    def publish_task(validation_result: dict):
        if validation_result.get("status") != "PASSED":
            raise AirflowSkipException(
                "Публикация пропущена: Quality Gate вернул BLOCKED."
            )
        return publish(get_current_context()["run_id"], validation_result)

    preparation = prepare_task()
    evaluation = evaluate_task()
    validation = validate_task(evaluation)
    publication = publish_task(validation)
    preparation >> evaluation
    evaluation >> validation >> publication


helpdesk_ml_pipeline()
