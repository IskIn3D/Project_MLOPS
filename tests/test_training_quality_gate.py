import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT_DIR / "pipeline" / "train_models.py"
GATE_SCRIPT = ROOT_DIR / "pipeline" / "quality_gate.py"

TRAIN_DATA = ROOT_DIR / "data" / "processed" / "train.csv"
EVAL_DATA = ROOT_DIR / "data" / "eval" / "eval_v1.csv"


def prepare_isolated_project(tmp_path: Path) -> Path:
    #Создаёт минимальную копию проекта для интеграционного теста.

    project_dir = tmp_path / "helpdesk_test"
    pipeline_dir = project_dir / "pipeline"

    pipeline_dir.mkdir(parents=True)
    (project_dir / "data" / "processed").mkdir(parents=True)
    (project_dir / "data" / "eval").mkdir(parents=True)

    shutil.copy2(TRAIN_SCRIPT, pipeline_dir / "train_models.py")
    shutil.copy2(GATE_SCRIPT, pipeline_dir / "quality_gate.py")
    shutil.copy2(TRAIN_DATA, project_dir / "data" / "processed" / "train.csv")
    shutil.copy2(EVAL_DATA, project_dir / "data" / "eval" / "eval_v1.csv")

    return project_dir


def run_python(script: Path, cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )


def test_training_blocks_model_below_threshold(tmp_path: Path) -> None:
    project_dir = prepare_isolated_project(tmp_path)

    result = run_python(
        project_dir / "pipeline" / "train_models.py",
        project_dir,
    )

    assert result.returncode == 0, (
        f"Обучение завершилось с ошибкой.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    metrics_path = (
        project_dir / "artifacts" / "evaluation" / "eval_metrics.json"
    )
    report_path = (
        project_dir / "artifacts" / "quality_gate" / "quality_gate_report.json"
    )

    assert metrics_path.exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Искусственно задаём результат ниже порога в изолированном проекте.
    metrics["models"]["candidate"]["macro_f1"] = 0.60
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    gate_result = run_python(
        project_dir / "pipeline" / "quality_gate.py",
        project_dir,
        "--metrics-file",
        str(metrics_path),
        "--metric-path",
        "models.candidate.macro_f1",
        "--threshold",
        "0.70",
        "--model-name",
        "candidate_v1",
        "--output",
        str(report_path),
    )

    assert gate_result.returncode == 2, (
        f"Ожидалась блокировка Quality Gate.\n"
        f"STDOUT:\n{gate_result.stdout}\n"
        f"STDERR:\n{gate_result.stderr}"
    )

    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["metric_value"] == 0.60
    assert report["decision"] == "BLOCKED"
    assert report["publish_allowed"] is False
    assert report["metric_path"] == "models.candidate.macro_f1"
    

def test_quality_gate_allows_model_above_threshold(tmp_path: Path) -> None:
    project_dir = prepare_isolated_project(tmp_path)

    train_result = run_python(
        project_dir / "pipeline" / "train_models.py",
        project_dir,
    )

    assert train_result.returncode == 0, (
        f"Обучение завершилось с ошибкой.\n"
        f"STDOUT:\n{train_result.stdout}\n"
        f"STDERR:\n{train_result.stderr}"
    )

    metrics_path = (
        project_dir / "artifacts" / "evaluation" / "eval_metrics.json"
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Изменяем метрику только в изолированной копии проекта.
    metrics["models"]["candidate"]["macro_f1"] = 0.80
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    report_path = (
        project_dir / "artifacts" / "quality_gate" / "quality_gate_pass_report.json"
    )

    result = run_python(
        project_dir / "pipeline" / "quality_gate.py",
        project_dir,
        "--metrics-file",
        str(metrics_path),
        "--metric-path",
        "models.candidate.macro_f1",
        "--threshold",
        "0.70",
        "--model-name",
        "integration_test_model",
        "--output",
        str(report_path),
    )

    assert result.returncode == 0, (
        f"Quality Gate завершился с ошибкой.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["metric_value"] == 0.80
    assert report["decision"] == "PASSED"
    assert report["publish_allowed"] is True
