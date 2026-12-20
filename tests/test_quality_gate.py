import json
import subprocess
import sys, os
from pathlib import Path

import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT_DIR / "pipeline" / "quality_gate.py"

EXIT_PASSED = 0
EXIT_ERROR = 1
EXIT_BLOCKED = 2



def run_quality_gate(
    metrics_file: Path,
    output_file: Path,
    metric_path: str = "models.candidate.macro_f1",
    threshold: float = 0.75,
) -> subprocess.CompletedProcess:
    """Запускает Quality Gate как отдельный процесс."""

    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--metrics-file",
        str(metrics_file),
        "--metric-path",
        metric_path,
        "--threshold",
        str(threshold),
        "--model-name",
        "test_model",
        "--output",
        str(output_file),
    ]

    # Обеспечиваем UTF-8 для дочернего Python-процесса в Windows. УРА ПОЧИНИЛ
    process_env = os.environ.copy()
    process_env["PYTHONIOENCODING"] = "utf-8"
    process_env["PYTHONUTF8"] = "1"

    return subprocess.run(
        command,
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=process_env,
        check=False,
    )


def create_metrics_file(
    directory: Path,
    value: float,
) -> Path:
    file_path = directory / "metrics.json"

    data = {
        "models": {
            "candidate": {
                "macro_f1": value
            }
        }
    }

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, allow_nan=True)

    return file_path


def test_quality_gate_passed(tmp_path):
    metrics_file = create_metrics_file(tmp_path, 0.80)
    output_file = tmp_path / "report.json"

    result = run_quality_gate(metrics_file, output_file)

    assert result.returncode == EXIT_PASSED
    assert output_file.exists()

    report = json.loads(output_file.read_text(encoding="utf-8"))

    assert report["decision"] == "PASSED"
    assert report["publish_allowed"] is True
    assert report["metric_value"] == 0.80


def test_quality_gate_blocked(tmp_path):
    metrics_file = create_metrics_file(tmp_path, 0.60)
    output_file = tmp_path / "report.json"

    result = run_quality_gate(metrics_file, output_file)

    assert result.returncode == EXIT_BLOCKED
    assert output_file.exists()

    report = json.loads(output_file.read_text(encoding="utf-8"))

    assert report["decision"] == "BLOCKED"
    assert report["publish_allowed"] is False
    assert report["metric_value"] == 0.60


def test_quality_gate_boundary_value(tmp_path):
    metrics_file = create_metrics_file(tmp_path, 0.75)
    output_file = tmp_path / "report.json"

    result = run_quality_gate(metrics_file, output_file)

    assert result.returncode == EXIT_PASSED

    report = json.loads(output_file.read_text(encoding="utf-8"))

    assert report["metric_value"] == 0.75
    assert report["decision"] == "PASSED"


def test_quality_gate_missing_metric(tmp_path):
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(
        '{"models": {"candidate": {}}}',
        encoding="utf-8",
    )

    output_file = tmp_path / "report.json"

    result = run_quality_gate(metrics_file, output_file)

    assert result.returncode == EXIT_ERROR
    assert not output_file.exists()
    assert "Метрика не найдена" in result.stderr


def test_quality_gate_invalid_json(tmp_path):
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(
        '{"models": invalid json}',
        encoding="utf-8",
    )

    output_file = tmp_path / "report.json"

    result = run_quality_gate(metrics_file, output_file)

    assert result.returncode == EXIT_ERROR
    assert not output_file.exists()
    assert "Некорректный JSON" in result.stderr


@pytest.mark.parametrize(
    "value",
    [
        True,
        "0.80",
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.01,
        1.01,
    ],
)
def test_quality_gate_invalid_metric_value(tmp_path, value):
    metrics_file = create_metrics_file(tmp_path, value)
    output_file = tmp_path / "report.json"

    result = run_quality_gate(metrics_file, output_file)

    assert result.returncode == EXIT_ERROR
    assert not output_file.exists()


def test_quality_gate_missing_file(tmp_path):
    metrics_file = tmp_path / "missing.json"
    output_file = tmp_path / "report.json"

    result = run_quality_gate(metrics_file, output_file)

    assert result.returncode == EXIT_ERROR
    assert not output_file.exists()
    assert "Файл с метриками не найден" in result.stderr


@pytest.mark.parametrize(
    "threshold",
    [
        -0.01,
        1.01,
    ],
)
def test_quality_gate_invalid_threshold(tmp_path, threshold):
    metrics_file = create_metrics_file(tmp_path, 0.80)
    output_file = tmp_path / "report.json"

    result = run_quality_gate(
        metrics_file,
        output_file,
        threshold=threshold,
    )

    assert result.returncode == EXIT_ERROR
    assert not output_file.exists()


def test_quality_gate_does_not_overwrite_metrics(tmp_path):
    metrics_file = create_metrics_file(tmp_path, 0.80)
    original_content = metrics_file.read_text(encoding="utf-8")

    result = run_quality_gate(
        metrics_file,
        metrics_file,
    )

    assert result.returncode == EXIT_ERROR
    assert metrics_file.read_text(encoding="utf-8") == original_content
