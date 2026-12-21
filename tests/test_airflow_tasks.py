from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest

from pipeline import airflow_tasks as tasks


def _write_inputs(root: Path, test_rows: int = 537) -> None:
    (root / "data/processed").mkdir(parents=True)
    (root / "data/eval").mkdir(parents=True)
    pd.DataFrame({"text": [f"train ticket {i}" for i in range(918)], "target_category": ["Software"] * 918}).to_csv(root / "data/processed/train.csv", index=False)
    pd.DataFrame({"text": [f"test ticket {i}" for i in range(test_rows)], "target_category": ["Software"] * test_rows}).to_csv(root / "data/processed/test.csv", index=False)
    pd.DataFrame({"eval_id": [f"eval-{i}" for i in range(15)], "text": [f"eval ticket {i}" for i in range(15)], "expected_category": ["Software"] * 15}).to_csv(root / "data/eval/eval_v1.csv", index=False)


def _configure(monkeypatch, root: Path) -> None:
    monkeypatch.setattr(tasks, "ROOT", root)
    monkeypatch.setattr(tasks, "RUNS_DIR", root / "artifacts/airflow/runs")
    monkeypatch.setattr(tasks, "REPORTS_DIR", root / "artifacts/airflow/reports")
    monkeypatch.setattr(tasks, "RELEASES_DIR", root / "artifacts/releases")
    monkeypatch.setattr(tasks, "TRAIN_DATA", root / "data/processed/train.csv")
    monkeypatch.setattr(tasks, "TEST_DATA", root / "data/processed/test.csv")
    monkeypatch.setattr(tasks, "EVAL_DATA", root / "data/eval/eval_v1.csv")



def _make_publish_validation(
    root: Path,
    run_id: str,
    model_bytes: bytes = b"model-bytes",
) -> dict:
    run_dir = root / "artifacts/airflow/runs" / run_id / "results"
    run_dir.mkdir(parents=True, exist_ok=True)

    model_path = run_dir / "candidate.joblib"
    model_path.write_bytes(model_bytes)

    metrics_path = run_dir / "eval_metrics.json"
    metrics_path.write_text(
        json.dumps({
            "classes": ["Software"],
            "models": {"candidate": {"macro_f1": 0.8}},
        }),
        encoding="utf-8",
    )

    model_hash = tasks._sha256(model_path)
    metrics_hash = tasks._sha256(metrics_path)

    lineage_path = run_dir / "run_manifest.json"
    lineage_path.write_text(
        json.dumps({
            "manifest_version": "1.0",
            "run_id": run_id,
            "release_id": tasks._slug(run_id),
            "git": {
                "commit": "test-commit",
            },
            "runtime": {
                "python_version": "3.14.0",
                "packages": {
                    "scikit-learn": "test-version",
                },
            },
            "artifacts": {
                "model_sha256": model_hash,
                "metrics_sha256": metrics_hash,
            },
        }),
        encoding="utf-8",
    )

    report_path = (
        root / "artifacts/airflow/reports" / run_id
        / "quality_gate_report.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({
            "decision": "PASSED",
            "source_sha256": metrics_hash,
            "metric_value": 0.8,
            "threshold": 0.70,
        }),
        encoding="utf-8",
    )

    return {
        "run_id": run_id,
        "status": "PASSED",
        "model_path": str(model_path.relative_to(root)),
        "model_sha256": model_hash,
        "metrics_path": str(metrics_path.relative_to(root)),
        "metrics_sha256": metrics_hash,
        "report_path": str(report_path.relative_to(root)),
        "metric_value": 0.8,
        "threshold": 0.70,
    }



def test_prepare_checks_inputs_without_modifying_them(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    _write_inputs(tmp_path)
    before = {p: tasks._sha256(p) for p in (tasks.TRAIN_DATA, tasks.TEST_DATA, tasks.EVAL_DATA)}
    result = tasks.prepare("manual__test")
    after = {p: tasks._sha256(p) for p in before}
    assert result["status"] == "PREPARED"
    assert result["row_counts"] == {"train": 918, "test": 537, "eval": 15}
    assert before == after


def test_prepare_rejects_recreated_552_row_test_split(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    _write_inputs(tmp_path, test_rows=552)
    with pytest.raises(ValueError, match="ожидалось 537"):
        tasks.prepare("manual__bad_test")


def test_prepare_rejects_train_eval_overlap(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    _write_inputs(tmp_path)
    train = pd.read_csv(tasks.TRAIN_DATA)
    evaluation = pd.read_csv(tasks.EVAL_DATA)
    evaluation.loc[0, "text"] = train.loc[0, "text"]
    evaluation.to_csv(tasks.EVAL_DATA, index=False)
    with pytest.raises(ValueError, match="train/eval"):
        tasks.prepare("manual__overlap")


def test_publish_blocks_nonpassed_gate(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="Публикация запрещена"):
        tasks.publish("manual__blocked", {"run_id": "manual__blocked", "status": "BLOCKED"})


def test_publish_is_idempotent_for_same_validated_artifacts(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    validation = _make_publish_validation(tmp_path, "run-1")

    first = tasks.publish("run-1", validation)
    second = tasks.publish("run-1", validation)

    assert first == second
    assert (tmp_path / first["model_path"]).is_file()
    assert (tmp_path / first["metrics_path"]).is_file()
    assert (tmp_path / first["quality_gate_report_path"]).is_file()


def test_publish_rejects_changed_model_after_validation(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    validation = _make_publish_validation(tmp_path, "run-2")

    validation["model_sha256"] = "0" * 64

    with pytest.raises(RuntimeError, match="изменилась"):
        tasks.publish("run-2", validation)


def test_evaluate_uses_isolated_workspace_and_preserves_shared_artifacts(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    _write_inputs(tmp_path)
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "pipeline/train_models.py").write_text("# fake trainer", encoding="utf-8")
    (tmp_path / "pipeline/quality_gate.py").write_text("# fake gate", encoding="utf-8")
    shared_model = tmp_path / "artifacts/models/candidate.joblib"
    shared_model.parent.mkdir(parents=True)
    shared_model.write_bytes(b"shared-model-must-not-change")
    shared_metrics = tmp_path / "artifacts/evaluation/eval_metrics.json"
    shared_metrics.parent.mkdir(parents=True)
    shared_metrics.write_text('{"keep": true}', encoding="utf-8")
    shared_model_hash = tasks._sha256(shared_model)
    shared_metrics_hash = tasks._sha256(shared_metrics)

    tasks.prepare("manual__isolated")

    def fake_run(command, cwd, **kwargs):
        if command[:3] == ["git", "rev-parse", "HEAD"]:
            return type(
                "Completed",
                (),
                {"returncode": 0, "stdout": "test-git-commit\n"},
            )()
        workspace = Path(cwd)
        metrics_file = workspace / "artifacts/evaluation/eval_metrics.json"
        model_file = workspace / "artifacts/models/candidate.joblib"
        train_hash = tasks._sha256(workspace / "data/processed/train.csv")
        eval_hash = tasks._sha256(workspace / "data/eval/eval_v1.csv")
        model_file.write_bytes(b"run-specific-candidate")
        metrics_file.write_text(json.dumps({
            "input_sha256": {"train.csv": train_hash, "eval_v1.csv": eval_hash},
            "models": {"candidate": {"macro_f1": 0.6, "accuracy": 0.6}},
        }), encoding="utf-8")
        return type("Completed", (), {"returncode": 2})()

    monkeypatch.setattr(tasks.subprocess, "run", fake_run)
    result = tasks.evaluate("manual__isolated")
    assert result["status"] == "EVALUATED"
    assert result["macro_f1"] == 0.6
    assert tasks._sha256(shared_model) == shared_model_hash
    assert tasks._sha256(shared_metrics) == shared_metrics_hash
    assert (tmp_path / result["model_path"]).read_bytes() == b"run-specific-candidate"

    lineage_path = (
        tasks.RUNS_DIR
        / result["run_id"]
        / "results"
        / "run_manifest.json"
    )
    assert lineage_path.exists()

    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    assert lineage["manifest_version"] == "1.0"
    assert lineage["run_id"] == result["run_id"]
    assert lineage["git"]["commit"] == "test-git-commit"
    assert lineage["artifacts"]["model_sha256"] == result["model_sha256"]
    assert lineage["artifacts"]["metrics_sha256"] == result["metrics_sha256"]


def test_validate_records_blocked_decision_for_run_specific_metrics(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    gate_source = Path(__file__).resolve().parents[1] / "pipeline/quality_gate.py"
    (tmp_path / "pipeline").mkdir()
    shutil.copy2(gate_source, tmp_path / "pipeline/quality_gate.py")
    metrics_path = tmp_path / "artifacts/airflow/runs/run-blocked/results/eval_metrics.json"
    metrics_path.parent.mkdir(parents=True)
    metrics_path.write_text(json.dumps({"models": {"candidate": {"macro_f1": 0.6}}}), encoding="utf-8")
    model_path = metrics_path.parent / "candidate.joblib"
    model_path.write_bytes(b"candidate")
    evaluation = {
        "run_id": "run-blocked",
        "metrics_path": str(metrics_path.relative_to(tmp_path)),
        "metrics_sha256": tasks._sha256(metrics_path),
        "model_path": str(model_path.relative_to(tmp_path)),
        "model_sha256": tasks._sha256(model_path),
    }
    result = tasks.validate("run-blocked", evaluation)
    assert result["status"] == "BLOCKED"
    assert result["metric_value"] == 0.6
    assert (tmp_path / result["report_path"]).is_file()


def test_publish_rejects_corrupted_existing_release(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    validation = _make_publish_validation(tmp_path, "run-3")

    release = tasks.publish("run-3", validation)
    released_model = tmp_path / release["model_path"]
    released_model.write_bytes(b"corrupted-model")

    with pytest.raises(RuntimeError):
        tasks.publish("run-3", validation)


def test_publish_rejects_existing_release_with_different_manifest(
    tmp_path, monkeypatch
):
    _configure(monkeypatch, tmp_path)
    validation = _make_publish_validation(tmp_path, "run-4")

    tasks.publish("run-4", validation)

    manifest_path = (
        tmp_path / "artifacts/releases/run-4/release_manifest.json"
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["metrics_sha256"] = "e" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(FileExistsError):
        tasks.publish("run-4", validation)


def test_publish_cleans_staging_after_failure(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)
    validation = _make_publish_validation(tmp_path, "run-5")

    def fail_write(*args, **kwargs):
        raise OSError("Искусственная ошибка записи")

    monkeypatch.setattr(tasks, "_json_write_atomic", fail_write)

    with pytest.raises(OSError):
        tasks.publish("run-5", validation)

    staging_dirs = list(tasks.RELEASES_DIR.glob("*.staging"))
    assert staging_dirs == []
