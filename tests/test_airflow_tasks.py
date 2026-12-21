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

    monkeypatch.setattr(
        tasks.release_management,
        "RELEASES_DIR",
        root / "artifacts/releases",
    )
    monkeypatch.setattr(
        tasks.release_management,
        "ACTIVE_RELEASE_PATH",
        root / "artifacts/releases/active_release.json",
    )
    monkeypatch.setattr(
        tasks.config,
        "LINEAGE_PATH",
        root / "artifacts/test_run_manifest.json",
    )
    monkeypatch.setattr(
        tasks.config,
        "HOLDOUT_METRICS_PATH",
        root / "artifacts/test_holdout_metrics.json",
    )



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
            "quality_gate_config": {
                "metric": "macro_f1",
                "threshold": 0.70,
            },
            "classes": ["Software"],
            "models": {
                "candidate": {
                    "macro_f1": 0.8,
                    "accuracy": 0.8,
                }
            },
        }),
        encoding="utf-8",
    )

    model_hash = tasks._sha256(model_path)
    metrics_hash = tasks._sha256(metrics_path)

    lineage_data = {
        "manifest_version": "1.0",
        "project": {
            "name": "helpdesk-ticket-classifier",
            "primary_metric": "macro_f1",
            "quality_gate_threshold": 0.70,
        },
        "git": {"commit": "test-commit"},
        "runtime": {
            "python_version": "3.14.0",
            "packages": {"scikit-learn": "test-version"},
        },
        "experiment": {
            "models": {
                "candidate": {"sha256": model_hash},
            },
            "metrics_file": {"sha256": metrics_hash},
        },
    }

    lineage_path = run_dir / "run_manifest.json"
    lineage_path.write_text(
        json.dumps({
            **lineage_data,
            "run_id": run_id,
            "release_id": tasks._slug(run_id),
            "artifacts": {
                "model_sha256": model_hash,
                "metrics_sha256": metrics_hash,
            },
        }),
        encoding="utf-8",
    )

    tasks.config.LINEAGE_PATH.write_text(
        json.dumps(lineage_data),
        encoding="utf-8",
    )

    holdout = {
        "holdout_version": "test-holdout-v1",
        "holdout_rows": 100,
        "leakage_check": {
            "status": "PASSED",
            "holdout_train_normalized_text_overlap": 0,
            "holdout_eval_normalized_text_overlap": 0,
        },
        "quality_gate": {
            "metric": "macro_f1",
            "threshold": 0.70,
            "candidate_value": 0.82,
            "status": "PASSED",
        },
        "models": {
            "candidate": {
                "macro_f1": 0.82,
                "accuracy": 0.84,
                "model_sha256": model_hash,
            }
        },
    }

    tasks.config.HOLDOUT_METRICS_PATH.write_text(
        json.dumps(holdout),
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
            "publish_allowed": True,
            "comparison": ">=",
            "metric_name": "macro_f1",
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


def test_evaluate_reuses_approved_model_and_preserves_shared_artifacts(
    tmp_path, monkeypatch
):
    _configure(monkeypatch, tmp_path)
    _write_inputs(tmp_path)

    artifacts = tmp_path / "artifacts"
    model_path = artifacts / "models/candidate.joblib"
    metrics_path = artifacts / "evaluation/eval_metrics.json"
    holdout_path = (
        artifacts / "holdout_evaluation/holdout_metrics.json"
    )

    model_path.parent.mkdir(parents=True)
    metrics_path.parent.mkdir(parents=True)
    holdout_path.parent.mkdir(parents=True)

    model_path.write_bytes(b"approved-candidate-model")

    train_hash = tasks._sha256(tasks.TRAIN_DATA)
    test_hash = tasks._sha256(tasks.TEST_DATA)
    eval_hash = tasks._sha256(tasks.EVAL_DATA)
    model_hash = tasks._sha256(model_path)

    metrics = {
        "input_sha256": {
            "train.csv": train_hash,
            "eval_v1.csv": eval_hash,
        },
        "models": {
            "candidate": {
                "macro_f1": 0.739048,
                "accuracy": 0.733333,
            }
        },
    }
    metrics_path.write_text(
        json.dumps(metrics),
        encoding="utf-8",
    )

    holdout = {
        "input_sha256": {
            "train.csv": train_hash,
            "test.csv": test_hash,
            "eval_v1.csv": eval_hash,
        },
        "leakage_check": {"status": "PASSED"},
        "quality_gate": {
            "metric": "macro_f1",
            "threshold": 0.70,
            "status": "PASSED",
        },
        "models": {
            "candidate": {
                "model_sha256": model_hash,
            }
        },
    }
    holdout_path.write_text(
        json.dumps(holdout),
        encoding="utf-8",
    )

    original_model_hash = tasks._sha256(model_path)
    original_metrics_hash = tasks._sha256(metrics_path)

    tasks.prepare("manual__approved")

    def fake_run(command, cwd, **kwargs):
        assert command[:3] == ["git", "rev-parse", "HEAD"]
        return type(
            "Completed",
            (),
            {"returncode": 0, "stdout": "test-git-commit\n"},
        )()

    monkeypatch.setattr(tasks.subprocess, "run", fake_run)

    result = tasks.evaluate("manual__approved")

    assert result["status"] == "EVALUATED"
    assert result["macro_f1"] == 0.739048
    assert result["accuracy"] == 0.733333

    copied_model = tmp_path / result["model_path"]
    copied_metrics = tmp_path / result["metrics_path"]

    assert copied_model.read_bytes() == b"approved-candidate-model"
    assert json.loads(copied_metrics.read_text(encoding="utf-8")) == metrics

    assert tasks._sha256(model_path) == original_model_hash
    assert tasks._sha256(metrics_path) == original_metrics_hash

    lineage_path = (
        tasks.RUNS_DIR
        / result["run_id"]
        / "results"
        / "run_manifest.json"
    )
    assert lineage_path.is_file()

    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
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


def test_validate_rejects_changed_model_after_evaluate(tmp_path, monkeypatch):
    _configure(monkeypatch, tmp_path)

    metrics_path = (
        tmp_path / "artifacts/airflow/runs/run-changed/results/eval_metrics.json"
    )
    metrics_path.parent.mkdir(parents=True)
    metrics_path.write_text(
        json.dumps({"models": {"candidate": {"macro_f1": 0.75}}}),
        encoding="utf-8",
    )

    model_path = metrics_path.parent / "candidate.joblib"
    model_path.write_bytes(b"original-model")

    evaluation = {
        "run_id": "run-changed",
        "metrics_path": str(metrics_path.relative_to(tmp_path)),
        "metrics_sha256": tasks._sha256(metrics_path),
        "model_path": str(model_path.relative_to(tmp_path)),
        "model_sha256": tasks._sha256(model_path),
    }

    model_path.write_bytes(b"changed-model")

    with pytest.raises(RuntimeError, match="Модель отсутствует или изменилась"):
        tasks.validate("run-changed", evaluation)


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

    with pytest.raises(RuntimeError, match="повреждён"):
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



def test_evaluate_rejects_model_not_matching_holdout(
    tmp_path, monkeypatch
):
    _configure(monkeypatch, tmp_path)
    _write_inputs(tmp_path)

    artifacts = tmp_path / "artifacts"
    model_path = artifacts / "models/candidate.joblib"
    metrics_path = artifacts / "evaluation/eval_metrics.json"
    holdout_path = (
        artifacts / "holdout_evaluation/holdout_metrics.json"
    )

    model_path.parent.mkdir(parents=True)
    metrics_path.parent.mkdir(parents=True)
    holdout_path.parent.mkdir(parents=True)

    model_path.write_bytes(b"changed-model")

    train_hash = tasks._sha256(tasks.TRAIN_DATA)
    test_hash = tasks._sha256(tasks.TEST_DATA)
    eval_hash = tasks._sha256(tasks.EVAL_DATA)

    metrics_path.write_text(
        json.dumps({
            "input_sha256": {
                "train.csv": train_hash,
                "eval_v1.csv": eval_hash,
            },
            "models": {
                "candidate": {
                    "macro_f1": 0.739048,
                    "accuracy": 0.733333,
                }
            },
        }),
        encoding="utf-8",
    )

    holdout_path.write_text(
        json.dumps({
            "input_sha256": {
                "train.csv": train_hash,
                "test.csv": test_hash,
                "eval_v1.csv": eval_hash,
            },
            "leakage_check": {"status": "PASSED"},
            "quality_gate": {
                "metric": "macro_f1",
                "threshold": 0.70,
                "status": "PASSED",
            },
            "models": {
                "candidate": {
                    "model_sha256": "0" * 64,
                }
            },
        }),
        encoding="utf-8",
    )

    tasks.prepare("manual__changed_model")

    with pytest.raises(RuntimeError, match="SHA-256 модели"):
        tasks.evaluate("manual__changed_model")
