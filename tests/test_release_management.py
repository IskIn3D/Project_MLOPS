import hashlib
import json

import pytest

from pipeline import release_management as releases


@pytest.fixture
def release_environment(tmp_path, monkeypatch):
    release_dir = tmp_path / "artifacts" / "releases"
    active_path = release_dir / "active_release.json"

    monkeypatch.setattr(releases, "RELEASES_DIR", release_dir)
    monkeypatch.setattr(releases, "ACTIVE_RELEASE_PATH", active_path)

    def create_release(release_id, macro_f1=0.80):
        directory = release_dir / release_id
        directory.mkdir(parents=True)

        model = directory / "candidate.joblib"
        model.write_bytes(f"model-{release_id}".encode())

        metrics = directory / "eval_metrics.json"
        metrics.write_text(
            json.dumps({
                "models": {
                    "candidate": {
                        "macro_f1": macro_f1,
                    }
                }
            }),
            encoding="utf-8",
        )

        metrics_sha256 = hashlib.sha256(
            metrics.read_bytes()
        ).hexdigest()

        report = directory / "quality_gate_report.json"
        report.write_text(
            json.dumps({
                "decision": "PASSED",
                "publish_allowed": True,
                "comparison": ">=",
                "source_sha256": metrics_sha256,
                "metric_value": macro_f1,
                "threshold": 0.70,
            }),
            encoding="utf-8",
        )

        lineage = directory / "run_manifest.json"
        lineage.write_text(
            json.dumps({
                "manifest_version": "1.0",
                "release_id": release_id,
                "git": {"commit": "test-commit"},
                "runtime": {
                    "python_version": "test",
                    "packages": {"scikit-learn": "test"},
                },
                "artifacts": {
                    "model_sha256": hashlib.sha256(
                        model.read_bytes()
                    ).hexdigest(),
                    "metrics_sha256": metrics_sha256,
                },
            }),
            encoding="utf-8",
        )

        manifest = {
            "release_id": release_id,
            "model_path": (
                f"artifacts/releases/{release_id}/candidate.joblib"
            ),
            "metrics_path": (
                f"artifacts/releases/{release_id}/eval_metrics.json"
            ),
            "quality_gate_report_path": (
                f"artifacts/releases/{release_id}/quality_gate_report.json"
            ),
            "model_sha256": hashlib.sha256(
                model.read_bytes()
            ).hexdigest(),
            "metrics_sha256": metrics_sha256,
            "quality_gate_report_sha256": hashlib.sha256(
                report.read_bytes()
            ).hexdigest(),
            "quality_gate": "PASSED",
            "threshold": 0.70,
            "macro_f1": macro_f1,
            "lineage_path": (
                f"artifacts/releases/{release_id}/run_manifest.json"
            ),
            "lineage_sha256": hashlib.sha256(
                lineage.read_bytes()
            ).hexdigest(),
        }

        (directory / "release_manifest.json").write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )

    return create_release


@pytest.fixture
def source_artifacts(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    source_dir.mkdir()

    model_path = source_dir / "candidate.joblib"
    model_path.write_bytes(b"test-model")

    metrics_path = source_dir / "eval_metrics.json"
    metrics_path.write_text(
        json.dumps({
            "quality_gate_config": {
                "threshold": 0.70,
                "metric": "macro_f1",
            },
            "models": {
                "candidate": {
                    "macro_f1": 0.80,
                }
            },
            "dataset_version": "test_dataset",
            "eval_version": "test_eval",
        }),
        encoding="utf-8",
    )

    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metrics_hash = hashlib.sha256(metrics_path.read_bytes()).hexdigest()

    holdout_path = source_dir / "holdout_metrics.json"
    holdout_path.write_text(
        json.dumps({
            "holdout_version": "test_holdout",
            "holdout_rows": 100,
            "leakage_check": {
                "holdout_train_normalized_text_overlap": 0,
                "holdout_eval_normalized_text_overlap": 0,
                "status": "PASSED",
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
                },
            },
        }),
        encoding="utf-8",
    )

    report_path = source_dir / "quality_gate_report.json"
    report_path.write_text(
        json.dumps({
            "decision": "PASSED",
            "publish_allowed": True,
            "comparison": ">=",
            "threshold": 0.70,
            "metric_name": "macro_f1",
            "metric_value": 0.80,
            "source_sha256": metrics_hash,
        }),
        encoding="utf-8",
    )

    lineage_path = source_dir / "run_manifest.json"
    lineage_path.write_text(
        json.dumps({
            "manifest_version": "1.0",
            "project": {
                "name": "helpdesk-ticket-classifier",
                "primary_metric": "macro_f1",
                "quality_gate_threshold": 0.70,
            },
            "git": {
                "commit": "test-commit",
            },
            "runtime": {
                "python_version": "3.14.3",
                "packages": {
                    "scikit-learn": "1.8.0",
                },
            },
            "experiment": {
                "models": {
                    "candidate": {
                        "sha256": model_hash,
                    },
                },
                "metrics_file": {
                    "sha256": metrics_hash,
                },
            },
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(releases.config, "HOLDOUT_METRICS_PATH", holdout_path)
    monkeypatch.setattr(releases.config, "MODEL_PATH", model_path)
    monkeypatch.setattr(releases.config, "METRICS_PATH", metrics_path)
    monkeypatch.setattr(releases.config, "QUALITY_GATE_PATH", report_path)
    monkeypatch.setattr(releases.config, "LINEAGE_PATH", lineage_path)

    return {
        "model": model_path,
        "metrics": metrics_path,
        "report": report_path,
        "lineage": lineage_path,
        "holdout": holdout_path,
    }


def test_activate_release(release_environment):
    release_environment("release-1")

    state = releases.activate_release("release-1")

    assert state["active_release_id"] == "release-1"
    assert state["previous_release_id"] is None
    assert releases.get_active_release() == "release-1"


def test_activate_new_release_preserves_previous(release_environment):
    release_environment("release-1")
    release_environment("release-2")

    releases.activate_release("release-1")
    state = releases.activate_release("release-2")

    assert state["active_release_id"] == "release-2"
    assert state["previous_release_id"] == "release-1"


def test_rollback_restores_previous_release(release_environment):
    release_environment("release-1")
    release_environment("release-2")

    releases.activate_release("release-1")
    releases.activate_release("release-2")

    state = releases.rollback_release()

    assert state["active_release_id"] == "release-1"
    assert state["previous_release_id"] == "release-2"


def test_rollback_without_previous_release_fails(release_environment):
    release_environment("release-1")
    releases.activate_release("release-1")

    with pytest.raises(releases.ReleaseError, match="Нет предыдущего"):
        releases.rollback_release()


def test_blocked_release_cannot_be_activated(release_environment):
    release_environment("release-1")

    manifest_path = (
        releases.RELEASES_DIR
        / "release-1"
        / "release_manifest.json"
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["quality_gate"] = "BLOCKED"

    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(releases.ReleaseError, match="Quality Gate"):
        releases.activate_release("release-1")


def test_corrupted_model_cannot_be_activated(release_environment):
    release_environment("release-1")

    model_path = (
        releases.RELEASES_DIR
        / "release-1"
        / "candidate.joblib"
    )

    model_path.write_bytes(b"corrupted")

    with pytest.raises(releases.ReleaseError, match="SHA-256"):
        releases.activate_release("release-1")


def test_release_below_threshold_cannot_be_activated(release_environment):
    release_environment("release-1", macro_f1=0.60)

    with pytest.raises(releases.ReleaseError, match="Macro F1"):
        releases.activate_release("release-1")


def test_invalid_release_id_is_rejected(release_environment):
    with pytest.raises(releases.ReleaseError, match="идентификатор"):
        releases.activate_release("../release-1")


def test_corrupted_metrics_cannot_be_activated(release_environment):
    release_environment("release-1")

    metrics_path = (
        releases.RELEASES_DIR
        / "release-1"
        / "eval_metrics.json"
    )
    metrics_path.write_text('{"corrupted": true}', encoding="utf-8")

    with pytest.raises(releases.ReleaseError, match="SHA-256 метрик"):
        releases.activate_release("release-1")


def test_corrupted_quality_gate_report_cannot_be_activated(
    release_environment,
):
    release_environment("release-1")

    report_path = (
        releases.RELEASES_DIR
        / "release-1"
        / "quality_gate_report.json"
    )
    report_path.write_text('{"decision": "BLOCKED"}', encoding="utf-8")

    with pytest.raises(
        releases.ReleaseError,
        match="SHA-256 отчёта Quality Gate",
    ):
        releases.activate_release("release-1")

def test_corrupted_lineage_cannot_be_activated(release_environment):
    release_id = "release-lineage-corrupted"
    release_environment(release_id)

    lineage_path = (
        releases.RELEASES_DIR
        / release_id
        / "run_manifest.json"
    )
    lineage_path.write_text(
        '{"corrupted": true}',
        encoding="utf-8",
    )

    with pytest.raises(releases.ReleaseError):
        releases.activate_release(release_id)

    assert releases.get_active_release() is None


def test_create_release_success(source_artifacts, tmp_path, monkeypatch):
    release_dir = tmp_path / "releases"
    monkeypatch.setattr(releases, "RELEASES_DIR", release_dir)

    result = releases.create_release("release-test")

    assert result["release_id"] == "release-test"
    assert result["quality_gate"] == "PASSED"
    assert result["threshold"] == 0.70
    assert result["macro_f1"] == 0.80
    assert result["status"] == "EXPERIMENTAL"

    release_path = release_dir / "release-test"

    assert (release_path / "candidate.joblib").is_file()
    assert (release_path / "eval_metrics.json").is_file()
    assert (release_path / "quality_gate_report.json").is_file()
    assert (release_path / "run_manifest.json").is_file()
    assert (release_path / "release_manifest.json").is_file()


def test_create_release_rejects_blocked_publication(
    source_artifacts,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        releases,
        "RELEASES_DIR",
        tmp_path / "releases",
    )

    report_path = source_artifacts["report"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["publish_allowed"] = False
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(releases.ReleaseError, match="запрещена"):
        releases.create_release("release-blocked")


def test_create_release_rejects_low_macro_f1(
    source_artifacts,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        releases,
        "RELEASES_DIR",
        tmp_path / "releases",
    )

    metrics_path = source_artifacts["metrics"]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["models"]["candidate"]["macro_f1"] = 0.60
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    with pytest.raises(releases.ReleaseError, match="не достигла"):
        releases.create_release("release-low-score")


def test_create_release_rejects_hash_mismatch(
    source_artifacts,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        releases,
        "RELEASES_DIR",
        tmp_path / "releases",
    )

    model_path = source_artifacts["model"]
    model_path.write_bytes(b"modified-model")

    with pytest.raises(releases.ReleaseError, match="lineage"):
        releases.create_release("release-corrupted")


def test_create_release_rejects_duplicate_id(
    source_artifacts,
    tmp_path,
    monkeypatch,
):
    release_dir = tmp_path / "releases"
    monkeypatch.setattr(releases, "RELEASES_DIR", release_dir)

    releases.create_release("release-duplicate")

    with pytest.raises(releases.ReleaseError, match="уже существует"):
        releases.create_release("release-duplicate")

def test_tampered_holdout_cannot_be_validated(
    source_artifacts,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        releases,
        "RELEASES_DIR",
        tmp_path / "releases",
    )

    releases.create_release("release-test")

    holdout_path = (
        tmp_path
        / "releases"
        / "release-test"
        / "holdout_metrics.json"
    )

    holdout = json.loads(
        holdout_path.read_text(encoding="utf-8")
    )

    holdout["models"]["candidate"]["accuracy"] = 0.99

    holdout_path.write_text(
        json.dumps(holdout, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        releases.ReleaseError,
        match="SHA-256 holdout",
    ):
        releases.validate_release("release-test")