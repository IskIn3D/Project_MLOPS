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