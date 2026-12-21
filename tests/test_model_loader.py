
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pytest

from app import config
from app.model_loader import ModelLoadError, load_approved_model
from pipeline import release_management as releases


class FakeModel:
    classes_ = ["A", "B"]

    def predict(self, texts):
        return ["A"] * len(texts)

    def predict_proba(self, texts):
        return [[0.8, 0.2] for _ in texts]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )


@pytest.fixture
def prepared_release(tmp_path: Path, monkeypatch):
    release_id = "test-release-001"
    root = tmp_path
    release_dir = root / "artifacts" / "releases" / release_id
    release_dir.mkdir(parents=True)

    monkeypatch.setattr(config, "ROOT_DIR", root)
    monkeypatch.setattr(config, "MODEL_NAME", "candidate")
    monkeypatch.setattr(
        releases,
        "ROOT",
        root,
    )
    monkeypatch.setattr(
        releases,
        "RELEASES_DIR",
        root / "artifacts" / "releases",
    )
    monkeypatch.setattr(
        releases,
        "ACTIVE_RELEASE_PATH",
        root / "artifacts" / "releases" / "active_release.json",
    )

    model_path = release_dir / "candidate.joblib"
    metrics_path = release_dir / "eval_metrics.json"
    report_path = release_dir / "quality_gate_report.json"
    lineage_path = release_dir / "run_manifest.json"

    joblib.dump(FakeModel(), model_path)

    metrics = {
        "classes": ["A", "B"],
        "dataset_version": "test_dataset",
        "eval_version": "test_eval",
        "quality_gate_config": {
            "metric": "macro_f1",
            "threshold": 0.70,
        },
        "models": {
            "candidate": {
                "macro_f1": 0.75,
            }
        },
    }
    write_json(metrics_path, metrics)
    metrics_hash = sha256_file(metrics_path)

    report = {
        "decision": "PASSED",
        "publish_allowed": True,
        "comparison": ">=",
        "model_name": "candidate_v1",
        "metric_name": "macro_f1",
        "metric_path": "models.candidate.macro_f1",
        "metric_value": 0.75,
        "threshold": 0.70,
        "source_sha256": metrics_hash,
    }
    write_json(report_path, report)

    model_hash = sha256_file(model_path)

    lineage = {
        "manifest_version": "1.0",
        "release_id": release_id,
        "project": {
            "name": "helpdesk-ticket-classifier",
            "primary_metric": "macro_f1",
            "quality_gate_threshold": 0.70,
        },
        "git": {
            "commit": "testcommit123",
        },
        "runtime": {
            "python_version": "3.14.3",
            "packages": {
                "scikit-learn": __import__("sklearn").__version__,
            },
        },
        "experiment": {
            "models": {
                "candidate": {
                    "sha256": model_hash,
                }
            },
            "metrics_file": {
                "sha256": metrics_hash,
            },
        },
        "artifacts": {
            "model_sha256": model_hash,
            "metrics_sha256": metrics_hash,
        },
    }
    write_json(lineage_path, lineage)

    manifest = {
        "release_id": release_id,
        "status": "EXPERIMENTAL",
        "quality_gate": "PASSED",
        "threshold": 0.70,
        "macro_f1": 0.75,
        "model_name": "candidate",
        "model_path": (
            f"artifacts/releases/{release_id}/candidate.joblib"
        ),
        "metrics_path": (
            f"artifacts/releases/{release_id}/eval_metrics.json"
        ),
        "quality_gate_report_path": (
            f"artifacts/releases/{release_id}/quality_gate_report.json"
        ),
        "lineage_path": (
            f"artifacts/releases/{release_id}/run_manifest.json"
        ),
        "model_sha256": model_hash,
        "metrics_sha256": metrics_hash,
        "quality_gate_report_sha256": sha256_file(report_path),
        "lineage_sha256": sha256_file(lineage_path),
    }
    write_json(release_dir / "release_manifest.json", manifest)

    return release_id, model_path, releases.ACTIVE_RELEASE_PATH


def test_loader_rejects_missing_active_release(prepared_release):
    with pytest.raises(ModelLoadError, match="Активный релиз не настроен"):
        load_approved_model()


def test_loader_loads_valid_active_release(prepared_release):
    release_id, _, active_path = prepared_release

    write_json(
        active_path,
        {
            "active_release_id": release_id,
            "previous_release_id": None,
        },
    )

    loaded = load_approved_model()

    assert loaded.model_name == "candidate"
    assert loaded.model_version == release_id
    assert loaded.classes == ["A", "B"]
    assert loaded.macro_f1 == 0.75
    assert loaded.threshold == 0.70
    assert loaded.model.predict(["test"]) == ["A"]


def test_loader_rejects_corrupted_model(prepared_release):
    release_id, model_path, active_path = prepared_release

    write_json(
        active_path,
        {
            "active_release_id": release_id,
            "previous_release_id": None,
        },
    )

    model_path.write_bytes(model_path.read_bytes() + b"corruption")

    with pytest.raises(ModelLoadError):
        load_approved_model()


def test_loader_rejects_blocked_release(prepared_release):
    release_id, _, active_path = prepared_release
    release_dir = releases.RELEASES_DIR / release_id
    report_path = release_dir / "quality_gate_report.json"
    manifest_path = release_dir / "release_manifest.json"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["publish_allowed"] = False
    write_json(report_path, report)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["quality_gate_report_sha256"] = sha256_file(report_path)
    write_json(manifest_path, manifest)

    write_json(
        active_path,
        {
            "active_release_id": release_id,
            "previous_release_id": None,
        },
    )

    with pytest.raises(ModelLoadError, match="Проверка активного релиза не пройдена"):
        load_approved_model()
