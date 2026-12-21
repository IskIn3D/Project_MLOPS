import pytest
from fastapi.testclient import TestClient

from app import config, main
from app.model_loader import LoadedModel


@pytest.fixture(autouse=True)
def isolate_monitoring_events(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config,
        "MONITORING_EVENTS_PATH",
        tmp_path / "predictions.jsonl",
    )
    monkeypatch.setattr(
        config,
        "MONITORING_ENV",
        "test",
    )


class FakeModel:
    classes_ = [
        "Access & Permissions",
        "General IT Support",
        "Hardware & Peripherals",
        "Software",
        "Storage",
    ]

    def predict(self, texts):
        return ["Hardware & Peripherals"] * len(texts)

    def predict_proba(self, texts):
        return [[0.05, 0.05, 0.80, 0.05, 0.05] for _ in texts]


def install_fake_model():
    main.app_state.loaded_model = LoadedModel(
        model=FakeModel(),
        model_name="test_model",
        model_version="test-version-001",
        classes=FakeModel.classes_,
        macro_f1=0.90,
        threshold=0.75,
    )
    main.app_state.model_error = None


def remove_fake_model():
    main.app_state.loaded_model = None
    main.app_state.model_error = None


def test_health_not_ready():
    remove_fake_model()

    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "not_ready"}


def test_version_not_ready():
    remove_fake_model()

    with TestClient(main.app) as client:
        response = client.get("/version")

    assert response.status_code == 200

    data = response.json()
    assert data["model_status"] == "not_ready"
    assert data["model_name"] is None
    assert data["model_version"] is None


def test_predict_not_ready():
    remove_fake_model()

    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            json={"text": "My computer does not start"},
        )

    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "model_not_ready"
    assert response.json()["detail"]["request_id"]



def test_predict_success_with_fake_model(monkeypatch):
    fake_loaded_model = LoadedModel(
        model=FakeModel(),
        model_name="test_model",
        model_version="test-version-001",
        classes=FakeModel.classes_,
        macro_f1=0.90,
        threshold=0.75,
    )

    monkeypatch.setattr(
        main,
        "load_approved_model",
        lambda: fake_loaded_model,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            json={"text": "My computer does not start"},
        )

    assert response.status_code == 200

    data = response.json()
    assert data["prediction"] == "Hardware & Peripherals"
    assert data["confidence"] == 0.80
    assert data["model_version"] == "test-version-001"
    assert data["request_id"]



def test_predict_rejects_empty_text():
    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            json={"text": "   "},
        )

    assert response.status_code == 422

    errors = response.json()["detail"]
    assert len(errors) == 1
    assert errors[0]["type"] == "string_too_short"
    assert errors[0]["loc"] == ["body", "text"]
    assert "input" not in errors[0]
    assert "ctx" not in errors[0]


def test_predict_rejects_extra_fields():
    sensitive_value = "test-sensitive-value-12345"

    with TestClient(main.app) as client:
        response = client.post(
            "/predict",
            json={
                "text": "My computer does not start",
                "unexpected": sensitive_value,
            },
        )

    assert response.status_code == 422

    errors = response.json()["detail"]
    assert len(errors) == 1
    assert errors[0]["type"] == "extra_forbidden"
    assert errors[0]["loc"] == ["body", "unexpected"]
    assert "input" not in errors[0]
    assert "ctx" not in errors[0]
    assert sensitive_value not in response.text
