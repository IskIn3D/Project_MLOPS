import hashlib

import joblib
import mlflow
import pytest

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from pipeline import run_mlflow_experiment as mlflow_experiment


@pytest.fixture
def mlflow_environment(tmp_path, monkeypatch):

    monkeypatch.setattr(
        mlflow_experiment,
        "DATABASE_PATH",
        tmp_path / "mlflow.db",
    )

    monkeypatch.setattr(
        mlflow_experiment,
        "MODEL_DIR",
        tmp_path / "models",
    )

    monkeypatch.setattr(
        mlflow_experiment,
        "ARTIFACT_FILES",
        [],
    )

    mlflow_experiment.MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    client = mlflow_experiment.configure_mlflow()

    experiment = client.get_experiment_by_name(
        mlflow_experiment.EXPERIMENT_NAME
    )

    return {
        "client": client,
        "experiment": experiment,
        "tmp_path": tmp_path,
    }


def create_test_model():

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB()),
    ])

    texts = [
        "software installation problem",
        "software application error",
        "hardware printer problem",
        "hardware computer failure",
    ]

    labels = [
        "Software",
        "Software",
        "Hardware & Peripherals",
        "Hardware & Peripherals",
    ]

    model.fit(texts, labels)

    return model


def test_calculate_sha256(tmp_path):

    file_path = tmp_path / "sample.txt"
    file_path.write_text("helpdesk", encoding="utf-8")

    expected = hashlib.sha256(
        b"helpdesk"
    ).hexdigest()

    assert (
        mlflow_experiment.calculate_sha256(file_path)
        == expected
    )


def test_flatten_parameters():

    parameters = {
        "ngram_range": [1, 2],
        "classifier": "LogisticRegression",
        "classifier_parameters": {
            "C": 1.0,
            "random_state": 17,
        },
        "optional": None,
    }

    result = mlflow_experiment.flatten_parameters(
        parameters
    )

    assert result["ngram_range"] == "[1, 2]"
    assert result["classifier"] == "LogisticRegression"
    assert result["classifier_parameters.C"] == "1.0"
    assert result["classifier_parameters.random_state"] == "17"
    assert result["optional"] == "null"


def test_configure_mlflow(mlflow_environment):

    experiment = mlflow_environment["experiment"]

    assert experiment is not None
    assert experiment.name == "helpdesk_ticket_classification"

    assert mlflow.get_tracking_uri().startswith("sqlite:///")


def test_log_model_and_registry(mlflow_environment):

    client = mlflow_environment["client"]
    experiment = mlflow_environment["experiment"]
    model_dir = mlflow_experiment.MODEL_DIR

    model = create_test_model()

    model_path = model_dir / "baseline.joblib"
    joblib.dump(model, model_path)

    metrics_sha256 = "a" * 64

    model_data = {
        "macro_f1": 0.60,
        "accuracy": 0.65,
        "correct": 9,
        "total": 15,
        "parameters": {
            "classifier": "MultinomialNB",
            "classifier_parameters": {
                "alpha": 1.0,
            },
        },
    }

    manifest = {
        "git": {
            "commit": "test-commit",
            "branch": "test",
        },
        "environment": {
            "python_version": "test",
            "packages": {
                "scikit-learn": "test",
            },
        },
    }

    first_result = mlflow_experiment.log_model_run(
        client=client,
        experiment_id=experiment.experiment_id,
        model_role="baseline",
        model_data=model_data,
        metrics_sha256=metrics_sha256,
        manifest=manifest,
        threshold=0.70,
    )

    assert first_result["status"] == "CREATED"
    assert first_result["quality_gate"] == "BLOCKED"

    run = client.get_run(first_result["run_id"])

    assert run.data.metrics["macro_f1"] == pytest.approx(0.60)
    assert run.data.metrics["accuracy"] == pytest.approx(0.65)
    assert run.data.tags["model_role"] == "baseline"
    assert run.data.tags["quality_gate"] == "BLOCKED"
    assert run.data.tags["release_status"] == "EXPERIMENTAL"

    registered_model = client.get_registered_model(
        "helpdesk_baseline"
    )

    assert registered_model.name == "helpdesk_baseline"
    assert len(registered_model.latest_versions) == 1

    second_result = mlflow_experiment.log_model_run(
        client=client,
        experiment_id=experiment.experiment_id,
        model_role="baseline",
        model_data=model_data,
        metrics_sha256=metrics_sha256,
        manifest=manifest,
        threshold=0.70,
    )

    assert second_result["status"] == "SKIPPED"
    assert second_result["run_id"] == first_result["run_id"]

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        max_results=100,
    )

    assert len(runs) == 1

    registered_model = client.get_registered_model(
        "helpdesk_baseline"
    )

    assert len(registered_model.latest_versions) == 1
