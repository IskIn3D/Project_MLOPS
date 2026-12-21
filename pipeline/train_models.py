from __future__ import annotations

import subprocess
import sys

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, FeatureUnion

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/processed/train.csv"
EVAL_PATH = ROOT / "data/eval/eval_v1.csv"
MODEL_DIR = ROOT / "artifacts/models"
EVAL_DIR = ROOT / "artifacts/evaluation"
SEED = 17
QUALITY_GATE_THRESHOLD = 0.70
DATASET_VERSION = "cleaned_v1"
EVAL_VERSION = "eval_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for path in (TRAIN_PATH, EVAL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    train = pd.read_csv(TRAIN_PATH)
    evaluation = pd.read_csv(EVAL_PATH)
    required_train = {"text", "target_category"}
    required_eval = {"eval_id", "text", "expected_category"}
    if not required_train.issubset(train.columns):
        raise ValueError(f"Train CSV must contain columns: {sorted(required_train)}")
    if not required_eval.issubset(evaluation.columns):
        raise ValueError(f"Eval CSV must contain columns: {sorted(required_eval)}")
    if train[list(required_train)].isna().any().any():
        raise ValueError("Training data contains missing text or target values")
    if evaluation[list(required_eval)].isna().any().any():
        raise ValueError("Evaluation data contains missing required values")
    if evaluation["eval_id"].duplicated().any():
        raise ValueError("eval_id values must be unique")

    X_train = train["text"].astype(str)
    y_train = train["target_category"].astype(str)
    X_eval = evaluation["text"].astype(str)
    y_eval = evaluation["expected_category"].astype(str)
    classes = sorted(y_train.unique().tolist())
    if sorted(y_eval.unique().tolist()) != classes:
        raise ValueError("Train/eval class sets do not match")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    models = {
        "baseline": Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 1),
                sublinear_tf=True,
            )),
            ("classifier", MultinomialNB()),
        ]),
        "candidate": Pipeline([
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=180000,
                )),
                ("char", TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=180000,
                )),
            ])),
            ("clf", LogisticRegression(
                max_iter=3000,
                random_state=SEED,
                C=1.0,
                class_weight="balanced",
            )),
        ]),
    }

    all_predictions = evaluation[["eval_id", "source_id", "expected_category", "scenario_type"]].copy()
    error_rows: list[dict] = []
    results: dict[str, dict] = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_eval)
        probabilities = model.predict_proba(X_eval)
        confidence = probabilities.max(axis=1)
        macro_f1 = f1_score(y_eval, predictions, labels=classes, average="macro", zero_division=0)
        accuracy = accuracy_score(y_eval, predictions)

        all_predictions[f"{model_name}_prediction"] = predictions
        all_predictions[f"{model_name}_confidence"] = confidence.round(6)
        for i, (actual, predicted) in enumerate(zip(y_eval, predictions)):
            if actual != predicted:
                error_rows.append({
                    "model": model_name,
                    "eval_id": evaluation.iloc[i]["eval_id"],
                    "source_id": evaluation.iloc[i]["source_id"],
                    "scenario_type": evaluation.iloc[i]["scenario_type"],
                    "text": X_eval.iloc[i],
                    "expected_category": actual,
                    "predicted_category": predicted,
                    "confidence": round(float(confidence[i]), 6),
                })

        report = classification_report(
            y_eval, predictions, labels=classes, output_dict=True, zero_division=0
        )
        matrix = confusion_matrix(y_eval, predictions, labels=classes)
        if model_name == "baseline":
            model_parameters = {
                "tfidf_ngram_range": list(
                    model.named_steps["tfidf"].ngram_range
                ),
                "tfidf_sublinear_tf": (
                    model.named_steps["tfidf"].sublinear_tf
                ),
                "classifier": type(
                    model.named_steps["classifier"]
                ).__name__,
                "classifier_parameters": (
                    model.named_steps["classifier"].get_params()
                ),
            }
        else:
            features = model.named_steps["features"]
            word = features.transformer_list[0][1]
            char = features.transformer_list[1][1]
            classifier = model.named_steps["clf"]

            model_parameters = {
                "architecture": "word_char_tfidf",
                "feature_extractors": {
                    "word": {
                        "ngram_range": list(word.ngram_range),
                        "sublinear_tf": word.sublinear_tf,
                        "min_df": word.min_df,
                        "max_features": word.max_features,
                    },
                    "char": {
                        "analyzer": char.analyzer,
                        "ngram_range": list(char.ngram_range),
                        "sublinear_tf": char.sublinear_tf,
                        "min_df": char.min_df,
                        "max_features": char.max_features,
                    },
                },
                "classifier": type(classifier).__name__,
                "classifier_parameters": classifier.get_params(),
            }
        results[model_name] = {
            "macro_f1": round(float(macro_f1), 6),
            "accuracy": round(float(accuracy), 6),
            "correct": int((y_eval.to_numpy() == predictions).sum()),
            "total": int(len(y_eval)),
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
            "model_path": str((MODEL_DIR / f"{model_name}.joblib").relative_to(ROOT)),
            "parameters": model_parameters,
        }
        joblib.dump(model, MODEL_DIR / f"{model_name}.joblib")

    output = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": DATASET_VERSION,
        "eval_version": EVAL_VERSION,
        "seed": SEED,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "train_rows": int(len(train)),
        "eval_rows": int(len(evaluation)),
        "classes": classes,
        "input_sha256": {"train.csv": sha256(TRAIN_PATH), "eval_v1.csv": sha256(EVAL_PATH)},
        "quality_gate_config": {
            "metric": "macro_f1",
            "metric_path": "models.candidate.macro_f1",
            "threshold": QUALITY_GATE_THRESHOLD,
            "report_path": "artifacts/quality_gate/quality_gate_report.json",
            "note": (
                "Решение о выпуске принимает отдельный скрипт quality_gate.py. "
                "eval_v1 содержит 15 примеров и является небольшим проверочным "
                "бенчмарком. Перед выпуском необходима независимая оценка "
                "на контрольной выборке."
            ),
        },
        "models": results,
    }

    (EVAL_DIR / "eval_metrics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    all_predictions.to_csv(EVAL_DIR / "eval_predictions.csv", index=False)
    pd.DataFrame(error_rows, columns=[
        "model", "eval_id", "source_id", "scenario_type", "text",
        "expected_category", "predicted_category", "confidence"
    ]).to_csv(EVAL_DIR / "error_analysis.csv", index=False)

    # Запускаем отдельный Quality Gate после формирования метрик.
    gate_command = [
        sys.executable,
        str(ROOT / "pipeline" / "quality_gate.py"),
        "--metrics-file",
        str(EVAL_DIR / "eval_metrics.json"),
        "--metric-path",
        "models.candidate.macro_f1",
        "--threshold",
        str(QUALITY_GATE_THRESHOLD),
        "--model-name",
        "candidate_v1",
        "--output",
        str(ROOT / "artifacts" / "quality_gate" / "quality_gate_report.json"),
    ]

    gate_result = subprocess.run(
        gate_command,
        cwd=ROOT,
        check=False,
    )

    if gate_result.returncode == 0:
        gate_status = "PASSED"
    elif gate_result.returncode == 2:
        gate_status = "BLOCKED"
    else:
        raise SystemExit(gate_result.returncode)

    print(json.dumps({
        "baseline_macro_f1": results["baseline"]["macro_f1"],
        "candidate_macro_f1": results["candidate"]["macro_f1"],
        "baseline_accuracy": results["baseline"]["accuracy"],
        "candidate_accuracy": results["candidate"]["accuracy"],
        "quality_gate_status": gate_status,
        "quality_gate_report": str(ROOT / "artifacts" / "quality_gate" / "quality_gate_report.json"),
        "error_rows": len(error_rows),
        "metrics_path": str(EVAL_DIR / "eval_metrics.json"),
        "predictions_path": str(EVAL_DIR / "eval_predictions.csv"),
        "errors_path": str(EVAL_DIR / "error_analysis.csv"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
