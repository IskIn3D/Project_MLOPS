from __future__ import annotations

import hashlib
import json
import platform
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data/processed/train.csv"
HOLDOUT_PATH = ROOT / "data/processed/test.csv"
EVAL_PATH = ROOT / "data/eval/eval_v1.csv"
MODEL_DIR = ROOT / "artifacts/models"
OUT_DIR = ROOT / "artifacts/holdout_evaluation"
CLASSES = [
    "Access & Permissions",
    "General IT Support",
    "Hardware & Peripherals",
    "Software",
    "Storage",
]
QUALITY_GATE_THRESHOLD = 0.75


def normalize(text: object) -> str:
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", value).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    for path in (TRAIN_PATH, HOLDOUT_PATH, EVAL_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    for name in ("baseline", "candidate"):
        if not (MODEL_DIR / f"{name}.joblib").is_file():
            raise FileNotFoundError(MODEL_DIR / f"{name}.joblib")

    train = pd.read_csv(TRAIN_PATH)
    holdout = pd.read_csv(HOLDOUT_PATH)
    evaluation = pd.read_csv(EVAL_PATH)
    for name, frame, required in [
        ("train", train, {"text", "target_category"}),
        ("holdout", holdout, {"id", "text", "target_category"}),
        ("eval", evaluation, {"text", "expected_category"}),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{name} contains missing required values")

    train_texts = {normalize(x) for x in train.text}
    eval_texts = {normalize(x) for x in evaluation.text}
    holdout_texts = [normalize(x) for x in holdout.text]
    train_overlap = sorted(set(holdout_texts) & train_texts)
    eval_overlap = sorted(set(holdout_texts) & eval_texts)
    if train_overlap or eval_overlap:
        raise ValueError(
            f"Holdout leakage check failed: train_overlap={len(train_overlap)}, "
            f"eval_overlap={len(eval_overlap)}"
        )

    y_true = holdout.target_category.astype(str)
    if sorted(y_true.unique()) != sorted(CLASSES):
        raise ValueError("Holdout class set does not match the project class list")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = holdout[["id", "text", "category_truth", "target_category"]].copy()
    errors: list[dict] = []
    results: dict[str, dict] = {}

    for model_name in ("baseline", "candidate"):
        model_path = MODEL_DIR / f"{model_name}.joblib"
        model = joblib.load(model_path)
        predicted = model.predict(holdout.text.astype(str))
        probabilities = model.predict_proba(holdout.text.astype(str))
        confidence = probabilities.max(axis=1)
        macro_f1 = f1_score(y_true, predicted, labels=CLASSES, average="macro", zero_division=0)
        accuracy = accuracy_score(y_true, predicted)
        predictions[f"{model_name}_prediction"] = predicted
        predictions[f"{model_name}_confidence"] = confidence.round(6)
        for i, (actual, guess) in enumerate(zip(y_true, predicted)):
            if actual != guess:
                errors.append({
                    "model": model_name,
                    "source_id": holdout.iloc[i]["id"],
                    "text": holdout.iloc[i]["text"],
                    "expected_category": actual,
                    "predicted_category": guess,
                    "confidence": round(float(confidence[i]), 6),
                })
        results[model_name] = {
            "macro_f1": round(float(macro_f1), 6),
            "accuracy": round(float(accuracy), 6),
            "correct": int((y_true.to_numpy() == predicted).sum()),
            "errors": int((y_true.to_numpy() != predicted).sum()),
            "classification_report": classification_report(
                y_true, predicted, labels=CLASSES, output_dict=True, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(y_true, predicted, labels=CLASSES).tolist(),
            "model_sha256": sha256(model_path),
        }

    candidate_f1 = results["candidate"]["macro_f1"]
    output = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "cleaned_v1",
        "eval_version": "eval_v1",
        "holdout_version": "cleaned_holdout_v1",
        "holdout_rows": int(len(holdout)),
        "classes": CLASSES,
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "leakage_check": {
            "holdout_train_normalized_text_overlap": len(train_overlap),
            "holdout_eval_normalized_text_overlap": len(eval_overlap),
            "status": "PASSED",
        },
        "input_sha256": {
            "train.csv": sha256(TRAIN_PATH),
            "test.csv": sha256(HOLDOUT_PATH),
            "eval_v1.csv": sha256(EVAL_PATH),
        },
        "quality_gate": {
            "metric": "macro_f1",
            "threshold": QUALITY_GATE_THRESHOLD,
            "candidate_value": candidate_f1,
            "status": "PASSED" if candidate_f1 >= QUALITY_GATE_THRESHOLD else "BLOCKED",
            "note": "Перед проведением этой оценки на отложенной выборке модели были зафиксированы; какая-либо настройка на отложенной выборке не выполнялась.",
        },
        "models": results,
    }
    (OUT_DIR / "holdout_metrics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    predictions.to_csv(OUT_DIR / "holdout_predictions.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT_DIR / "holdout_errors.csv", index=False)

    lines = [
        "# Независимая оценка на holdout",
        "",
        f"- Версия: `cleaned_holdout_v1`; размер: **{len(holdout)}**.",
        "- Модели загружены из сохранённых `.joblib`; переобучение и подбор параметров не выполнялись.",
        "- Проверка пересечений нормализованных текстов с train и eval: **0**.",
        "- Порог выпуска: Macro F1 ≥ **{:.2f}**.".format(QUALITY_GATE_THRESHOLD),
        "",
        "| Модель | Macro F1 | Accuracy | Верно | Ошибок |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        lines.append(
            f"| {name} | {result['macro_f1']:.3f} | {result['accuracy']:.3f} | "
            f"{result['correct']}/{len(holdout)} | {result['errors']} |"
        )
    lines += [
        "",
        f"## Quality Gate: **{output['quality_gate']['status']}**",
        "",
        f"Candidate Macro F1 = **{candidate_f1:.3f}**. "
        + ("Порог достигнут." if candidate_f1 >= QUALITY_GATE_THRESHOLD else "Порог не достигнут; выпуск заблокирован."),
        "",
        "## Метрики по классам candidate",
        "",
        "| Класс | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls in CLASSES:
        row = results["candidate"]["classification_report"][cls]
        lines.append(
            f"| {cls} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1-score']:.3f} | {int(row['support'])} |"
        )
    lines += [
        "",
        "## Ограничения",
        "",
        "Holdout использован для независимой проверки после фиксации моделей. "
        "Не использовать эти результаты для многократного ручного подбора параметров: "
        "для следующей итерации потребуется новая версия данных/eval или вложенная валидация.",
        "",
        "Полные предсказания: `holdout_predictions.csv`; ошибки: `holdout_errors.csv`; "
        "машиночитаемые метрики и хеши: `holdout_metrics.json`.",
    ]
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "holdout_rows": len(holdout),
        "leakage_check": output["leakage_check"],
        "baseline": {k: results["baseline"][k] for k in ("macro_f1", "accuracy", "correct", "errors")},
        "candidate": {k: results["candidate"][k] for k in ("macro_f1", "accuracy", "correct", "errors")},
        "quality_gate": output["quality_gate"],
        "report": str(OUT_DIR / "REPORT.md"),
        "errors": str(OUT_DIR / "holdout_errors.csv"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
