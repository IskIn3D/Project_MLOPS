"""Формирование версионируемого слоя исправлений разметки helpdesk.

Скрипт читает только проверенную очередь аудита. Исходные данные и предыдущие
версии исправлений не изменяются. Повторный запуск с теми же входными данными
безопасен: идентичные результаты не перезаписываются, расхождения вызывают ошибку.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VALID_CATEGORIES = {
    "Hardware & Peripherals",
    "Software",
    "Access & Permissions",
    "Storage",
    "General IT Support",
}
REQUIRED_QUEUE_COLUMNS = {
    "review_id", "review_source", "source_id", "review_status",
    "expected_category", "mapped_label", "original_source_label",
    "predicted_category", "confidence", "reviewer_decision",
    "confirmed_category", "reviewer_comment", "label_issue_confirmed",
}
CORRECTION_COLUMNS = [
    "review_id", "review_source", "source_id", "original_source_label",
    "original_mapped_label", "original_expected_category",
    "original_predicted_category", "model_confidence", "confirmed_category",
    "decision", "rationale", "reviewer", "review_date", "audit_version",
    "label_issue_confirmed",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv_idempotent(frame: pd.DataFrame, destination: Path) -> str:
    """Создать CSV; при повторном запуске принять только идентичное содержимое."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    candidate = destination.with_name(destination.name + ".tmp")
    frame.to_csv(candidate, index=False, encoding="utf-8-sig")
    if destination.exists():
        if sha256(candidate) == sha256(destination):
            candidate.unlink()
            return "без изменений"
        candidate.unlink()
        raise FileExistsError(
            f"Файл {destination} уже существует и отличается от результата. "
            "Создайте новую версию, не перезаписывайте опубликованный артефакт."
        )
    candidate.replace(destination)
    return "создан"


def build(queue: pd.DataFrame, version: str, reviewer: str, review_date: str) -> pd.DataFrame:
    missing = sorted(REQUIRED_QUEUE_COLUMNS - set(queue.columns))
    if missing:
        raise ValueError(f"В очереди отсутствуют обязательные столбцы: {missing}")
    if queue["review_id"].astype(str).duplicated().any():
        raise ValueError("В очереди обнаружены повторяющиеся review_id")
    if queue["source_id"].astype(str).duplicated().any():
        raise ValueError("В очереди обнаружены повторяющиеся source_id")

    confirmed = queue.loc[queue["review_status"].eq("confirmed")].copy()
    unresolved = queue.loc[~queue["review_status"].eq("confirmed")]
    if not unresolved.empty:
        statuses = unresolved["review_status"].value_counts().to_dict()
        raise ValueError(f"Есть неразрешённые решения; публикация запрещена: {statuses}")
    if confirmed.empty:
        raise ValueError("Нет подтверждённых решений для публикации")

    rows = []
    for row in confirmed.to_dict(orient="records"):
        rid = str(row["review_id"])
        mapped = str(row["mapped_label"])
        expected = str(row["expected_category"])
        category = str(row["confirmed_category"])
        decision = str(row["reviewer_decision"])
        if mapped != expected:
            raise ValueError(f"{rid}: expected_category не совпадает с исходной mapped_label")
        if category not in VALID_CATEGORIES:
            raise ValueError(f"{rid}: неизвестная итоговая категория {category!r}")
        expected_decision = "keep" if category == mapped else "change"
        if decision != expected_decision:
            raise ValueError(
                f"{rid}: reviewer_decision={decision!r}, но ожидается {expected_decision!r}"
            )
        rationale = str(row.get("reviewer_comment", "")).strip()
        if not rationale:
            raise ValueError(f"{rid}: отсутствует обоснование решения")
        rows.append({
            "review_id": rid,
            "review_source": row["review_source"],
            "source_id": row["source_id"],
            "original_source_label": row["original_source_label"],
            "original_mapped_label": mapped,
            "original_expected_category": expected,
            "original_predicted_category": row["predicted_category"],
            "model_confidence": row["confidence"],
            "confirmed_category": category,
            "decision": expected_decision,
            "rationale": rationale,
            "reviewer": reviewer,
            "review_date": review_date,
            "audit_version": version,
            "label_issue_confirmed": "yes" if expected_decision == "change" else "no",
        })
    result = pd.DataFrame(rows, columns=CORRECTION_COLUMNS)
    if result["review_id"].duplicated().any() or result["source_id"].astype(str).duplicated().any():
        raise ValueError("В итоговом слое исправлений обнаружены повторяющиеся идентификаторы")
    if set(result["review_id"]) != set(confirmed["review_id"].astype(str)):
        raise ValueError("Состав исправлений не совпадает с подтверждённой очередью")
    return result.sort_values(["review_source", "review_id"], kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сформировать версию исправлений из проверенной очереди аудита.")
    parser.add_argument("--queue", type=Path, default=ROOT / "data/audit/label_audit_queue_v3_reviewed.csv",
                        help="Путь к финальной проверенной очереди CSV")
    parser.add_argument("--version", default="v2", help="Номер версии, например v2 или v3")
    parser.add_argument("--reviewer", default="user", help="Идентификатор проверяющего")
    parser.add_argument("--review-date", default=date.today().isoformat(), help="Дата решений в формате ГГГГ-ММ-ДД")
    parser.add_argument("--check-only", action="store_true", help="Проверить данные, не записывая файлы")
    args = parser.parse_args()

    if not args.version.replace("_", "").replace("-", "").isalnum():
        parser.error("Версия должна содержать только буквы, цифры, дефис или подчёркивание")
    try:
        datetime.strptime(args.review_date, "%Y-%m-%d")
    except ValueError as exc:
        parser.error(f"Некорректная дата: {exc}")

    queue = pd.read_csv(args.queue, keep_default_na=False)
    version_name = f"label_corrections_{args.version}"
    corrections = build(queue, version_name, args.reviewer, args.review_date)
    counts = corrections["decision"].value_counts().to_dict()
    categories = corrections["confirmed_category"].value_counts().to_dict()
    summary = {
        "audit_version": version_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "queue_file": str(args.queue.relative_to(ROOT)) if args.queue.is_relative_to(ROOT) else str(args.queue),
        "queue_sha256": sha256(args.queue),
        "records": len(corrections),
        "decisions": counts,
        "categories": categories,
        "holdout_corrections_are_for_audit_only": True,
        "training_policy": "Не использовать решения по holdout/eval для обучения или подбора параметров.",
    }
    if args.check_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    output = ROOT / f"data/annotations/{version_name}.csv"
    status = write_csv_idempotent(corrections, output)
    manifest_path = ROOT / f"artifacts/label_audit/{version_name}_manifest.json"
    manifest = {**summary, "output_file": str(output.relative_to(ROOT)), "output_sha256": sha256(output)}
    manifest_status = "без изменений"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if manifest_path.exists():
        if manifest_path.read_text(encoding="utf-8") != manifest_text:
            # Время генерации не должно делать повторный запуск невоспроизводимым.
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for key in ("generated_at_utc",):
                old.pop(key, None); manifest.pop(key, None)
            if old != manifest:
                raise FileExistsError(f"Манифест {manifest_path} отличается; нужна новая версия")
    else:
        manifest_path.write_text(manifest_text, encoding="utf-8")
        manifest_status = "создан"

    report_path = ROOT / f"artifacts/label_audit/{version_name}_report.md"
    report = [
        f"# Отчёт аудита разметки — {version_name}", "",
        f"- Подтверждённых решений: **{len(corrections)}**.",
        f"- Сохранение исходной категории (`keep`): **{counts.get('keep', 0)}**.",
        f"- Изменение категории (`change`): **{counts.get('change', 0)}**.",
        "- Исправления holdout/eval предназначены только для аудита и отчётности; они не используются для обучения.",
        "- Исходные метки и предыдущие версии файлов не изменяются.", "",
        "## Распределение подтверждённых категорий", "",
    ]
    report += [f"- {category}: {count}" for category, count in sorted(categories.items())]
    report += ["", "## Контроль качества", "",
               "Проверены уникальность `review_id` и `source_id`, допустимость категорий, согласованность `expected_category` с `mapped_label`, а также соответствие решения `keep/change` итоговой категории.",
               "Повторный запуск допускается только при идентичном результате. Для изменения решений создаётся новая версия.", ""]
    report_text = "\n".join(report)
    if report_path.exists() and report_path.read_text(encoding="utf-8") != report_text:
        raise FileExistsError(f"Отчёт {report_path} уже существует и отличается; создайте новую версию")
    if not report_path.exists():
        report_path.write_text(report_text, encoding="utf-8")

    print(json.dumps({"output": str(output), "status": status, "manifest_status": manifest_status,
                      "records": len(corrections), "decisions": counts, "categories": categories},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
