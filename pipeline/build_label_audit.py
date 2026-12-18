from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
QUEUE_INPUT = ROOT / "artifacts/model_selection/label_audit_queue.csv"
TEST = ROOT / "data/processed/test_before_eval_split.csv"
EVAL = ROOT / "data/eval/eval_v1.csv"
OUT_DIR = ROOT / "data/audit"
ART_DIR = ROOT / "artifacts/model_selection"
QUEUE_OUTPUT = OUT_DIR / "label_audit_queue_v2.csv"
CORRECTIONS = ROOT / "data/annotations/label_corrections_v1.csv"
REVIEWED_QUEUE = OUT_DIR / "label_audit_queue_v2_reviewed.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_for_review(row: pd.Series) -> tuple[str, str, str, str]:
    text = str(row["text"]).casefold()
    source = row["original_source_label"]
    category = row["expected_category"]

    if category == "Software" and (
        re.search(r"shared mailbox", text)
        or re.search(r"zugriff.*(mailbox|postfach)|kein zugriff.*mailbox", text)
        or re.search(r"add member.*distribution list|adding a name.*distribution list", text)
        or re.search(r"pc locked out.*reset.*account|locked out.*reset.*account", text)
    ):
        return (
            "high", "possible_label_mismatch", "Access & Permissions",
            "Возможно, запрос связан с созданием или изменением почтового ящика, состава группы либо сбросом заблокированной учётной записи. По согласованной таксономии управление учётными записями и доступом относится к Access & Permissions; перед изменением метки необходимо подтвердить основное действие.",
        )

    if category == "General IT Support" and source == "Support general" and re.search(
        r"security tools.*aktualisierung|os updates|install request|install.*work apps|install apps|update.*program|program.*update", text
    ):
        return (
            "high", "possible_label_mismatch", "Software",
            "В тексте явно описана установка, обновление или настройка программы. Следует проверить, не является ли исходная метка Support general слишком общей.",
        )

    if category == "General IT Support" and source == "Support general" and re.search(
        r"access to .*fileserver|fileserver.*not possible|shared folder access|shared folders access", text
    ):
        return (
            "high", "possible_label_mismatch", "Storage",
            "Основной объект обращения, вероятно, файловый сервер или общая папка. По согласованному правилу доступ к файловому ресурсу относится к Storage; необходимо отличить неисправность ресурса от проблемы общих прав пользователя.",
        )

    if category == "General IT Support" and source == "Support general" and re.search(
        r"mobile phone|new phone|iphone|new device", text
    ):
        return (
            "medium", "taxonomy_boundary", "Hardware & Peripherals",
            "Устройство явно упоминается, но запрос может касаться физического оборудования, настройки телефона или приложения. Перед изменением категории нужно определить основное действие.",
        )

    if category == "Software" and source == "O365" and re.search(
        r"replies all|sent items|receives a copy|outlook|excel|skype", text
    ):
        return (
            "low", "mapping_consistent", "Software",
            "Описано поведение приложения или почтового клиента, а не предоставление доступа. Текущая категория Software выглядит обоснованной; вероятнее всего, это ошибка модели или пограничный случай таксономии.",
        )

    if category in {"Access & Permissions", "Storage", "Hardware & Peripherals"}:
        return (
            "low", "likely_model_error", "",
            "Текст в целом соответствует ожидаемой категории. Несовпадение с предсказанием, вероятнее всего, является ошибкой модели, а не разметки. Сохраняйте исходную категорию, если проверяющий не обнаружит противоположных свидетельств.",
        )

    return (
        "medium", "needs_human_context", "",
        "Обращение короткое, многоязычное, шаблонное или содержит несколько задач. Одного текста недостаточно для безопасного изменения метки; при возможности проверьте полное описание и дополнительный контекст.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Формирование очереди ручного аудита разметки")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Разрешить перезапись исходной очереди, если слой подтверждённых исправлений ещё не создан.",
    )
    args = parser.parse_args()

    if not QUEUE_INPUT.is_file() or not TEST.is_file() or not EVAL.is_file():
        raise FileNotFoundError("Не найдены все необходимые входные файлы. Проверьте очередь ошибок, test_before_eval_split.csv и eval_v1.csv.")
    if QUEUE_OUTPUT.exists() and not args.overwrite:
        raise FileExistsError(
            f"Очередь уже существует: {QUEUE_OUTPUT}. Перезапись запрещена. "
            "Используйте --overwrite только после резервного копирования и проверки, что решения аудитора не будут потеряны."
        )
    if args.overwrite and (CORRECTIONS.exists() or REVIEWED_QUEUE.exists()):
        raise RuntimeError(
            "Перезапись запрещена: найден слой подтверждённых исправлений или проверенная очередь. "
            "Создайте новую версию аудита в отдельной директории, не заменяя текущие результаты."
        )

    queue = pd.read_csv(QUEUE_INPUT, keep_default_na=False)
    test = pd.read_csv(TEST)
    eval_df = pd.read_csv(EVAL)
    required_queue = {"review_id", "review_source", "source_id", "text", "expected_category", "predicted_category", "confidence"}
    required_test = {"id", "category_truth", "target_category"}
    required_eval = {"source_id", "expected_category"}
    for name, frame, required in (
        ("очередь ошибок", queue, required_queue),
        ("тестовая выборка до выделения eval", test, required_test),
        ("eval-набор", eval_df, required_eval),
    ):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"В файле '{name}' отсутствуют обязательные столбцы: {missing}")
    if queue["review_id"].duplicated().any():
        raise ValueError("В очереди обнаружены повторяющиеся review_id")

    source_lookup = test[["id", "category_truth", "target_category"]].rename(
        columns={"id": "source_id", "category_truth": "original_source_label", "target_category": "mapped_label"}
    )
    if source_lookup["source_id"].duplicated().any():
        raise ValueError("В test_before_eval_split.csv обнаружены повторяющиеся source_id")
    eval_lookup = eval_df[["source_id", "expected_category"]].rename(columns={"expected_category": "eval_mapped_label"})
    if eval_lookup["source_id"].duplicated().any():
        raise ValueError("В eval_v1.csv обнаружены повторяющиеся source_id")

    lookup = source_lookup.merge(eval_lookup, on="source_id", how="left", validate="one_to_one")
    mismatch = lookup["eval_mapped_label"].notna() & (lookup["mapped_label"] != lookup["eval_mapped_label"])
    if mismatch.any():
        raise ValueError("Категории в eval_v1.csv расходятся с исходной тестовой выборкой")

    df = queue.merge(source_lookup, on="source_id", how="left", validate="many_to_one")
    if df["original_source_label"].isna().any():
        missing_ids = df.loc[df["original_source_label"].isna(), "source_id"].tolist()
        raise ValueError(f"Не удалось восстановить исходные метки для source_id: {missing_ids[:10]}")
    if not (df["expected_category"] == df["mapped_label"]).all():
        raise ValueError("Ожидаемые категории в очереди не совпадают с преобразованными метками датасета")

    tags = df.apply(classify_for_review, axis=1, result_type="expand")
    tags.columns = ["audit_priority", "audit_hypothesis_type", "tentative_category_for_review", "audit_rationale"]
    df = pd.concat([df, tags], axis=1)
    df["reviewer_decision"] = ""
    df["confirmed_category"] = ""
    df["reviewer_comment"] = ""
    df["label_issue_confirmed"] = ""
    priority_order = {"high": 0, "medium": 1, "low": 2}
    df["_priority_order"] = df["audit_priority"].map(priority_order)
    df = df.sort_values(["_priority_order", "review_source", "review_id"]).drop(columns="_priority_order")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(QUEUE_OUTPUT, index=False, encoding="utf-8-sig")
    batch = df[df["audit_priority"].isin(["high", "medium"])].head(20).copy()
    batch.to_csv(OUT_DIR / "label_audit_batch_01.csv", index=False, encoding="utf-8-sig")

    summary = {
        "audit_queue_version": "label_audit_v2",
        "records": int(len(df)),
        "by_source": df["review_source"].value_counts().to_dict(),
        "by_priority": df["audit_priority"].value_counts().to_dict(),
        "by_hypothesis": df["audit_hypothesis_type"].value_counts().to_dict(),
        "original_source_labels": df["original_source_label"].value_counts().to_dict(),
        "tentative_categories_for_review": df.loc[df["tentative_category_for_review"].ne(""), "tentative_category_for_review"].value_counts().to_dict(),
        "confirmed_label_changes": 0,
        "note": "Предложения являются гипотезами для ручной проверки; метки и обучающие/оценочные данные не изменялись.",
        "input_sha256": {
            "label_audit_queue.csv": sha256(QUEUE_INPUT),
            "test_before_eval_split.csv": sha256(TEST),
            "eval_v1.csv": sha256(EVAL),
        },
    }
    (ART_DIR / "label_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Предварительный отчёт о проверке разметки — label_audit_v2

## Объём проверки

- Записей в очереди: **{len(df)}**.
- Ошибок предыдущей модели на уже использованной контрольной выборке: **{int((df.review_source == 'previous_candidate_holdout_v1').sum())}**.
- Ошибок новой модели на eval_v1: **{int((df.review_source == 'candidate_cv_eval_v1').sum())}**.
- Подтверждённых изменений меток на этапе формирования очереди: **0**.

## Результаты предварительной сортировки

| Приоритет / тип гипотезы | Количество |
|---|---:|
"""
    for (priority, hypothesis), count in df.groupby(["audit_priority", "audit_hypothesis_type"]).size().sort_values(ascending=False).items():
        report += f"| {priority} / {hypothesis} | {count} |\n"
    report += """
## Интерпретация

1. **Ошибки модели.** Обращения классов Access & Permissions часто предсказываются как General IT Support; Hardware & Peripherals и Storage — как Software.
2. **Возможные противоречия таксономии и меток.** Некоторые обращения с исходной меткой O365 связаны с управлением почтовыми ящиками или списками рассылки; некоторые обращения Support general явно описывают установку или обновление программ. Их следует проверять по согласованным определениям классов.
3. **Недостаток контекста.** Короткие, многоязычные и шаблонные обращения нельзя безопасно перемаркировать только по краткому тексту.

## Согласованные правила классификации

- Блокировка учётной записи, сброс пароля, создание учётной записи, членство в группах и общие права доступа → **Access & Permissions**.
- Общие папки, сетевые диски, файловые серверы, каталоги и доступ к файловым ресурсам → **Storage**.
- Физические компьютеры и периферийные устройства (принтеры, сканеры, мониторы и т. п.) → **Hardware & Peripherals**.
- Установка, настройка, обновление и неисправности приложений → **Software**.
- Общие или недостаточно конкретизированные IT-запросы, которые нельзя отнести к более узкой категории → **General IT Support**.
- Для границы Storage и Access & Permissions определяющим является основной объект: файловый ресурс → Storage; учётная запись пользователя или общие права → Access & Permissions.

## Порядок ручной проверки

Файл `data/audit/label_audit_batch_01.csv` содержит первую партию обращений для проверки. Поле `tentative_category_for_review` — только гипотеза, а не исправленная метка. Заполняйте поля `reviewer_decision`, `confirmed_category`, `reviewer_comment` и `label_issue_confirmed` только после проверки текста и контекста.

Не изменяйте исходные CSV, `train.csv`, `test.csv`, `eval_v1.csv` и сохранённые предсказания. Контрольная выборка из 537 строк уже использовалась для оценки модели и формирования очереди ошибок; её нельзя использовать для подбора параметров или считать нетронутым финальным тестом. `eval_v1` следует оставить фиксированным небольшим регрессионным набором. Для итоговой оценки нужна новая независимая выборка или заранее зафиксированный отдельный протокол.
"""
    (ART_DIR / "LABEL_AUDIT_REPORT.md").write_text(report, encoding="utf-8")

    readme = """# Ручная проверка разметки

В этой директории находится копия ошибочных предсказаний для проверки человеком. Исходный датасет не изменяется.

- `label_audit_queue_v2.csv` — полная очередь из 165 записей с исходными метками и гипотезами для проверки.
- `label_audit_batch_01.csv` — первая партия из 20 обращений с высоким или средним приоритетом.

Поле `tentative_category_for_review` содержит только предположение. Менять категорию можно после проверки основного запроса и фиксации причины. Сохраняйте исходную метку и предсказания модели для прослеживаемости.

Заполняйте следующие поля:
- `reviewer_decision`: `keep` (оставить) или `change` (изменить);
- `confirmed_category`: одна из пяти согласованных целевых категорий;
- `reviewer_comment`: краткое обоснование по смыслу обращения;
- `label_issue_confirmed`: `yes` (да) или `no` (нет).

Не используйте ранее проверенную контрольную выборку из 537 строк для настройки модели или в качестве нетронутого финального теста.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Полная очередь: {QUEUE_OUTPUT}")
    print(f"Первая партия: {OUT_DIR / 'label_audit_batch_01.csv'}")


if __name__ == "__main__":
    main()
