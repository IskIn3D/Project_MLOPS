from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLASS_MAPPING = {
    "Computer-Services": "Hardware & Peripherals",
    "Software": "Software",
    "O365": "Software",
    "Active Directory": "Access & Permissions",
    "Fileservice": "Storage",
    "Support general": "General IT Support",
    "EOL": "General IT Support",
}

EXPECTED_FILES = ("X_train.csv", "y_train.csv", "X_test.csv", "y_test.csv")


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"\s+", " ", text).strip().casefold()
    return text


def load_split(x_path: Path, y_path: Path, split_name: str) -> pd.DataFrame:
    x_df = pd.read_csv(x_path)
    y_df = pd.read_csv(y_path)

    if not {"id", "text"}.issubset(x_df.columns):
        raise ValueError(f"{x_path.name}: expected columns 'id' and 'text'")
    if not {"id", "category_truth"}.issubset(y_df.columns):
        raise ValueError(f"{y_path.name}: expected columns 'id' and 'category_truth'")
    if x_df["id"].duplicated().any() or y_df["id"].duplicated().any():
        raise ValueError(f"Duplicate IDs found in {split_name} source files")

    merged = x_df[["id", "text"]].merge(
        y_df[["id", "category_truth"]], on="id", how="outer", validate="one_to_one", indicator=True
    )
    if not (merged["_merge"] == "both").all():
        bad = merged.loc[merged["_merge"] != "both", ["id", "_merge"]]
        raise ValueError(f"ID mismatch in {split_name}:\n{bad.head(10)}")
    merged = merged.drop(columns="_merge")
    merged["split"] = split_name
    return merged


def duplicate_stats(df: pd.DataFrame) -> dict:
    counts = df["normalized_text"].value_counts()
    duplicate_groups = counts[counts > 1]
    return {
        "rows": int(len(df)),
        "unique_normalized_texts": int(df["normalized_text"].nunique()),
        "duplicate_groups": int(len(duplicate_groups)),
        "extra_duplicate_rows": int((duplicate_groups - 1).sum()),
        "rows_in_duplicate_groups": int(duplicate_groups.sum()),
    }


def main() -> None:
    missing = [name for name in EXPECTED_FILES if not (RAW_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing source files in data/raw/: " + ", ".join(missing)
        )

    train = load_split(RAW_DIR / "X_train.csv", RAW_DIR / "y_train.csv", "train")
    test = load_split(RAW_DIR / "X_test.csv", RAW_DIR / "y_test.csv", "test")
    original_train_rows, original_test_rows = len(train), len(test)

    all_data = pd.concat([train, test], ignore_index=True)
    all_data["normalized_text"] = all_data["text"].map(normalize_text)

    if all_data["text"].isna().any() or all_data["normalized_text"].eq("").any():
        raise ValueError("Missing or empty ticket texts found; inspect raw files before proceeding")

    unknown_labels = sorted(set(all_data["category_truth"]) - set(CLASS_MAPPING))
    if unknown_labels:
        raise ValueError(f"Unexpected source labels: {unknown_labels}")

    label_counts = all_data.groupby("normalized_text")["category_truth"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    conflicting_rows = int(all_data["normalized_text"].isin(conflicting_texts).sum())

    train = train.assign(normalized_text=train["text"].map(normalize_text))
    test = test.assign(normalized_text=test["text"].map(normalize_text))

    train = train.loc[~train["normalized_text"].isin(conflicting_texts)].copy()
    test = test.loc[~test["normalized_text"].isin(conflicting_texts)].copy()

    train_before_dedup = len(train)
    test_before_dedup = len(test)
    train = train.drop_duplicates(subset="normalized_text", keep="first").copy()
    test = test.drop_duplicates(subset="normalized_text", keep="first").copy()
    train_internal_duplicates_removed = train_before_dedup - len(train)
    test_internal_duplicates_removed = test_before_dedup - len(test)

    test_texts = set(test["normalized_text"])
    overlap_mask = train["normalized_text"].isin(test_texts)
    train_test_overlap_removed = int(overlap_mask.sum())
    train = train.loc[~overlap_mask].copy()

    for frame in (train, test):
        frame["target_category"] = frame["category_truth"].map(CLASS_MAPPING)
        frame.drop(columns=["normalized_text", "split"], inplace=True)
        frame.reset_index(drop=True, inplace=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    report = {
        "source": "Zenodo Classification of IT Support Tickets v2",
        "source_url": "https://zenodo.org/records/7648117",
        "normalization_for_duplicate_detection": "Unicode NFKC, casefold, whitespace collapse",
        "original": {
            "train_rows": original_train_rows,
            "test_rows": original_test_rows,
            "total_rows": original_train_rows + original_test_rows,
        },
        "duplicate_analysis_before_cleaning": {
            "train": duplicate_stats(pd.concat([
                load_split(RAW_DIR / "X_train.csv", RAW_DIR / "y_train.csv", "train").assign(
                    normalized_text=lambda d: d["text"].map(normalize_text)
                )
            ], ignore_index=True)),
            "test": duplicate_stats(pd.concat([
                load_split(RAW_DIR / "X_test.csv", RAW_DIR / "y_test.csv", "test").assign(
                    normalized_text=lambda d: d["text"].map(normalize_text)
                )
            ], ignore_index=True)),
            "conflicting_normalized_text_groups": len(conflicting_texts),
            "rows_in_conflicting_groups": conflicting_rows,
        },
        "cleaning": {
            "train_internal_duplicate_rows_removed": train_internal_duplicates_removed,
            "test_internal_duplicate_rows_removed": test_internal_duplicates_removed,
            "train_rows_removed_due_to_test_overlap": train_test_overlap_removed,
            "conflicting_group_rows_removed": conflicting_rows,
        },
        "final": {
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_class_counts": train["target_category"].value_counts().sort_index().to_dict(),
            "test_class_counts": test["target_category"].value_counts().sort_index().to_dict(),
            "remaining_train_test_text_overlap": len(
                set(train["text"].map(normalize_text)) & set(test["text"].map(normalize_text))
            ),
        },
        "class_mapping": CLASS_MAPPING,
    }

    with (PROCESSED_DIR / "data_quality_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with (PROCESSED_DIR / "class_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(CLASS_MAPPING, f, ensure_ascii=False, indent=2)

    print("Data preparation completed.")
    print(f"Train: {len(train)} rows; Test: {len(test)} rows")
    print("Train class counts:")
    print(train["target_category"].value_counts().sort_index().to_string())
    print("Test class counts:")
    print(test["target_category"].value_counts().sort_index().to_string())
    print(f"Report: {PROCESSED_DIR / 'data_quality_report.json'}")

if __name__ == "__main__":
    main()
