from pathlib import Path
import pandas as pd
import  json, re, unicodedata

ROOT=Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
E = ROOT / "data" / "eval"
A = ROOT / "artifacts"
SELECTION = [
  (1433, 'Access & Permissions', 'typical', 'Short account-lockout request.'),
  (1418, 'Access & Permissions', 'boundary', 'Missing Active Directory group; access-management wording.'),
  (9767, 'Access & Permissions', 'multilingual', 'Portuguese request to cancel a user and associated access.'),
  (977, 'General IT Support', 'ambiguous', 'Short iPad/Wi-Fi issue with limited context.'),
  (799, 'General IT Support', 'edge_case', 'Automated system lifecycle/security notification.'),
  (1144, 'General IT Support', 'multilingual', 'Short Portuguese computer/accounting request.'),
  (1039, 'Hardware & Peripherals', 'typical', 'Printer-driver installation request.'),
  (6661, 'Hardware & Peripherals', 'multilingual', 'Portuguese printer availability problem.'),
  (882, 'Hardware & Peripherals', 'ambiguous', 'Vague malfunction report without device details.'),
  (1083, 'Software', 'typical', 'Request to reinstall a desktop utility.'),
  (1007, 'Software', 'boundary', 'PDF files opening in WordPad; file-format/application boundary.'),
  (4482, 'Software', 'complex', 'Detailed email/distribution-list behavior problem.'),
  (237, 'Storage', 'typical', 'Structured file-share access request.'),
  (6694, 'Storage', 'boundary', 'Access problem involving a mapped drive and shared folders.'),
  (2665, 'Storage', 'complex', 'Create shared network folder with different permission levels.')
]

def norm(x):
    return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",str(x))).strip().casefold()

def main():
    train = pd.read_csv(P / "train.csv")
    source_test = P / "test_before_eval_split.csv"
    test = pd.read_csv(source_test if source_test.exists() else P / "test.csv")
    rows = []

    for n,(sid,cat,scenario,note) in enumerate(SELECTION,1):
        m = test.loc[test.id == sid]
        if len(m) != 1:
           raise ValueError(f"Expected one row for id={sid}; found {len(m)}")
        
        r = m.iloc[0]

        if r.target_category != cat:
           raise ValueError(f"Label mismatch for {sid}")
        
        rows.append({
           "eval_id": f"eval-{n:03d}",
           "source_id": int(sid),
           "text": r.text,
           "expected_category": cat,
           "scenario_type": scenario,
           "selection_note": note,
           "dataset_version": "eval_v1"
        })

    ev = pd.DataFrame(rows)

    if len(ev) != 15 or not ev.expected_category.value_counts().eq(3).all():
        raise ValueError("Expected 15 rows, 3 per class")
    if set(train.text.map(norm)) & set(ev.text.map(norm)):
        raise ValueError("Train/eval text overlap")
    
    E.mkdir(parents=True,exist_ok=True)
    A.mkdir(parents=True,exist_ok=True)

    audit = P / "test_before_eval_split.csv"

    if not audit.exists():
        test.to_csv(audit,index=False)
    ev.to_csv(E/"eval_v1.csv",index=False)
    remaining = test.loc[~test.id.isin(set(ev.source_id))].copy()
    remaining.to_csv(P/"test.csv",index=False)
    manifest={
        "eval_version" : "eval_v1",
        "size" : len(ev),
        "class_counts" : ev.expected_category.value_counts().sort_index().to_dict(),
        "source_ids" : ev.source_id.tolist(),
        "leakage_check" : {
            "eval_train_normalized_text_overlap" : 0,
            "eval_examples_removed_from_test" : len(ev),
            "remaining_test_rows" : len(remaining)
        },
        "notes" : [
            "Файл test_before_eval_split.csv пересекается с eval_v1 и предназначен только для аудита.",
            "15 примеров - это лишь небольшой проверочный набор (smoke benchmark), а не надежная оценка обобщающей способности.",
            "Некорректные входные данные для API тестируются отдельно.",
        ]
    }
    (A / "eval_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"eval_rows" : len(ev), "remaining_test_rows" : len(remaining), "class_counts" : manifest["class_counts"], "train_eval_overlap" : 0}, ensure_ascii=False, indent=2))


if __name__=="__main__":
    main()
