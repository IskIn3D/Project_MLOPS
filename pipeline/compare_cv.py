from __future__ import annotations
import hashlib, json, platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline, FeatureUnion

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'data/processed/train.csv'
EVAL = ROOT / 'data/eval/eval_v1.csv'
OUT = ROOT / 'artifacts/model_selection'
SEED = 17
FOLDS = 5
THRESHOLD = 0.70


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_models():
    return {
        'word_lr_default': Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ('clf', LogisticRegression(max_iter=3000, random_state=SEED, C=1.0)),
        ]),
        'word_lr_balanced': Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ('clf', LogisticRegression(max_iter=3000, random_state=SEED, C=1.0, class_weight='balanced')),
        ]),
        'word_lr_balanced_c2': Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ('clf', LogisticRegression(max_iter=3000, random_state=SEED, C=2.0, class_weight='balanced')),
        ]),
        'char_lr_balanced': Pipeline([
            ('tfidf', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=180000)),
            ('clf', LogisticRegression(max_iter=3000, random_state=SEED, C=1.0, class_weight='balanced')),
        ]),
        'word_char_lr_balanced': Pipeline([
            ('features', FeatureUnion([
                ('word', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=180000)),
                ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=180000)),
            ])),
            ('clf', LogisticRegression(max_iter=3000, random_state=SEED, C=1.0, class_weight='balanced')),
        ]),
        'word_complement_nb': Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ('clf', ComplementNB(alpha=0.5)),
        ]),
    }


def main():
    if not TRAIN.exists() or not EVAL.exists():
        raise FileNotFoundError('Expected train.csv and eval_v1.csv were not found')
    train = pd.read_csv(TRAIN)
    ev = pd.read_csv(EVAL)
    if train[['text', 'target_category']].isna().any().any():
        raise ValueError('Missing values in training text/labels')
    if ev[['text', 'expected_category']].isna().any().any():
        raise ValueError('Missing values in eval text/labels')
    X = train.text.astype(str)
    y = train.target_category.astype(str)
    Xe = ev.text.astype(str)
    ye = ev.expected_category.astype(str)
    classes = sorted(y.unique())
    if set(ye.unique()) != set(classes):
        raise ValueError('Train/eval class sets differ')

    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scoring = {'macro_f1': 'f1_macro', 'accuracy': 'accuracy'}
    cv_results = {}
    models = build_models()

    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False)
        f1s = scores['test_macro_f1']
        accs = scores['test_accuracy']
        cv_results[name] = {
            'fold_macro_f1': [round(float(v), 6) for v in f1s],
            'macro_f1_mean': round(float(np.mean(f1s)), 6),
            'macro_f1_std': round(float(np.std(f1s, ddof=1)), 6),
            'fold_accuracy': [round(float(v), 6) for v in accs],
            'accuracy_mean': round(float(np.mean(accs)), 6),
            'fit_time_mean_seconds': round(float(np.mean(scores['fit_time'])), 4),
        }

    selected_name = sorted(cv_results, key=lambda n: (-cv_results[n]['macro_f1_mean'], n))[0]
    selected = build_models()[selected_name]
    selected.fit(X, y)
    pred = selected.predict(Xe)
    proba = selected.predict_proba(Xe)
    eval_f1 = f1_score(ye, pred, labels=classes, average='macro', zero_division=0)
    eval_acc = accuracy_score(ye, pred)
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / 'candidate_cv.joblib'
    joblib.dump(selected, model_path)

    pred_df = ev[['eval_id', 'source_id', 'expected_category', 'scenario_type']].copy()
    pred_df['predicted_category'] = pred
    pred_df['confidence'] = proba.max(axis=1).round(6)
    pred_df['is_correct'] = pred_df.expected_category == pred_df.predicted_category
    pred_df.to_csv(OUT / 'eval_v1_predictions.csv', index=False)
    errors = pred_df.loc[~pred_df.is_correct].copy()
    errors.insert(4, 'text', Xe.loc[errors.index].values)
    errors.to_csv(OUT / 'eval_v1_errors.csv', index=False)

    report = classification_report(ye, pred, labels=classes, output_dict=True, zero_division=0)
    result = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'dataset_version': 'cleaned_v1', 'eval_version': 'eval_v1',
        'seed': SEED, 'cv': {'type': 'StratifiedKFold', 'n_splits': FOLDS, 'shuffle': True, 'random_state': SEED},
        'training_rows': int(len(train)), 'eval_rows': int(len(ev)),
        'python_version': platform.python_version(), 'scikit_learn_version': sklearn.__version__,
        'input_sha256': {'train.csv': sha256(TRAIN), 'eval_v1.csv': sha256(EVAL)},
        'selection_rule': 'Highest mean 5-fold CV Macro F1 on training data only; no holdout access.',
        'cv_results': cv_results, 'selected_model': selected_name,
        'eval_v1_check': {
            'macro_f1': round(float(eval_f1), 6), 'accuracy': round(float(eval_acc), 6),
            'correct': int((ye.to_numpy() == pred).sum()), 'total': int(len(ye)),
            'classification_report': report,
            'quality_gate_threshold': THRESHOLD,
            'status': 'PASSED' if eval_f1 >= THRESHOLD else 'BLOCKED',
            'note': 'eval_v1 - это небольшой регрессионный/базовый проверочный набор (smoke benchmark); он не используется для подбора гиперпараметров. Независимая отложенная выборка (holdout set) не задействовалась.'
        },
        'model_artifact': str(model_path.relative_to(ROOT)),
    }
    (OUT / 'model_selection.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

    lines = [
        '# Сравнение моделей с кросс-валидацией', '',
        '## Методика',
        f'- Только обучающая выборка: {len(train)} строк.',
        f'- StratifiedKFold: {FOLDS} фолдов, shuffle=True, random_state={SEED}.',
        '- Векторизаторы обучаются внутри каждого фолда через sklearn Pipeline.',
        '- Holdout из 537 строк скриптом не читается.',
        '- Выбор конфигурации выполняется только по среднему CV Macro F1.', '',
        '## Результаты CV',
        '| Конфигурация | Macro F1, среднее ± std | Accuracy, среднее |',
        '|---|---:|---:|'
    ]
    for n in sorted(cv_results, key=lambda n: -cv_results[n]['macro_f1_mean']):
        r = cv_results[n]
        lines.append(f"| {n} | {r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} | {r['accuracy_mean']:.3f} |")
    lines += ['', f'**Выбрана:** `{selected_name}`.', '', '## Контроль на eval_v1',
              f"- Macro F1: {eval_f1:.3f}; Accuracy: {eval_acc:.3f}; правильных ответов: {(ye.to_numpy() == pred).sum()}/{len(ye)}.",
              f"- Quality Gate (порог {THRESHOLD:.2f}): **{'PASSED' if eval_f1 >= THRESHOLD else 'BLOCKED'}**.",
              '- Этот небольшой набор используется как regression/smoke check, а не для выбора параметров.',
              '- Независимый holdout не использовался в данном эксперименте.', '',
              '## Ограничения',
              '- Объём данных небольшой, а классы несбалансированы; CV-оценка имеет неопределённость.',
              '- Стратификация сохраняет доли классов, но не гарантирует независимость похожих шаблонов между фолдами.',
              '- Ошибки и возможные проблемы разметки требуют экспертной проверки; автоматически менять метки нельзя.', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({
        'cv_ranked': [{'model': n, **cv_results[n]} for n in sorted(cv_results, key=lambda n: -cv_results[n]['macro_f1_mean'])],
        'selected_model': selected_name, 'eval_v1_macro_f1': round(float(eval_f1), 6),
        'eval_v1_accuracy': round(float(eval_acc), 6), 'eval_v1_errors': int((ye.to_numpy() != pred).sum()),
        'quality_gate': result['eval_v1_check']['status'], 'output_dir': str(OUT)
    }, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
