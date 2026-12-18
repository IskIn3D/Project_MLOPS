from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Служебные слова и часто встречающиеся в IT-заявках термины, обладающие относительно высокой значимостью. Взято из интернета, надеюсь соответсвует реальности.
LEXICONS = {
    "en": set("the a an and or but for to from with without of in on at by is are was were be been being have has had do does did can could cannot not this that these those it user users please your you my we they he she new remove create access folder file share shared mailbox account password printer computer laptop system issue problem error unable need request following".split()),
    "pt": set("o a os as um uma uns umas e ou mas para de do da dos das em no na nos nas por com sem é são foi está estão ser ter não que usuário utilizador acesso pasta ficheiro arquivo correio email senha computador impressora novo nova remover criar precisa preciso favor erro problema consegue entrar funciona configuração".split()),
    "es": set("el la los las un una unos unas y o pero para de del al en por con sin es son fue está están ser tener no que usuario acceso carpeta archivo correo contraseña ordenador equipo impresora nuevo nueva quitar crear necesita favor error problema puede entrar funciona configuración".split()),
    "de": set("der die das ein eine einer eines und oder aber für von zu mit ohne im in am auf ist sind war waren nicht kein keine dass benutzer zugriff ordner datei freigabe konto passwort rechner drucker computer neu entfernen erstellen bitte fehler problem kann funktioniert".split()),
    "fr": set("le la les un une des et ou mais pour de du dans sur avec sans est sont était pas ne que utilisateur accès dossier fichier courrier mot passe ordinateur imprimante nouveau nouvelle supprimer créer veuillez erreur problème peut fonctionne".split()),
}

TOKEN_RE = re.compile(r"[a-zà-ÿ]+", re.IGNORECASE)


def detect_language(value: object) -> tuple[str, float, dict[str, int]]:
    text = str(value or "").casefold()
    tokens = TOKEN_RE.findall(text)
    scores = {lang: sum(token in words for token in tokens) for lang, words in LEXICONS.items()}
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_lang, best_score = ranked[0]
    second_score = ranked[1][1]
    # Conservative threshold: short/templated texts should remain undetermined.
    if len(tokens) < 4 or best_score < 2 or best_score - second_score < 1:
        return "und", 0.0, scores
    # This is a normalized lexical score, NOT a calibrated probability.
    confidence = best_score / max(sum(scores.values()), 1)
    return best_lang, round(confidence, 4), scores


def main() -> None:
    frames = []
    for split in ("train", "test"):
        path = PROCESSED_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Не найден {path}. Сначала запустите pipeline/prepare_data.py")
        frame = pd.read_csv(path)
        required = {"id", "text", "target_category"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{path.name}: ожидались столбцы {sorted(required)}")
        frame = frame[["id", "text", "target_category"]].copy()
        frame["split"] = split
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    detected = data["text"].apply(detect_language)
    data["language"] = detected.apply(lambda x: x[0])
    data["lexical_score"] = detected.apply(lambda x: x[1])
    data["language_evidence"] = detected.apply(lambda x: json.dumps(x[2], ensure_ascii=False))

    total = len(data)
    overall = data["language"].value_counts().rename_axis("language").reset_index(name="count")
    overall["share"] = (overall["count"] / total).round(4)
    by_split = pd.crosstab(data["split"], data["language"]).reset_index()
    by_class = pd.crosstab(data["target_category"], data["language"]).reset_index()
    by_class_split = pd.crosstab([data["split"], data["target_category"]], data["language"]).reset_index()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED_DIR / "language_annotated.csv", index=False)
    overall.to_csv(PROCESSED_DIR / "language_distribution.csv", index=False)
    by_class.to_csv(PROCESSED_DIR / "language_by_class.csv", index=False)

    report = {
        "method": "deterministic lexical heuristic; not a trained language-identification model",
        "languages": {"en": "English", "pt": "Portuguese", "es": "Spanish", "de": "German", "fr": "French", "und": "Undetermined"},
        "total_rows": total,
        "overall": overall.to_dict(orient="records"),
        "by_split": by_split.to_dict(orient="records"),
        "by_class": by_class.to_dict(orient="records"),
        "by_class_and_split": by_class_split.to_dict(orient="records"),
        "undetermined_count": int((data["language"] == "und").sum()),
        "limitations": [
            "В кратких темах обращений и стандартных шаблонах может быть недостаточно языковых данных",
            "Технические термины, имена, плейсхолдеры и многоязычный текст могут привести к ошибкам при лексическом сопоставлении",
            "Показатель `lexical_score` не является откалиброванной вероятностью, поэтому его не следует воспринимать как меру уверенности",
            "В ходе этой проверки строки не удаляются и не переводятся",
            "Перед принятием решений относительно языковой политики стоит изучить выборочные примеры для каждого из определенных языков",
        ],
    }
    with (ARTIFACTS_DIR / "language_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Analyzed rows: {total}")
    print("\nOverall language distribution:")
    print(overall.to_string(index=False))
    print("\nBy split:")
    print(by_split.to_string(index=False))
    print("\nBy target category:")
    print(by_class.to_string(index=False))
    print(f"\nUndetermined: {report['undetermined_count']} / {total}")
    print("\nOutputs written:")
    print(PROCESSED_DIR / "language_annotated.csv")
    print(PROCESSED_DIR / "language_distribution.csv")
    print(PROCESSED_DIR / "language_by_class.csv")
    print(ARTIFACTS_DIR / "language_analysis.json")


if __name__ == "__main__":
    main()
