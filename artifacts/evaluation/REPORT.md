# Отчёт по обучению и первичной оценке моделей

## Методика
- Обучающая выборка: `data/processed/train.csv` (918 строк).
- Eval: `data/eval/eval_v1.csv` (15 строк, по 3 на каждый из 5 классов).
- Независимый holdout `data/processed/test.csv` (537 строк) на этом этапе не использовался.
- Seed: `17`; Macro F1 - основная метрика; порог Quality Gate - `0.75`.

## Результаты

| Модель | Macro F1 | Accuracy | Верных ответов | Ошибок |
|---|---:|---:|---:|---:|
| baseline | 0.276 | 0.333 | 5/15 | 10 |
| candidate | 0.599 | 0.600 | 9/15 | 6 |

## Решение Quality Gate

Candidate Macro F1 = **0.599**, что ниже порога **0.75**. Статус: **BLOCKED**. Публикация модели запрещена.

## Ошибки candidate

В candidate зафиксировано 6 ошибок. Ниже приведены все ошибочные примеры (сокращённые описания; полные тексты находятся в `error_analysis.csv`).

- **eval-001 (typical)**: ожидалось `Access & Permissions`, получено `General IT Support`; confidence=0.419. Текст: User [EMAIL] locked out
- **eval-003 (multilingual)**: ожидалось `Access & Permissions`, получено `Software`; confidence=0.319. Текст: Cancelamento Usuário e Acessos Glauco Santos BahiaPor gentileza efetuar o cancelamento do usuário do Glauco Santos Bahia e criar aliás para e-mail do [NAME]. conforme termo em anexo. Obrigada!
- **eval-008 (multilingual)**: ожидалось `Hardware & Peripherals`, получено `Software`; confidence=0.360. Текст: pROBLEMAS[LOCATION]IMPRENSSORABom dia. A impressora não esta disponivel na minha maquina
- **eval-009 (ambiguous)**: ожидалось `Hardware & Peripherals`, получено `Software`; confidence=0.441. Текст: [TICKET ID] - New Support Ticket received - Malfunction [SERVER]
- **eval-012 (complex)**: ожидалось `Software`, получено `General IT Support`; confidence=0.381. Текст: [NAME] and [NAME]Hello. When [NAME] replies all to an email he receives a copy of the email he just sent. I believe this is due to the way his email is setup. as a distribution list (figure 1). I suspect this issue is affecting all the u...
- **eval-015 (complex)**: ожидалось `Storage`, получено `Software`; confidence=0.343. Текст: Criar pasta na redeBoa tarde. Favor criar uma pasta na rede no qual todos possam ter acesso ao protocolo das notas fiscais enviadas a contabilidade para lançamento. Neste arquivo preciso que seja liberado para manipulação de dados os usu...

## Предварительная интерпретация

1. Короткие обращения (`User ... locked out`) содержат мало контекста и плохо отделяются от общей IT-поддержки.
2. Португалоязычные обращения и смешение языков приводят к ошибкам: словарь TF-IDF в основном опирается на совпадения токенов, а не на смысл.
3. Некоторые тикеты с шаблонными заголовками или описанием нескольких проблем неоднозначны для одной метки.
4. Candidate улучшил результат относительно baseline, но 15 примеров - слишком маленькая выборка для надёжной оценки обобщающей способности. Результат следует считать предварительным.

## Следующие действия

- Не подбирать параметры многократно под `eval_v1`: это приведёт к переобучению на eval.
- Зафиксировать обе модели и текущий заблокированный результат.
- На следующем этапе отдельно исследовать ошибки и после фиксации подхода выполнить независимую оценку на 537 строках holdout.
- Не публиковать candidate до прохождения Quality Gate и независимой проверки.
