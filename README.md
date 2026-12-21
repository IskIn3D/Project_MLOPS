# Help Desk Ticket Classifier

Проект по дисциплине «Жизненный цикл моделей ML».

Система многоклассовой классификации текстовых обращений в IT-службу поддержки (Help Desk). Решение автоматически определяет категорию обращения и предоставляет предсказание через REST API.

## 1. Цель проекта

Разработка воспроизводимого MLOps-конвейера полного цикла: от подготовки данных и обучения моделей до проверки качества, регистрации, публикации, обслуживания и отката модели.

Система предназначена для вспомогательной маршрутизации обращений и не заменяет специалиста технической поддержки.

## 2. Целевые категории

Используются пять классов:

- `Access & Permissions` - учётные записи и права доступа;
- `General IT Support` - общие IT-вопросы;
- `Hardware & Peripherals` - оборудование и периферийные устройства;
- `Software` - программное обеспечение;
- `Storage` - файловые ресурсы и хранилища.

## 3. Данные и модели

Источник данных: [Zenodo - Classification of IT Support Tickets](https://zenodo.org/records/7648117), лицензия CC BY 4.0.

В проекте используются baseline и candidate:

| Модель | Подход |
|---|---|
| Baseline | TF-IDF (униграммы) + Multinomial Naive Bayes |
| Candidate | TF-IDF (word/char признаки) + Logistic Regression |

Основная метрика - Macro F1. Дополнительно рассчитываются Accuracy, Precision, Recall, F1-score по классам и анализ ошибок.

Eval-набор содержит 15 примеров. Для дополнительной проверки используется holdout-выборка.

### Результаты экспериментов

| Показатель | Baseline | Candidate |
|---|---:|---:|
| Eval Macro F1 | 0.275824 | 0.739048 |
| Eval Accuracy | 0.333333 | 0.733333 |

Candidate также показала Macro F1 = 0.759545 на holdout-выборке.

Результаты зафиксированы в `artifacts/evaluation/` и `artifacts/holdout_evaluation/`.

## 4. Архитектура MLOps

Основные компоненты:

- **scikit-learn** - обучение и инференс;
- **MLflow Tracking и Model Registry** - эксперименты, метрики, параметры и версии моделей;
- **Apache Airflow** - оркестрация конвейера;
- **FastAPI** - REST API для инференса;
- **Docker Compose** - контейнеризация сервисов;
- **pytest** - автоматические тесты;
- **GitHub Actions** - CI.

Конвейер Airflow `helpdesk_ml_pipeline` состоит из задач:

`prepare → evaluate → validate → publish`

Публикация разрешается только после прохождения Quality Gate и проверок целостности артефактов.

## 5. Quality Gate

Минимальный порог качества:

**Macro F1 ≥ 0.70**

Проверка выполняется по метрике `models.candidate.macro_f1`.

При невыполнении условия публикация блокируется. Проверки релизов дополнительно контролируют метрики, lineage и SHA-256 артефактов.

## 6. MLflow

Эксперименты сохраняются в `helpdesk_ticket_classification`.

Зарегистрированные модели:

- `helpdesk_baseline`;
- `helpdesk_candidate`.

Локальная база MLflow - `mlflow.db`.

В Registry проверена версия `helpdesk_candidate` со статусом `READY`, Macro F1 = 0.739048 и порогом Quality Gate = 0.70.

## 7. Управление релизами

Модуль `pipeline/release_management.py` обеспечивает:

- создание релиза;
- проверку релиза и целостности файлов;
- активацию версии;
- откат к предыдущей версии.

Активная версия хранится в `artifacts/releases/active_release.json`.

После проверки rollback API был перезапущен и подтвердил загрузку исходной версии со статусом `ready`.

## 8. REST API

Сервис реализован на FastAPI.

Endpoints:

| Метод | Endpoint | Назначение |
|---|---|---|
| GET | `/health` | Проверка состояния сервиса |
| GET | `/version` | Информация о версии сервиса и модели |
| POST | `/predict` | Классификация обращения |

API проверяет входной текст, ограничивает его длину, формирует идентификатор запроса и возвращает предсказание, confidence и версию модели.

Документация API доступна по адресу `http://localhost:8000/docs` при запущенном сервисе.

## 9. Мониторинг

Модуль `monitoring/` собирает структурированные события инференса.

Сохраняются идентификатор запроса, время, задержка, статус, версия модели, confidence и предсказанный класс.

Сырые тексты обращений в журнал мониторинга не записываются.

Основные результаты мониторинга формируются в:

- `artifacts/monitoring/reports/monitoring_report.json`;
- `artifacts/monitoring/reports/monitoring_report.md`.

Текущая реализация обеспечивает сбор событий и формирование отчётов. Автоматическая оценка качества по отложенным истинным меткам и автоматический запуск переобучения не заявляются как реализованные функции.

## 10. Запуск проекта

Необходимы Python и Docker Desktop с Docker Compose.

Установка зависимостей для локальной работы:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Перед запуском контейнеров настройте переменные окружения на основе `.env.example`.

Запуск сервисов:

```bash
docker compose up -d --build
```

Проверка API:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/version
```

Открыть Swagger UI:

`http://localhost:8000/docs`

Проверка тестов:

```bash
python -m pytest -q
```

## 11. Проверка качества и релизов

Quality Gate можно запустить отдельно:

```bash
python -m pipeline.quality_gate --metrics-file artifacts/evaluation/eval_metrics.json --metric-path models.candidate.macro_f1 --threshold 0.70 --model-name candidate --output artifacts/quality_gate/quality_gate_report.json
```

Управление релизами реализовано в `pipeline/release_management.py`.

Airflow используется для запуска полного конвейера, включая проверку качества и публикацию.

## 12. Тестирование и CI

Автоматические тесты покрывают подготовку данных, проверки качества, работу API, загрузку модели, мониторинг, Airflow и управление релизами.

В GitHub Actions настроен CI workflow:

`.github/workflows/ci.yml`

Последний подтверждённый локальный результат: **76 passed, 2 warnings**. Успешное выполнение CI также подтверждено в GitHub Actions.

## 13. Структура проекта

```text
app/                         API и загрузка модели
dags/                        Airflow DAG
data/                        Исходные и подготовленные данные
docker/                      Dockerfile сервисов
monitoring/                  Мониторинг и отчёты
pipeline/                    ML pipeline и управление релизами
artifacts/evaluation/         Результаты оценки
artifacts/quality_gate/       Отчёты Quality Gate
artifacts/lineage/            Метаданные происхождения модели
artifacts/releases/           Опубликованные релизы
artifacts/holdout_evaluation/ Holdout-оценка
tests/                       Автоматические тесты
```

## 14. Безопасность и ограничения

- Система предназначена для вспомогательной маршрутизации обращений.
- Низкоуверенные и неоднозначные предсказания требуют ручной проверки.
- Confidence не гарантирует корректность классификации без отдельной калибровки.
- В мониторинг не записывается исходный текст обращения.
- Возможны дисбаланс классов и изменение распределения входящих данных.
- Автоматический retraining по результатам мониторинга не входит в подтверждённый функционал.

## 15. Воспроизводимость

Для экспериментов фиксируются параметры моделей, версии данных, метрики, Git commit, версии библиотек и lineage.

Артефакты экспериментов, оценки качества и релизов хранятся в каталоге `artifacts/`.

## 16. Репозиторий

GitHub: https://github.com/IskIn3D/Project_MLOPS

Спецификация проекта: `project_specification.md`.

Паспорт модели: `MODEL_CARD.md`.