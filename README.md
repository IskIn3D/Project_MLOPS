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

### 10.1. Требования

Для запуска проекта необходимы:

- Git;
- Python с поддержкой используемых зависимостей;
- Docker Desktop с Docker Compose;
- доступ к интернету для загрузки Docker-образов и Python-пакетов.

### 10.2. Получение проекта

```bash
git clone https://github.com/IskIn3D/Project_MLOPS.git
cd Project_MLOPS
```

### 10.3. Настройка переменных окружения

Создать локальный файл `.env` на основе шаблона:

```cmd
copy .env.example .env
notepad .env
```

Заполнить переменные:

```dotenv
AIRFLOW_ADMIN_CREDENTIALS=admin:admin
AIRFLOW_JWT_SECRET=<сгенерированный-секрет>
POSTGRES_PASSWORD=<надёжный-пароль>
```

`AIRFLOW_ADMIN_CREDENTIALS` задаёт пользователя и роль Airflow Simple Auth Manager. Пароль пользователя генерируется Airflow автоматически. Его можно получить из файла:

```bash
docker compose exec airflow-apiserver cat /opt/airflow/logs/simple_auth_manager_passwords.json.generated
```

Файл `.env` содержит секреты и не должен добавляться в Git.

### 10.4. Запуск Docker-инфраструктуры

Сборка образов:

```bash
docker compose build
```

Запуск PostgreSQL:

```bash
docker compose up -d postgres
```

Инициализация базы данных Airflow:

```bash
docker compose run --rm airflow-init
```

Запуск API и компонентов Airflow:

```bash
docker compose up -d api airflow-apiserver airflow-scheduler airflow-dag-processor airflow-triggerer
```

Проверка состояния контейнеров:

```bash
docker compose ps
```

Основные адреса сервисов:

| Компонент | Адрес |
|---|---|
| REST API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Airflow UI | http://localhost:8080 |

Для запуска ML-конвейера через Airflow:

1. Открыть Airflow UI: http://localhost:8080.
2. Войти под пользователем `admin`, используя автоматически сгенерированный пароль из файла `simple_auth_manager_passwords.json.generated`.
3. Найти DAG `helpdesk_ml_pipeline`.
4. При необходимости снять паузу с DAG.
5. Нажать Trigger DAG для запуска конвейера.

Конвейер выполняет задачи в следующем порядке:

`prepare → evaluate → validate → publish`.

Результаты выполнения и состояние задач доступны в интерфейсе Airflow.

Проверка API:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/version
```

### 10.5. Запуск MLflow

Создание виртуального окружения и установка зависимостей:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Запуск регистрации моделей и метрик:

```bash
python -m pipeline.run_mlflow_experiment
```

Скрипт регистрирует baseline и candidate в эксперименте `helpdesk_ticket_classification`, сохраняет Runs и версии моделей в Model Registry. Отчёт выполнения записывается в `artifacts/mlflow/mlflow_runs.json`.

Для принудительного создания новых Runs и версий моделей:

```bash
python -m pipeline.run_mlflow_experiment --force
```

Запуск интерфейса MLflow в отдельном терминале:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Интерфейс доступен по адресу http://127.0.0.1:5000.

Локальная база `mlflow.db` создаётся при первом запуске. История экспериментов и зарегистрированные версии моделей не хранятся в Git и формируются заново при развёртывании чистого клона.

### 10.6. Запуск тестов

```bash
python -m pytest -q
```

### 10.7. Остановка сервисов

Остановка контейнеров:

```bash
docker compose down
```

Команда сохраняет Docker volumes с данными PostgreSQL и Airflow. Для полного удаления данных вместе с volumes используется `docker compose down -v`; это приведёт к потере истории Airflow и данных PostgreSQL.

## 11. Проверка качества и управление релизами

### 11.1. Отдельный запуск Quality Gate

Проверка качества модели может выполняться независимо от Airflow:

```bash
python -m pipeline.quality_gate --metrics-file artifacts/evaluation/eval_metrics.json --metric-path models.candidate.macro_f1 --threshold 0.70 --model-name candidate --output artifacts/quality_gate/quality_gate_report.json
```

В качестве основной метрики используется Macro F1. Порог допуска к публикации — `0.70`.

Результат проверки сохраняется в `artifacts/quality_gate/quality_gate_report.json`.

### 11.2. Управление релизами

Управление публикацией, проверкой целостности и откатом моделей реализовано в `pipeline/release_management.py` и интегрировано с задачей `publish` в Airflow.

Артефакты релизов сохраняются в `artifacts/releases/`.

Публикация модели разрешается только при успешном прохождении Quality Gate и проверок целостности артефактов.

### 11.3. Полный конвейер

Полный цикл обработки запускается через Airflow DAG `helpdesk_ml_pipeline`.

Последовательность задач:

`prepare → evaluate → validate → publish`.

Состояние выполнения, журналы задач и результат публикации доступны в Airflow UI.

## 12. Тестирование и CI

Автоматические тесты покрывают:

- подготовку и проверку данных;
- вычисление метрик и Quality Gate;
- загрузку модели и REST API;
- мониторинг предсказаний;
- задачи Airflow;
- управление релизами и проверку целостности артефактов.

Локальный запуск тестов:

```bash
python -m pytest -q
```

В GitHub Actions настроен CI workflow:

`.github/workflows/ci.yml`

Workflow выполняет автоматические проверки при изменениях в репозитории. Актуальный статус проверок и история запусков доступны во вкладке Actions репозитория.

На момент подготовки документации последний подтверждённый локальный результат: **76 passed, 2 warnings**.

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

Паспорт проекта: `project_passport.md`.