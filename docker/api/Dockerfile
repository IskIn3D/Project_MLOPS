FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt requirements-api.txt ./

RUN pip install --no-cache-dir -r requirements-api.txt \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p artifacts/models artifacts/evaluation \
       artifacts/quality_gate artifacts/lineage \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser pipeline/ ./pipeline/
COPY --chown=appuser:appuser monitoring/ ./monitoring/

COPY --chown=appuser:appuser \
    artifacts/models/candidate.joblib \
    ./artifacts/models/candidate.joblib

COPY --chown=appuser:appuser \
    artifacts/evaluation/eval_metrics.json \
    ./artifacts/evaluation/eval_metrics.json

COPY --chown=appuser:appuser \
    artifacts/quality_gate/quality_gate_report.json \
    ./artifacts/quality_gate/quality_gate_report.json

COPY --chown=appuser:appuser \
    artifacts/lineage/run_manifest.json \
    ./artifacts/lineage/run_manifest.json

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
