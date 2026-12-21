from pathlib import Path
import os


ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_NAME = os.getenv("MODEL_NAME", "candidate")

MODEL_PATH = ROOT_DIR / "artifacts" / "models" / f"{MODEL_NAME}.joblib"
METRICS_PATH = ROOT_DIR / "artifacts" / "evaluation" / "eval_metrics.json"
QUALITY_GATE_PATH = (
    ROOT_DIR / "artifacts" / "quality_gate" / "quality_gate_report.json"
)
LINEAGE_PATH = ROOT_DIR / "artifacts" / "lineage" / "run_manifest.json"

HOLDOUT_METRICS_PATH = (
    ROOT_DIR / "artifacts" / "holdout_evaluation" / "holdout_metrics.json"
)

EXPECTED_QUALITY_GATE_THRESHOLD = 0.70

APP_NAME = "Helpdesk Ticket Classifier API"
APP_VERSION = "0.1.0"

MAX_TEXT_LENGTH = 10_000
MIN_TEXT_LENGTH = 1

MONITORING_EVENTS_PATH = Path(
    os.getenv(
        "MONITORING_EVENTS_PATH",
        str(
            ROOT_DIR
            / "artifacts"
            / "monitoring"
            / "events"
            / "predictions.jsonl"
        ),
    )
)

MONITORING_ENV = os.getenv(
    "MONITORING_ENV",
    "production",
).strip().lower()
