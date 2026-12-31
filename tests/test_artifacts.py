# Checks that the pipeline produced every file the dashboard needs.
import json

from src.config import (
    DEFAULTS_PATH,
    ERA_CSV,
    GENRE_CSV,
    IMPORTANCE_CSV,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTIONS_CSV,
    PVA_PNG,
    SHAP_PNG,
)


def test_dashboard_files_exist():
    required = [
        MODEL_PATH, DEFAULTS_PATH, METRICS_PATH, PREDICTIONS_CSV, GENRE_CSV,
        ERA_CSV, IMPORTANCE_CSV, SHAP_PNG, PVA_PNG,
    ]
    missing = [p.name for p in required if not p.exists()]
    assert not missing, f"Missing: {missing}. Run: python -m src.run_pipeline"


def test_metrics_contain_all_models():
    metrics = json.loads(METRICS_PATH.read_text())
    assert set(metrics) == {"baseline_mean", "ridge", "lightgbm"}