# Central settings for paths, features, the train/test split, and dashboard files.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"

MOVIES_CSV = RAW_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = RAW_DIR / "tmdb_5000_credits.csv"
TRAINING_PARQUET = PROC_DIR / "training.parquet"

# Files written by the pipeline and read by the dashboard.
MODEL_PATH = ARTIFACT_DIR / "lgbm_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
DEFAULTS_PATH = ARTIFACT_DIR / "feature_defaults.json"
PREDICTIONS_CSV = ARTIFACT_DIR / "test_predictions.csv"
GENRE_CSV = ARTIFACT_DIR / "error_by_genre.csv"
ERA_CSV = ARTIFACT_DIR / "error_by_era.csv"
IMPORTANCE_CSV = ARTIFACT_DIR / "feature_importance.csv"
SHAP_PNG = ARTIFACT_DIR / "shap_summary.png"
PVA_PNG = ARTIFACT_DIR / "pred_vs_actual.png"

# Films released before this year train the model; later films test it.
TRAIN_CUTOFF_YEAR = 2012
TARGET = "log_revenue"

# Only information known before release. Popularity, vote counts, and
# ratings are excluded because they are recorded after release (leakage).
FEATURES = [
    "log_budget",
    "runtime",
    "release_year",
    "release_month",
    "n_genres",
    "cast_size",
    "has_homepage",
    "is_english",
    "dir_prev_films",
    "dir_prev_mean_log_rev",
    "lead_prev_films",
    "lead_prev_mean_log_rev",
]

for _folder in (RAW_DIR, PROC_DIR, ARTIFACT_DIR):
    _folder.mkdir(parents=True, exist_ok=True)