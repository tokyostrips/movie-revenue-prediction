# Results dashboard: estimator, model metrics, error analysis, and explanations.
# It reads saved files from artifacts/ only, so it never needs Spark or the raw data.
import json
import sys
from pathlib import Path

import streamlit as st

# Make the src package importable when Streamlit runs this file.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    DEFAULTS_PATH,
    ERA_CSV,
    FEATURES,
    GENRE_CSV,
    IMPORTANCE_CSV,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTIONS_CSV,
    PVA_PNG,
    SHAP_PNG,
    TRAIN_CUTOFF_YEAR,
)

st.set_page_config(page_title="Movie revenue dashboard", page_icon="🎬", layout="wide")

REQUIRED = [
    MODEL_PATH, DEFAULTS_PATH, METRICS_PATH, PREDICTIONS_CSV, GENRE_CSV,
    ERA_CSV, IMPORTANCE_CSV, SHAP_PNG, PVA_PNG,
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_json(path):
    return json.loads(path.read_text())


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


st.title("Movie revenue prediction dashboard")
st.caption(
    f"Trained on films released before {TRAIN_CUTOFF_YEAR}. "
    f"Tested on films released {TRAIN_CUTOFF_YEAR} onward."
)

missing_files = [p.name for p in REQUIRED if not p.exists()]
if missing_files:
    st.error(
        "Some results are missing: " + ", ".join(missing_files)
        + ". Run `python -m src.run_pipeline` from the project folder, then refresh."
    )
    st.stop()

metrics = load_json(METRICS_PATH)
lgb_metrics = metrics["lightgbm"]
base_metrics = metrics["baseline_mean"]
predictions = load_csv(PREDICTIONS_CSV)

tab_estimate, tab_models, tab_errors, tab_explain = st.tabs(
    ["Estimate a film", "Model results", "Error analysis", "What drives the estimate"]
)

# ---------------------------------------------------------------- Estimate
with tab_estimate:
    st.subheader("Estimate a film's worldwide revenue")
    st.write(
        "Enter details known before release. This is an approximate guide, "
        "not a forecast of box office success."
    )
    model = load_model()
    defaults = load_json(DEFAULTS_PATH)
    mae = lgb_metrics["mae_usd"]

    col1, col2 = st.columns(2)
    with col1:
        budget_m = st.number_input("Budget (USD millions)", min_value=0.1, value=20.0, step=1.0)
        runtime = st.slider("Runtime (minutes)", 40, 240, 105)
        year = st.slider("Release year", 2012, 2025, 2017)
        month = st.selectbox("Release month", list(range(1, 13)), index=5)
    with col2:
        n_genres = st.slider("Number of genres", 1, 6, 2)
        cast_size = st.slider("Number of listed cast members", 1, 100, 25)
        is_english = st.checkbox("Original language is English", value=True)
        has_homepage = st.checkbox("Has an official website", value=True)

    # Director and lead-actor history are not asked for here,
    # so the estimate uses typical values from the training data.
    row = dict(defaults)
    row.update({
        "log_budget": np.log1p(budget_m * 1e6),
        "runtime": runtime,
        "release_year": year,
        "release_month": month,
        "n_genres": n_genres,
        "cast_size": cast_size,
        "has_homepage": int(has_homepage),
        "is_english": int(is_english),
    })
    X = pd.DataFrame([row])[FEATURES]
    estimate = float(np.expm1(model.predict(X)[0]))
    low = max(estimate - mae, 0)
    high = estimate + mae

    st.metric("Estimated worldwide revenue", f"${estimate / 1e6:,.1f}M")
    st.caption(
        f"Typical error on films the model had not seen: about ±${mae / 1e6:,.1f}M "
        f"(range ${low / 1e6:,.1f}M to ${high / 1e6:,.1f}M)."
    )
    st.info(
        "Director and lead-actor track records are set to typical values here. "
        "Estimates for well-known directors or stars will usually differ."
    )

# ---------------------------------------------------------------- Models
with tab_models:
    st.subheader("How the models compare on films the model never saw")
    improvement = (base_metrics["mae_usd"] - lgb_metrics["mae_usd"]) / base_metrics["mae_usd"] * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("LightGBM typical error (MAE)", f"${lgb_metrics['mae_usd'] / 1e6:,.1f}M")
    c2.metric("LightGBM median error", f"${lgb_metrics['median_ae_usd'] / 1e6:,.1f}M")
    c3.metric(
        "Error vs. predicting the average",
        f"{improvement:+.1f}%",
        help="Positive means the model's typical error is lower than the simple average baseline.",
    )

    table = pd.DataFrame(
        {
            "Model": ["Predict the average", "Ridge regression", "LightGBM"],
            "MAE (USD millions)": [
                metrics["baseline_mean"]["mae_usd"] / 1e6,
                metrics["ridge"]["mae_usd"] / 1e6,
                metrics["lightgbm"]["mae_usd"] / 1e6,
            ],
            "Median absolute error (USD millions)": [
                metrics["baseline_mean"]["median_ae_usd"] / 1e6,
                metrics["ridge"]["median_ae_usd"] / 1e6,
                metrics["lightgbm"]["median_ae_usd"] / 1e6,
            ],
            "R² (log scale)": [
                metrics["baseline_mean"]["r2_log"],
                metrics["ridge"]["r2_log"],
                metrics["lightgbm"]["r2_log"],
            ],
        }
    )
    st.dataframe(table.round(3), hide_index=True)
    st.bar_chart(table.set_index("Model")["MAE (USD millions)"])
    st.caption(f"Test set: {len(predictions)} films released {TRAIN_CUTOFF_YEAR} or later.")

    st.image(str(PVA_PNG), caption="Predicted vs actual revenue for each test film (log scale)")

# ---------------------------------------------------------------- Errors
with tab_errors:
    st.subheader("Where the estimates miss")
    view_df = predictions.copy()
    view_df["actual_m"] = view_df["actual_usd"] / 1e6
    view_df["pred_m"] = view_df["pred_usd"] / 1e6

    genres = ["All genres"] + sorted(view_df["primary_genre"].dropna().unique().tolist())
    choice = st.selectbox("Filter by primary genre", genres)
    shown = view_df if choice == "All genres" else view_df[view_df["primary_genre"] == choice]

    m1, m2 = st.columns(2)
    m1.metric("Films shown", f"{len(shown)}")
    m2.metric("Median absolute error", f"${shown['abs_err_usd'].median() / 1e6:,.1f}M")

    st.write("Ten largest misses in this view")
    worst = shown.sort_values("abs_err_usd", ascending=False).head(10)
    st.dataframe(
        worst[["title", "release_year", "primary_genre", "actual_m", "pred_m"]]
        .rename(columns={
            "title": "Film",
            "release_year": "Year",
            "primary_genre": "Genre",
            "actual_m": "Actual (USD M)",
            "pred_m": "Predicted (USD M)",
        })
        .round(1),
        hide_index=True,
    )

    st.write("Predicted vs actual, every test film")
    st.scatter_chart(view_df, x="actual_m", y="pred_m", x_label="Actual (USD M)", y_label="Predicted (USD M)")

    left, right = st.columns(2)
    with left:
        g = load_csv(GENRE_CSV)
        g = g.rename(columns={g.columns[0]: "Genre", "films": "Films", "median_abs_err": "Median error (USD M)"})
        g["Median error (USD M)"] = (g["Median error (USD M)"] / 1e6).round(1)
        st.write("Error by genre (genres with 5+ test films)")
        st.dataframe(g, hide_index=True)
    with right:
        e = load_csv(ERA_CSV)
        e = e.rename(columns={e.columns[0]: "Release period", "films": "Films", "median_abs_err": "Median error (USD M)"})
        e["Median error (USD M)"] = (e["Median error (USD M)"] / 1e6).round(1)
        st.write("Error by release period")
        st.dataframe(e, hide_index=True)

# ---------------------------------------------------------------- Explain
with tab_explain:
    st.subheader("What drives the estimate")
    importance = load_csv(IMPORTANCE_CSV).sort_values("mean_abs_shap", ascending=False)
    st.write("Average size of each feature's push on the prediction (larger = more influence).")
    st.bar_chart(importance.set_index("feature")["mean_abs_shap"])
    st.image(
        str(SHAP_PNG),
        caption="SHAP summary: each dot is one film. Red means a high feature value, blue a low one.",
    )