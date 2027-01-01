# Movie Revenue Prediction

Estimates worldwide movie revenue from information known before release, using PySpark for feature engineering, LightGBM for prediction, and a results dashboard.

**Business question:** Before a film is released, how accurately can a studio estimate its revenue from its budget, timing, genres, and the track records of its director and lead actor?

## Key results

Test set: 617 films released in 2012 or later. Training set: 2,613 films released before 2012. Usable films after cleaning: 3,230.

| Model | Typical error, MAE (USD M) | Median error (USD M) | R² (log scale) |
|---|---|---|---|
| Predict the average | 152.2 | 47.8 | -0.064 |
| Ridge regression | 111.7 | 43.9 | 0.447 |
| LightGBM | 93.0 | 43.2 | 0.413 |

LightGBM has the lowest typical dollar error. Ridge regression fits the overall pattern slightly better on the log scale. Both models clearly beat the simple average. The two models trade off: LightGBM handles large-budget films better, while ridge is steadier across the typical range.

**Main drivers (SHAP):**
1. **Budget (log_budget):** the strongest influence by far. Larger budgets go with larger revenue.
2. **Release year:** the second strongest. Part of this is likely inflation and changes in the market over time.
3. **Cast size:** films with larger casts tend to earn more.

**Where the model struggles:** Errors are largest for Adventure ($127.0M median error), Family ($110.6M), and Science Fiction ($103.7M). These genres include blockbusters, where revenue depends on marketing and franchise status, which this data does not contain. Drama ($21.7M) and Crime ($22.0M) are the most predictable. Errors do not grow clearly for newer films.

## Dashboard

Run `streamlit run app/streamlit_app.py` to open a dashboard with four tabs:

1. **Estimate a film:** enter pre-release details and get an estimated revenue with a typical error range.
2. **Model results:** compare the three models on films the model never saw.
3. **Error analysis:** filter by genre, see the largest misses, and compare errors across release periods.
4. **What drives the estimate:** feature importance and SHAP explanations.

[Insert screenshot of the dashboard here]

## Data

TMDB 5000 Movie Dataset from Kaggle (`tmdb/tmdb-movie-metadata`). Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` into `data/raw/`. The data is not included in this repository. This project uses TMDB data under TMDB's terms of use and is not endorsed or certified by TMDB.

## Method

1. **Feature pipeline (PySpark):** parse the JSON columns, join the credits, clean the records, and build the features.
2. **Leakage prevention:** director and lead-actor history uses only earlier films, enforced by a test. Popularity, vote counts, and ratings are excluded because they are recorded after release.
3. **Time-based split:** train on films before 2012, test on 2012 and later. A random split would mix future films into training and overstate accuracy.
4. **Models:** mean baseline, ridge regression, and LightGBM.
5. **Explanation:** SHAP values for every feature.

## Limitations

- Revenue depends on marketing, competition, and release strategy, which this dataset does not contain.
- Revenue is not adjusted for inflation. Release year is a feature, which only partly accounts for it.
- The data covers films up to 2017 and is a sample, not the whole film industry.
- The dashboard's estimator uses typical values for director and actor history, so it cannot reflect star power.
- The test set is small (617 films), so the differences between LightGBM and ridge are not large enough to declare a definite winner.

## How to run

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Place tmdb_5000_movies.csv and tmdb_5000_credits.csv in data/raw/
python -m src.run_pipeline
pytest -q
streamlit run app/streamlit_app.py
```

Java 17 is required for Spark. Python 3.11 is required for PySpark 3.5.

## Project structure

```
src/        feature pipeline, models, explanations, error analysis, one-command pipeline
app/        results dashboard (Streamlit)
tests/      tests for history features, leakage rules, and dashboard files
artifacts/  saved model, metrics, charts, and tables used by the dashboard
```

## Tech stack

PySpark, pandas, LightGBM, scikit-learn, SHAP, Streamlit, matplotlib, pytest, GitHub Actions, Docker