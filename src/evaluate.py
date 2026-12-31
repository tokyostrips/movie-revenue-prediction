# Breaks down test-set errors and saves the tables and charts the dashboard reads.
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    ERA_CSV,
    FEATURES,
    GENRE_CSV,
    MODEL_PATH,
    PREDICTIONS_CSV,
    PVA_PNG,
    TARGET,
    TRAIN_CUTOFF_YEAR,
    TRAINING_PARQUET,
)


def main():
    df = pd.read_parquet(TRAINING_PARQUET)
    test = df[df["release_year"] >= TRAIN_CUTOFF_YEAR].copy()

    model = joblib.load(MODEL_PATH)
    test["pred_usd"] = np.expm1(model.predict(test[FEATURES]))
    test["actual_usd"] = np.expm1(test[TARGET])
    test["abs_err_usd"] = (test["actual_usd"] - test["pred_usd"]).abs()

    # One row per test film: the dashboard's main results table.
    test[["title", "release_year", "primary_genre", "actual_usd", "pred_usd", "abs_err_usd"]].to_csv(
        PREDICTIONS_CSV, index=False
    )

    by_genre = (
        test.groupby("primary_genre")["abs_err_usd"]
        .agg(films="count", median_abs_err="median")
        .query("films >= 5")
        .sort_values("films", ascending=False)
    )
    era = pd.cut(
        test["release_year"],
        bins=[2011, 2013, 2015, 2017],
        labels=["2012-2013", "2014-2015", "2016-2017"],
    )
    by_era = test.groupby(era, observed=True)["abs_err_usd"].agg(
        films="count", median_abs_err="median"
    )
    by_genre.to_csv(GENRE_CSV)
    by_era.to_csv(ERA_CSV)

    # Predicted vs actual chart on log axes, with a dashed "perfect prediction" line.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(test["actual_usd"] / 1e6, test["pred_usd"] / 1e6, alpha=0.6, s=18)
    lo = max(min(test["actual_usd"].min(), test["pred_usd"].min()) / 1e6, 0.01)
    hi = max(test["actual_usd"].max(), test["pred_usd"].max()) / 1e6 * 1.1
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="grey")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual revenue (USD millions, log scale)")
    ax.set_ylabel("Predicted revenue (USD millions, log scale)")
    ax.set_title("Test films: predicted vs actual revenue")
    fig.tight_layout()
    fig.savefig(PVA_PNG, dpi=150)
    plt.close(fig)

    print("Error by primary genre (genres with 5+ test films, error in USD millions):")
    print(by_genre.assign(median_abs_err=lambda d: (d["median_abs_err"] / 1e6).round(1)).to_string())
    print("\nError by release period (USD millions):")
    print(by_era.assign(median_abs_err=lambda d: (d["median_abs_err"] / 1e6).round(1)).to_string())
    print(f"\nSaved {len(test)} test predictions to {PREDICTIONS_CSV.name}")


if __name__ == "__main__":
    main()