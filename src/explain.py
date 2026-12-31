# Creates the SHAP summary plot and a feature-importance table for the dashboard.
import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src.config import (  # noqa: E402
    FEATURES,
    IMPORTANCE_CSV,
    MODEL_PATH,
    SHAP_PNG,
    TRAIN_CUTOFF_YEAR,
    TRAINING_PARQUET,
)


def main():
    df = pd.read_parquet(TRAINING_PARQUET)
    test = df[df["release_year"] >= TRAIN_CUTOFF_YEAR]
    X = test[FEATURES]

    model = joblib.load(MODEL_PATH)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    shap.summary_plot(shap_values, X, show=False, max_display=12)
    plt.savefig(SHAP_PNG, dpi=150, bbox_inches="tight")
    plt.close("all")

    importance = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(IMPORTANCE_CSV, index=False)

    print("Mean absolute SHAP value per feature (higher = more influence):")
    print(importance.round(3).to_string(index=False))


if __name__ == "__main__":
    main()