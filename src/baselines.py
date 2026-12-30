# Trains the two simple reference models and reports honest test metrics.
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES, TARGET, TRAIN_CUTOFF_YEAR, TRAINING_PARQUET


def load_split():
    df = pd.read_parquet(TRAINING_PARQUET)
    train = df[df["release_year"] < TRAIN_CUTOFF_YEAR].copy()
    test = df[df["release_year"] >= TRAIN_CUTOFF_YEAR].copy()
    return train, test


def score(y_true_log, y_pred_log):
    """Report error on the log scale and in dollars, which is easier to explain."""
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return {
        "mae_log": float(mean_absolute_error(y_true_log, y_pred_log)),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "mae_usd": float(mean_absolute_error(y_true, y_pred)),
        "median_ae_usd": float(np.median(np.abs(y_true - y_pred))),
    }


def make_ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))


def main():
    train, test = load_split()
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]
    print(f"Train films: {len(train)}  Test films: {len(test)}")

    dummy = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
    print("baseline (predict average):", score(y_te, dummy.predict(X_te)))

    ridge = make_ridge().fit(X_tr, y_tr)
    print("ridge regression:", score(y_te, ridge.predict(X_te)))


if __name__ == "__main__":
    main()