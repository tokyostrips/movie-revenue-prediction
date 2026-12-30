# Trains the LightGBM model next to the baselines, then saves the model and metrics.
import json

import joblib
import lightgbm as lgb
from sklearn.dummy import DummyRegressor

from src.baselines import load_split, make_ridge, score
from src.config import (
    DEFAULTS_PATH,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    TARGET,
)


def main():
    train, test = load_split()
    if len(test) == 0:
        raise SystemExit("No test films after the cutoff. Check TRAIN_CUTOFF_YEAR.")
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]
    print(f"Train films: {len(train)}  Test films: {len(test)}")

    results = {}

    dummy = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
    results["baseline_mean"] = score(y_te, dummy.predict(X_te))

    ridge = make_ridge().fit(X_tr, y_tr)
    results["ridge"] = score(y_te, ridge.predict(X_te))

    model = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_tr, y_tr)
    results["lightgbm"] = score(y_te, model.predict(X_te))

    # Save what the dashboard, SHAP, and error analysis need.
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(results, indent=2))
    defaults = train[FEATURES].median(numeric_only=True).to_dict()
    DEFAULTS_PATH.write_text(json.dumps(defaults, indent=2))

    print(f"{'model':16s} {'MAE log':>8s} {'R2 log':>8s} {'MAE $M':>8s} {'median AE $M':>13s}")
    for name, m in results.items():
        print(
            f"{name:16s} {m['mae_log']:8.3f} {m['r2_log']:8.3f} "
            f"{m['mae_usd'] / 1e6:8.1f} {m['median_ae_usd'] / 1e6:13.1f}"
        )


if __name__ == "__main__":
    main()