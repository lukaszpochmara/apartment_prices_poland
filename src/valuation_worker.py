"""Run one valuation in an isolated process and return only the estimates."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.compact_forest import predict_forest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "notebooks"))


def predict_tree_file(filename, data):
    pipeline = joblib.load(PROJECT_ROOT / "models" / filename)
    return np.asarray(pipeline.predict(tree_input_features(data)), dtype=float).tolist()


def predict_random_forest(data):
    path = PROJECT_ROOT / "models" / "random_forest_inference.joblib"
    if path.is_file():
        return predict_forest(joblib.load(path), tree_input_features(data)).tolist()
    return predict_tree_file("random_forest_pipeline.joblib", data)


def predict_ols(data):
    models_dir = PROJECT_ROOT / "models"
    prep = joblib.load(models_dir / "preprocessing_final.joblib")
    transformed = pd.DataFrame(
        prep["preprocessor"].transform(data[prep["input_features"]]),
        columns=prep["output_features"],
    )
    artifact = joblib.load(
        models_dir / "linear_regression_v2.joblib"
    )
    model = artifact["model"]
    values = transformed[artifact["features"]].assign(const=1.0)
    prices = np.expm1(model.predict(values[model.model.exog_names]))
    return np.asarray(prices, dtype=float).tolist()


def tree_input_features(data):
    """Przywróć nazwy i znaczniki braków oczekiwane przez modele drzewiaste."""
    raw_features = data.rename(columns={"lat_model": "lat", "lon_model": "lon"}).copy()
    for column, flag in (
        ("lok_pow_przyn", "brak_pow_przyn"),
        ("nier_pow_gruntu", "brak_nier_pow_gruntu"),
    ):
        if flag in raw_features:
            raw_features[column] = raw_features[column].mask(raw_features[flag].astype(bool))
    return raw_features


def main():
    data = pd.DataFrame.from_records(json.load(sys.stdin))
    estimates = {
        "Random Forest": predict_random_forest(data),
        "XGBoost": predict_tree_file("xgboost_pipeline.joblib", data),
        "Linear Regression": predict_ols(data),
    }
    json.dump(estimates, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
