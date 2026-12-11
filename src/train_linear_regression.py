"""Trening i zapis kompletnego pipeline'u regresji liniowej.

Skrypt odtwarza podział stosowany w notebookach (80/20, random_state=42,
stratyfikacja po roku), ocenia model na zbiorze testowym, a następnie dopasowuje
wersję wdrożeniową na całym zbiorze. Zmienna celu jest modelowana w skali
logarytmicznej i automatycznie przekształcana z powrotem do złotych.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.pipeline import INPUT_FEATURES, build_model_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "rcn_mieszkania_clean.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "linear_regression.joblib"
METRICS_PATH = PROJECT_ROOT / "reports" / "results" / "linear_regression.json"
TARGET = "lok_cena_brutto"


def load_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """Wczytaj RCN i przygotuj surowe kolumny oczekiwane przez pipeline."""
    source_columns = [
        column
        for column in INPUT_FEATURES
        if column not in {"lat_model", "lon_model"}
    ] + ["lat", "lon", TARGET]

    data = pd.read_parquet(DATA_PATH, columns=source_columns)
    data = data.rename(columns={"lat": "lat_model", "lon": "lon_model"})
    data = data.dropna(subset=[TARGET]).copy()

    # Duplikaty usuwamy przed podziałem, aby ten sam rekord nie znalazł się
    # jednocześnie w treningu i teście.
    data = data.drop_duplicates(subset=INPUT_FEATURES + [TARGET])
    return data[INPUT_FEATURES].copy(), data[TARGET].copy()


def make_pipeline():
    """Utwórz regresję liniową ze wspólnym preprocessingiem i log-ceną."""
    estimator = TransformedTargetRegressor(
        regressor=LinearRegression(),
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )
    return build_model_pipeline(estimator)


def calculate_metrics(y_true: pd.Series, prediction: np.ndarray) -> dict[str, float]:
    """Policz metryki w oryginalnej skali cen wyrażonych w złotych."""
    return {
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "r2": float(r2_score(y_true, prediction)),
        "mape_percent": float(np.mean(np.abs((y_true - prediction) / y_true)) * 100),
    }


def main() -> None:
    X, y = load_training_data()
    stratify_year = X["rok"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_year,
    )

    evaluation_pipeline = make_pipeline()
    evaluation_pipeline.fit(X_train, y_train)
    prediction = evaluation_pipeline.predict(X_test)
    metrics = calculate_metrics(y_test, prediction)
    metrics.update(
        {
            "model": "Linear Regression",
            "target_transformation": "log1p/expm1",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "input_features": int(len(INPUT_FEATURES)),
            "random_state": 42,
        }
    )

    # Model wdrożeniowy korzysta ze wszystkich dostępnych rekordów. Metryki
    # powyżej nadal pochodzą wyłącznie z wydzielonego zbioru testowego.
    deployment_pipeline = make_pipeline()
    deployment_pipeline.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(deployment_pipeline, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    transformed_features = deployment_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Liczba cech po transformacji: {len(transformed_features)}")
    print(f"Zapisano model: {MODEL_PATH}")
    print(f"Zapisano metryki: {METRICS_PATH}")


if __name__ == "__main__":
    main()
