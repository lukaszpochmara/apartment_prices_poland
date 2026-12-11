"""Wspólny pipeline przygotowania cech i predykcji.

Moduł definiuje jeden kontrakt danych dla aplikacji i wszystkich modeli.
Pipeline przyjmuje cechy w naturalnej, nieprzekształconej postaci. Następnie:

1. sprawdza obecność wymaganych kolumn,
2. tworzy cechę czasu i wskaźniki braków,
3. uzupełnia brakujące wartości,
4. skaluje cechy numeryczne,
5. koduje cechy kategoryczne,
6. przekazuje stałą macierz numeryczną do estymatora.

Dzięki temu aplikacja nie musi samodzielnie odtwarzać około 67 kolumn
powstających po transformacji.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Cechy, które muszą być dostępne w surowym rekordzie z aplikacji lub danych
# treningowych. Wartości mogą być puste, ale same kolumny muszą istnieć.
INPUT_FEATURES = [
    "lok_pow_uzyt",
    "lok_liczba_izb",
    "lok_nr_kond",
    "lok_pow_przyn",
    "nier_pow_gruntu",
    "tran_rodzaj_rynku",
    "tran_sprzedajacy",
    "tran_kupujacy",
    "nier_prawo",
    "rok",
    "miesiac",
    "teryt",
    "lat_model",
    "lon_model",
]

NUMERIC_FEATURES = [
    "lok_pow_uzyt",
    "lok_liczba_izb",
    "lok_nr_kond",
    "lok_pow_przyn",
    "nier_pow_gruntu",
    "rok",
    "miesiac",
    "czas_miesiac",
    "lat_model",
    "lon_model",
    "brak_liczby_izb",
    "brak_kondygnacji",
    "brak_lokalizacji",
    "brak_pow_przyn",
    "brak_nier_pow_gruntu",
]

CATEGORICAL_FEATURES = [
    "tran_rodzaj_rynku",
    "tran_sprzedajacy",
    "tran_kupujacy",
    "nier_prawo",
    "teryt",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class ApartmentFeatureBuilder(BaseEstimator, TransformerMixin):
    """Waliduj surowe dane i utwórz deterministyczne cechy pochodne.

    Transformer nie uzupełnia wartości. Zachowuje ``NaN``, aby kolejne kroki
    pipeline'u mogły zastosować statystyki poznane wyłącznie na treningu.
    Flagi braków są obliczane ponownie, nawet jeśli aplikacja przekazała już
    kolumny techniczne. Zapobiega to rozbieżnościom między UI a treningiem.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "ApartmentFeatureBuilder":
        self._validate_frame(X)
        self.feature_names_in_ = np.asarray(INPUT_FEATURES, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_frame(X)
        data = X.copy()

        # Konwersja zabezpiecza obliczenie czasu przed tekstowymi wartościami.
        data["rok"] = pd.to_numeric(data["rok"], errors="coerce")
        data["miesiac"] = pd.to_numeric(data["miesiac"], errors="coerce")
        data["czas_miesiac"] = (data["rok"] - 2020) * 12 + data["miesiac"]

        data["brak_liczby_izb"] = data["lok_liczba_izb"].isna().astype(int)
        data["brak_kondygnacji"] = data["lok_nr_kond"].isna().astype(int)
        data["brak_lokalizacji"] = (
            data["lat_model"].isna() | data["lon_model"].isna()
        ).astype(int)
        data["brak_pow_przyn"] = data["lok_pow_przyn"].isna().astype(int)
        data["brak_nier_pow_gruntu"] = data["nier_pow_gruntu"].isna().astype(int)

        # TERYT jest kategorią. Konwersja zapobiega potraktowaniu kodu jak liczby.
        data["teryt"] = data["teryt"].astype("string")
        return data.loc[:, MODEL_FEATURES]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(MODEL_FEATURES, dtype=object)

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Pipeline oczekuje danych w postaci pandas.DataFrame.")

        missing_columns = [column for column in INPUT_FEATURES if column not in X]
        if missing_columns:
            names = ", ".join(missing_columns)
            raise ValueError(f"Brak wymaganych kolumn wejściowych: {names}")


def build_preprocessor() -> ColumnTransformer:
    """Zbuduj preprocessing dopasowywany wyłącznie na zbiorze treningowym."""
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="brak",
                    keep_empty_features=True,
                ),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Połącz przygotowanie cech, preprocessing i wskazany model.

    Parametr ``estimator`` może być instancją regresji liniowej, Random Forest
    albo XGBoost. Każdy model otrzyma dane przygotowane w identyczny sposób.
    """
    if estimator is None or not hasattr(estimator, "fit") or not hasattr(estimator, "predict"):
        raise TypeError("Estimator musi implementować metody fit() i predict().")

    return Pipeline(
        steps=[
            ("features", ApartmentFeatureBuilder()),
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )
