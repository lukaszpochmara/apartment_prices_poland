from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from rf_preprocessing import CATEGORICAL, PrepareFeatures


OLS_NUMERIC = [
    "lok_pow_uzyt", "lok_liczba_izb", "lok_nr_kond", "lok_pow_przyn",
    "nier_pow_gruntu", "rok", "miesiac", "czas_miesiac", "lat_model", "lon_model",
    "brak_liczby_izb", "brak_kondygnacji", "brak_lokalizacji",
    "brak_pow_przyn", "brak_nier_pow_gruntu",
]
REFERENCE_CATEGORIES = {
    "tran_rodzaj_rynku": "pierwotny",
    "tran_sprzedajacy": "osobaFizyczna",
    "tran_kupujacy": "osobaFizyczna",
    "nier_prawo": "wlasnoscLokaluWrazZPrawemZwiazanym",
    "teryt": "1465",
}


class PrepareOLSFeatures(PrepareFeatures):
    def fit(self, X, y=None):
        super().fit(X, y)
        self.floor_median_ = X["lok_nr_kond"].median()
        return self

    def transform(self, X):
        prepared = super().transform(X)
        prepared["lok_nr_kond"] = prepared["lok_nr_kond"].fillna(self.floor_median_)
        return prepared.rename(columns={"lat": "lat_model", "lon": "lon_model"})


def ols_preprocessor():
    # Ustalona konfiguracja klasyfikatora liczby izb z notebooka 04.
    rooms = RandomForestClassifier(
        n_estimators=350, min_samples_split=10, min_samples_leaf=2,
        max_features=0.8, max_depth=35, class_weight="balanced_subsample",
        random_state=42, n_jobs=-1,
    )
    return Pipeline([
        ("prepare", PrepareOLSFeatures(room_classifier=rooms)),
        ("encode", ColumnTransformer([
            ("num", StandardScaler(), OLS_NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]).set_output(transform="pandas")),
    ])


def ols_columns(X, *, min_category_count=None):
    """Wyznacz kolumny OLS na przekształconej części treningowej."""
    excluded = {"num__czas_miesiac"}
    for column, reference in REFERENCE_CATEGORIES.items():
        prefix = f"cat__{column}_"
        categories = [name for name in X.columns if name.startswith(prefix)]
        if categories:
            preferred = prefix + reference
            excluded.add(preferred if preferred in categories else categories[0])

    if min_category_count is not None:
        counts = X.filter(regex="^cat__").sum()
        excluded.update(counts.index[counts < min_category_count])
    return [column for column in X.columns if column not in excluded]
