from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


CATEGORICAL = [
    "tran_rodzaj_rynku", "tran_sprzedajacy", "tran_kupujacy", "nier_prawo", "teryt"
]
ROOM_NUMERIC = ["lok_pow_uzyt", "lok_nr_kond", "rok", "miesiac"]
ROOM_CATEGORICAL = ["tran_rodzaj_rynku", "teryt"]
COORDINATES = ["lat", "lon"]
MISSING_FLAGS = {
    "lok_liczba_izb": "brak_liczby_izb",
    "lok_nr_kond": "brak_kondygnacji",
    "lok_pow_przyn": "brak_pow_przyn",
    "nier_pow_gruntu": "brak_nier_pow_gruntu",
}
NUMERIC = [
    "lok_pow_uzyt", "lok_liczba_izb", "lok_nr_kond", "lok_pow_przyn",
    "nier_pow_gruntu", "rok", "miesiac", "czas_miesiac",
    *COORDINATES, *MISSING_FLAGS.values(), "brak_lokalizacji",
]


class PrepareFeatures(TransformerMixin, BaseEstimator):
    room_classifier = None

    def __init__(self, room_classifier=None):
        self.room_classifier = room_classifier

    def fit(self, X, y=None):
        X = self._normalize_categories(X)
        self.location_medians_ = X.groupby("teryt")[COORDINATES].median()
        self.global_location_medians_ = X[COORDINATES].median()
        known_rooms = X["lok_liczba_izb"].notna()
        classifier = (
            RandomForestClassifier(
                n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=1
            )
            if self.room_classifier is None
            else clone(self.room_classifier)
        )
        self.rooms_ = Pipeline([
            ("features", ColumnTransformer([
                ("numeric", SimpleImputer(strategy="median"), ROOM_NUMERIC),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), ROOM_CATEGORICAL),
            ])),
            ("classifier", classifier),
        ])
        self.rooms_.fit(X.loc[known_rooms], X.loc[known_rooms, "lok_liczba_izb"].astype(int))
        return self

    @staticmethod
    def _normalize_categories(X):
        X = X.copy()
        for column in CATEGORICAL:
            X[column] = X[column].astype("string").fillna("brak").astype(str)
        return X

    def transform(self, X):
        X = self._normalize_categories(X)
        for column, flag in MISSING_FLAGS.items():
            X[flag] = X[column].isna().astype(int)
        X["brak_lokalizacji"] = X[COORDINATES].isna().any(axis=1).astype(int)

        missing_rooms = X["lok_liczba_izb"].isna()
        if missing_rooms.any():
            X.loc[missing_rooms, "lok_liczba_izb"] = self.rooms_.predict(X.loc[missing_rooms])

        for coordinate in COORDINATES:
            local = X["teryt"].map(self.location_medians_[coordinate])
            X[coordinate] = X[coordinate].fillna(local).fillna(self.global_location_medians_[coordinate])
        return X.fillna({"lok_pow_przyn": 0, "nier_pow_gruntu": 0})


def random_forest_pipeline(regressor):
    return Pipeline([
        ("prepare", PrepareFeatures()),
        ("encode", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True),
             NUMERIC),
        ]).set_output(transform="pandas")),
        ("model", regressor),
    ])
