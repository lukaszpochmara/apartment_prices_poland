"""Interaktywny dashboard predykcji cen mieszkań w woj. mazowieckim.

Wyceny pochodzą z wytrenowanych modeli, a analizy okolicy z transakcji RCN.

Układ pliku odpowiada kolejności elementów na ekranie:
1. konfiguracja, 2. style, 3. funkcje pomocnicze, 4. panel boczny,
5. logika wyceny, 6. karty wyników, 7. mapa i metryki, 8. dolne analizy.
"""
import html
import json
import math
import sys
from pathlib import Path

import folium
import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

# Udostępnij pakiet ``src`` również wtedy, gdy Streamlit zostanie uruchomiony
# z katalogu nadrzędnego zamiast z katalogu projektu.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# Zapisane pipeline’y odwołują się do klas z notebooków treningowych.
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

from src.pipeline import INPUT_FEATURES  # noqa: E402
from src.private_assets import ensure_private_asset  # noqa: E402

# =============================================================================
# 1. KONFIGURACJA STRONY I STAŁE
# =============================================================================
# set_page_config musi być pierwszym poleceniem Streamlit w pliku.
st.set_page_config(
    page_title="System predykcji cen mieszkań",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS = ["Random Forest", "XGBoost", "Linear Regression"]
COLORS = ["#08734e", "#2366b5", "#7844a0"]

# Domyślny punkt mapy: centrum Warszawy.
DEFAULT_LATITUDE = 52.2297
DEFAULT_LONGITUDE = 21.0122
LINEAR_MODEL_PATH = PROJECT_ROOT / "models" / "linear_regression.joblib"
LINEAR_METRICS_PATH = PROJECT_ROOT / "reports" / "results" / "linear_regression.json"
RCN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "rcn_mieszkania_clean.parquet"
COUNTY_BOUNDARIES_PATH = PROJECT_ROOT / "data" / "processed" / "prg_mazowieckie_powiaty.parquet"

# Jednostki powiatowe Mazowsza według PRG. Do modeli trafia kod TERYT.
TERYT_OPTIONS = {
    "powiat białobrzeski": "1401",
    "powiat ciechanowski": "1402",
    "powiat garwoliński": "1403",
    "powiat gostyniński": "1404",
    "powiat grodziski": "1405",
    "powiat grójecki": "1406",
    "powiat kozienicki": "1407",
    "powiat legionowski": "1408",
    "powiat lipski": "1409",
    "powiat łosicki": "1410",
    "powiat makowski": "1411",
    "powiat miński": "1412",
    "powiat mławski": "1413",
    "powiat nowodworski": "1414",
    "powiat ostrołęcki": "1415",
    "powiat ostrowski": "1416",
    "powiat otwocki": "1417",
    "powiat piaseczyński": "1418",
    "powiat płocki": "1419",
    "powiat płoński": "1420",
    "powiat pruszkowski": "1421",
    "powiat przasnyski": "1422",
    "powiat przysuski": "1423",
    "powiat pułtuski": "1424",
    "powiat radomski": "1425",
    "powiat siedlecki": "1426",
    "powiat sierpecki": "1427",
    "powiat sochaczewski": "1428",
    "powiat sokołowski": "1429",
    "powiat szydłowiecki": "1430",
    "powiat warszawski zachodni": "1432",
    "powiat węgrowski": "1433",
    "powiat wołomiński": "1434",
    "powiat wyszkowski": "1435",
    "powiat zwoleński": "1436",
    "powiat żuromiński": "1437",
    "powiat żyrardowski": "1438",
    "Ostrołęka": "1461",
    "Płock": "1462",
    "Radom": "1463",
    "Siedlce": "1464",
    "Warszawa": "1465",
}

AREA_BY_CODE = {code: name for name, code in TERYT_OPTIONS.items()}


# =============================================================================
# 2. STYLE INTERFEJSU
# =============================================================================
# Streamlit nie udostępnia wszystkich elementów makiety jako natywnych
# komponentów, dlatego wygląd nagłówka, kart modeli i ofert definiuje CSS.

st.markdown("""
<style>
:root {
  color-scheme: light;
  --bg: #ffffff;
  --surface: #f6f9fd;
  --surface-2: #eaf1fa;
  --border: rgba(73, 104, 143, .16);
  --border-strong: rgba(73, 104, 143, .26);
  --text: #172b46;
  --muted: #52667d;
  --primary: #2366b5;
}
html, body, [class*="css"] { font-family: Inter, "Segoe UI", sans-serif; }
.stApp {
  color: var(--text);
  background: var(--bg);
}
[data-testid="stHeader"], [data-testid="stToolbar"] { display: none; }
.block-container { max-width: 1660px; padding: 0 1.5rem 2.5rem; }

/* Panel boczny i kontrolki formularza */
[data-testid="stSidebar"] {
  background: var(--surface);
  border-right: 1px solid var(--border);
  box-shadow: 18px 0 50px rgba(31, 64, 104, .06);
}
[data-testid="stSidebar"] > div:first-child { padding-top: .8rem; }
[data-testid="stSidebar"] h3 { margin: .65rem 0 .25rem; font-size: 1rem; }
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p { font-size: .79rem; }
[data-testid="stSidebar"] hr { margin: 1rem 0; border-color: var(--border); }
[data-testid="stWidgetLabel"] p { color: #415670; font-weight: 550; }
input, [data-baseweb="select"] > div {
  min-height: 2.55rem;
  color: var(--text) !important;
  background: #ffffff !important;
  border-color: var(--border-strong) !important;
  border-radius: 10px !important;
}
input:focus, [data-baseweb="select"] > div:focus-within {
  border-color: var(--primary) !important;
  box-shadow: 0 0 0 3px rgba(60, 167, 255, .12) !important;
}
[data-baseweb="radio"] { gap: .35rem; }
[data-baseweb="radio"] > div { border-radius: 9px; }
[data-testid="stSlider"] [role="slider"] { box-shadow: 0 0 0 4px rgba(60, 167, 255, .16); }

/* Przyciski */
.stButton > button {
  min-height: 2.75rem;
  border: 1px solid var(--border-strong);
  border-radius: 10px;
  font-weight: 700;
  transition: transform .16s ease, border-color .16s ease, box-shadow .16s ease;
}
.stButton > button:hover { transform: translateY(-1px); border-color: #4eb3ff; }
.stButton > button[kind="primary"] {
  color: white;
  background: linear-gradient(135deg, #194c99, #216bc0);
  border-color: #53b7ff;
  box-shadow: 0 10px 24px rgba(19, 133, 222, .25);
}

/* Górna nawigacja */
.topbar {
  min-height: 76px;
  margin: 0 -1.5rem 1.15rem;
  padding: 0 1.5rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: linear-gradient(110deg, #eef5ff, #ffffff 78%);
  border-bottom: 1px solid var(--border);
  box-shadow: 0 12px 40px rgba(31, 64, 104, .07);
  backdrop-filter: blur(16px);
}
.brand { display: flex; align-items: center; gap: .8rem; min-width: 330px; }
.brand-icon {
  width: 42px; height: 42px; display: grid; place-items: center;
  font-size: 1.35rem; background: rgba(60, 167, 255, .12);
  border: 1px solid rgba(60, 167, 255, .25); border-radius: 12px;
}
.brand-title { font-size: 1rem; font-weight: 760; letter-spacing: -.01em; }
.brand-sub { margin-top: .12rem; color: var(--muted); font-size: .69rem; }
.nav { display: flex; flex-wrap: wrap; align-items: center; gap: .3rem; }
.nav-item { padding: .7rem .85rem; color: #52667d; font-size: .75rem; border-radius: 9px; white-space: nowrap; }
.nav a.nav-item, .nav a.nav-item:visited { color: #174b87; text-decoration: none; }
.nav a.nav-item:hover, .nav a.nav-item:focus-visible { background: #e8f2ff; text-decoration: underline; }
.page-intro { display: flex; align-items: end; justify-content: space-between; gap: 1rem; margin: .15rem 0 1rem; }
.page-intro h1 { margin: 0; color: #172033; font-size: clamp(1.25rem, 2vw, 1.65rem); letter-spacing: -.035em; }
.page-intro p { margin: .28rem 0 0; color: #5f6f82; font-size: .78rem; }
.data-badge { padding: .38rem .65rem; color: #79500d; background: rgba(245, 171, 53, .09); border: 1px solid rgba(245, 171, 53, .22); border-radius: 999px; font-size: .66rem; font-weight: 700; white-space: nowrap; }

/* Panele i nagłówki sekcji */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface);
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  box-shadow: 0 14px 34px rgba(31, 64, 104, .06);
}
.section-title { display: flex; align-items: center; gap: .55rem; margin: .25rem 0 .65rem; font-size: .98rem; font-weight: 720; letter-spacing: -.012em; }
.section-icon { color: #2366b5; font-size: 1rem; }

/* Karty predykcji */
.model-card {
  position: relative; overflow: hidden; min-height: 174px; padding: 1.05rem 1.2rem;
  background: linear-gradient(145deg, var(--shade), #ffffff 80%);
  border: 1px solid color-mix(in srgb, var(--accent) 60%, transparent);
  border-radius: 14px; box-shadow: inset 0 0 45px var(--glow), 0 14px 28px rgba(31, 64, 104, .07);
  transition: transform .18s ease, box-shadow .18s ease;
}
.model-card:hover { transform: translateY(-2px); box-shadow: inset 0 0 45px var(--glow), 0 18px 34px rgba(31, 64, 104, .12); }
.model-card:after { content: ""; position: absolute; width: 90px; height: 90px; right: -32px; top: -32px; border-radius: 50%; background: var(--accent); opacity: .08; filter: blur(2px); }
.model-name { display: flex; align-items: center; gap: .65rem; font-size: .9rem; font-weight: 750; }
.model-glyph { color: var(--accent); font-size: 1.25rem; }
.model-status { margin-left: auto; padding: .18rem .4rem; color: var(--accent); background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.08); border-radius: 999px; font-size: .55rem; font-weight: 750; letter-spacing: .035em; }
.model-caption { margin-top: .85rem; color: var(--muted); font-size: .7rem; text-transform: uppercase; letter-spacing: .055em; }
.model-price { margin: .16rem 0; color: var(--accent); font-size: clamp(1.55rem, 2vw, 1.9rem); line-height: 1.18; font-weight: 800; letter-spacing: -.035em; }
.model-sqm { color: #334b66; font-size: .83rem; font-weight: 650; }
.range { display: flex; justify-content: space-between; margin-top: .7rem; padding: .45rem .6rem; color: #415670; background: rgba(255, 255, 255, .65); border: 1px solid var(--border); border-radius: 8px; font-size: .68rem; }

/* Statystyki i oferty */
.stats { overflow: hidden; border: 1px solid var(--border); border-radius: 10px; background: #ffffff; }
.stat-row { display: flex; justify-content: space-between; gap: 1rem; padding: .55rem .65rem; color: #415670; font-size: .71rem; border-bottom: 1px solid var(--border); }
.stat-row:last-child { border-bottom: 0; }.stat-row b { color: #174b87; white-space: nowrap; }
.property { display: grid; grid-template-columns: 54px 1fr auto; gap: .65rem; align-items: center; padding: .55rem; margin-bottom: .5rem; background: #ffffff; border: 1px solid var(--border); border-radius: 10px; font-size: .67rem; transition: border-color .15s ease, background .15s ease; }
.property:hover { background: #edf5ff; border-color: rgba(60, 167, 255, .32); }
.property-img { position: relative; width: 54px; height: 44px; background: linear-gradient(135deg, #526a7d, #c8d0d5 48%, #405667); border-radius: 8px; }
.property-img:after { content: "🏢"; position: absolute; left: 13px; top: 6px; font-size: 1.55rem; }
.distance { padding: .2rem .42rem; color: #334b66; background: var(--surface-2); border-radius: 999px; white-space: nowrap; }
.tiny-note { color: #52667d; font-size: .64rem; }
[data-testid="stDataFrame"] { overflow: hidden; border: 1px solid var(--border); border-radius: 10px; }
iframe { border-radius: 10px; }

/* Kompaktowy podgląd rekordu przekazywanego do pipeline'u */
.preview-list { overflow: hidden; border: 1px solid var(--border); border-radius: 10px; background: #ffffff; }
.preview-row { display: grid; grid-template-columns: minmax(190px, 1fr) minmax(150px, 1.1fr); gap: 1rem; align-items: center; min-height: 38px; padding: .48rem .7rem; border-bottom: 1px solid var(--border); }
.preview-row:last-child { border-bottom: 0; }
.preview-label { color: #52667d; font-size: .72rem; }
.preview-value { color: #172b46; font-size: .74rem; font-weight: 650; text-align: right; overflow-wrap: anywhere; }
.preview-missing { color: #79500d; font-weight: 650; }
.preview-code { color: #52667d; font-family: "Cascadia Code", Consolas, monospace; font-size: .65rem; }
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }
[data-testid="stExpander"] summary { font-size: .78rem; font-weight: 650; }

/* Dyskretne paski przewijania */
* { scrollbar-width: thin; scrollbar-color: #a9b9cd transparent; }
@media (max-width: 1100px) {
  .topbar { flex-direction: column; align-items: flex-start; gap: .5rem; padding-block: .75rem; }
  .brand { min-width: 0; }
}
</style>""", unsafe_allow_html=True)


# =============================================================================
# 3. FUNKCJE POMOCNICZE
# =============================================================================

def section_title(icon, title, help_text=""):
    """Wyświetl ujednolicony tytuł sekcji z ikoną i opcjonalną podpowiedzią."""
    hint = f'<span title="{html.escape(help_text)}" style="color:#52667d;font-size:.7rem">ⓘ</span>' if help_text else ""
    st.markdown(f'<div class="section-title"><span class="section-icon">{icon}</span>{html.escape(title)}{hint}</div>', unsafe_allow_html=True)


def pln(value):
    """Sformatuj liczbę jako kwotę z odstępami między tysiącami."""
    return f"{value:,.0f}".replace(",", " ")


def preview_value(value):
    """Sformatuj pojedynczą wartość w technicznym podglądzie rekordu."""
    if pd.isna(value):
        return '<span class="preview-missing">Nie podano</span>'
    if isinstance(value, (float, np.floating)):
        return html.escape(f"{value:,.4f}".rstrip("0").rstrip(".").replace(",", " "))
    return html.escape(str(value))


def preview_list(data, columns, labels):
    """Zbuduj kompaktową listę wartości bez jasnej tabeli Streamlit."""
    rows = []
    record = data.iloc[0]
    for column in columns:
        label = html.escape(labels.get(column, column))
        rows.append(
            '<div class="preview-row">'
            f'<div><div class="preview-label">{label}</div>'
            f'<div class="preview-code">{html.escape(column)}</div></div>'
            f'<div class="preview-value">{preview_value(record[column])}</div>'
            "</div>"
        )
    return '<div class="preview-list">' + "".join(rows) + "</div>"


@st.cache_resource
def load_linear_pipeline():
    """Wczytaj jeden raz kompletny pipeline regresji liniowej."""
    return joblib.load(LINEAR_MODEL_PATH)

@st.cache_resource
def load_tree_models():
    """Wczytaj preprocessing OLS i kompletne pipeline’y modeli drzewiastych."""

    models_dir = PROJECT_ROOT / "models"

    prep = joblib.load(
        models_dir / "preprocessing_final.joblib"
    )

    rf = joblib.load(
        models_dir / "random_forest_pipeline.joblib"
    )

    xgb = joblib.load(
        models_dir / "xgboost_pipeline.joblib"
    )

    return prep, rf, xgb


def predict_tree_prices(pipeline, data):
    """Uruchom pipeline na surowych cechach i zwróć ceny w złotych."""
    raw_features = data.rename(columns={"lat_model": "lat", "lon_model": "lon"}).copy()
    for column, flag in (
        ("lok_pow_przyn", "brak_pow_przyn"),
        ("nier_pow_gruntu", "brak_nier_pow_gruntu"),
    ):
        if flag in raw_features:
            raw_features[column] = raw_features[column].mask(raw_features[flag].astype(bool))
    return pipeline.predict(raw_features)


@st.cache_data
def load_linear_metrics():
    """Wczytaj metryki regresji policzone na wydzielonym zbiorze testowym."""
    return json.loads(LINEAR_METRICS_PATH.read_text(encoding="utf-8"))

@st.cache_data
def load_model_metrics():
    """Wczytaj rzeczywiste wyniki trzech modeli."""

    results_dir = PROJECT_ROOT / "reports" / "results"

    metrics = {}

    files = {
        "Random Forest": "random_forest.json",
        "XGBoost": "xgboost.json",
        "Linear Regression": "linear_regression.json"
    }

    for model_name, filename in files.items():
        path = results_dir / filename

        with open(path, "r", encoding="utf-8") as f:
            metrics[model_name] = json.load(f)

    return metrics

@st.cache_data(show_spinner=False)
def load_neighborhood_data():
    """Wczytaj minimalny zestaw kolumn potrzebnych do analizy przestrzennej."""
    deployment_path = RCN_DATA_PATH.with_name("rcn_mieszkania_app.parquet")
    data_path = RCN_DATA_PATH if RCN_DATA_PATH.is_file() else ensure_private_asset(
        deployment_path, "transactions"
    )
    data = pd.read_parquet(
        data_path,
        columns=[
            "lat", "lon", "teryt", "lok_cena_brutto", "lok_pow_uzyt",
            "lok_liczba_izb", "lok_nr_kond", "lok_adres", "rok",
        ],
    )
    data = data.dropna(
        subset=["lat", "lon", "lok_cena_brutto", "lok_pow_uzyt", "rok"]
    ).copy()
    data = data[
        (data["lok_pow_uzyt"] > 0)
        & (data["lok_cena_brutto"] > 0)
    ].copy()
    data["cena_m2"] = data["lok_cena_brutto"] / data["lok_pow_uzyt"]
    data["rok"] = data["rok"].astype(int)
    return data


@st.cache_data
def load_county_boundaries():
    boundaries = gpd.read_parquet(COUNTY_BOUNDARIES_PATH).sort_values("teryt")
    if len(boundaries) != len(AREA_BY_CODE) or set(boundaries["teryt"]) != set(AREA_BY_CODE):
        raise ValueError("Lista TERYT aplikacji nie odpowiada plikowi granic PRG.")
    return boundaries


def county_at(latitude, longitude):
    boundaries = load_county_boundaries()
    point = gpd.GeoSeries(
        gpd.points_from_xy([longitude], [latitude]), crs="EPSG:4326"
    ).to_crs(boundaries.crs).iloc[0]
    matches = boundaries.loc[boundaries.geometry.covers(point), "teryt"]
    return None if matches.empty else matches.iloc[0]


def calculate_neighborhood(data, latitude, longitude):
    """Policz statystyki transakcji oddalonych o 1, 3 i 5 km od punktu."""
    earth_radius_km = 6371.0088
    latitudes = np.radians(data["lat"].to_numpy())
    longitudes = np.radians(data["lon"].to_numpy())
    selected_latitude = math.radians(latitude)
    selected_longitude = math.radians(longitude)

    delta_latitude = latitudes - selected_latitude
    delta_longitude = longitudes - selected_longitude
    haversine = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(selected_latitude)
        * np.cos(latitudes)
        * np.sin(delta_longitude / 2) ** 2
    )
    distances = 2 * earth_radius_km * np.arcsin(np.sqrt(haversine))

    nearby = data.assign(odleglosc_km=distances)
    statistics = {}
    for radius in (1, 3, 5):
        transactions = nearby[nearby["odleglosc_km"] <= radius]
        statistics[radius] = {
            "count": int(len(transactions)),
            "median": (
                float(transactions["cena_m2"].median())
                if len(transactions) >= 3
                else None
            ),
        }

    # Trend pokazujemy dla 3 km, a przy małej liczbie obserwacji rozszerzamy
    # obszar do 5 km. Lata z mniej niż trzema transakcjami są pomijane.
    trend_radius = 3 if statistics[3]["count"] >= 20 else 5
    trend_source = nearby[nearby["odleglosc_km"] <= trend_radius]
    trend = (
        trend_source.groupby("rok")["cena_m2"]
        .agg(mediana="median", liczba="size")
        .reset_index()
    )
    trend = trend[trend["liczba"] >= 3]
    return statistics, trend, trend_radius


def find_similar_properties(
    data,
    latitude,
    longitude,
    apartment_area,
    apartment_rooms,
    apartment_floor,
    limit=3,
):
    """Znajdź najbliższe transakcje najbardziej podobne do formularza."""
    latitudes = np.radians(data["lat"].to_numpy())
    longitudes = np.radians(data["lon"].to_numpy())
    selected_latitude = math.radians(latitude)
    selected_longitude = math.radians(longitude)
    delta_latitude = latitudes - selected_latitude
    delta_longitude = longitudes - selected_longitude
    haversine = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(selected_latitude)
        * np.cos(latitudes)
        * np.sin(delta_longitude / 2) ** 2
    )
    distances = 2 * 6371.0088 * np.arcsin(np.sqrt(haversine))

    candidates = data.assign(odleglosc_km=distances)
    candidates = candidates[candidates["odleglosc_km"] <= 10].copy()
    if candidates.empty:
        return candidates

    candidates["roznica_pow"] = (
        (candidates["lok_pow_uzyt"] - apartment_area).abs()
        / max(float(apartment_area), 1.0)
    )
    close_area = candidates[candidates["roznica_pow"] <= .35].copy()
    if not close_area.empty:
        candidates = close_area

    candidates["roznica_izb"] = (
        candidates["lok_liczba_izb"].sub(apartment_rooms).abs().fillna(2)
    )
    candidates["roznica_kond"] = (
        candidates["lok_nr_kond"].sub(apartment_floor).abs().fillna(5)
    )
    latest_year = int(data["rok"].max())
    candidates["wynik_podobienstwa"] = (
        3.0 * candidates["roznica_pow"]
        + .45 * candidates["roznica_izb"]
        + .08 * candidates["roznica_kond"]
        + .25 * (candidates["odleglosc_km"] / 5)
        + .08 * (latest_year - candidates["rok"])
    )
    candidates = candidates.drop_duplicates(
        subset=["lok_adres", "lok_cena_brutto", "lok_pow_uzyt", "rok"]
    )
    return candidates.nsmallest(limit, "wynik_podobienstwa")


def calculate_linear_contributions(pipeline, data):
    """Policz lokalny, orientacyjny wpływ grup cech na wycenę w złotych.

    Regresja pracuje na logarytmie ceny. Dla każdej grupy wyznaczamy różnicę
    między bieżącą predykcją a kontrfaktyczną predykcją po wyzerowaniu wkładu
    tej grupy w skali logarytmicznej. Wyniki pokazują kierunek i względną siłę
    wpływu, ale nie tworzą addytywnego rozkładu ceny.
    """
    feature_frame = pipeline.named_steps["features"].transform(data)
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(feature_frame)
    transformed_names = preprocessor.get_feature_names_out()

    target_transformer = pipeline.named_steps["model"]
    regressor = target_transformer.regressor_
    coefficients = np.asarray(regressor.coef_).reshape(-1)
    values = np.asarray(transformed).reshape(-1)
    prediction_log = float(regressor.predict(transformed)[0])
    prediction_price = float(np.expm1(prediction_log))

    categorical_names = [
        "tran_rodzaj_rynku",
        "tran_sprzedajacy",
        "tran_kupujacy",
        "nier_prawo",
        "teryt",
    ]
    grouped_log_contributions = {}
    for transformed_name, contribution in zip(
        transformed_names,
        values * coefficients,
    ):
        base_name = transformed_name.split("__", 1)[-1]
        for categorical_name in categorical_names:
            if base_name == categorical_name or base_name.startswith(f"{categorical_name}_"):
                base_name = categorical_name
                break
        grouped_log_contributions[base_name] = (
            grouped_log_contributions.get(base_name, 0.0) + float(contribution)
        )

    rows = []
    for feature_name, log_contribution in grouped_log_contributions.items():
        counterfactual_price = float(np.expm1(prediction_log - log_contribution))
        rows.append(
            {
                "feature": feature_name,
                "effect": prediction_price - counterfactual_price,
            }
        )

    return pd.DataFrame(rows).sort_values(
        "effect",
        key=lambda series: series.abs(),
        ascending=False,
    )


# Session State zachowuje współrzędne po kliknięciu mapy i ponownym
# przeliczeniu całego skryptu przez Streamlit.
st.session_state.setdefault("lat", DEFAULT_LATITUDE)
st.session_state.setdefault("lon", DEFAULT_LONGITUDE)
st.session_state.setdefault("lat_input", DEFAULT_LATITUDE)
st.session_state.setdefault("lon_input", DEFAULT_LONGITUDE)
st.session_state.setdefault("selected_area", "Warszawa")

# Zmiana wartości widgetów musi nastąpić przed ich utworzeniem. Kliknięcie mapy
# zapisuje więc wybór jako oczekujący, a ten blok stosuje go po st.rerun().
pending_map_selection = st.session_state.pop("pending_map_selection", None)
if pending_map_selection:
    st.session_state.lat_input = pending_map_selection["lat"]
    st.session_state.lon_input = pending_map_selection["lon"]
    st.session_state.selected_area = pending_map_selection["area"]
    st.session_state.map_detected_area = pending_map_selection["area"]
    st.session_state.map_detected_point = (pending_map_selection["lat"], pending_map_selection["lon"])
    st.session_state.map_detection_note = pending_map_selection["note"]


# =============================================================================
# 4. PANEL BOCZNY — DANE WEJŚCIOWE UŻYTKOWNIKA
# =============================================================================
with st.sidebar:
    section_title("📍", "Lokalizacja", "Wybierz punkt na mapie lub podaj współrzędne.")
    mode = st.radio("Sposób wyboru", ["Kliknij na mapie", "Wpisz adres"], horizontal=True, label_visibility="collapsed")
    st.text_input("Adres" if mode == "Wpisz adres" else "Wybrana lokalizacja", "Warszawa, Wola", disabled=mode != "Wpisz adres")
    lat = st.number_input(
        "Szerokość geograficzna (lat)",
        min_value=50.9,
        max_value=53.6,
        step=.0001,
        format="%.4f",
        key="lat_input",
    )
    lon = st.number_input(
        "Długość geograficzna (lon)",
        min_value=19.0,
        max_value=23.2,
        step=.0001,
        format="%.4f",
        key="lon_input",
    )
    selected_area = st.selectbox(
        "Powiat lub miasto na prawach powiatu",
        options=list(TERYT_OPTIONS),
        key="selected_area",
    )
    teryt = TERYT_OPTIONS[selected_area]
    st.caption(f"Kod TERYT: {teryt}")
    if (
        st.session_state.get("map_detection_note")
        and selected_area == st.session_state.get("map_detected_area")
        and (lat, lon) == st.session_state.get("map_detected_point")
    ):
        st.info(st.session_state.map_detection_note)
    official_teryt = county_at(lat, lon)
    location_error = None
    if official_teryt is None:
        location_error = "Współrzędne leżą poza granicami województwa mazowieckiego według PRG."
    elif official_teryt != teryt:
        location_error = (
            f"Punkt leży w jednostce „{AREA_BY_CODE[official_teryt]}” "
            f"(TERYT {official_teryt}). Zmień powiat lub współrzędne."
        )
    location_valid = location_error is None
    if location_error:
        st.warning(location_error)
    st.session_state.lat, st.session_state.lon = lat, lon

    st.divider()
    section_title("🏠", "Parametry lokalu")
    area = st.number_input(
        "Powierzchnia użytkowa (m²)",
        min_value=10.0,
        max_value=300.0,
        value=65.0,
        step=1.0,
    )
    rooms = st.number_input("Liczba izb", min_value=1, max_value=10, value=3)
    floor = st.number_input("Kondygnacja", min_value=-5, max_value=53, value=3)

    additional_area_unknown = st.checkbox(
        "Nie znam powierzchni pomieszczeń przynależnych",
        value=True,
    )
    additional_area_input = st.number_input(
        "Powierzchnia pomieszczeń przynależnych (m²)",
        min_value=0.0,
        max_value=500.0,
        value=0.0,
        step=0.5,
        disabled=additional_area_unknown,
    )
    additional_area = 0.0 if additional_area_unknown else additional_area_input

    land_area_unknown = st.checkbox("Nie znam powierzchni gruntu", value=True)
    land_area_input = st.number_input(
        "Powierzchnia gruntu (m²)",
        min_value=0.0,
        max_value=25_000.0,
        value=0.0,
        step=1.0,
        disabled=land_area_unknown,
    )
    land_area = 0.0 if land_area_unknown else land_area_input

    st.divider()
    section_title("⚖", "Informacje prawne i transakcyjne")

    market_labels = {
        "wtorny": "Rynek wtórny",
        "pierwotny": "Rynek pierwotny",
        "brak": "Brak informacji",
    }
    party_labels = {
        "osobaFizyczna": "Osoba fizyczna",
        "osobaPrawna": "Osoba prawna",
        "jednostkaSamorzaduTerytorialnego": "Jednostka samorządu terytorialnego",
        "skarbPanstwa": "Skarb Państwa",
        "brak": "Brak informacji",
    }
    right_labels = {
        "wlasnoscLokaluWrazZPrawemZwiazanym": "Własność lokalu wraz z prawem związanym",
        "wlasnoscBudynkuWrazZPrawemZwiazanym": "Własność budynku wraz z prawem związanym",
        "wlasnoscNieruchomosciGruntowej": "Własność nieruchomości gruntowej",
        "uzytkowanieWieczyste": "Użytkowanie wieczyste",
        "brak": "Brak informacji",
    }

    market = st.selectbox(
        "Rodzaj rynku",
        list(market_labels),
        format_func=market_labels.get,
    )
    seller = st.selectbox(
        "Typ sprzedającego",
        list(party_labels),
        format_func=party_labels.get,
    )
    buyer = st.selectbox(
        "Typ kupującego",
        list(party_labels),
        format_func=party_labels.get,
    )
    property_right = st.selectbox(
        "Prawo do nieruchomości",
        list(right_labels),
        format_func=right_labels.get,
    )
    transaction_year = st.number_input(
        "Rok przewidywanej transakcji",
        min_value=2020,
        max_value=2030,
        value=2025,
    )
    transaction_month = st.selectbox(
        "Miesiąc przewidywanej transakcji",
        list(range(1, 13)),
        index=9,
    )
    transaction_month_index = (transaction_year - 2020) * 12 + transaction_month

    # Te pola zachowujemy z prototypu, lecz obecne modele RCN ich nie używają.
    with st.expander("Dodatkowe informacje (poza obecnym modelem)"):
        floors = st.number_input("Liczba pięter w budynku", 1, 50, 8)
        building_year = st.number_input("Rok budowy", 1800, 2026, 2018)
        standard = st.selectbox("Stan wykończenia", ["Dobry", "Bardzo dobry", "Deweloperski", "Do remontu"])
        balcony = st.selectbox("Balkon / taras", ["Tak", "Nie"])
        parking = st.selectbox("Miejsce parkingowe", ["Nie", "Tak"])

    known_features = 15 - int(additional_area_unknown) - int(land_area_unknown)
    st.caption(f"Kompletność danych modelowych: {known_features}/15 cech")
    st.progress(known_features / 15)

    if transaction_year > 2025:
        st.warning(
            "Wycena dla lat 2026–2030 jest ekstrapolacją poza zakres danych "
            "treningowych (2020–2025). Jakość prognoz po 2025 r. nie została "
            "zweryfikowana na danych z tych lat."
        )

    st.divider()
    section_title("▥", "Modele predykcyjne")
    show_all = st.checkbox("Pokaż wszystkie modele", value=True)
    selected_models = [m for m in MODELS if st.checkbox(m, value=True, disabled=show_all, key=f"show_{m}")]
    if show_all:
        selected_models = MODELS
    valuation_requested = st.button(
        "⌕  Wyceń mieszkanie",
        type="primary",
        use_container_width=True,
    )


# Rekord formularza zawiera wartości i flagi braków używane przez preprocessing.
model_input = pd.DataFrame(
    [
        {
            "lok_pow_uzyt": area,
            "lok_liczba_izb": rooms,
            "lok_nr_kond": floor,
            "lok_pow_przyn": additional_area,
            "nier_pow_gruntu": land_area,
            "tran_rodzaj_rynku": market,
            "tran_sprzedajacy": seller,
            "tran_kupujacy": buyer,
            "nier_prawo": property_right,
            "rok": transaction_year,
            "miesiac": transaction_month,
            "czas_miesiac": transaction_month_index,
            "teryt": teryt,
            "lat_model": lat,
            "lon_model": lon,
            "brak_liczby_izb": 0,
            "brak_kondygnacji": 0,
            "brak_lokalizacji": 0,
            "brak_pow_przyn": int(additional_area_unknown),
            "brak_nier_pow_gruntu": int(land_area_unknown),
        }
    ]
)

# Predykcja modeli drzewiastych oraz przygotowanie cech dla OLS V2
tree_predictions = {}
tree_model_error = None

try:
    prep, rf_model, xgb_model = load_tree_models()

    # Wybór 20 cech wymaganych przez preprocessing
    tree_input = model_input[prep["input_features"]].copy()

    # Transformacja do 73 cech
    tree_transformed = prep["preprocessor"].transform(tree_input)

    # Zachowanie nazw i kolejności cech
    ols_prepared_features = pd.DataFrame(
        tree_transformed,
        columns=prep["output_features"],
        index=tree_input.index
    )

    # Predykcje rzeczywistych wytrenowanych modeli
    tree_predictions["Random Forest"] = float(
        predict_tree_prices(rf_model, model_input)[0]
    )

    # Pipeline XGBoost sam przelicza logarytm ceny na złote.
    tree_predictions["XGBoost"] = float(
        predict_tree_prices(xgb_model, model_input)[0]
    )

except (FileNotFoundError, ValueError, KeyError, TypeError) as error:
    tree_model_error = str(error)


# Walidacja danych wpisanych w formularzu.
validation_messages = []
if location_error:
    validation_messages.append(location_error)
if area <= 0:
    validation_messages.append("Powierzchnia użytkowa musi być większa od zera.")

# Pierwszy rzeczywisty model podłączony do aplikacji. Pipeline sam wybiera
# wymagane 14 kolumn, tworzy cechy pochodne i wykonuje cały preprocessing.

# Predykcja aktualnego modelu OLS V2
linear_prediction = None
linear_metrics = None
linear_model_error = None
linear_contributions = None

if tree_model_error is None:
    try:
        # Wczytanie finalnego modelu OLS V2
        ols_artifact = joblib.load(
            ensure_private_asset(
                PROJECT_ROOT / "models" / "linear_regression_v2.joblib", "ols"
            )
        )
        ols_model = ols_artifact["model"]
        ols_features = ols_artifact["features"]

        # Wybór 55 cech ze wspólnego preprocessingu
        missing_features = set(ols_features) - set(ols_prepared_features.columns)

        if missing_features:
            raise ValueError(
                f"Brak cech dla OLS V2: {sorted(missing_features)}"
            )

        X_ols = ols_prepared_features[ols_features].copy()

        # Wyraz wolny wymagany przez statsmodels
        X_ols.insert(0, "const", 1.0)

        # Dokładna kolejność cech użytych przy treningu
        X_ols = X_ols[ols_model.model.exog_names]
        

        # Predykcja logarytmu ceny i przeliczenie na złotówki
        prediction_log = float(
            np.asarray(ols_model.predict(X_ols))[0]
        )

        linear_prediction = float(np.expm1(prediction_log))

        if not np.isfinite(linear_prediction) or linear_prediction <= 0:
            raise ValueError("OLS V2 zwrócił nieprawidłową cenę.")

        # Rzeczywiste metryki testowe OLS V2
        linear_metrics = load_linear_metrics()

    except (
        FileNotFoundError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError
    ) as error:
        linear_model_error = str(error)


st.markdown(
    """
    <div class="topbar">
      <div class="brand">
        <div class="brand-icon">⌂</div>
        <div>
          <div class="brand-title">System predykcji cen mieszkań</div>
          <div class="brand-sub">Województwo mazowieckie</div>
        </div>
      </div>
      <nav class="nav" aria-label="Nawigacja po aplikacji">
        <a class="nav-item" href="#wycena" target="_self">Wyceń mieszkanie</a>
        <a class="nav-item" href="#analiza-rynku" target="_self">Analiza rynku</a>
        <a class="nav-item" href="#porownanie-modeli" target="_self">Porównanie modeli</a>
        <a class="nav-item" href="#o-projekcie" target="_self">O projekcie</a>
        <a class="nav-item" href="#dane-i-metodologia" target="_self">Dane i metodologia</a>
      </nav>
    </div>
    <div class="page-intro">
      <div>
        <h1 id="wycena">Wycena mieszkania</h1>
        <p>Porównaj prognozy modeli i przeanalizuj lokalny rynek nieruchomości.</p>
      </div>
      <span class="data-badge">RCN 2020–2025</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if valuation_requested:
    if validation_messages:
        for message in validation_messages:
            st.error(message)
    elif linear_model_error:
        st.error(f"Nie udało się wykonać predykcji regresji liniowej: {linear_model_error}")
    elif tree_model_error is None:
        st.success("Obliczono wyceny dla trzech modeli.")

with st.expander("Podgląd danych wejściowych dla pipeline'u", expanded=False):
    st.caption(
        "Narzędzie diagnostyczne: surowy rekord przed imputacją, skalowaniem "
        "i kodowaniem kategorii."
    )

    preview_labels = {
        "lok_pow_uzyt": "Powierzchnia użytkowa",
        "lok_liczba_izb": "Liczba izb",
        "lok_nr_kond": "Kondygnacja",
        "lok_pow_przyn": "Powierzchnia przynależna",
        "nier_pow_gruntu": "Powierzchnia gruntu",
        "tran_rodzaj_rynku": "Rodzaj rynku",
        "tran_sprzedajacy": "Typ sprzedającego",
        "tran_kupujacy": "Typ kupującego",
        "nier_prawo": "Prawo do nieruchomości",
        "rok": "Rok transakcji",
        "miesiac": "Miesiąc transakcji",
        "czas_miesiac": "Indeks czasu",
        "teryt": "Kod TERYT",
        "lat_model": "Szerokość geograficzna",
        "lon_model": "Długość geograficzna",
        "brak_liczby_izb": "Brak liczby izb",
        "brak_kondygnacji": "Brak kondygnacji",
        "brak_lokalizacji": "Brak lokalizacji",
        "brak_pow_przyn": "Brak powierzchni przynależnej",
        "brak_nier_pow_gruntu": "Brak powierzchni gruntu",
    }
    user_columns = [
        "lok_pow_uzyt", "lok_liczba_izb", "lok_nr_kond", "lok_pow_przyn",
        "nier_pow_gruntu", "tran_rodzaj_rynku", "tran_sprzedajacy",
        "tran_kupujacy", "nier_prawo", "rok", "miesiac", "teryt",
        "lat_model", "lon_model",
    ]
    technical_columns = [
        "czas_miesiac", "brak_liczby_izb", "brak_kondygnacji",
        "brak_lokalizacji", "brak_pow_przyn", "brak_nier_pow_gruntu",
    ]

    user_tab, technical_tab = st.tabs(["Dane użytkownika", "Cechy techniczne"])
    with user_tab:
        st.markdown(
            preview_list(model_input, user_columns, preview_labels),
            unsafe_allow_html=True,
        )
    with technical_tab:
        st.markdown(
            preview_list(model_input, technical_columns, preview_labels),
            unsafe_allow_html=True,
        )


# =============================================================================
# 5. LOGIKA WYCENY — PREDYKCJE WYTRAINOWANYCH MODELI
# =============================================================================

# Zatrzymaj renderowanie wyników, jeśli brakuje predykcji.
if tree_model_error is not None:
    st.error(f"Błąd predykcji RF / XGBoost: {tree_model_error}")
    st.stop()

if len(tree_predictions) != 2:
    st.error("Nie uzyskano predykcji obu modeli drzewiastych.")
    st.stop()

if linear_prediction is None:
    st.error("Nie uzyskano predykcji regresji liniowej.")
    st.stop()

# Kolejność zgodna z MODELS
prices = [
    tree_predictions["Random Forest"],
    tree_predictions["XGBoost"],
    linear_prediction
]



# =============================================================================
# 6. KARTY Z WYNIKAMI TRZECH MODELI
# =============================================================================

section_title(
    "",
    "Predykcja ceny – porównanie modeli",
    "Szacunki trzech wytrenowanych modeli dla podanych parametrów."
)

glyphs = ["♣", "▥", "⌁"]
shades = ["#e6f7ee", "#e8f2ff", "#f3ebfc"]

# Rzeczywiste metryki ze zbioru testowego
model_metrics = load_model_metrics()

for col, model, price, color, glyph, shade in zip(
    st.columns(3, gap="medium"),
    MODELS,
    prices,
    COLORS,
    glyphs,
    shades
):
    with col:
        if not location_valid:
            st.info("Wycena dostępna po poprawieniu lokalizacji.")
        elif model not in selected_models:
            st.markdown(
                '<div class="model-card" '
                'style="--accent:#526575;--shade:#eef2f6;--glow:#0000">'
                '<div class="model-name">Model ukryty</div></div>',
                unsafe_allow_html=True
            )
        else:
            # Wszystkie trzy ceny pochodzą z wytrenowanych modeli
            status = "MODEL RCN"

            # Średni błąd bezwzględny na zbiorze testowym
            model_mae = float(model_metrics[model]["mae"])

            # Orientacyjny zakres ceny oparty na MAE
            # Nie jest to przedział ufności ani przedział predykcji
            range_label = "Cena ± testowy MAE"
            lower = max(0.0, price - model_mae)
            upper = price + model_mae

            st.markdown(
                f'<div class="model-card" '
                f'style="--accent:{color};'
                f'--shade:{shade};--glow:{color}18">'
                f'<div class="model-name">'
                f'<span class="model-glyph">{glyph}</span>{model}'
                f'<span class="model-status">{status}</span></div>'
                f'<div class="model-caption">Przewidywana cena</div>'
                f'<div class="model-price">{pln(price)} zł</div>'
                f'<div class="model-sqm">{pln(price / area)} zł/m²</div>'
                f'<div class="range">'
                f'<span>{range_label}</span>'
                f'<b>{pln(lower)} – {pln(upper)} zł</b>'
                f'</div></div>',
                unsafe_allow_html=True
            )


st.caption(
    "MAE to średni błąd bezwzględny modelu na zbiorze testowym. Wartości "
    "przy kartach pokazują cenę pomniejszoną i powiększoną o ten błąd "
    "(z dolną granicą co najmniej 0 zł). Zakres nie określa prawdopodobieństwa, "
    "że cena tego mieszkania znajdzie się w podanych granicach."
)

# =============================================================================
# 7. ŚRODKOWY WIERSZ — MAPA, METRYKI I BŁĘDY MODELI
# =============================================================================
st.write("")
map_col, analysis_col = st.columns([1.42, 1], gap="medium")
with map_col:
    with st.container(border=True):
        section_title("🗺", "Lokalizacja na mapie")
        # Bezkluczowa warstwa bazowa. CARTO zaczęło odrzucać anonimowe
        # zapytania komunikatem "API KEY REQUIRED".
        fmap = folium.Map(
            location=[lat, lon],
            zoom_start=11,
            tiles="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
            attr="© OpenStreetMap contributors",
        )
        folium.CircleMarker([lat, lon], radius=11, color="#d52b32", weight=3, fill=True, fill_color="#ff3f46", fill_opacity=.9, tooltip="Wybrana lokalizacja").add_to(fmap)
        event = st_folium(fmap, height=390, use_container_width=True, key="valuation_map", returned_objects=["last_clicked"])
        if event and event.get("last_clicked"):
            point = event["last_clicked"]
            new_location = (round(point["lat"], 4), round(point["lng"], 4))
            if new_location != st.session_state.get("last_map_click") and new_location != (lat, lon):
                st.session_state.last_map_click = new_location
                detected_code = county_at(*new_location)
                if detected_code is None:
                    st.warning("Wybierz punkt wewnątrz granic województwa mazowieckiego.")
                else:
                    detected_area = AREA_BY_CODE[detected_code]
                    st.session_state.pending_map_selection = {
                        "lat": new_location[0],
                        "lon": new_location[1],
                        "area": detected_area,
                        "note": f"Powiat według granic PRG: {detected_area} (TERYT {detected_code}).",
                    }
                    st.rerun()
with analysis_col:
    with st.container(border=True):
        st.markdown('<div id="porownanie-modeli"></div>', unsafe_allow_html=True)
        section_title(
            "▥",
            "Porównanie modeli – metryki jakości",
            "Wyniki na zbiorze testowym: 41 304 transakcje."
        )

        model_metrics = load_model_metrics()

        metrics = pd.DataFrame([
            {
                "Model": model,
                "MAE (zł)": model_metrics[model]["mae"],
                "RMSE (zł)": model_metrics[model]["rmse"],
                "R²": model_metrics[model]["r2"]
            }
            for model in MODELS
        ])

        st.dataframe(
            metrics.style.format({
                "MAE (zł)": "{:,.0f}",
                "RMSE (zł)": "{:,.0f}",
                "R²": "{:.4f}"
            }),
            hide_index=True,
            use_container_width=True,
            height=145
        )

        st.caption(
            "Rzeczywiste wyniki trzech modeli na wspólnym zbiorze testowym "
            "(41 304 transakcje RCN)."
        )
    with st.container(border=True):
        
        section_title(
            "⌘",
            "Porównanie błędów modeli (zbiór testowy)",
            "Rzeczywiste wartości MAE i RMSE dla 41 304 transakcji."
        )

        model_metrics = load_model_metrics()

        fig_err = go.Figure()

        for metric, color in [
            ("mae", "#2366b5"),
            ("rmse", "#7844a0")
        ]:
            fig_err.add_trace(
                go.Bar(
                    name=metric.upper(),
                    x=MODELS,
                    y=[model_metrics[model][metric] for model in MODELS],
                    marker_color=color,
                    hovertemplate=(
                        "%{x}<br>"
                        + metric.upper()
                        + ": %{y:,.0f} zł<extra></extra>"
                    )
                )
            )

        fig_err.update_layout(
            barmode="group",
            height=270,
            margin=dict(l=10, r=5, t=10, b=5),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#334b66",
            legend=dict(orientation="h", y=1.15),
            yaxis=dict(
                title="Błąd predykcji (zł)",
                gridcolor="#dce6f1"
            ),
            xaxis=dict(gridcolor="#dce6f1")
        )

        st.plotly_chart(
            fig_err,
            use_container_width=True,
            config={"displayModeBar": False}
        )


# =============================================================================
# 8. DOLNY WIERSZ — CECHY, ANALIZA OKOLICY I PODOBNE OFERTY
# =============================================================================
bottom_a, bottom_b, bottom_c = st.columns([1.18, .95, 1], gap="medium")
with bottom_a:
    with st.container(border=True):
        section_title("⌕", "Jak zmiana parametrów wpływa na wycenę")
        if location_valid:
            interpretation_model = st.segmented_control(
                "Model",
                MODELS,
                default="Linear Regression",
                label_visibility="collapsed",
                key="interpretation_model",
            )

            area_step = 5 if area <= 295 else -5
            rooms_step = 1 if rooms < 10 else -1
            floor_step = 1 if floor < 53 else -1
            other_market = "wtorny" if market == "pierwotny" else "pierwotny"
            scenarios = [
                (f"Powierzchnia {area_step:+g} m²", "lok_pow_uzyt", area + area_step),
                (f"Liczba izb {rooms_step:+d}", "lok_liczba_izb", rooms + rooms_step),
                (f"Kondygnacja {floor_step:+d}", "lok_nr_kond", floor + floor_step),
                (market_labels[other_market], "tran_rodzaj_rynku", other_market),
            ]
            scenario_inputs = pd.concat(
                [model_input.assign(**{column: value}) for _, column, value in scenarios],
                ignore_index=True,
            )
            scenario_features = pd.DataFrame(
                prep["preprocessor"].transform(scenario_inputs[prep["input_features"]]),
                columns=prep["output_features"],
            )

            if interpretation_model == "Linear Regression":
                scenario_ols = scenario_features.assign(const=1.0)[ols_model.model.exog_names]
                scenario_prices = np.expm1(ols_model.predict(scenario_ols))
                base_price = linear_prediction
            else:
                tree_model = rf_model if interpretation_model == "Random Forest" else xgb_model
                scenario_prices = predict_tree_prices(tree_model, scenario_inputs)
                base_price = tree_predictions[interpretation_model]

            changes = sorted(
                zip((label for label, _, _ in scenarios), np.asarray(scenario_prices) - base_price),
                key=lambda item: abs(item[1]),
                reverse=True,
            )
            features, effects = zip(*changes)
            interpretation_caption = (
                "Każdy słupek pokazuje różnicę względem bieżącej wyceny po zmianie "
                "jednego parametru. Pozostałe wartości formularza są takie same."
            )

            fig = go.Figure(
                go.Bar(
                    x=effects,
                    y=features,
                    orientation="h",
                    marker_color=["#65b6f0" if value >= 0 else "#f05b8d" for value in effects],
                    hovertemplate="%{y}<br>Zmiana wyceny: %{x:+,.0f} zł<extra></extra>",
                )
            )
            fig.update_layout(
                height=268,
                margin=dict(l=5, r=5, t=5, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#334b66", size=10),
                xaxis=dict(title="Zmiana wyceny (zł)", gridcolor="#dce6f1"),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            st.caption(interpretation_caption)
        else:
            st.info("Wybierz zgodne współrzędne i powiat, aby zobaczyć wykres.")
with bottom_b:
    with st.container(border=True):
        st.markdown('<div id="analiza-rynku"></div>', unsafe_allow_html=True)
        section_title("📍", "Analiza okolicy")
        neighborhood_data = load_neighborhood_data()
        neighborhood_stats, neighborhood_trend, trend_radius = calculate_neighborhood(
            neighborhood_data,
            lat,
            lon,
        )

        if neighborhood_stats[5]["count"] == 0:
            st.warning(
                "Słabe pokrycie danymi RCN. W promieniu 5 km od wybranej "
                "lokalizacji nie znaleziono transakcji w użytym zbiorze. "
                "Traktuj wycenę ostrożnie i porównaj ją z danymi z szerszego obszaru."
            )
        elif neighborhood_stats[3]["count"] == 0:
            st.warning(
                "Ograniczone pokrycie danymi RCN. Najbliższe transakcje "
                "w użytym zbiorze są w odległości od 3 do 5 km."
            )

        statistic_rows = []
        for radius in (1, 3, 5):
            result = neighborhood_stats[radius]
            if result["median"] is None:
                value = f"Za mało danych (n={result['count']})"
            else:
                value = f"{pln(result['median'])} zł"
            statistic_rows.append(
                '<div class="stat-row">'
                f'<span>Mediana ceny za m² ({radius} km)</span>'
                f"<b>{value}</b></div>"
            )
        statistic_rows.append(
            '<div class="stat-row">'
            '<span>Liczba transakcji w promieniu 3 km</span>'
            f'<b>{neighborhood_stats[3]["count"]:,}</b></div>'.replace(",", " ")
        )
        st.markdown(
            '<div class="stats">' + "".join(statistic_rows) + "</div>",
            unsafe_allow_html=True,
        )

        st.caption(f"Trend mediany ceny za m² · promień {trend_radius} km")
        if neighborhood_trend.empty:
            st.info("Brak wystarczającej liczby transakcji do wyznaczenia trendu.")
        else:
            fig = go.Figure(
                go.Scatter(
                    x=neighborhood_trend["rok"],
                    y=neighborhood_trend["mediana"],
                    customdata=neighborhood_trend["liczba"],
                    mode="lines+markers",
                    line=dict(color="#2da7ff", width=3),
                    marker=dict(color="#7dd4ff", size=6),
                    hovertemplate=(
                        "Rok: %{x}<br>Mediana: %{y:,.0f} zł/m²"
                        "<br>Transakcje: %{customdata}<extra></extra>"
                    ),
                )
            )
            fig.update_layout(
                height=207,
                margin=dict(l=5, r=5, t=5, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#334b66", size=9),
                yaxis=dict(gridcolor="#dce6f1", tickformat=",.0f"),
                xaxis=dict(gridcolor="#dce6f1", dtick=1),
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                config={"displayModeBar": False},
            )
        st.caption("Źródło: oczyszczone transakcje RCN z lat 2020–2025.")
with bottom_c:
    with st.container(border=True):
        section_title("⌕", "Podobne nieruchomości w okolicy")
        similar_properties = find_similar_properties(
            load_neighborhood_data(),
            lat,
            lon,
            area,
            rooms,
            floor,
            limit=3,
        )

        if similar_properties.empty:
            st.info("Nie znaleziono porównywalnych transakcji w promieniu 10 km.")
        else:
            for _, property_row in similar_properties.iterrows():
                property_rooms = (
                    f"{int(property_row['lok_liczba_izb'])} izby"
                    if pd.notna(property_row["lok_liczba_izb"])
                    else "liczba izb: brak"
                )
                property_floor = (
                    f"kond. {int(property_row['lok_nr_kond'])}"
                    if pd.notna(property_row["lok_nr_kond"])
                    else "kondygnacja: brak"
                )
                property_address = (
                    str(property_row["lok_adres"])
                    if pd.notna(property_row["lok_adres"])
                    else "Adres nieudostępniony"
                )
                title = (
                    f"{property_row['lok_pow_uzyt']:.0f} m² · "
                    f"{property_rooms} · {property_floor}"
                )
                details = (
                    f"{property_address} · transakcja {int(property_row['rok'])}"
                )
                price = f"{pln(property_row['lok_cena_brutto'])} zł"
                price_per_m2 = f"{pln(property_row['cena_m2'])} zł/m²"
                distance = f"{property_row['odleglosc_km']:.1f} km"
                st.markdown(
                    '<div class="property"><div class="property-img"></div><div>'
                    f'<b>{html.escape(title)}</b><br>'
                    f'<span class="tiny-note">{html.escape(details)}</span><br>'
                    f'<b>{price}</b> <span class="tiny-note">· {price_per_m2}</span>'
                    f'</div><span class="distance">{distance}</span></div>',
                    unsafe_allow_html=True,
                )
        st.caption(
            "Rzeczywiste transakcje RCN uszeregowane według lokalizacji, "
            "powierzchni, liczby izb, kondygnacji i roku."
        )

st.header("O projekcie", anchor="o-projekcie")
st.markdown(
    "Aplikacja powstała w ramach pracy dyplomowej porównującej regresję liniową, "
    "Random Forest i XGBoost w predykcji cen transakcyjnych mieszkań w województwie "
    "mazowieckim. Aby porównać wyceny, wybierz lokalizację, uzupełnij parametry "
    "lokalu i kliknij **Wyceń mieszkanie** w panelu bocznym."
)

st.header("Dane i metodologia", anchor="dane-i-metodologia")
st.markdown(
    """
    - **Dane.** Modele i statystyki okolicy opierają się na oczyszczonych transakcjach
      mieszkaniowych z Rejestru Cen Nieruchomości (RCN) z lat 2020–2025.
    - **Wycena.** Modele szacują cenę transakcyjną na podstawie m.in. powierzchni,
      liczby izb, kondygnacji, lokalizacji, rodzaju rynku i daty transakcji.
      Cena za m² to oszacowana cena podzielona przez powierzchnię użytkową.
    - **Jakość modeli.** MAE i RMSE opisują błędy na zbiorze testowym. Wykres
      parametrów pokazuje, jak zmienia się wycena po zmianie jednej wartości formularza.
    - **Porównanie lokalne.** Mediany cen za m² i podobne transakcje pokazują
      historyczne ceny w otoczeniu punktu. Przy małej liczbie transakcji
      interpretuj wycenę ostrożnie.
    """
)
