# Predykcja cen mieszkań w województwie mazowieckim

Projekt jest częścią pracy dyplomowej poświęconej porównaniu skuteczności
regresji liniowej, Random Forest i XGBoost w predykcji cen transakcyjnych
lokali mieszkalnych.

## Źródło danych

Podstawę modelowania stanowią dane z Rejestru Cen Nieruchomości (RCN) dla
województwa mazowieckiego z lat 2020–2025. 
## Struktura projektu

- `data/raw` — dane źródłowe,
- `data/processed` — dane po czyszczeniu i przygotowaniu cech,
- `notebooks` — kolejne etapy analizy i modelowania,
- `models` — miejsce na zapisane pipeline'y modeli,
- `src` — docelowy kod przygotowania danych i predykcji,
- `app` — aplikacja Streamlit,
- `reports` — wyniki, tabele, wykresy i dokumentacja audytu.

## Uruchomienie aplikacji

Uruchom polecenia z katalogu `apartment_prices_poland`. Poniższe polecenia
tworzą osobne środowisko Python 3.13 w katalogu `.venv`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Aplikacja korzysta z wytrenowanej regresji liniowej, Random Forest i XGBoost.
Do uruchomienia potrzebuje następujących plików:

- `models/`: `preprocessing_final.joblib`, `linear_regression_v2.joblib`,
  `random_forest_pipeline.joblib` i `xgboost_pipeline.joblib`,
- `notebooks/rf_preprocessing.py`, używany przy wczytywaniu pipeline’ów,
- `reports/results/`: `linear_regression.json`, `random_forest.json`
  i `xgboost.json`,
- `data/processed/rcn_mieszkania_app.parquet` (lub lokalny plik `rcn_mieszkania_clean.parquet`),
- `data/processed/prg_mazowieckie_powiaty.parquet`, granice 42 jednostek
  powiatowych z [usługi WFS Państwowego Rejestru Granic GUGiK](https://mapy.geoportal.gov.pl/wss/service/PZGIK/PRG/WFS/AdministrativeBoundaries).
  Migawka warstwy `A02_Granice_powiatow` dla kodów `14*` z 8 grudnia 2026 r.

Kafelki mapy OpenStreetMap wymagają dostępu do internetu w przeglądarce.

## Sprawdzenie przed pokazem

1. Dla domyślnej Warszawy kliknij **Wyceń mieszkanie**. Sprawdź trzy wyceny
   oraz opis testowego MAE pod kartami.
2. Kliknij inny punkt na mapie. Sprawdź zmianę współrzędnych w formularzu
   i przypisanie powiatu według granic PRG.
3. Wpisz ręcznie szerokość `50.9000` i długość `19.0000`. Sprawdź
   ostrzeżenie o położeniu poza województwem i wstrzymanie wyceny.
