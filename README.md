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
Jeśli dostępny jest `models/random_forest_inference.joblib`, używa kompaktowego
zapisu drzew z tego samego Random Forest. Eksport można odtworzyć poleceniem
`python src/export_compact_forest.py`, korzystając z oryginalnego pipeline’u
i lokalnego zbioru testowego.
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

## Prywatne pliki na Streamlit Community Cloud

Wgraj oryginalny plik `linear_regression_v2.joblib` i jeden z plików
transakcji wymienionych powyżej do prywatnego folderu na Google Drive.
Włącz Google Drive API w projekcie Google Cloud i udostępnij oba pliki
adresowi e-mail konta serwisowego jako odbiorcy z dostępem do odczytu.

W panelu aplikacji Streamlit dodaj konfigurację w **Settings → Secrets**.
Identyfikator pliku znajdziesz pomiędzy `/d/` i `/view` w jego linku.
Sumy SHA-256 oblicz dla dokładnie tych plików, które trafiły na Dysk,
np. poleceniem `Get-FileHash -Algorithm SHA256 <ścieżka>` w PowerShell.

```toml
[private_assets]
ols_id = "ID_PLIKU_MODELU"
ols_sha256 = "SHA256_PLIKU_MODELU"
transactions_id = "ID_PLIKU_TRANSAKCJI"
transactions_sha256 = "SHA256_PLIKU_TRANSAKCJI"

[google_service_account]
type = "service_account"
client_email = "ADRES_KONTA_SERWISOWEGO"
token_uri = "https://oauth2.googleapis.com/token"
private_key = """KLUCZ_PRYWATNY_Z_PLIKU_JSON_KONTA_SERWISOWEGO"""
```

Wartość `private_key` musi zachować podziały wierszy klucza PEM.
Ustaw widoczność wdrożenia zgodnie z uprawnieniami do oglądania danych
transakcyjnych, ponieważ aplikacja wyświetla informacje o transakcjach.

## Sprawdzenie przed pokazem

1. Dla domyślnej Warszawy kliknij **Wyceń mieszkanie**. Sprawdź trzy wyceny
   oraz opis testowego MAE pod kartami.
2. Kliknij inny punkt na mapie. Sprawdź zmianę współrzędnych w formularzu
   i przypisanie powiatu według granic PRG.
3. Wpisz ręcznie szerokość `50.9000` i długość `19.0000`. Sprawdź
   ostrzeżenie o położeniu poza województwem i wstrzymanie wyceny.
