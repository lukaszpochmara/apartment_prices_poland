# Przewodnik po aplikacji Streamlit

`app.py` jest wykonywany przy uruchomieniu i po zmianie kontrolki. Wczytywanie
pipeline’ów drzewiastych oraz zbioru RCN korzysta z pamięci podręcznej Streamlit.

## Od formularza do wyceny

1. Panel boczny tworzy `model_input` z parametrów lokalu i transakcji.
2. `predict_tree_prices` przekazuje cechy do tych samych kompletnych pipeline’ów
   Random Forest i XGBoost, które wykorzystuje `08_model_comparison_poprawiony.ipynb`.
   Odtwarza braki z flag formularza i zamienia nazwy kolumn współrzędnych na
   `lat` i `lon`. Pipeline XGBoost zwraca cenę w złotych.
3. OLS V2 korzysta z `preprocessing_final.joblib` i podzbioru cech z artefaktu
   modelu. Po dodaniu wyrazu wolnego aplikacja przelicza prognozę z użyciem
   `expm1`, zgodnie z notebookiem regresji liniowej.
4. Karty pokazują cenę całkowitą, cenę za m² i zakres oparty na testowym MAE.
   Wykres zmian parametrów korzysta z tych samych modeli co karty wycen.

## Mapa i dane lokalne

Kliknięcie mapy zapisuje współrzędne i powiat ustalony z granic PRG w stanie
sesji. Po ponownym wykonaniu skryptu formularz przyjmuje nowe wartości.
Przy ręcznym wpisywaniu współrzędnych aplikacja weryfikuje położenie punktu
w Mazowieckiem i zgodność z wybranym powiatem przed pokazaniem wyceny.

Sekcje analizy rynku pokazują mediany cen za m², trend cen i podobne
transakcje. Metryki modeli są wczytywane z plików w `reports/results/`.
