"""Export the model coefficients and the transaction columns used by Streamlit."""

import json
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def main():
    models = ROOT / "models"
    artifact = joblib.load(models / "linear_regression_v2.joblib")
    model = artifact["model"]
    coefficients = np.asarray(model.params, dtype=float)
    sample = model.model.exog[:100]
    np.testing.assert_allclose(sample @ coefficients, model.predict(sample))
    payload = {
        "features": artifact["features"],
        "columns": model.model.exog_names,
        "coefficients": coefficients.tolist(),
    }
    (models / "linear_regression_v2.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    data = ROOT / "data" / "processed"
    columns = [
        "lat", "lon", "teryt", "lok_cena_brutto", "lok_pow_uzyt",
        "lok_liczba_izb", "lok_nr_kond", "lok_adres", "rok",
    ]
    transactions = pq.read_table(data / "rcn_mieszkania_clean.parquet", columns=columns)
    pq.write_table(transactions.replace_schema_metadata(None), data / "rcn_mieszkania_app.parquet")


if __name__ == "__main__":
    main()
