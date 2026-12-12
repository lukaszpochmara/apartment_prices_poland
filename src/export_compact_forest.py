"""Export the fitted forest and verify predictions against the original."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from compact_forest import export_forest, predict_forest

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT / "notebooks"))
    models = ROOT / "models"
    original = joblib.load(models / "random_forest_pipeline.joblib")
    sample = pd.read_parquet(ROOT / "data" / "processed" / "test_rf_raw.parquet")
    sample = sample.sample(n=256, random_state=42).drop(columns="lok_cena_brutto")
    expected = original.predict(sample)
    artifact = export_forest(original)
    del original
    np.testing.assert_allclose(predict_forest(artifact, sample), expected, rtol=1e-12, atol=1e-7)
    path = models / "random_forest_inference.joblib"
    joblib.dump(artifact, path, compress=1)
    print(f"{path.name}: {path.stat().st_size:,} bytes; 256 matching predictions.")


if __name__ == "__main__":
    main()
