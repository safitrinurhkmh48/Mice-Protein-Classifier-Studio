"""Smoke test inferensi kedua model, tanpa perlu menjalankan server Streamlit."""
from pathlib import Path
import numpy as np
import pandas as pd

from predict import load_bundle, predict_frame, validate_feature_frame

ROOT = Path(__file__).resolve().parent
bundle = load_bundle()
features = bundle["features"]
example = pd.read_csv(ROOT / "contoh_input.csv")
assert len(features) == 77, f"Jumlah fitur tidak 77: {len(features)}"
assert len(bundle["classes"]) == 8, f"Jumlah kelas tidak 8: {len(bundle['classes'])}"

for model_name in bundle["model_names"]:
    results, probabilities = predict_frame(example, bundle, model_name)
    assert len(results) == len(example) == 8
    assert probabilities.shape == (8, 8)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    print(f"PASS {model_name}: {len(results)} baris, probabilitas delapan kelas valid")

# Negatif dan missing parsial tetap boleh; imputasi ditangani pipeline.
probe = example.iloc[[0]].copy()
probe.iloc[0, 0] = -0.062
probe.iloc[0, 1] = np.nan
for model_name in bundle["model_names"]:
    results, _ = predict_frame(probe, bundle, model_name)
    assert int(results["Fitur Kosong"].iloc[0]) >= 1
    print(f"PASS {model_name}: nilai negatif dan missing parsial diterima")

# Baris seluruhnya kosong harus ditolak.
all_missing = pd.DataFrame([{feature: np.nan for feature in features}])
try:
    validate_feature_frame(all_missing, features)
except ValueError:
    print("PASS validasi: baris yang seluruh fiturnya kosong ditolak")
else:
    raise AssertionError("Baris seluruhnya kosong seharusnya ditolak")

print("Semua pemeriksaan inferensi berhasil.")
