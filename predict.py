"""Validasi dan inferensi Mice Protein Classifier (Random Forest / SVM RBF)."""
from __future__ import annotations

from pathlib import Path
import io
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def load_bundle():
    path = ROOT / "models" / "model_bundle.joblib"
    if not path.exists():
        raise FileNotFoundError("Model belum tersedia. Pastikan folder models berisi model_bundle.joblib.")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "models" not in bundle or "features" not in bundle:
        raise ValueError("Format bundle model tidak dikenali. Jalankan train_model.py kembali.")
    return bundle


def validate_feature_frame(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Memvalidasi kolom dan numerik; NaN parsial boleh diimputasi pipeline.

    Nilai negatif tetap diperbolehkan karena dataset sumber memang memiliki nilai negatif.
    Metadata tambahan (mis. MouseID) tidak menjadi prediktor dan akan diabaikan.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input harus berupa tabel/dataframe.")
    if frame.empty:
        raise ValueError("Belum ada sampel yang dimasukkan.")
    if len(frame) > 10000:
        raise ValueError("Maksimal 10.000 sampel dalam satu kali proses.")
    if frame.columns.duplicated().any():
        dup = frame.columns[frame.columns.duplicated()].astype(str).tolist()
        raise ValueError("Nama kolom duplikat ditemukan: " + ", ".join(dup[:5]))

    missing = [col for col in features if col not in frame.columns]
    if missing:
        preview = ", ".join(missing[:8])
        more = " dan seterusnya" if len(missing) > 8 else ""
        raise ValueError(f"Input belum memiliki seluruh 77 fitur. Kolom yang hilang: {preview}{more}.")

    original = frame.loc[:, features]
    numeric = original.apply(pd.to_numeric, errors="coerce")
    invalid_text = numeric.isna() & original.notna()
    if invalid_text.any().any():
        cols = invalid_text.columns[invalid_text.any()].tolist()[:8]
        raise ValueError("Ada nilai nonnumerik pada fitur: " + ", ".join(cols) + ".")
    values = numeric.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Nilai infinity tidak diperbolehkan. Gunakan angka biasa atau kosongkan nilai.")
    all_missing = numeric.isna().all(axis=1)
    if all_missing.any():
        rows = (np.flatnonzero(all_missing.to_numpy()) + 1).tolist()
        raise ValueError(f"Semua nilai protein kosong pada baris: {rows[:8]}.")
    return numeric


def predict_frame(frame: pd.DataFrame, bundle: dict, model_name: str):
    """Keluarkan tabel label dan probabilitas untuk model yang dipilih."""
    models = bundle.get("models", {})
    if model_name not in models:
        raise ValueError(f"Model {model_name!r} tidak ditemukan dalam bundle.")
    features = list(bundle["features"])
    numeric = validate_feature_frame(frame, features)
    model = models[model_name]
    predictions = model.predict(numeric)
    probabilities = model.predict_proba(numeric)
    classes = [str(c) for c in model.classes_]

    sample_names = frame["Nama Sampel"].astype(str).tolist() if "Nama Sampel" in frame.columns else [f"Sampel {i}" for i in range(1, len(frame) + 1)]
    output = pd.DataFrame({
        "Nama Sampel": sample_names,
        "Prediksi Kelas": predictions,
        "Probabilitas Tertinggi": probabilities.max(axis=1),
        "Fitur Kosong": numeric.isna().sum(axis=1).to_numpy(),
        "Algoritma": model_name,
    })
    if "MouseID" in frame.columns:
        output.insert(1, "MouseID", frame["MouseID"].astype(str).to_numpy())
    probability_df = pd.DataFrame(probabilities, columns=classes)
    return output, probability_df


def read_csv_bytes(payload: bytes) -> pd.DataFrame:
    if not payload:
        raise ValueError("File CSV kosong.")
    if len(payload) > 10_000_000:
        raise ValueError("Ukuran file maksimal 10 MB.")
    try:
        return pd.read_csv(io.BytesIO(payload))
    except Exception as exc:
        raise ValueError("CSV tidak dapat dibaca. Gunakan file CSV dengan pemisah koma.") from exc
