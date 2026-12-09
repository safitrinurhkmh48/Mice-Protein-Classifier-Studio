from __future__ import annotations

import json
import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve, auc

from predict import load_bundle, predict_frame, validate_feature_frame, read_csv_bytes

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "mice_protein.csv"
EXAMPLE_PATH = ROOT / "contoh_input.csv"
TEMPLATE_PATH = ROOT / "template_input.csv"
SUMMARY_PATH = ROOT / "hasil" / "summary.json"
EVALUATION_PATH = ROOT / "hasil" / "evaluation.joblib"
APP_VERSION = "3.1 · Statistical & Demo Refinements"

st.set_page_config(
    page_title="Mice Protein Classifier | Bioinformatics Studio",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Visual system — warm ivory, midnight navy, teal, and muted gold.
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
      --ink:#1D303B; --muted:#657780; --navy:#172E3A; --navy2:#203D49;
      --teal:#26796F; --teal2:#3C9788; --mint:#E8F3EE; --gold:#D8A65B;
      --paper:#F5F7F5; --white:#FFFFFF; --line:#DFE7E3; --soft:#EEF3F0;
    }
    html, body, [data-testid="stApp"] { background:var(--paper); color:var(--ink); font-family:'DM Sans','Segoe UI',sans-serif; }
    [data-testid="stAppViewContainer"] { background:var(--paper); }
    .block-container { max-width:1480px; padding-top:1.5rem; padding-bottom:3rem; }
    h1,h2,h3,h4 { font-family:'Manrope','Segoe UI',sans-serif !important; color:var(--ink); letter-spacing:-.025em; }
    p, label, li, div { font-family:'DM Sans','Segoe UI',sans-serif; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#172E3A 0%,#1D3C45 100%); border-right:1px solid #294c54; }
    [data-testid="stSidebar"] * { color:#ECF4F1; }
    [data-testid="stSidebar"] .stRadio > label { color:#BBD0C9 !important; font-size:.72rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }
    [data-testid="stSidebar"] .stRadio [role="radiogroup"] { gap:.3rem; }
    [data-testid="stSidebar"] .stRadio [role="radio"] { background:transparent; padding:.54rem .65rem; border-radius:11px; border:1px solid transparent; }
    [data-testid="stSidebar"] .stRadio [role="radio"]:hover { background:#244952; }
    [data-testid="stSidebar"] .stRadio [aria-checked="true"] { background:#2B625F; border-color:#4B8981; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#ADC4BC !important; }
    [data-testid="stSidebar"] hr { border-color:#36565B; }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:14px 16px; box-shadow:0 5px 18px rgba(23,46,58,.035); }
    [data-testid="stMetricLabel"] { color:var(--muted) !important; font-weight:700; }
    [data-testid="stMetricValue"] { color:var(--ink) !important; font-family:'Manrope',sans-serif; font-weight:800; }
    div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {
      border-radius:11px; min-height:2.65rem; font-weight:700; border:1px solid #D4E0DB;
      transition:all .16s ease; box-shadow:none;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover { border-color:var(--teal); color:var(--teal); transform:translateY(-1px); }
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] { background:var(--teal); border-color:var(--teal); color:#fff; }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover { background:#1D625A; color:#fff; }
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div[data-baseweb="select"] { border-radius:10px; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap:.35rem; border-bottom:1px solid var(--line); }
    [data-testid="stTabs"] [data-baseweb="tab"] { background:#EDF2EF; border-radius:10px 10px 0 0; padding:.65rem 1rem; color:#52666B; }
    [data-testid="stTabs"] [aria-selected="true"] { background:#fff !important; color:var(--teal) !important; border-bottom:2px solid var(--teal); }
    [data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:13px; }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    [data-testid="stAlert"] { border-radius:12px; }
    [data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1rem 1.1rem; }
    .brand-lockup { padding:.55rem .2rem 1rem; }
    .brand-mark { display:flex; width:46px; height:46px; align-items:center; justify-content:center; border-radius:14px; background:linear-gradient(145deg,#D9EEE5,#A8D3C2); color:#184C46; font-size:1.6rem; margin-bottom:.8rem; box-shadow:0 8px 20px rgba(4,20,28,.15); }
    .brand-name { color:#fff; font-family:'Manrope',sans-serif; font-weight:800; font-size:1.04rem; letter-spacing:.04em; }
    .brand-sub { color:#AFCBC1; font-size:.66rem; font-weight:700; letter-spacing:.16em; margin-top:.15rem; }
    .side-note { background:#24464D; border:1px solid #39636A; border-radius:13px; padding:.8rem .85rem; color:#DDEBE5; font-size:.78rem; line-height:1.5; }
    .side-chip { display:inline-block; border:1px solid #54847A; background:#2D625C; color:#E7F5EE; border-radius:999px; padding:.22rem .6rem; font-size:.68rem; font-weight:800; letter-spacing:.08em; }
    .hero { position:relative; overflow:hidden; border-radius:24px; padding:2.1rem 2.25rem; color:#fff; background:linear-gradient(112deg,#172F3B 0%,#20544F 56%,#348779 100%); box-shadow:0 18px 44px rgba(25,64,65,.14); margin-bottom:1.25rem; }
    .hero:after { content:'🧬'; position:absolute; right:4%; top:7%; font-size:7.5rem; opacity:.13; transform:rotate(-17deg); }
    .hero-kicker { color:#BFE0D2; font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .hero h1 { color:#fff !important; font-size:clamp(2rem,4vw,3.15rem); line-height:1.1; margin:.55rem 0 .6rem; max-width:850px; }
    .hero p { color:#E0EEE8; max-width:800px; font-size:1.02rem; line-height:1.65; margin:0; }
    .hero-tag { display:inline-block; margin-top:1.05rem; color:#F6E6C8; border:1px solid rgba(240,216,177,.35); background:rgba(255,255,255,.08); border-radius:999px; padding:.32rem .72rem; font-size:.72rem; font-weight:700; }
    .eyebrow { color:var(--teal); font-size:.7rem; font-weight:800; text-transform:uppercase; letter-spacing:.15em; margin:0 0 .25rem; }
    .section-title { color:var(--ink); font-family:'Manrope',sans-serif; font-size:1.5rem; font-weight:800; letter-spacing:-.035em; margin:0 0 .22rem; }
    .section-desc { color:var(--muted); font-size:.9rem; line-height:1.6; margin:0 0 1rem; }
    .card { background:#fff; border:1px solid var(--line); border-radius:17px; padding:1rem 1.1rem; box-shadow:0 5px 20px rgba(23,46,58,.035); height:100%; }
    .card-label { color:#718188; font-size:.7rem; font-weight:800; letter-spacing:.11em; text-transform:uppercase; }
    .card-value { color:var(--ink); font-family:'Manrope',sans-serif; font-weight:800; font-size:1.75rem; margin:.35rem 0 .2rem; }
    .card-note { color:var(--muted); font-size:.82rem; line-height:1.5; }
    .feature-card { background:#fff; border:1px solid var(--line); border-radius:15px; padding:1rem; height:100%; }
    .feature-icon { width:37px; height:37px; display:flex; align-items:center; justify-content:center; border-radius:11px; background:#E7F2EC; color:#26796F; font-size:1.1rem; margin-bottom:.65rem; }
    .feature-title { color:var(--ink); font-weight:800; margin-bottom:.25rem; }
    .feature-copy { color:var(--muted); font-size:.83rem; line-height:1.55; }
    .step { background:#fff; border:1px solid var(--line); border-radius:13px; padding:.9rem 1rem; margin:.45rem 0; }
    .step-no { color:#B68B4B; font-family:'Manrope',sans-serif; font-weight:800; font-size:.78rem; letter-spacing:.1em; }
    .step-title { color:var(--ink); font-weight:800; margin:.12rem 0 .16rem; }
    .step-copy { color:var(--muted); font-size:.83rem; line-height:1.5; }
    .note { background:#EDF5F1; border:1px solid #D5E8DE; color:#31594D; padding:.85rem 1rem; border-radius:12px; line-height:1.55; font-size:.86rem; }
    .note-gold { background:#FFF7EB; border:1px solid #F0DFC1; color:#75582F; padding:.85rem 1rem; border-radius:12px; line-height:1.55; font-size:.86rem; }
    .footer { color:#7B8B8C; border-top:1px solid var(--line); margin-top:2.2rem; padding-top:1rem; font-size:.76rem; }
    .mini-stat { color:#D8EBE2; font-size:.8rem; }
    .mini-stat b { color:#fff; font-family:'Manrope',sans-serif; font-size:1.05rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Load local project assets
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model dan hasil evaluasi...")
def load_assets():
    bundle = load_bundle()
    evaluation = joblib.load(EVALUATION_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return bundle, evaluation, summary


@st.cache_data(show_spinner=False)
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_examples():
    return pd.read_csv(EXAMPLE_PATH)


try:
    bundle, evaluation, summary = load_assets()
    dataset = load_dataset()
    examples = load_examples()
except Exception as exc:
    st.error(f"Aset aplikasi belum dapat dimuat: {exc}")
    st.info("Pastikan folder data, models, dan hasil tersedia. Jika belum, jalankan train_model.py.")
    st.stop()

features = list(bundle["features"])
classes = list(bundle["classes"])
models = bundle["models"]
model_names = list(models.keys())
default_model = bundle["default_model"]

GENOTYPE = {"c": "Kontrol", "t": "Trisomi (Ts65Dn)"}
BEHAVIOR = {"CS": "Context → Shock", "SC": "Shock → Context"}
TREATMENT = {"s": "Saline", "m": "Memantine"}
CLASS_COLORS = ["#1F6E65", "#D6A45C", "#547C9D", "#AC7E9F", "#6A9C79", "#C17B5B", "#8A91B5", "#78999A"]


def section(eyebrow: str, title: str, description: str = ""):
    st.markdown(
        f"<div class='eyebrow'>{html.escape(eyebrow)}</div><div class='section-title'>{html.escape(title)}</div>"
        + (f"<div class='section-desc'>{html.escape(description)}</div>" if description else ""),
        unsafe_allow_html=True,
    )


def fmt_decimal_id(value, digits=3):
    """Format angka untuk tampilan UI Indonesia (koma desimal, titik ribuan)."""
    if value is None or pd.isna(value):
        return "—"
    text = f"{float(value):,.{digits}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_integer_id(value):
    if value is None or pd.isna(value):
        return "—"
    return f"{int(value):,}".replace(",", ".")


def pct(value, digits=1):
    return f"{float(value) * 100:.{digits}f}%".replace(".", ",")


def parse_decimal_id(value):
    """Parse input manual dengan koma desimal Indonesia; titik desimal juga diterima."""
    text = str(value).strip()
    if text == "":
        return np.nan
    if "," in text and "." in text:
        raise ValueError("Gunakan satu pemisah desimal saja (contoh: 0,123456).")
    try:
        return float(text.replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"Nilai '{text}' bukan angka yang valid.") from exc


def style_indonesian(df, digits=3, percent_columns=None):
    """Format kolom numerik pada tabel UI dengan koma desimal."""
    percent_columns = set(percent_columns or [])
    fmt = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in percent_columns:
            fmt[col] = lambda x: pct(x, 1)
        elif pd.api.types.is_integer_dtype(df[col]):
            fmt[col] = lambda x: fmt_integer_id(x)
        else:
            fmt[col] = lambda x, d=digits: fmt_decimal_id(x, d)
    return df.style.format(fmt, na_rep="—")


def class_info(label: str):
    parts = str(label).split("-")
    if len(parts) != 3:
        return str(label)
    return f"{GENOTYPE.get(parts[0], parts[0])} · {BEHAVIOR.get(parts[1], parts[1])} · {TREATMENT.get(parts[2], parts[2])}"


def metric_record(model_name):
    return next(x for x in summary["model_metrics"] if x["model"] == model_name)


def probability_chart(probability_row, title="Distribusi probabilitas per kelas"):
    series = pd.Series(probability_row, index=list(probability_row.index) if isinstance(probability_row, pd.Series) else None)
    ordered = series.sort_values(ascending=True)
    fig = px.bar(
        x=ordered.values, y=ordered.index, orientation="h", text=[pct(v) for v in ordered.values],
        labels={"x": "Probabilitas model", "y": "Kelas eksperimen"},
        color=ordered.values, color_continuous_scale=["#DCEDE5", "#86B7A2", "#26796F"],
    )
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0)
    fig.update_layout(
        title=title, height=370, margin=dict(l=10, r=48, t=55, b=12), showlegend=False,
        coloraxis_showscale=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(range=[0, min(1.18, max(.2, float(ordered.max()) * 1.2))], tickformat=".0%", gridcolor="#E8EFEB", title="Probabilitas"),
        yaxis=dict(title=None), font=dict(family="DM Sans", color="#344B52"),
    )
    return fig


def confusion_chart(matrix, title):
    arr = np.asarray(matrix)
    fig = go.Figure(go.Heatmap(
        z=arr, x=classes, y=classes, colorscale=[[0, "#F2F6F4"], [.45, "#89B9A6"], [1, "#1B645B"]],
        text=arr, texttemplate="%{text}", hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        colorbar=dict(title="Jumlah"),
    ))
    fig.update_layout(
        title=title, height=520, margin=dict(l=12, r=10, t=55, b=15),
        xaxis_title="Kelas prediksi", yaxis_title="Kelas aktual", xaxis=dict(tickangle=-35),
        yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#344B52"),
    )
    return fig


def get_training_medians(model_name):
    estimator = models[model_name]
    # SVM dibungkus CalibratedClassifierCV; median tetap berasal dari
    # pipeline imputasi yang menjadi estimator dasar.
    pipeline = estimator if hasattr(estimator, "named_steps") else getattr(estimator, "estimator", None)
    if pipeline is None or "imputer" not in pipeline.named_steps:
        raise RuntimeError("Pipeline imputasi median tidak ditemukan pada model.")
    return pipeline.named_steps["imputer"].statistics_


def clear_manual_prediction():
    st.session_state.pop("manual_prediction", None)


def _manual_key(feature):
    return f"manual_text__{feature}"


def initialise_manual_values():
    medians = get_training_medians(default_model)
    example = examples.iloc[0]
    for feature, median in zip(features, medians):
        key = _manual_key(feature)
        if key not in st.session_state:
            value = example[feature] if feature in example.index and pd.notna(example[feature]) else median
            st.session_state[key] = fmt_decimal_id(value, 6)
    if "manual_example_selector" not in st.session_state:
        st.session_state.manual_example_selector = 1
    if "manual_sample_name" not in st.session_state:
        st.session_state.manual_sample_name = str(example.get("Nama Sampel", "Sampel manual"))


def callback_load_example():
    idx = int(st.session_state.manual_example_selector) - 1
    row = examples.iloc[idx]
    medians = get_training_medians(default_model)
    for feature, median in zip(features, medians):
        value = row[feature]
        if pd.isna(value):
            value = median
        st.session_state[_manual_key(feature)] = fmt_decimal_id(value, 6)
    st.session_state.manual_sample_name = str(row.get("Nama Sampel", f"Contoh holdout {idx + 1}"))
    st.session_state.pop("manual_prediction", None)
    st.session_state.pop("manual_prediction_ground_truth", None)


def callback_load_medians():
    medians = get_training_medians(default_model)
    for feature, value in zip(features, medians):
        st.session_state[_manual_key(feature)] = fmt_decimal_id(value, 6)
    st.session_state.manual_sample_name = "Profil median data latih"
    st.session_state.pop("manual_prediction", None)
    st.session_state.pop("manual_prediction_ground_truth", None)


def identify_manual_holdout_example(manual_values):
    """Kembalikan metadata kelas aktual hanya jika nilai masih identik dengan contoh holdout."""
    idx = int(st.session_state.get("manual_example_selector", 1)) - 1
    if idx < 0 or idx >= len(examples):
        return None
    row = examples.iloc[idx]
    medians = get_training_medians(default_model)
    expected = {}
    for feature, median in zip(features, medians):
        value = row[feature]
        expected[feature] = float(median if pd.isna(value) else value)
    # Nilai form ditampilkan sampai 6 angka desimal; pembandingan memakai presisi tampilan itu.
    expected_display = {f: parse_decimal_id(fmt_decimal_id(v, 6)) for f, v in expected.items()}
    unchanged = all(np.isclose(float(manual_values[f]), expected_display[f], rtol=0, atol=1e-10) for f in features)
    if not unchanged or pd.isna(row.get("class", np.nan)):
        return None
    return {
        "mouse_id": str(row.get("MouseID", "—")),
        "mouse_group": str(row.get("ID Mencit", "—")),
        "actual_class": str(row["class"]),
        "source": "Contoh data holdout berlabel",
    }


# -----------------------------------------------------------------------------
# Sidebar navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
          <div class="brand-mark">🧬</div>
          <div class="brand-name">MICE PROTEIN</div>
          <div class="brand-sub">CLASSIFIER · BIOINFORMATICS STUDIO</div>
        </div>
        <hr>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "NAVIGASI UTAMA",
        ["Beranda", "Prediksi", "Eksplorasi Dataset", "Evaluasi Model", "Metodologi", "Tentang Proyek"],
        format_func=lambda x: {
            "Beranda": "⌂   Beranda",
            "Prediksi": "⌁   Prediksi",
            "Eksplorasi Dataset": "◫   Eksplorasi Dataset",
            "Evaluasi Model": "▤   Evaluasi Model",
            "Metodologi": "◎   Metodologi",
            "Tentang Proyek": "ⓘ   Tentang Proyek",
        }[x],
        key="navigation",
    )
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<span class='side-chip'>MODEL UNGGULAN</span>", unsafe_allow_html=True)
    st.markdown(f"**{default_model}**")
    default_metric = metric_record(default_model)
    st.caption(f"CV Macro-F1 seleksi: {fmt_decimal_id(default_metric['cv_f1_macro_mean'], 3)} ± {fmt_decimal_id(default_metric['cv_f1_macro_std'], 3)}")
    st.markdown(
        f"<div class='side-note'>77 fitur protein · 8 kelas eksperimen<br>Dataset publik UCI · {APP_VERSION}<br><br>Alat eksplorasi dan pembelajaran, bukan diagnosis klinis.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.caption("MINI PROJECT DATA MINING · 2026")


# -----------------------------------------------------------------------------
# BERANDA
# -----------------------------------------------------------------------------
if page == "Beranda":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Mini Project · Data Mining · Bioinformatika</div>
          <h1>Mice Protein<br>Classifier Studio</h1>
          <p>Platform eksplorasi profil ekspresi protein untuk mengklasifikasikan delapan kelompok eksperimen mencit menggunakan Random Forest dan Support Vector Machine (RBF).</p>
          <div class="hero-tag">GROUP-AWARE MACHINE LEARNING · 5-FOLD VALIDATION</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    section("Overview · Dataset", "Data penelitian dalam angka", "Ringkasan dataset Mice Protein Expression yang digunakan sebagai dasar pemodelan.")
    mice_count = dataset["MouseID"].astype(str).str.rsplit("_", n=1).str[0].nunique()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total pengukuran", f"{len(dataset):,}".replace(",", "."), "baris data")
    c2.metric("Individu mencit", f"{mice_count}", "38 kontrol · 34 trisomi")
    c3.metric("Fitur protein", f"{len(features)}", "variabel prediktor")
    c4.metric("Kelompok eksperimen", f"{len(classes)}", "kelas target")

    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.12, .88], gap="large")
    with left:
        section("Project brief", "Mengapa klasifikasi ini dilakukan?", "Profil protein memuat banyak variabel yang saling berkaitan. Model klasifikasi digunakan untuk mempelajari pola multivariat tersebut.")
        st.markdown(
            "<div class='card'><div class='card-label'>LATAR BELAKANG</div><p style='color:#40565D;line-height:1.7;margin:.55rem 0'>Model mencit Ts65Dn digunakan untuk mempelajari perbedaan biologis antara kelompok kontrol dan trisomi dalam konteks pembelajaran dan memori. Dataset ini memuat 77 pengukuran protein/protein termodifikasi di korteks serebral.</p><div class='card-label' style='margin-top:.85rem'>TUJUAN PROYEK</div><ul style='color:#40565D;line-height:1.8;margin:.45rem 0 0 1.1rem'><li>Mengklasifikasikan delapan kelompok eksperimen.</li><li>Membandingkan Random Forest dan SVM (RBF).</li><li>Mengidentifikasi protein yang informatif melalui permutation importance.</li><li>Mengemas model dalam aplikasi web interaktif.</li></ul></div>",
            unsafe_allow_html=True,
        )
    with right:
        section("Class landscape", "Distribusi kelompok", "Jumlah pengukuran per label pada dataset sumber.")
        counts = dataset["class"].value_counts().reindex(classes).fillna(0).astype(int).rename_axis("Kelas").reset_index(name="Jumlah")
        fig = px.bar(counts, x="Jumlah", y="Kelas", orientation="h", text="Jumlah", color="Kelas", color_discrete_sequence=CLASS_COLORS)
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(height=365, margin=dict(l=4,r=32,t=5,b=5), showlegend=False, xaxis_title="Jumlah baris pengukuran", yaxis_title=None, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", xaxis=dict(gridcolor="#E8EFEB"), font=dict(family="DM Sans",color="#344B52"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False, "locale":"id"})

    section("Workflow", "Satu aplikasi, enam alur kerja", "Semua komponen utama yang dijelaskan pada rancangan aplikasi dan proposal tersedia melalui navigasi kiri.")
    cards = st.columns(3, gap="medium")
    items = [
        ("01", "Input data", "Form 77 fitur untuk satu sampel atau upload CSV untuk banyak pengukuran."),
        ("02", "Validasi input", "Pemeriksaan nama kolom, nilai numerik, nilai kosong, dan data tidak valid."),
        ("03", "Pipeline", "Median imputation; standardisasi khusus SVM; metadata dikeluarkan dari prediktor."),
        ("04", "Pilih model", "Jalankan Random Forest atau SVM dengan kernel RBF."),
        ("05", "Prediksi kelas", "Keluaran label kelas, probabilitas delapan kelas, dan ringkasan input."),
        ("06", "Evaluasi & ekspor", "Metrik, confusion matrix, ROC OvR, permutation importance, dan unduh CSV.")
    ]
    for i, item in enumerate(items):
        with cards[i % 3]:
            st.markdown(f"<div class='feature-card'><div class='step-no'>{item[0]}</div><div class='feature-title'>{item[1]}</div><div class='feature-copy'>{item[2]}</div></div>", unsafe_allow_html=True)

    section("Model snapshot", "Perbandingan performa", "Model unggulan ditetapkan berdasarkan rerata Macro-F1 pada 5-fold Stratified Group Cross-Validation.")
    comp = pd.DataFrame(summary["model_metrics"])
    metric_cols = st.columns(2)
    for col, row in zip(metric_cols, summary["model_metrics"]):
        with col:
            st.markdown(
                f"<div class='card'><div class='card-label'>{html.escape(row['model'])}</div><div class='card-value'>{fmt_decimal_id(row['cv_f1_macro_mean'], 3)} <span style='font-size:.85rem;color:#7C8B8D'>± {fmt_decimal_id(row['cv_f1_macro_std'], 3)}</span></div><div class='card-note'>Skor seleksi 5-fold Group CV · rerata ± SD. Holdout disajikan terpisah sebagai pemeriksaan pada 18 individu mencit.</div></div>",
                unsafe_allow_html=True,
            )
    st.markdown(f"<div class='note' style='margin-top:.8rem'><b>Model unggulan saat ini: {html.escape(default_model)}.</b> Model dipilih berdasarkan rerata Macro-F1 pada 5-fold Stratified Group Cross-Validation. Skor ini digunakan untuk seleksi model/parameter.</div>", unsafe_allow_html=True)
    st.markdown("<div class='note-gold' style='margin-top:.55rem'><b>Catatan interpretasi:</b> Rerata ± SD 5-fold Group CV digunakan sebagai skor seleksi utama. Namun, fold yang sama juga digunakan GridSearchCV untuk memilih hyperparameter, sehingga skor CV tersebut dapat sedikit optimistis dan bukan estimasi final yang sepenuhnya independen. Holdout merupakan satu split terpisah, tetapi hanya mencakup 18 individu (270 pengukuran berulang), sehingga estimasinya juga memiliki ketidakpastian besar. Untuk estimasi generalisasi yang lebih tidak bias, rancangan nested group cross-validation diperlukan.</div>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PREDIKSI — manual and batch input, selectable RF/SVM
# -----------------------------------------------------------------------------
elif page == "Prediksi":
    section("Inference workspace", "Prediksi kelompok eksperimen", "Pilih algoritma, masukkan profil ekspresi protein, lalu tinjau hasil prediksi delapan kelas.")
    top1, top2 = st.columns([1, 1.4])
    with top1:
        selected_model = st.selectbox("Algoritma klasifikasi", model_names, index=model_names.index(default_model), key="prediction_model", on_change=clear_manual_prediction)
    with top2:
        compare_both = st.toggle("Bandingkan hasil kedua algoritma", value=False, help="Jika aktif, input yang sama diproses oleh Random Forest dan SVM.")
    st.markdown(
        f"<div class='note'>Model terpilih: <b>{html.escape(selected_model)}</b>. {('Kedua algoritma akan dihitung.' if compare_both else 'Hanya model yang dipilih akan digunakan untuk prediksi.')}</div>",
        unsafe_allow_html=True,
    )
    tab_manual, tab_batch = st.tabs(["✎  Input satu sampel", "▦  Input banyak sampel (CSV)"])

    with tab_manual:
        st.markdown("##### Profil ekspresi protein")
        st.caption("Masukkan 77 nilai ekspresi protein. Untuk demonstrasi, pilih satu contoh berlabel dari data holdout; tersedia satu contoh dari setiap kelas dan setiap contoh berasal dari individu mencit yang berbeda.")
        st.info("Format desimal tampilan Indonesia: gunakan koma, misalnya 0,123456. Nilai kosong parsial akan diimputasi median oleh pipeline. Untuk file CSV, gunakan format angka standar dengan titik desimal.")
        initialise_manual_values()
        controls = st.columns([1.5, 1.1, 1.3])
        with controls[0]:
            st.selectbox(
                "Muat contoh data holdout",
                options=list(range(1, len(examples) + 1)),
                key="manual_example_selector",
                format_func=lambda x: f"Contoh {x} · {examples.iloc[x-1].get('class', '—')} · ID {examples.iloc[x-1].get('ID Mencit', '—')}",
                on_change=callback_load_example,
            )
        with controls[1]:
            st.button("Isi median data latih", on_click=callback_load_medians, use_container_width=True, help="Mengisi seluruh fitur dengan median yang dipelajari pada data latih.")
        with controls[2]:
            st.text_input("Nama sampel (opsional)", key="manual_sample_name")

        feature_groups = [features[:20], features[20:40], features[40:60], features[60:]]
        with st.form("manual_protein_form", clear_on_submit=False):
            feature_tabs = st.tabs([
                f"Panel 1 · {len(feature_groups[0])} fitur",
                f"Panel 2 · {len(feature_groups[1])} fitur",
                f"Panel 3 · {len(feature_groups[2])} fitur",
                f"Panel 4 · {len(feature_groups[3])} fitur",
            ])
            for panel, group in zip(feature_tabs, feature_groups):
                with panel:
                    for start in range(0, len(group), 4):
                        cols = st.columns(4)
                        for col, feature in zip(cols, group[start:start + 4]):
                            with col:
                                st.text_input(
                                    feature, key=_manual_key(feature),
                                    help="Gunakan koma sebagai pemisah desimal. Contoh: 0,123456. Nilai negatif diperbolehkan bila berasal dari pengukuran. Kosongkan jika nilai tidak tersedia."
                                )
            submitted = st.form_submit_button("Jalankan prediksi", type="primary", use_container_width=True)

        if submitted:
            try:
                manual_values = {feature: parse_decimal_id(st.session_state[_manual_key(feature)]) for feature in features}
                ground_truth = identify_manual_holdout_example(manual_values)
                manual_frame = pd.DataFrame([manual_values])
                manual_frame["Nama Sampel"] = st.session_state.get("manual_sample_name", "Sampel manual") or "Sampel manual"
                if ground_truth:
                    manual_frame["MouseID"] = ground_truth["mouse_id"]
                    manual_frame["class"] = ground_truth["actual_class"]
                    manual_frame["ID Mencit"] = ground_truth["mouse_group"]
                run_models = model_names if compare_both else [selected_model]
                results = {}
                for model_to_run in run_models:
                    result_df, probability_df = predict_frame(manual_frame, bundle, model_to_run)
                    results[model_to_run] = {
                        "result": result_df.iloc[0].to_dict(),
                        "probabilities": probability_df.iloc[0].to_dict(),
                    }
                st.session_state.manual_prediction = results
                st.session_state.manual_prediction_models = run_models
                st.session_state.manual_prediction_ground_truth = ground_truth
            except Exception as exc:
                st.error(f"Prediksi tidak dapat dijalankan: {exc}")

        saved = st.session_state.get("manual_prediction")
        if saved:
            st.markdown("---")
            section("Prediction output", "Hasil klasifikasi", "Prediksi merupakan keluaran model untuk profil input ini, bukan kepastian biologis.")
            chosen = selected_model if selected_model in saved else list(saved.keys())[0]
            record = saved[chosen]
            ground_truth = st.session_state.get("manual_prediction_ground_truth")
            r1, r2, r3 = st.columns([1.1, 1, 1])
            r1.metric("Prediksi kelas", record["result"]["Prediksi Kelas"])
            r2.metric("Probabilitas tertinggi", pct(record["result"]["Probabilitas Tertinggi"]))
            r3.metric("Fitur kosong", fmt_integer_id(record["result"]["Fitur Kosong"]))
            st.markdown(f"<div class='note'><b>Interpretasi label:</b> {html.escape(class_info(record['result']['Prediksi Kelas']))}</div>", unsafe_allow_html=True)
            if ground_truth:
                gt_col1, gt_col2, gt_col3 = st.columns([1, 1.2, 1.3])
                gt_col1.metric("Kelas sebenarnya", ground_truth["actual_class"])
                gt_col2.metric("ID pengukuran / individu", f"{ground_truth['mouse_id']} / {ground_truth['mouse_group']}")
                is_correct = record["result"]["Prediksi Kelas"] == ground_truth["actual_class"]
                gt_col3.metric("Kecocokan prediksi", "Sesuai" if is_correct else "Tidak sesuai")
                st.caption("Contoh berlabel diambil dari data holdout yang tidak digunakan untuk melatih model. Kelas sebenarnya hanya ditampilkan jika 77 nilai input masih sama persis dengan contoh tersebut.")
            else:
                st.info("Kelas sebenarnya tidak tersedia untuk input manual baru. Label aktual hanya diketahui untuk contoh holdout berlabel atau data yang memiliki kolom class.")
            probs = pd.Series(record["probabilities"])
            st.plotly_chart(probability_chart(probs), use_container_width=True, config={"displayModeBar":False, "locale":"id"})
            if len(saved) > 1:
                comparison_rows = []
                for model_n, output in saved.items():
                    row = {"Algoritma": model_n, "Prediksi": output["result"]["Prediksi Kelas"], "Probabilitas tertinggi": output["result"]["Probabilitas Tertinggi"]}
                    if ground_truth:
                        row["Kelas sebenarnya"] = ground_truth["actual_class"]
                        row["Status"] = "Sesuai" if output["result"]["Prediksi Kelas"] == ground_truth["actual_class"] else "Tidak sesuai"
                    comparison_rows.append(row)
                comp_table = pd.DataFrame(comparison_rows)
                st.dataframe(comp_table.style.format({"Probabilitas tertinggi": lambda x: pct(x)}), use_container_width=True, hide_index=True)
            prob_export_row = {"Nama Sampel": record["result"]["Nama Sampel"], "Algoritma": chosen, **record["probabilities"], "Prediksi": record["result"]["Prediksi Kelas"]}
            if ground_truth:
                prob_export_row["MouseID"] = ground_truth["mouse_id"]
                prob_export_row["ID Mencit"] = ground_truth["mouse_group"]
                prob_export_row["Kelas Sebenarnya"] = ground_truth["actual_class"]
                prob_export_row["Status"] = "Sesuai" if record["result"]["Prediksi Kelas"] == ground_truth["actual_class"] else "Tidak sesuai"
            prob_export = pd.DataFrame([prob_export_row])
            st.download_button("Unduh hasil prediksi (.CSV)", prob_export.to_csv(index=False).encode("utf-8-sig"), file_name="hasil_prediksi_satu_sampel.csv", mime="text/csv")
            st.caption("Catatan: probabilitas SVM diperoleh melalui kalibrasi sigmoid yang menggunakan pembagian grup mencit. Angka probabilitas bukan jaminan bahwa prediksi benar.")

    with tab_batch:
        st.markdown("##### Pemrosesan beberapa pengukuran sekaligus")
        st.write("CSV merupakan opsi untuk pengguna yang sudah memiliki tabel pengukuran. Ini bukan satu-satunya cara input aplikasi. Gunakan titik sebagai pemisah desimal di CSV agar kompatibel dengan format data standar.")
        downloads = st.columns(2)
        with downloads[0]:
            st.download_button("Unduh template 77 fitur", TEMPLATE_PATH.read_bytes(), file_name="template_77_fitur.csv", mime="text/csv", use_container_width=True)
        with downloads[1]:
            st.download_button("Unduh 8 contoh data uji", EXAMPLE_PATH.read_bytes(), file_name="contoh_8_sampel.csv", mime="text/csv", use_container_width=True)
        upload = st.file_uploader("Pilih file CSV", type=["csv"], key="batch_upload", help="CSV minimal berisi seluruh 77 kolom fitur. MouseID boleh disertakan sebagai metadata.")
        if upload is not None:
            try:
                batch_frame = read_csv_bytes(upload.getvalue())
                numeric_preview = validate_feature_frame(batch_frame, features)
                st.success(f"File terbaca: {fmt_integer_id(len(batch_frame))} sampel · {len(features)} fitur wajib ditemukan.")
                st.dataframe(style_indonesian(batch_frame.head(8), digits=4), use_container_width=True, hide_index=True)
                if any(c in batch_frame.columns for c in ["Kelas Sebenarnya", "class", "Kelas Aktual"]):
                    st.caption("Kolom kelas aktual dikenali sebagai metadata evaluasi dan tidak digunakan sebagai fitur prediktor.")
                st.caption(f"Nilai kosong parsial: {int(numeric_preview.isna().sum().sum())}. Nilai tersebut akan ditangani oleh imputasi median pipeline masing-masing model.")
                if st.button("Prediksi seluruh sampel", type="primary", use_container_width=True, key="run_batch"):
                    run_models = model_names if compare_both else [selected_model]
                    out_frames = []
                    prob_frames = []
                    actual_column = next((c for c in ["Kelas Sebenarnya", "class", "Kelas Aktual"] if c in batch_frame.columns), None)
                    for model_to_run in run_models:
                        out, prob = predict_frame(batch_frame, bundle, model_to_run)
                        if actual_column is not None:
                            actual_values = batch_frame[actual_column].astype(str).to_numpy()
                            out["Kelas Sebenarnya"] = actual_values
                            out["Status Prediksi"] = np.where(out["Prediksi Kelas"].astype(str).to_numpy() == actual_values, "Sesuai", "Tidak sesuai")
                        out_frames.append(out)
                        prob.insert(0, "Nomor Sampel", np.arange(1, len(prob) + 1))
                        prob.insert(1, "Algoritma", model_to_run)
                        if "Nama Sampel" in out.columns:
                            prob.insert(2, "Nama Sampel", out["Nama Sampel"].to_numpy())
                        if "MouseID" in out.columns:
                            prob.insert(3 if "Nama Sampel" in prob.columns else 2, "MouseID", out["MouseID"].to_numpy())
                        prob_frames.append(prob)
                    final_out = pd.concat(out_frames, ignore_index=True)
                    final_prob = pd.concat(prob_frames, ignore_index=True)
                    st.session_state.batch_results = final_out
                    st.session_state.batch_probabilities = final_prob
                    st.session_state.batch_model_names = run_models
            except Exception as exc:
                st.error(f"Input CSV belum valid: {exc}")
        if st.session_state.get("batch_results") is not None:
            out = st.session_state.batch_results
            probs = st.session_state.batch_probabilities
            st.markdown("---")
            section("Batch output", "Hasil prediksi massal", f"{len(out)} baris prediksi dihasilkan oleh {', '.join(st.session_state.batch_model_names)}.")
            st.dataframe(style_indonesian(out, digits=4, percent_columns={"Probabilitas Tertinggi"}), use_container_width=True, hide_index=True)
            if "Kelas Sebenarnya" in out.columns:
                accuracy_batch = out.groupby("Algoritma")["Status Prediksi"].apply(lambda values: float((values == "Sesuai").mean())).rename("Kecocokan terhadap label aktual")
                accuracy_table = accuracy_batch.reset_index()
                st.dataframe(accuracy_table.style.format({"Kecocokan terhadap label aktual": lambda value: pct(value)}), use_container_width=True, hide_index=True)
                st.caption("Kolom class hanya dipakai untuk membandingkan hasil prediksi setelah inferensi; kolom tersebut tidak masuk ke 77 fitur model.")
            st.download_button("Unduh tabel hasil dan probabilitas (.CSV)", out.to_csv(index=False).encode("utf-8-sig"), file_name="hasil_prediksi_batch.csv", mime="text/csv")
            st.download_button("Unduh probabilitas delapan kelas (.CSV)", probs.to_csv(index=False).encode("utf-8-sig"), file_name="probabilitas_delapan_kelas.csv", mime="text/csv")
            distribution = out.groupby(["Algoritma", "Prediksi Kelas"]).size().reset_index(name="Jumlah")
            fig = px.bar(distribution, x="Prediksi Kelas", y="Jumlah", color="Algoritma", barmode="group", text="Jumlah", color_discrete_sequence=["#D5A052", "#26796F"])
            fig.update_layout(height=330, margin=dict(l=5,r=5,t=15,b=5), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", xaxis_title="Kelas prediksi", yaxis_title="Jumlah sampel")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False, "locale":"id"})


# -----------------------------------------------------------------------------
# DATA EXPLORATION
# -----------------------------------------------------------------------------
elif page == "Eksplorasi Dataset":
    section("Data understanding", "Eksplorasi dataset", "Kenali struktur data, distribusi target, nilai hilang, dan pola ekspresi protein sebelum membaca hasil klasifikasi.")
    features_only = dataset[features].apply(pd.to_numeric, errors="coerce")
    missing_total = int(features_only.isna().sum().sum())
    mouse_groups = dataset["MouseID"].astype(str).str.rsplit("_", n=1).str[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baris pengukuran", f"{len(dataset):,}".replace(",", "."))
    k2.metric("Individu biologis", f"{mouse_groups.nunique()}")
    k3.metric("Missing values", f"{missing_total:,}".replace(",", "."))
    k4.metric("Fitur prediktor", str(len(features)))

    tab_dist, tab_missing, tab_features, tab_preview = st.tabs(["Distribusi kelas", "Missing values", "Profil protein", "Pratinjau data"])
    with tab_dist:
        a, b = st.columns(2)
        counts_rows = dataset["class"].value_counts().reindex(classes).fillna(0).astype(int).rename_axis("Kelas").reset_index(name="Pengukuran")
        counts_mice = pd.DataFrame({"MouseID": mouse_groups, "Kelas": dataset["class"]}).drop_duplicates()["Kelas"].value_counts().reindex(classes).fillna(0).astype(int).rename_axis("Kelas").reset_index(name="Individu mencit")
        with a:
            st.markdown("**Berdasarkan baris pengukuran**")
            fig = px.bar(counts_rows, x="Kelas", y="Pengukuran", color="Kelas", color_discrete_sequence=CLASS_COLORS, text="Pengukuran")
            fig.update_layout(showlegend=False, height=340, margin=dict(l=5,r=5,t=10,b=5), yaxis_title="Jumlah baris", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False, "locale":"id"})
        with b:
            st.markdown("**Berdasarkan individu biologis**")
            fig = px.bar(counts_mice, x="Kelas", y="Individu mencit", color="Kelas", color_discrete_sequence=CLASS_COLORS, text="Individu mencit")
            fig.update_layout(showlegend=False, height=340, margin=dict(l=5,r=5,t=10,b=5), yaxis_title="Jumlah mencit", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False, "locale":"id"})
        st.markdown("<div class='note'>Satu individu mencit memiliki 15 pengukuran berulang. Karena itu, jumlah baris pengukuran tidak sama dengan jumlah individu biologis.</div>", unsafe_allow_html=True)
    with tab_missing:
        missing = features_only.isna().sum().sort_values(ascending=False)
        missing_df = missing[missing > 0].rename_axis("Protein").reset_index(name="Nilai kosong")
        if missing_df.empty:
            st.success("Tidak ada missing values pada fitur protein.")
        else:
            fig = px.bar(missing_df.head(25).sort_values("Nilai kosong"), x="Nilai kosong", y="Protein", orientation="h", text="Nilai kosong", color="Nilai kosong", color_continuous_scale=["#DCEDE5", "#D6A45C"])
            fig.update_layout(height=520, margin=dict(l=5,r=40,t=15,b=5), coloraxis_showscale=False, xaxis_title="Jumlah nilai hilang", yaxis_title=None, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False, "locale":"id"})
            st.dataframe(style_indonesian(missing_df, digits=0), use_container_width=True, hide_index=True)
    with tab_features:
        f1, f2 = st.columns([1,1])
        with f1:
            chosen_feature = st.selectbox("Pilih protein", features, index=features.index("DYRK1A_N") if "DYRK1A_N" in features else 0)
            fig = px.histogram(dataset, x=chosen_feature, color="class", marginal="box", barmode="overlay", opacity=.72, color_discrete_sequence=CLASS_COLORS)
            fig.update_layout(height=400, margin=dict(l=5,r=5,t=20,b=5), xaxis_title="Nilai ekspresi", yaxis_title="Frekuensi", legend_title="Kelas", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False, "locale":"id"})
        with f2:
            st.markdown("**Statistik deskriptif protein terpilih**")
            desc = features_only[chosen_feature].describe().to_frame("Nilai").round(4)
            st.dataframe(style_indonesian(desc, digits=4), use_container_width=True)
            st.markdown("**Sebaran nilai berdasarkan kelas**")
            box = px.box(dataset, x="class", y=chosen_feature, color="class", color_discrete_sequence=CLASS_COLORS, points="outliers")
            box.update_layout(height=300, showlegend=False, margin=dict(l=5,r=5,t=10,b=5), xaxis_title="Kelas", yaxis_title="Nilai ekspresi", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(box, use_container_width=True, config={"displayModeBar":False, "locale":"id"})
    with tab_preview:
        st.markdown("**Cuplikan kolom identitas, metadata, target, dan fitur pilihan**")
        cols_preview = ["MouseID", "Genotype", "Treatment", "Behavior", "class"] + features[:8]
        st.dataframe(style_indonesian(dataset[cols_preview].head(15), digits=4), use_container_width=True, hide_index=True)
        st.download_button("Unduh ringkasan statistik 77 fitur", features_only.describe().T.to_csv().encode("utf-8-sig"), file_name="statistik_deskriptif_77_protein.csv", mime="text/csv")


# -----------------------------------------------------------------------------
# MODEL EVALUATION
# -----------------------------------------------------------------------------
elif page == "Evaluasi Model":
    section("Model assessment", "Evaluasi & perbandingan model", "Hasil tuning dan evaluasi dua algoritma sesuai proposal: Random Forest dan SVM dengan kernel RBF. Angka desimal pada tampilan menggunakan koma.")
    metrics_rows = []
    for name in model_names:
        item = evaluation["models"][name]
        metrics_rows.append({
            "Algoritma": name,
            "CV Macro-F1 seleksi (mean ± SD)": f"{fmt_decimal_id(item['cv']['f1_macro']['mean'], 3)} ± {fmt_decimal_id(item['cv']['f1_macro']['std'], 3)}",
            "CV Accuracy (mean ± SD)": f"{fmt_decimal_id(item['cv']['accuracy']['mean'], 3)} ± {fmt_decimal_id(item['cv']['accuracy']['std'], 3)}",
            "CV Balanced Acc. (mean ± SD)": f"{fmt_decimal_id(item['cv']['balanced_accuracy']['mean'], 3)} ± {fmt_decimal_id(item['cv']['balanced_accuracy']['std'], 3)}",
            "Holdout Accuracy · baris": item["test"]["accuracy"],
            "Holdout Macro-F1 · baris": item["test"]["f1_macro"],
            "Holdout Macro-F1 · individu": item["test_per_mouse"]["f1_macro"],
            "Holdout Accuracy · individu": item["test_per_mouse"]["accuracy"],
            "Holdout ROC-AUC OvR · baris": item["test"]["roc_auc_ovr"],
        })
    metrics_df = pd.DataFrame(metrics_rows)
    st.dataframe(style_indonesian(metrics_df, digits=3), use_container_width=True, hide_index=True)
    cv_best = evaluation["models"][default_model]["cv"]["f1_macro"]
    st.markdown(f"<div class='note'><b>Model unggulan:</b> {html.escape(default_model)} berdasarkan rerata 5-fold CV Macro-F1 sebesar {fmt_decimal_id(cv_best['mean'], 3)} ± {fmt_decimal_id(cv_best['std'], 3)}. CV digunakan sebagai skor seleksi model/parameter, bukan sebagai estimasi nested-CV yang independen.</div>", unsafe_allow_html=True)
    st.markdown("<div class='note-gold' style='margin-top:.6rem'><b>Mengapa nilai CV dan holdout dapat berbeda?</b> CV merangkum lima fold pada 54 individu latih, sedangkan holdout berasal dari satu pembagian terpisah yang hanya berisi 18 individu mencit. Setiap individu memiliki 15 pengukuran yang berkorelasi. Komposisi kelompok pada satu split holdout dapat membuat skornya berbeda. Selain itu, skor CV yang ditampilkan berasal dari fold yang juga dipakai GridSearchCV untuk memilih hyperparameter, sehingga dapat optimistis. Laporkan CV sebagai skor seleksi internal dan holdout sebagai pemeriksaan terpisah dengan ketidakpastian tinggi. Untuk estimasi performa yang lebih tidak bias, gunakan nested group CV.</div>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Perbandingan metrik", "Confusion matrix", "ROC-AUC OvR", "Permutation importance"])
    with t1:
        selected_metrics = st.multiselect("Metrik validasi silang untuk dibandingkan", ["accuracy","balanced_accuracy","precision_macro","recall_macro","f1_macro"], default=["accuracy","balanced_accuracy","f1_macro"], format_func=lambda x: {"accuracy":"Accuracy","balanced_accuracy":"Balanced Accuracy","precision_macro":"Precision Macro","recall_macro":"Recall Macro","f1_macro":"Macro-F1"}[x])
        chart_rows=[]
        labels_map={"accuracy":"Accuracy","balanced_accuracy":"Balanced Accuracy","precision_macro":"Precision Macro","recall_macro":"Recall Macro","f1_macro":"Macro-F1"}
        for name in model_names:
            for metric in selected_metrics:
                chart_rows.append({"Algoritma":name,"Metrik":labels_map[metric],"Mean CV":evaluation["models"][name]["cv"].get(metric,{}).get("mean",np.nan),"Holdout":evaluation["models"][name]["test"][metric]})
        if chart_rows:
            chart_df=pd.DataFrame(chart_rows)
            melted=chart_df.melt(id_vars=["Algoritma","Metrik"],var_name="Set Evaluasi",value_name="Skor")
            fig=px.bar(melted,x="Metrik",y="Skor",color="Algoritma",pattern_shape="Set Evaluasi",barmode="group",text=melted["Skor"].map(lambda v:fmt_decimal_id(v, 2)),color_discrete_sequence=["#D4A25A","#26796F"])
            fig.update_traces(textposition="outside",cliponaxis=False)
            fig.update_layout(height=440,margin=dict(l=5,r=5,t=20,b=5),yaxis=dict(range=[0,1.15],tickformat=".0%",title="Skor"),xaxis_title=None,plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",legend_title=None)
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False, "locale":"id"})
        st.markdown("**Rerata skor pada setiap fold validasi**")
        fold_rows=[fold for name in model_names for fold in evaluation["models"][name]["folds"]]
        fold_df=pd.DataFrame(fold_rows)
        fig=px.line(fold_df,x="fold",y="f1_macro",color="model",markers=True,color_discrete_sequence=["#D4A25A","#26796F"])
        fig.update_layout(height=310,margin=dict(l=5,r=5,t=10,b=5),xaxis_title="Fold",yaxis_title="Macro-F1",yaxis=dict(range=[0,1]),plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)",legend_title=None)
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False, "locale":"id"})
        params_rows=[{"Algoritma":name,"Parameter terbaik":str(evaluation["models"][name]["best_params"])} for name in model_names]
        with st.expander("Lihat hyperparameter terbaik dari GridSearchCV"):
            st.dataframe(pd.DataFrame(params_rows),use_container_width=True,hide_index=True)
    with t2:
        c1,c2=st.columns([.8,1.2])
        with c1:
            cm_model=st.selectbox("Pilih algoritma",model_names,key="cm_model")
            cm_unit=st.radio("Unit evaluasi",["Baris pengukuran","Individu mencit"],key="cm_unit")
        cm_key="confusion_matrix_rows" if cm_unit=="Baris pengukuran" else "confusion_matrix_mice"
        cm=evaluation["models"][cm_model][cm_key]
        with c2:
            st.markdown(f"**{cm_model} · {cm_unit}**")
            st.caption("Baris menunjukkan kelas aktual; kolom menunjukkan kelas prediksi.")
        st.plotly_chart(confusion_chart(cm,f"Confusion matrix · {cm_model} · {cm_unit}"),use_container_width=True,config={"displayModeBar":False, "locale":"id"})
        report_key="classification_report_rows" if cm_unit=="Baris pengukuran" else "classification_report_mice"
        report=evaluation["models"][cm_model][report_key]
        report_table=pd.DataFrame([{"Kelas":label,"Precision":report[label]["precision"],"Recall":report[label]["recall"],"F1-score":report[label]["f1-score"],"Support":int(report[label]["support"])} for label in classes])
        st.markdown("**Performa per kelas**")
        st.dataframe(style_indonesian(report_table, digits=3),use_container_width=True,hide_index=True)
        st.caption("Agregasi per individu dilakukan dengan merata-ratakan probabilitas dari pengukuran berulang milik ID mencit yang sama sebelum menentukan kelas akhir.")
    with t3:
        roc_model = st.selectbox("Model ROC", model_names, key="roc_model")
        roc_record = evaluation["models"][roc_model]
        roc_unit = st.radio(
            "Unit analisis kurva ROC",
            ["Baris pengukuran", "Individu mencit"],
            horizontal=True,
            help="Pilih tingkat pengukuran atau agregasi probabilitas per individu mencit.",
        )
        if roc_unit == "Baris pengukuran":
            y_true = np.asarray(roc_record["y_true"])
            y_prob = np.asarray(roc_record["y_prob"])
            roc_n = len(y_true)
        else:
            y_true = np.asarray(roc_record["mouse_y_true"])
            y_prob = np.asarray(roc_record["mouse_y_prob"])
            roc_n = len(y_true)
        selected_classes = st.multiselect("Kelas one-vs-rest", classes, default=classes)
        fig = go.Figure()
        for label in selected_classes:
            idx = classes.index(label)
            y_binary = (y_true == label).astype(int)
            if y_binary.sum() == 0 or y_binary.sum() == len(y_binary):
                continue
            fpr, tpr, _ = roc_curve(y_binary, y_prob[:, idx])
            area = auc(fpr, tpr)
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{label} · AUC {fmt_decimal_id(area, 2)}"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline", line=dict(color="#9AA9A5", dash="dash")))
        fig.update_layout(height=480, margin=dict(l=5, r=5, t=20, b=5), xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", xaxis=dict(range=[0, 1], gridcolor="#E8EFEB", tickformat=".1%"), yaxis=dict(range=[0, 1.03], gridcolor="#E8EFEB", tickformat=".1%"), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", legend_title="Kelas")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "locale":"id"})
        holdout_mouse_count = int(summary["train_test"]["test_mice"])
        if roc_unit == "Baris pengukuran":
            st.warning(f"ROC-AUC pada panel ini dihitung one-vs-rest pada {fmt_integer_id(roc_n)} baris pengukuran dari {fmt_integer_id(holdout_mouse_count)} individu mencit holdout. Setiap mencit menyumbang pengukuran berulang yang saling berkorelasi; jadi jumlah baris bukan jumlah subjek independen. Kurva ini menggambarkan diskriminasi pada tingkat pengukuran dan perlu dibaca secara eksploratif.")
        else:
            st.warning(f"ROC-AUC pada panel ini dihitung setelah probabilitas pengukuran berulang dirata-ratakan per individu mencit (n={fmt_integer_id(roc_n)} individu). Unit ini menghindari penghitungan pengukuran berulang sebagai subjek terpisah, tetapi jumlah individu masih kecil sehingga kurva per kelas bersifat eksploratif.")
        st.caption("AUC mengukur kemampuan diskriminasi one-vs-rest; AUC bukan ukuran kalibrasi probabilitas.")
    with t4:
        imp_model=st.selectbox("Algoritma untuk permutation importance",model_names,key="importance_model")
        importances=pd.DataFrame(evaluation["models"][imp_model]["permutation_importance"])
        top_n=st.slider("Jumlah protein yang ditampilkan",5,30,15)
        selected_imp=importances.head(top_n).sort_values("importance_mean")
        fig=px.bar(selected_imp,x="importance_mean",y="feature",orientation="h",error_x="importance_std",text=selected_imp["importance_mean"].map(lambda x:fmt_decimal_id(x, 3)),color="importance_mean",color_continuous_scale=["#DCEDE5","#79AFA0","#26796F"])
        fig.update_traces(textposition="outside",cliponaxis=False)
        fig.update_layout(height=max(430,top_n*28),margin=dict(l=5,r=50,t=15,b=5),coloraxis_showscale=False,xaxis_title="Penurunan Macro-F1 saat fitur diacak",yaxis_title=None,plot_bgcolor="rgba(0,0,0,0)",paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False, "locale":"id"})
        st.caption("Permutation importance dihitung pada holdout dengan 3 pengulangan. Nilai menunjukkan kontribusi prediktif pada model ini, bukan hubungan sebab-akibat biologis.")
        st.download_button("Unduh permutation importance",importances.to_csv(index=False).encode("utf-8-sig"),file_name=f"permutation_importance_{imp_model.lower().replace(' ','_')}.csv",mime="text/csv")
    st.download_button("Unduh tabel perbandingan metrik",pd.DataFrame(summary["model_metrics"]).drop(columns=["best_params"]).to_csv(index=False).encode("utf-8-sig"),file_name="perbandingan_random_forest_svm.csv",mime="text/csv")


# -----------------------------------------------------------------------------
# METHODOLOGY
# -----------------------------------------------------------------------------
elif page == "Metodologi":
    section("Methodology", "Rancangan metode & pipeline", "Implementasi mengikuti tahapan data mining pada proposal: persiapan data, eksplorasi, pemodelan, evaluasi, dan deployment Streamlit.")
    steps=[
        ("01","Data collection","Dataset Mice Protein Expression dari UCI; 1.080 baris pengukuran, 72 individu mencit, 77 protein, delapan kelas."),
        ("02","Data cleaning & preparation","Pisahkan X=77 fitur protein dan y=class. ID mencit sebagai group diturunkan dari prefiks MouseID (mis. 309_1–309_15 menjadi 309). Genotype, Treatment, dan Behavior tidak masuk sebagai prediktor."),
        ("03","Exploratory data analysis","Periksa struktur dataset, kelas, nilai hilang, rentang nilai, dan distribusi ekspresi protein."),
        ("04","Modeling","Bandingkan Random Forest dan SVM kernel RBF dengan hyperparameter tuning berbasis Macro-F1."),
        ("05","Model evaluation","Gunakan 5-fold StratifiedGroupKFold dengan ID mencit yang diturunkan dari prefiks MouseID; evaluasi Accuracy, Balanced Accuracy, Precision, Recall, Macro-F1, ROC-AUC OvR, confusion matrix, dan permutation importance."),
        ("06","Deployment","Aplikasi Streamlit menerima input manual atau CSV; pengguna memilih RF/SVM dan memperoleh prediksi delapan kelas serta hasil yang dapat diunduh."),
    ]
    for no,title,copy in steps:
        st.markdown(f"<div class='step'><div class='step-no'>STEP {no}</div><div class='step-title'>{title}</div><div class='step-copy'>{copy}</div></div>",unsafe_allow_html=True)

    section("Preprocessing design", "Perlakuan berbeda untuk setiap algoritma", "Imputasi median dilakukan di dalam pipeline agar statistik imputasi dipelajari hanya dari bagian data latih pada setiap fold.")
    col1,col2=st.columns(2)
    with col1:
        st.markdown("<div class='card'><div class='card-label'>RANDOM FOREST</div><div class='card-value' style='font-size:1.25rem'>Median Imputation → RF</div><div class='card-note'>Random Forest berbasis pohon sehingga tidak memerlukan standardisasi fitur. Parameter dituning melalui GridSearchCV.</div></div>",unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='card'><div class='card-label'>SUPPORT VECTOR MACHINE</div><div class='card-value' style='font-size:1.25rem'>Median → StandardScaler → SVM RBF</div><div class='card-note'>SVM sensitif terhadap skala variabel. Scaling ditempatkan di dalam pipeline dan parameter C serta gamma dituning.</div></div>",unsafe_allow_html=True)

    section("Validation strategy", "Memisahkan data berdasarkan individu mencit", "ID mencit diturunkan dari prefiks MouseID. Contoh MouseID 309_1 sampai 309_15 dipetakan ke satu ID individu, yaitu 309.")
    train_test=summary["train_test"]
    v1,v2,v3=st.columns(3)
    v1.metric("Individu latih",str(train_test["train_mice"]))
    v2.metric("Individu holdout",str(train_test["test_mice"]))
    v3.metric("Overlap individu",str(train_test["mouse_overlap"]))
    st.markdown("<div class='note'>Validasi silang menggunakan <b>5-fold StratifiedGroupKFold</b> dengan <b>ID mencit turunan MouseID</b> sebagai group. Kolom MouseID mengidentifikasi pengukuran (contoh 309_1, 309_2, …, 309_15); prefiks sebelum garis bawah digunakan sebagai ID individu (309). Split holdout juga dilakukan pada tingkat individu, sehingga seluruh pengukuran satu mencit berada pada partisi yang sama dan tidak terjadi kebocoran antarpartisi.</div>",unsafe_allow_html=True)
    st.markdown("**Hyperparameter yang dicari**")
    st.dataframe(pd.DataFrame([
        {"Model":"Random Forest","Parameter":"max_depth, min_samples_leaf, max_features","Ruang pencarian":"None / 18; 1 / 2; sqrt"},
        {"Model":"SVM (RBF)","Parameter":"C, gamma","Ruang pencarian":"0,5 / 1 / 10; scale / auto"},
    ]),use_container_width=True,hide_index=True)
    st.markdown("<div class='note-gold'><b>Catatan evaluasi hyperparameter:</b> Pada build ini, GridSearchCV memilih parameter terbaik dengan lima split group-aware yang sama dengan split yang skor rata-ratanya ditampilkan. Skor tersebut adalah skor seleksi internal dan dapat sedikit optimistis. Untuk mengikuti interpretasi paling ketat dari evaluasi luar dengan tuning hanya di data latih setiap fold, diperlukan nested Stratified Group CV (outer fold untuk evaluasi, inner fold untuk tuning).</div>", unsafe_allow_html=True)

    section("Input schema", "Struktur fitur dan metadata", "Hanya 77 kolom ekspresi protein yang digunakan sebagai X.")
    st.dataframe(pd.DataFrame([
        {"Elemen":"Prediktor (X)","Kolom":"77 fitur protein numerik","Digunakan model?":"Ya"},
        {"Elemen":"Group ID","Kolom":"ID mencit diturunkan dari prefiks MouseID (mis. 309_1 → 309)","Digunakan model?":"Tidak; hanya untuk split grup"},
        {"Elemen":"Metadata eksperimen","Kolom":"Genotype, Treatment, Behavior","Digunakan model?":"Tidak; membentuk label target"},
        {"Elemen":"Target (y)","Kolom":"class","Digunakan model?":"Label delapan kelas"},
    ]),use_container_width=True,hide_index=True)


# -----------------------------------------------------------------------------
# ABOUT / PROJECT BRIEF / TEAM / REFERENCES
# -----------------------------------------------------------------------------
elif page == "Tentang Proyek":
    section("Project information", "Tentang Mice Protein Classifier", "Konteks biologis, tujuan, pengguna, anggota kelompok, dan sumber data/rujukan.")
    about1,about2=st.columns([1.15,.85],gap="large")
    with about1:
        st.markdown("<div class='card'><div class='card-label'>LATAR BELAKANG</div><p style='line-height:1.75;color:#40565D'>Down syndrome berkaitan dengan trisomi kromosom 21 dan dapat memengaruhi fungsi kognitif, termasuk pembelajaran dan memori. Model mencit Ts65Dn digunakan untuk mempelajari perbedaan biologis antara kelompok kontrol dan trisomi. Profil protein di korteks serebral menjadi sumber informasi multivariat untuk mengeksplorasi pola pada kelompok eksperimen.</p><div class='card-label' style='margin-top:.8rem'>RUMUSAN MASALAH</div><ol style='line-height:1.75;color:#40565D'><li>Apakah 77 fitur ekspresi protein dapat mengklasifikasikan delapan kelompok eksperimen?</li><li>Bagaimana perbandingan Random Forest dan SVM berdasarkan validasi yang mencegah kebocoran antar-pengukuran dari mencit yang sama?</li><li>Protein apa yang paling berkontribusi berdasarkan permutation feature importance?</li></ol></div>",unsafe_allow_html=True)
    with about2:
        st.markdown("<div class='card'><div class='card-label'>TUJUAN & MANFAAT</div><ul style='line-height:1.8;color:#40565D'><li>Mengembangkan model klasifikasi delapan kelas.</li><li>Membandingkan Random Forest dan SVM.</li><li>Mengidentifikasi fitur protein informatif.</li><li>Mengintegrasikan model ke aplikasi web.</li></ul><div class='card-label' style='margin-top:.7rem'>PENGGUNA</div><p style='line-height:1.7;color:#40565D'>Mahasiswa Bioinformatika, peneliti biologi, dan peneliti bioinformatika yang mempelajari data proteomik.</p></div>",unsafe_allow_html=True)
    st.markdown("---")
    section("Target classes", "Delapan kelompok eksperimen", "Label merupakan kombinasi Genotype, Behavior, dan Treatment pada dataset.")
    class_rows=[]
    for label in classes:
        p=label.split("-")
        class_rows.append({"Label":label,"Genotype":GENOTYPE.get(p[0],p[0]),"Behavior":BEHAVIOR.get(p[1],p[1]),"Treatment":TREATMENT.get(p[2],p[2]),"Jumlah pengukuran":int((dataset["class"]==label).sum())})
    st.dataframe(pd.DataFrame(class_rows),use_container_width=True,hide_index=True)
    st.markdown("---")
    section("Research context", "Penelitian terdahulu", "Rujukan yang dicantumkan dalam slide teori dan proposal kelompok.")
    refs=[
        ("Higuera et al. (2015)","Self-Organizing Feature Maps Identify Proteins Critical to Learning in a Mouse Model of Down Syndrome.","PLOS ONE, 10(6), e0129126."),
        ("Furat & Ibrikci (2018)","Classification of Down Syndrome of Mice Protein Dataset on MongoDB Database.","Balkan Journal of Electrical and Computer Engineering, 6(2), 112–117."),
        ("Bati & Ser (2021)","Evaluation of Machine Learning Hyperparameters Performance for Mice Protein Expression Data in Different Situations.","European Journal of Technique, 11(2), 255–263."),
        ("Ahmed et al. (2014)","Protein profiles associated with context fear conditioning and their modulation by memantine.","Molecular & Cellular Proteomics, 13(4), 919–937."),
    ]
    for author,title,journal in refs:
        st.markdown(f"<div class='step'><b>{html.escape(author)}</b><br><span style='color:#40565D'>{html.escape(title)}</span><br><span class='feature-copy'>{html.escape(journal)}</span></div>",unsafe_allow_html=True)
    st.markdown("**Dataset:** Mice Protein Expression · UCI Machine Learning Repository · ID 342 · [Buka halaman dataset](https://archive.ics.uci.edu/dataset/342/mice+protein+expression)")
    st.markdown("---")
    section("Project team", "Tim pengembang", "Nama anggota mengikuti daftar pada proposal kelompok yang diunggah.")
    team=[
        ("Gea Nurbriandini","Koordinator & Penulisan","255091200111011"),
        ("Cahya Nurani Din Putri","Pemodelan Random Forest","255091200111027"),
        ("Askia Syaza Siti Kazumi","Data & Praproses","255091207111010"),
        ("Rachel Aulia","Aplikasi & Integrasi","255091200111005"),
        ("Safitri Nur Hikmah","Pemodelan SVM & Evaluasi","255091207111008"),
    ]
    team_cols=st.columns(5)
    for col,(name,role,nim) in zip(team_cols,team):
        with col:
            st.markdown(f"<div class='feature-card'><div class='feature-icon'>✦</div><div class='feature-title' style='font-size:.9rem'>{html.escape(name)}</div><div class='feature-copy'>{html.escape(role)}<br><br><span style='font-size:.72rem'>{html.escape(nim)}</span></div></div>",unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div class='note-gold'><b>Batasan penggunaan.</b> Aplikasi hanya mempelajari delapan kelompok eksperimen pada dataset mencit. Hasil klasifikasi tidak dimaksudkan untuk mendiagnosis Down syndrome pada manusia, menentukan efektivitas terapi, atau menyimpulkan hubungan sebab-akibat biologis. Generalisasi ke populasi/eksperimen lain membutuhkan validasi eksternal.</div>",unsafe_allow_html=True)


st.markdown(
    f"<div class='footer'>Mice Protein Classifier Studio · Mini Project Data Mining · Program Studi Bioinformatika · Universitas Brawijaya · {APP_VERSION}</div>",
    unsafe_allow_html=True,
)
