import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model_retur.joblib")


@st.cache_data
def load_meta():
    return json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))


model, meta = load_model(), load_meta()

st.title("📦 Prediksi Pengajuan Retur Pesanan")
st.write("Isi data pesanan, lalu tekan **Prediksi** untuk melihat apakah pelanggan berisiko mengembalikan pesanan ini.")

with st.sidebar:
    st.header("Tentang model")
    st.write(f"**{meta['model_name']}**")
    st.caption("Performa pada data uji")
    for name, value in meta["metrics"].items():
        st.metric(name, f"{value:.3f}")

tab_pred, tab_info = st.tabs(["Prediksi", "Penjelasan fitur"])

with tab_pred:
    with st.form("form"):
        cols = st.columns(3)
        row = {}
        for i, f in enumerate(meta["features"]):
            box = cols[i % 3]
            if f["type"] == "numeric":
                kind = int if f["integer"] else float
                row[f["name"]] = box.number_input(
                    f["label"], min_value=kind(f["min"]), max_value=kind(f["max"]),
                    value=kind(f["default"]), step=1 if f["integer"] else 0.1, help=f["help"])
            else:
                row[f["name"]] = box.selectbox(
                    f["label"], f["options"], index=f["options"].index(f["default"]),
                    format_func=lambda v: v.title(), help=f["help"])
        submitted = st.form_submit_button("Prediksi", type="primary")

    if submitted:
        X = pd.DataFrame([row], columns=[f["name"] for f in meta["features"]])
        proba = float(model.predict_proba(X)[0, 1])
        if int(model.predict(X)[0]) == 1:
            st.error(f"**Pelanggan berisiko mengajukan retur** (skor risiko {proba:.0%})")
        else:
            st.success(f"**Pelanggan kemungkinan tidak mengajukan retur** (skor risiko {proba:.0%})")
        st.progress(proba)
        st.caption("Model menebak retur jika skor mencapai 50% atau lebih. Gunakan skor ini untuk membandingkan "
                   "risiko antar pesanan, bukan sebagai peluang retur yang pasti.")

with tab_info:
    st.subheader("Fitur yang paling berpengaruh")
    imp = pd.DataFrame(meta["importance"])
    st.altair_chart(alt.Chart(imp).mark_bar().encode(
        x=alt.X("importance", title="Penurunan F1 saat fitur diacak"),
        y=alt.Y("label", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=[alt.Tooltip("label", title="Fitur"), alt.Tooltip("importance", title="Penurunan F1", format=".3f")],
    ))
    st.subheader("Arti setiap fitur")
    st.dataframe(pd.DataFrame([{"Fitur": f["label"], "Keterangan": f["help"]} for f in meta["features"]]),
                 hide_index=True, width="stretch")
