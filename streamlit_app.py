import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3
  { font-family: 'DM Sans', sans-serif; }
.block-container { max-width: 1280px; padding-top: 3.5rem; }
.sub, .note { color: #5B6170; font-size: 14px; }
.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 28px 32px;
  padding: 24px 0; margin-bottom: 24px; border-top: 1px solid #E5E7EB; border-bottom: 1px solid #E5E7EB; }
.metrics small { color: #5B6170; font-size: 13px; }
.metrics div.v { font-size: 44px; line-height: 1.2; font-weight: 300; letter-spacing: -0.03em; }
.track { height: 4px; border-radius: 3px; background: #E5E7EB; overflow: hidden; }
.track div { height: 100%; background: #1546B0; }
.score { font-size: 132px; line-height: 1.05; font-weight: 300; letter-spacing: -0.06em; }
.score span { font-size: 44px; letter-spacing: 0; }
.panel { padding: 20px; border-radius: 8px; margin: 8px 0 24px; }
.panel .badge { display: inline-block; padding: 6px 14px; border-radius: 999px; color: #fff; font-size: 14px; font-weight: 600; }
.panel .summary { font-size: 18px; font-weight: 600; margin: 12px 0; line-height: 1.4; }
.panel b { font-size: 14px; }
.panel li { font-size: 14px; }
.imp { display: flex; align-items: center; gap: 16px; font-size: 14px; margin-bottom: 8px; }
.imp span:first-child { flex: 0 0 220px; }
.imp span.bar { flex: 1; }
.imp span.bar i { display: block; height: 10px; border-radius: 3px; background: #1546B0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(HERE / "model_retur.joblib")


@st.cache_data
def load_meta():
    return json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))


model, meta = load_model(), load_meta()
FEATURES = {f["name"]: f for f in meta["features"]}
ORDER = list(FEATURES)

GROUPS = {
    "Pelanggan": ["customer_segment", "account_age_months", "estimated_monthly_spend_usd",
                  "customer_rating", "preferred_contact_channel"],
    "Produk dan pesanan": ["product_category", "product_weight_kg", "package_size",
                           "order_value_band", "order_priority", "payment_method"],
    "Pengiriman": ["delivery_status", "shipping_method", "promised_delivery_days",
                   "delivery_attempts", "warehouse_processing_hours", "locker_distance_km"],
    "Kepuasan dan layanan": ["support_contact_count", "survey_satisfaction_score", "order_amount_hike_pct"],
}
SLIDERS = {"support_contact_count", "survey_satisfaction_score"}

# Saran tindakan (bukan keluaran model), silakan sesuaikan.
ACTIONS = {
    "support_contact_count": "Selesaikan keluhan yang masih terbuka.",
    "survey_satisfaction_score": "Tanyakan keluhan pelanggan secara langsung.",
    "order_amount_hike_pct": "Konfirmasi ulang jumlah pesanan kepada pelanggan.",
    "customer_rating": "Hubungi pelanggan dan tanyakan pengalamannya.",
    "promised_delivery_days": "Kirim kabar status pengiriman kepada pelanggan.",
    "account_age_months": "Kirim panduan produk sebelum paket tiba.",
}


def contributions(row):
    """Sumbangan tiap fitur ke nilai z model, dibandingkan dengan nilai acuan.

    Angka: acuannya rata-rata data latih (nilai z-score 0).
    Kategori: acuannya rata-rata semua pilihan pada fitur itu.
    """
    prep, clf = model[:-1], model[-1]
    names = list(prep[-1].get_feature_names_out())
    result = {}
    for name, f in FEATURES.items():
        prefix = ("num__" + name) if f["type"] == "numeric" else ("cat__" + name + "_")
        idx = [i for i, n in enumerate(names)
               if (n == prefix if f["type"] == "numeric" else n.startswith(prefix))]
        options = [] if f["type"] == "numeric" else [o for o in f["options"] if o != "tidak ada"]
        rows = [row] + [{**row, name: o} for o in options]
        X = prep.transform(pd.DataFrame(rows, columns=ORDER))
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        values = X[:, idx] @ clf.coef_[0][idx]
        result[name] = float(values[0] - (values[1:].mean() if options else 0))
    return result


def sentence(name, value):
    f = FEATURES[name]
    if f["type"] != "numeric":
        return f"{f['label']}: {value.title()}."
    x = f"{value:g}".replace(".", ",")
    return {
        "support_contact_count": f"Pelanggan menghubungi layanan bantuan {x} kali.",
        "survey_satisfaction_score": f"Pelanggan memberi skor survei {x} dari 10.",
        "order_amount_hike_pct": f"Pelanggan menaikkan nilai pesanan {x}%.",
        "customer_rating": f"Pelanggan memberi rating {x} dari 5.",
        "account_age_months": f"Pelanggan memakai akun selama {x} bulan.",
        "promised_delivery_days": f"Toko menjanjikan pengiriman {x} hari.",
    }.get(name, f"{f['label']}: {x}.")


def reset():
    for name, f in FEATURES.items():
        kind = str if f["type"] != "numeric" else (int if f["integer"] else float)
        st.session_state[name] = kind(f["default"])


if ORDER[0] not in st.session_state:
    reset()


def widget(name):
    f = FEATURES[name]
    if f["type"] != "numeric":
        return st.selectbox(f["label"], f["options"], key=name, format_func=str.title, help=f["help"])
    kind = int if f["integer"] else float
    args = dict(min_value=kind(f["min"]), max_value=kind(f["max"]),
                step=1 if f["integer"] else 0.1, key=name, help=f["help"])
    return (st.slider if name in SLIDERS else st.number_input)(f["label"], **args)


head, button = st.columns([5, 1])
with head:
    st.title("Prediksi Pengajuan Retur Pesanan")
    st.markdown('<div class="sub">Isi data pesanan untuk melihat apakah pelanggan berisiko '
                'mengembalikan pesanan ini.</div>', unsafe_allow_html=True)
button.button("Kembalikan ke awal", on_click=reset, type="tertiary")

tab_pred, tab_info = st.tabs(["Prediksi", "Penjelasan fitur"])

with tab_pred:
    cards = "".join(
        f'<div><small>{k}</small><div class="v">{v:.3f}</div>'
        f'<div class="track"><div style="width:{v:.0%}"></div></div></div>'.replace("0.", "0,", 1)
        for k, v in meta["metrics"].items())
    st.markdown(f'<div class="metrics">{cards}</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 2.6], gap="large")
    with right:
        row = {}
        for title, names in GROUPS.items():
            st.markdown(f"**{title}**")
            cols = st.columns(3)
            for i, name in enumerate(names):
                with cols[i % 3]:
                    row[name] = widget(name)
            st.divider()

    X = pd.DataFrame([row], columns=ORDER)
    proba = float(model.predict_proba(X)[0, 1])
    risky = bool(model.predict(X)[0] == 1)
    contrib = contributions(row)
    picked = sorted((n for n, d in contrib.items() if (d > 0.1 if risky else d < -0.1)),
                    key=lambda n: -abs(contrib[n]))[:4]
    reasons = [sentence(n, row[n]) for n in picked] or ["Gabungan seluruh isian menghasilkan skor ini."]
    if risky:
        actions = [ACTIONS[n] for n in picked if n in ACTIONS][:3] or ["Konfirmasi pesanan sebelum mengirim."]
    else:
        actions = ["Proses pesanan seperti biasa."]
    color, bg = ("#B85400", "#FDF1E7") if risky else ("#0B7A3E", "#EAF6EF")
    items = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"

    with left:
        st.markdown(f"""
<div class="sub">Skor risiko retur</div>
<div class="score">{proba * 100:.0f}<span>%</span></div>
<div class="panel" style="background:{bg}">
<div class="badge" style="background:{color}">{"Berisiko retur" if risky else "Risiko rendah"}</div>
<div class="summary">{"Pelanggan berisiko mengajukan retur." if risky else "Pelanggan kemungkinan tidak mengajukan retur."}</div>
<b>{"Apa yang menaikkan skornya?" if risky else "Apa yang menurunkan skornya?"}</b>
{items(reasons)}
<b>Yang perlu Anda lakukan</b>
{items(actions)}
</div>
<div class="note">Model: {meta["model_name"]}. Model menebak retur jika skor mencapai 50% atau lebih.
Gunakan skor ini untuk membandingkan risiko antar pesanan, bukan sebagai peluang retur yang pasti.</div>
""", unsafe_allow_html=True)

with tab_info:
    st.subheader("Fitur yang paling berpengaruh")
    top = max(i["importance"] for i in meta["importance"])
    st.markdown("".join(
        f'<div class="imp"><span>{i["label"]}</span><span class="bar"><i style="width:{max(1, i["importance"] / top * 100):.0f}%"></i></span>'
        f'<span>{i["importance"]:.3f}</span></div>' for i in meta["importance"]), unsafe_allow_html=True)
    st.caption("Angka menunjukkan penurunan F1 saat fitur diacak.")
    st.subheader("Arti setiap fitur")
    st.dataframe(pd.DataFrame([{"Fitur": f["label"], "Keterangan": f["help"]} for f in meta["features"]]),
                 hide_index=True, width="stretch")
