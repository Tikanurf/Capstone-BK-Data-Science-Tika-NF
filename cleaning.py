"""Fungsi pembersihan data untuk notebook dan aplikasi Streamlit.

clean_frame hanya memakai aturan tetap, jadi kita aman menjalankannya sebelum membagi data.
Pipeline menangani outlier, nilai kosong, scaling, dan encoding, dan mempelajari angkanya
hanya dari data latih.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "return_requested"
NUMERIC = [
    "product_weight_kg", "account_age_months", "promised_delivery_days",
    "warehouse_processing_hours", "customer_rating", "delivery_attempts",
    "survey_satisfaction_score", "order_amount_hike_pct", "support_contact_count",
    "locker_distance_km", "estimated_monthly_spend_usd",
]
CATEGORICAL = [
    "customer_city", "customer_segment", "order_priority", "delivery_status",
    "package_size", "product_category", "order_value_band", "payment_method",
    "shipping_method", "preferred_contact_channel", "origin_zone_code",
    "product_certification",
]
PLACEHOLDERS = {"", "?", "-", "--", "na", "n/a", "nan", "none", "null", "unknown",
                "tidak diketahui", "not available", "missing", "undefined",
                "tidak diisi"}
# Rentang logis (batas bawah, batas atas); clean_frame mengosongkan nilai di luar rentang ini.
VALID_RANGE = {
    "product_weight_kg": (0, None), "account_age_months": (0, 600),
    "promised_delivery_days": (0, 365), "warehouse_processing_hours": (0, 200),
    "customer_rating": (1, 5), "delivery_attempts": (0, 50),
    "support_contact_count": (0, None), "locker_distance_km": (0, None),
    "estimated_monthly_spend_usd": (0, None),
}
# Varian penulisan -> bentuk baku. Excel mengubah "10-49" menjadi "Oct-49".
CATEGORY_MAP = {"order_value_band": {"oct-49": "10-49"}}
# Nilai terbuka pada usia akun: ubah "<1" menjadi 0 dan ">20" menjadi 21.
OPEN_ENDED = {"<1": "0", ">20": "21"}


def to_number(s):
    """Ambil angka dari teks seperti '2.5 kg' atau '3 days'."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    text = s.astype("string").str.strip().replace(OPEN_ENDED).str.replace(",", ".", regex=False)
    return pd.to_numeric(text.str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce").astype(float)


def to_category(s, mapping=None):
    text = s.astype("string").str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    text = text.mask(text.isin(PLACEHOLDERS))
    if mapping:
        text = text.replace(mapping)
    return text.astype(object).where(text.notna(), np.nan)


def clean_frame(df):
    out = df.copy()
    for c in NUMERIC:
        if c in out:
            v = to_number(out[c])
            lo, hi = VALID_RANGE.get(c, (None, None))
            if lo is not None:
                v = v.mask(v < lo)
            if hi is not None:
                v = v.mask(v > hi)
            out[c] = v
    for c in CATEGORICAL:
        if c in out:
            out[c] = to_category(out[c], CATEGORY_MAP.get(c))
    return out


class IQRClipper(TransformerMixin, BaseEstimator):
    """Batasi outlier ke [Q1 - k*IQR, Q3 + k*IQR]; fit() mempelajari batasnya dari data latih."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        iqr = q3 - q1
        # Lewati kolom yang hampir konstan (IQR 0) agar variasinya tidak hilang.
        self.low_ = np.where(iqr > 0, q1 - self.k * iqr, -np.inf)
        self.high_ = np.where(iqr > 0, q3 + self.k * iqr, np.inf)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
