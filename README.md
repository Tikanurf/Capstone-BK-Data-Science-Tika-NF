# Prediksi Pengajuan Retur Pesanan E-Commerce

Capstone Project Bimbingan Karir Data Science 2026/2027

**Nama:** Tika Nur Firdausiana
**NIM:** A12.2023.07080

🔗 **Aplikasi:** https://capstone-bk-data-science-tikanf.streamlit.app/

## Deskripsi
Aplikasi ini memprediksi apakah pelanggan akan mengajukan retur pesanan berdasarkan data pesanan, pelanggan, pengiriman, dan interaksi dengan layanan bantuan.

## Perbandingan 9 Model
Proyek ini membangun 9 model dari kombinasi 3 jenis model (Logistic Regression, Random Forest, dan Voting Classifier) dan 3 skenario eksperimen (Direct, Preprocessing, dan Tuning).

| No | Model | Skenario | F1-score |
|---|---|---|---|
| 1 | Logistic Regression | Direct | 0,858 |
| 2 | Random Forest | Direct | 0,923 |
| 3 | Voting Classifier | Direct | 0,830 |
| 4 | Logistic Regression | Preprocessing | 0,693 |
| 5 | Random Forest | Preprocessing | 0,702 |
| 6 | Voting Classifier | Preprocessing | 0,638 |
| 7 | Logistic Regression | Tuning | **0,706** |
| 8 | Random Forest | Tuning | 0,707 |
| 9 | Voting Classifier | Tuning | 0,713 |

*Nilai F1-score diukur pada data uji. Skor skenario Direct tidak valid karena kolom `return_reason` dan baris duplikat menyebabkan data leakage.*

## Model Terbaik
**Logistic Regression hasil tuning** menjadi model terbaik karena model ini mencapai F1 validasi silang tertinggi (0,709). Performa model pada data uji:

| Accuracy | Precision | Recall | F1-score |
|---|---|---|---|
| 0,845 | 0,672 | 0,744 | 0,706 |

## Struktur Repositori
| File | Fungsi |
|---|---|
| `streamlit_app.py` | Aplikasi Streamlit |
| `.streamlit/config.toml` | Tema warna aplikasi |
| `model_retur.joblib` | Pipeline preprocessing dan model terbaik |
| `cleaning.py` | Fungsi pembersihan data |
| `metadata.json` | Daftar fitur untuk form aplikasi |
| `requirements.txt` | Daftar pustaka yang diperlukan |

## Menjalankan Secara Lokal
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Deployment
1. Unggah seluruh file ke repositori GitHub.
2. Buka share.streamlit.io, lalu masuk dengan akun GitHub.
3. Pilih repositori ini, branch `main`, dan main file path `streamlit_app.py`.
4. Pada Advanced settings, pilih Python 3.13.
5. Klik Deploy.
