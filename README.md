# Prediksi Pengajuan Retur Pesanan E-Commerce

Capstone Project Bimbingan Karir Data Science 

**Nama:** Tika Nur Firdausiana
**NIM:** A12.2023.07080

🔗 **Aplikasi:** https://capstone-bk-data-science-tikanf.streamlit.app/

## Deskripsi
Aplikasi ini memprediksi apakah pelanggan akan mengajukan retur pesanan berdasarkan data pesanan, pelanggan, pengiriman, dan interaksi dengan layanan bantuan.

## Model
Proyek ini membandingkan 9 model dari 3 kategori dan 3 skenario eksperimen:

| Model | Direct | Preprocessing | Tuning |
|---|---|---|---|
| Logistic Regression | 0,858 | 0,693 | **0,706** |
| Random Forest | 0,923 | 0,702 | 0,707 |
| Voting Classifier | 0,830 | 0,638 | 0,713 |

*Nilai pada tabel adalah F1-score data uji. Skor skenario Direct tidak valid karena kolom `return_reason` menyebabkan data leakage.*

Model terbaik: **Logistic Regression hasil tuning** (accuracy 0,845; precision 0,672; recall 0,744; F1 0,706).

## Struktur Repositori
| File | Fungsi |
|---|---|
| `streamlit_app.py` | Aplikasi Streamlit |
| `model_retur.joblib` | Pipeline preprocessing dan model terbaik |
| `cleaning.py` | Fungsi pembersihan data |
| `metadata.json` | Daftar fitur untuk form aplikasi |
| `requirements.txt` | Daftar pustaka yang diperlukan |

Seluruh file berada di folder `aplikasi-streamlit/`.

## Menjalankan Secara Lokal
    cd aplikasi-streamlit
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Deployment
1. Unggah seluruh file ke repositori GitHub.
2. Buka share.streamlit.io, lalu masuk dengan akun GitHub.
3. Pilih repositori ini, branch `main`, dan main file path `aplikasi-streamlit/streamlit_app.py`.
4. Pada Advanced settings, pilih Python 3.13.
5. Klik Deploy.
