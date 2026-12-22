# Prediksi Retur Pesanan

Aplikasi Streamlit untuk memprediksi pengajuan retur pesanan e-commerce.

## Menjalankan di komputer sendiri
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy ke Streamlit Cloud
1. Buat repositori GitHub, lalu unggah semua file di folder ini ke bagian terluar repositori.
2. Buka https://share.streamlit.io, masuk dengan GitHub, lalu buat aplikasi baru dari repositori itu.
3. Isi **Main file path** dengan `streamlit_app.py`. Di **Advanced settings**, pilih Python **3.13**.
4. Klik **Deploy**, lalu pastikan aplikasinya publik dengan membuka tautannya di jendela penyamaran (incognito).

Bila model dilatih ulang di Colab, ganti `model_retur.joblib`, `metadata.json`, dan `requirements.txt`
sekaligus dengan file dari sesi Colab yang sama, dan pilih versi Python yang sama dengan Colab.
