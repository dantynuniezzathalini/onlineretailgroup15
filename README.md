# 🛍️ Customer Intelligence Dashboard
**RFM Segmentation, Churn Prediction & Market Basket Analysis — UCI Online Retail II**

Tim: Danty Nuniez Zathalini (5003241008) · Hazel Raihan Gamisyah (5003241009) · Dita Amelia Risti (500324101011)

---

## 1. Alur kerja (ringkas)

1. **Tahap A**: jalankan `DMV_Dashboard_Data_Export.ipynb` di Google Colab dengan data mentah `online_retail_II.xlsx.zip`.
2. Notebook mengulang analisis notebook asli (cleaning → RFM + K-Means → churn → FP-Growth) dengan `random_state=42`.
3. Hasilnya: 43 CSV kecil di `dashboard_data/`, 2 model di `models/`, 3 gambar di `dashboard_images/`, semuanya di-zip menjadi `dashboard_package.zip`.
4. **Tahap B**: ekstrak zip di sebelah `app.py`, lalu `streamlit run app.py` (lokal) atau deploy ke Streamlit Community Cloud.
5. Dashboard hanya membaca file Tahap A. Tidak ada data mentah 1 juta baris dan tidak ada pelatihan ulang model.

## 2. Struktur folder proyek

```
customer-intelligence-dashboard/
├── app.py                          ← aplikasi Streamlit
├── requirements.txt
├── README.md                       ← file ini
├── DATA_DICTIONARY.md              ← daftar kolom setiap CSV
├── DMV_Dashboard_Data_Export.ipynb ← notebook Tahap A
├── .streamlit/
│   └── config.toml                 ← tema berwarna
├── assets/                         ← (opsional) gambar header lokal: home.jpg, data.jpg, segments.jpg, churn.jpg, risk.jpg, basket.jpg, insights.jpg
├── dashboard_data/                 ← 43 CSV dari Tahap A
├── dashboard_images/               ← dendrogram.png, silhouette_plot.png, shap_summary.png
└── models/                         ← churn.joblib, segmentasi.joblib, versions.txt
```

## 3. File → halaman dashboard

| File | Halaman yang memakai |
|---|---|
| `kpi_summary.csv` | 🏠 Home, 🧹 Data, 🔮 Churn, 🧭 Insights |
| `preprocessing_log.csv`, `data_quality_audit.csv` | 🧹 Data (funnel, audit) |
| `eda_monthly.csv`, `eda_hourly.csv`, `eda_weekday.csv`, `eda_top_products.csv`, `eda_country.csv`, `eda_pareto.csv`, `eda_rfm_distribution.csv`, `eda_skewness.csv` | 🧹 Data |
| `segment_profile.csv` | 🏠 Home (Q1), 👥 Segmentation (kartu, donut, heatmap) |
| `customer_segments.csv` | 👥 Segmentation (PCA 2D/3D) |
| `segment_rfm_index.csv` | 👥 Segmentation (radar) |
| `k_selection.csv`, `clustering_comparison.csv`, `clustering_agreement_ari.csv`, `clustering_stability.csv`, `hopkins.csv`, `clustering_diagnostics.csv`, `gmm_covariance_comparison.csv`, `segment_silhouette_summary.csv`, `segment_stat_tests.csv` | 👥 Segmentation (`clustering_comparison` juga untuk Home Q2) |
| `churn_model_comparison.csv`, `roc_curve_data.csv`, `confusion_matrix.csv`, `logreg_odds_ratio.csv`, `shap_values_sample.csv`, `feature_selection_rfecv.csv`, `rfecv_curve.csv`, `selected_features.csv`, `churn_by_segment.csv`, `sensitivity_analysis.csv`, `model_with_vs_without_segment.csv` | 🔮 Churn |
| `permutation_importance.csv` | 🔮 Churn, 🏠 Home (Q3) |
| `gains_lift.csv` | 🔮 Churn, 🏠 Home (key takeaways) |
| `churn_scores.csv` | 🎯 Risk & Value, 🔮 Churn (rentang slider What-if) |
| `rules.csv`, `rules_summary.csv`, `rules_temporal_validation.csv`, `segment_jaccard.csv` | 🧺 Market Basket |
| `signature_pairs.csv` | 🧺 Market Basket, 🏠 Home (Q5) |
| `integrated_segment_table.csv` | 🧭 Insights, 🎯 Risk, 🏠 Home (Q4, takeaways) |
| `models/churn.joblib`, `models/segmentasi.joblib` | 🔮 Churn (What-if predictor) |
| `dashboard_images/*.png` | 👥 Segmentation (dendrogram, silhouette), 🔮 Churn (SHAP) |

## 4. Menjalankan Tahap A (Google Colab)

1. Buka `DMV_Dashboard_Data_Export.ipynb` di Colab.
2. Upload `online_retail_II.xlsx.zip` (atau `.xlsx`) ke `/content/`. Kalau belum di-upload, notebook akan meminta upload.
3. *Runtime → Run all*. Cell pertama memasang **scikit-learn 1.6.1**. Kalau Colab meminta *Restart session*, klik restart lalu jalankan ulang mulai dari cell kedua.
4. Lama proses ±10–20 menit, terutama di RFECV dan RandomizedSearchCV.
5. Cek tabel **Validasi** di akhir: semua baris harus `PASS`, termasuk `total customers = 5,852`.
6. `dashboard_package.zip` terunduh otomatis. Ekstrak isinya ke folder proyek.

## 5. Menjalankan dashboard di komputer sendiri

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501. Untuk membuka halaman tertentu langsung, pakai deep link seperti `?page=churn`, `?page=risk`, atau `?page=basket`.

## 6. Deploy ke Streamlit Community Cloud

1. Buat repo GitHub dengan struktur seperti bagian 2. File yang **wajib** ikut: `app.py`, `requirements.txt`, `.streamlit/config.toml`, `dashboard_data/`, `models/`, `dashboard_images/`.
2. **Jangan** upload data mentah (`online_retail_II.xlsx`, ±45 MB) maupun `data/clean.parquet`. Dashboard tidak membutuhkannya.
3. **Ukuran file:** batas GitHub 100 MB per file. File terbesar biasanya `churn_scores.csv`, `customer_segments.csv`, dan `eda_rfm_distribution.csv` (masing-masing < 1 MB untuk ±4.941 pelanggan), lalu `rules.csv` dan `churn.joblib` (beberapa MB). Total paket biasanya hanya beberapa MB.
4. Di https://share.streamlit.io: *Create app → From existing repo*, pilih repo, branch, dan `app.py`.
5. Di **Advanced settings → Python version** pilih **3.12** (atau 3.11 / 3.13). scikit-learn 1.6.1 belum menyediakan paket siap pasang untuk Python 3.14, jadi instalasi bisa gagal kalau memakai 3.14.
6. Klik *Deploy*. Instalasi pertama butuh ±2–4 menit.

### Kecocokan versi scikit-learn (penting untuk `churn.joblib`)
- File joblib hanya aman dibaca oleh **versi scikit-learn yang sama** dengan saat model disimpan.
- Notebook Tahap A mengunci `scikit-learn==1.6.1`, sama dengan `requirements.txt`, dan menulis versi aktualnya di `models/versions.txt`.
- Kalau versi di `versions.txt` **berbeda** (misalnya instalasi di Colab gagal), samakan baris `scikit-learn==...` di `requirements.txt` dengan versi di `versions.txt`.
- Kalau versinya tetap tidak cocok, semua halaman tetap jalan. Hanya *What-if predictor* yang menampilkan peringatan ramah.

## 7. Daftar cek setelah dijalankan

- [ ] Sidebar bergradasi biru tua → merah tua, menu berikon bisa diklik, dan filter global tampil.
- [ ] **Home**: 6 KPI card terisi angka. Total Customers = 5,852, dan Overall Churn Rate ≈ 47.9%.
- [ ] Tidak ada kotak biru `... was not found` di halaman mana pun. Kalau ada, file CSV tersebut belum disalin.
- [ ] Hero banner tiap halaman menampilkan foto bertema dengan overlay gradasi. Kalau internet atau Unsplash diblokir, yang tampil blok gradasi + ikon besar, dan itu juga normal.
- [ ] Ikon Twemoji tampil. Kalau CDN diblokir, yang tampil emoji biasa.
- [ ] Warna segmen konsisten di semua grafik dan kartu: Champions merah bata, Potential Loyalist biru baja, At-Risk merah tua, Lost biru tua.
- [ ] Galeri 6 foto online shop tampil di Home, dan kartu foto tampil di halaman Segmentation, Churn, Risk, Market Basket, dan Insights.
- [ ] **Segmentation**: badge "🏆 K-Means wins", gambar dendrogram dan silhouette tampil.
- [ ] **Churn**: gauge AUC dan F1, ROC, confusion matrix biru→merah, SHAP interaktif. Slider What-if mengubah gauge, dan tombol *Predict* memunculkan toast (balon untuk risiko rendah, salju untuk risiko tinggi).
- [ ] **Risk**: scatter kuadran, tabel *Top customers to rescue* dengan progress bar, dan tombol Download CSV.
- [ ] **Market Basket**: kartu *signature pair* per segmen. Kalau slider diketatkan, jumlah aturan berkurang.
- [ ] **Insights**: tabel integrasi berwarna dan kartu *Action playbook* berurutan sesuai prioritas.
- [ ] Peta negara (halaman Data) butuh internet untuk memuat peta dunia Plotly.

## 8. Palet warna

Dashboard memakai palet **Molten Lava `#780000` · Brick Red `#C1121F` · Deep Space Blue `#003049` · Papaya Whip `#FDF0D5` · Steel Blue `#669BBC`**.

| Elemen | Warna |
|---|---|
| Latar halaman | Papaya Whip `#FDF0D5` |
| Teks & judul | Deep Space Blue `#003049` (judul memakai font poster *Archivo Black*) |
| Sidebar | gradasi Deep Space Blue → Molten Lava |
| Tombol, tab aktif, menu aktif | Molten Lava → Brick Red |
| Segmen | Champions = Brick Red, Potential Loyalist = Steel Blue, At-Risk = Molten Lava, Lost = Deep Space Blue |
| Prioritas | Rescue = Brick Red, Retain = Deep Space Blue, Low-cost campaign = Steel Blue, Monitor = karamel `#D9A86C` |
| Hero banner | gradasi dari palet + foto online shop + strip 5 warna di bagian bawah |

Foto (Unsplash, gratis) sudah dicek satu per satu: tidak ada logo merek atau karakter berhak cipta. Semua ID foto ada di
`IMAGES` dan `GALLERY` di bagian atas `app.py`.

## 9. Menyesuaikan tampilan
- **Gambar**: ganti URL di dictionary `IMAGES` (bagian atas `app.py`), atau taruh file `assets/<nama_halaman>.jpg`. File lokal otomatis lebih diutamakan daripada URL.
- **Ikon**: dictionary `ICONS` (kode Twemoji + emoji fallback). Set `USE_TWEMOJI = False` untuk memakai emoji biasa.
- **Animasi**: dictionary `LOTTIES`. Kalau `streamlit-lottie` atau internet tidak tersedia, yang tampil ikon besar.
- **Warna**: `LAVA, BRICK, NAVY, PAPAYA, STEEL`, `COLORS`, `SEG_COLORS`, `THEMES`.
