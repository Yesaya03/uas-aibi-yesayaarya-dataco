# Prediksi Risiko Keterlambatan Pengiriman — DataCo Smart Supply Chain

Project UAS mata kuliah **Kecerdasan Buatan dan Inteligensia Bisnis** (Ganjil 2026/2027).

**Masalah bisnis:** sekitar 57% pesanan DataCo terlambat dibanding janji pengiriman. Project ini (1) mencari akar penyebab keterlambatan dan (2) membangun model yang memberi skor risiko keterlambatan **saat pesanan dibuat**, dengan alur CRISP-DM.

## Struktur folder
```
├── UAS_AIBI_DataCo_LateDelivery.ipynb   # notebook utama (CRISP-DM, sudah berisi output)
├── data/
│   ├── DataCoSupplyChainDataset.csv      # dataset Kaggle (tidak diunggah ke GitHub karena >25 MB; unduh dari tautan di bawah)
│   └── DescriptionDataCoSupplyChain.csv  # kamus data
├── figures/                              # grafik hasil notebook (untuk laporan)
├── app/
│   ├── app.py                            # aplikasi Streamlit
│   ├── model.joblib                      # model terlatih (HistGradientBoosting)
│   ├── model_meta.json                   # metrik, ambang, daftar fitur
│   └── app_data.parquet                  # data ringkas untuk dashboard
├── requirements.txt
└── README.md
```

## Dataset
DataCo Smart Supply Chain for Big Data Analysis, Kaggle:
https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis
180.519 baris item pesanan × 53 kolom, Jan 2015 – Jan 2018.

## Demo online
Dashboard: [isi tautan https://....streamlit.app setelah deploy]

## Cara menjalankan
```bash
# 0. butuh Python 3.11 atau lebih baru
# 1. (disarankan) buat virtual environment
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# 2. pasang paket (jupyter hanya perlu untuk membuka notebook)
pip install -r requirements.txt jupyter
# 3. jalankan ulang notebook (± 3 menit). Notebook ini juga membuat ulang isi folder app/
jupyter notebook UAS_AIBI_DataCo_LateDelivery.ipynb       # lalu Run All
# 4. jalankan aplikasi
streamlit run app/app.py
```
Versi `scikit-learn` sengaja dikunci (1.9.1) karena `model.joblib` hanya dijamin terbaca pada versi yang sama. Bila memakai versi lain, jalankan ulang notebook terlebih dahulu untuk membuat model baru.

## Ringkasan metodologi
| Tahap | Keputusan utama |
|---|---|
| Data preparation | Keluarkan 7.754 pesanan batal/fraud (label tidak bermakna); buang kolom yang membocorkan informasi pasca-pengiriman (`Days for shipping (real)`, `Delivery Status`, `shipping date`, `Order Status`); buang PII dan kolom redundan; tambah fitur waktu, domestik, dan ukuran pesanan |
| Split | Out-of-time: latih < 1 Jul 2017 (149.478 baris), uji ≥ 1 Jul 2017 (23.287 baris); validasi silang GroupKFold-5 per `Order Id` |
| Model | Baseline (Shipping Mode saja), Logistic Regression, Random Forest, HistGradientBoosting (terpilih) |
| Ambang | 0,39, dipilih pada prediksi out-of-fold data latih agar recall kelas terlambat ≥ 0,80 |

## Hasil utama (data uji)
| Model | ROC-AUC | Accuracy@0.5 | F1@0.5 |
|---|---|---|---|
| Baseline (Shipping Mode) | 0,750 | 0,699 | 0,676 |
| Logistic Regression | 0,754 | 0,697 | 0,704 |
| Random Forest | 0,785 | 0,729 | 0,721 |
| **HistGradientBoosting** | **0,785** | 0,727 | 0,722 |

HistGradientBoosting pada ambang 0,39: recall 0,854, precision 0,655, F1 0,741.

**Temuan bisnis:**
1. First Class dijanjikan 1 hari, tetapi selalu tiba dalam 2 hari, sehingga 100% terlambat.
2. Pesanan Same Day yang masuk pukul 12.00 ke atas selalu terlambat (cut-off tersembunyi).
3. Di luar dua pola tersebut, hari kirim aktual tersebar merata (acak), sehingga model hanya sedikit mengungguli baseline.
4. Menyesuaikan janji First Class menjadi 2 hari menaikkan OTD dari 43% menjadi 58%.

## Fitur aplikasi Streamlit
- **Dashboard KPI:** OTD, tingkat terlambat, penjualan berisiko, SLA gap; filter periode, market, moda, dan departemen
- **Simulasi SLA:** ubah janji hari per moda dan lihat dampaknya ke OTD
- **Prediksi pesanan:** form input yang menghasilkan probabilitas terlambat dan keputusan
- **Daftar prioritas:** urutan pesanan periode uji berdasarkan skor risiko, dapat diunduh (CSV)
