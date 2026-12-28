# Analisis Sentimen Ulasan Aplikasi DANA (VoC Sentiment Intelligence)

Proyek Akhir Mata Kuliah **Natural Language Processing (NLP)** — S1 Teknik Informatika STT Cipasung.

## 1. Deskripsi Masalah & Tujuan
Ulasan pengguna aplikasi dompet digital **DANA** (`id.dana`) di Google Play Store mengandung ribuan masukan harian berupa keluhan transaksi, kendala login/OTP, bug aplikasi, hingga pujian fitur. Proyek ini membangun sistem analisis sentimen **3 kelas** (`negatif`, `netral`, `positif`) secara *end-to-end*—mulai dari akuisisi data, terjemahan EN→ID, *smart sentiment labeling* berbasis negasi, pemodelan klasik (Word + Char TF-IDF + fitur leksikon + threshold tuning) vs Transformer (IndoBERT Lite), hingga *error analysis* terstruktur. Seluruh kode berada di dalam notebook (tanpa modul `.py` terpisah) agar setiap tahap terdokumentasi dan dapat direproduksi.

## 2. Sumber Dataset
- **Sumber:** Google Play Store (`id.dana`, bahasa Indonesia `lang="id"`, `country="id"`) menggunakan `google-play-scraper`.
- **Volume Data:**
  - Data mentah penuh: **23.336 ulasan** (`dataset/raw/dana_reviews_1bulan_full.csv`).
  - Setelah pembersihan dan deduplikasi: **15.713 ulasan unik** (`dataset/processed/dana_reviews_preprocessed.csv`).
  - Dataset final siap latih (bebas duplikat `text_svm` & bebas *data leakage*): **14.731 ulasan** (`dataset/final/train.csv`: **11.784** | `dataset/final/test.csv`: **2.947**).
- **Distribusi label final (dataset processed 15.713 ulasan):** `negatif` 8.664, `positif` 6.510, `netral` 539 (train: 6.782 / 4.585 / 417; test: 1.696 / 1.147 / 104) setelah terjemahan EN→ID (kamus Tahap 5: 350 → 642 entri kata + 128 → 188 frasa), labeling sadar-negasi, normalisasi reduplikasi, negasi kata negatif → netral (`tidak jelek` → netral), dan ragam negasi/slang (`kaga`, `ngk`, `gabisa`, dll.) dinormalkan sebelum pencocokan leksikon.

## 3. Struktur Proyek
```text
sentiment-dana/
├── dataset/
│   ├── raw/                  # Hasil scraping mentah Google Play
│   ├── processed/            # Hasil EDA & preprocessing (termasuk content_en hasil terjemahan)
│   ├── final/                # Split train.csv & test.csv bebas leakage
│   └── gold/                 # Gold subset anotasi manual (blind + key)
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb        # Terjemahan EN→ID, labeling negasi, cleaning, normalisasi, stopword, stemming, split
│   ├── 04_classic_models.ipynb       # TF-IDF Word+Char + fitur leksikon, tuning, threshold bias OOF, ensemble, analisis overfitting
│   ├── 05_indobert.ipynb             # Fine-tuning IndoBERT Lite (sequence classification, weighted CE, val 10%, bias validasi)
│   ├── 06_evaluation_error_analysis.ipynb  # Perbandingan model (termasuk IndoBERT fine-tuned), error analysis, verifikasi inferensi
│   ├── 07_label_audit.ipynb          # Audit kualitas label, verifikasi anti-leakage, pembuatan & evaluasi gold subset
│   ├── 08_tahap3_evaluasi_robustness.ipynb  # Learning curve, CV & bootstrap CI, ablation leksikon, audit confusion, sarkasme v2, kalibrasi & confidence, robustness
│   └── 09_tahap4_finalisasi.ipynb    # Pemilihan model final, keputusan bias OOF, freeze SHA-256 artefak, verifikasi teks mentah vs fitur training
├── models/
│   ├── classic/              # best_classic_pipeline.joblib (dict: pipeline + classes + bias + model_name)
│   └── indobert/             # indobert_finetuned/ (model + tokenizer) & indobert_head.joblib (metadata model_dir, labels, bias, best_epoch)
├── outputs/
│   ├── config/               # preprocessing_config.json (kamus terjemahan, leksikon, normalisasi) — sumber tunggal dari notebook 03
│   ├── figures/              # Grafik EDA, perbandingan model, confusion matrix, top fitur, error analysis
│   ├── logs/                 # Log eksekusi notebook (nb03–nb09)
│   └── metrics/              # Tabel metrik JSON/CSV, error analysis, manifest freeze & seleksi model final
├── docs/                     # Spesifikasi tugas besar, laporan akhir (.docx), template laporan (.pdf)
├── api/                      # FastAPI serverless entry (Vercel): /api/predict, /api/predict/batch, /api/metrics, /api/figures, /api/chat
├── public/                   # Frontend dashboard (index.html)
├── vercel.json               # Rewrite /api/* ke api/index
├── requirements.txt          # Dependensi notebook + API dengan versi terkunci
├── requirements-vercel.txt   # Dependensi ringan untuk deploy Vercel
└── README.md
```

## 4. Ringkasan Performa Model (Test Set = 2.947 Ulasan)
| Model | Accuracy | Macro-F1 | Netral-F1 |
|---|---:|---:|---:|
| **`LinearSVC_Word_Tuned`** (Tuned: TF-IDF Word + leksikon + bias OOF) | **0.9318** | **0.8134** | **0.5616** |
| `MultinomialNB_Word_Tuned` (Tuned) | 0.9277 | 0.8113 | 0.5638 |
| `Ensemble_WordChar_SoftVoting` (Tuned) | 0.9267 | 0.8079 | 0.5556 |
| `LogReg_Word_Tuned` (Tuned) | 0.9223 | 0.8078 | 0.5638 |
| `LogReg_WordChar_Tuned` (Tuned) | 0.9253 | 0.8068 | 0.5541 |
| `MultinomialNB_Word_Tuned` (Baseline, tanpa threshold) | 0.9274 | 0.8147 | 0.5753 |
| `LinearSVC_Word_Tuned` (Baseline) | 0.9291 | 0.8058 | 0.5368 |
| `Ensemble_WordChar_SoftVoting` (Baseline) | 0.9189 | 0.7802 | 0.4739 |
| `LogReg_Word_Tuned` (Baseline) | 0.9148 | 0.7805 | 0.4762 |
| `LogReg_WordChar_Tuned` (Baseline) | 0.9067 | 0.7733 | 0.4648 |
| `IndoBERT_Finetuned_Tuned` *(fine-tuned 4 epoch, CPU, + bias validasi)* | 0.9196 | 0.8020 | 0.5421 |
| `IndoBERT_Finetuned` *(fine-tuned 4 epoch, CPU, tanpa bias; epoch terbaik 4)* | 0.9111 | 0.7894 | 0.5115 |
| `IndoBERT_MLP` *(frozen embedding, CPU — baseline lama)* | 0.6865 | 0.4681 | 0.0000 |
| `IndoBERT_LogReg_Balanced` *(frozen embedding, CPU — baseline lama)* | 0.5208 | 0.4397 | 0.1269 |

**Catatan Tahap 2–5:** audit label (Notebook 07) memperbaiki `top`/`gelisah` di `POSITIVE_WORDS` dan *tie* mengikuti rating; audit Tahap 5 memperbaiki kamus EN→ID (kata negatif/slang/kontraksi: `shit`, `sucks`, `awful`, `garbage`, `fuck`, `wtf`, `stupid`, `dumb`, `idiot`, dll. — 350 → 642 entri kata, 128 → 188 frasa), menambah normalisasi reduplikasi (`jelek jelek` → `jelek`, `tiba-tiba`/`tiba2` → `tiba tiba`), menghitung negasi kata negatif sebagai **netral** (`tidak jelek`, `gak gagal`), memindahkan `tidak bagus` ke negatif, menormalkan ragam negasi/slang (`kaga`, `ngk`, `ndak`, `tida`, `gabisa`, `gbs`), serta melengkapi leksikon negatif/positif/netral (71 positif, 234 negatif, 41 netral). Seluruh pipeline dijalankan ulang 03 → 09. Model klasik *tuned* terbaik **`LinearSVC_Word_Tuned`** (Acc 0,9318 | Macro-F1 0,8134 | Netral-F1 0,5616), gap OOF-train vs test −0,0058 (seimbang). IndoBERT Lite fine-tuned (CPU, 4 epoch, epoch terbaik 4, bias validasi) mencapai Macro-F1 0,8020 — hanya 0,0240 di bawah model klasik.
**Penguatan evaluasi (Notebook 08):** 5-fold CV Macro-F1 0,8193 ± 0,0182; bootstrap 95% CI test [0,7813; 0,8474]; learning curve plateau di 75–100% data; ablation leksikon Δ Macro-F1 +0,1087 (tanpa token `zx_*` jatuh ke 0,6971); kalibrasi raw Brier 0,1291 / ECE 0,0809; threshold confidence 0,50 → coverage test 92,11% (2.714/2.947; 233 baris perlu review) dengan Accuracy covered 0,9558 dan Macro-F1 covered 0,8734; setelah digabung guard anti-halusinasi (50 abstain) coverage efektif 90,36% (2.663 baris) dengan Accuracy 0,9609 dan Macro-F1 0,8736 (284 baris perlu review/abstain). Anti-leakage lulus: overlap train–test = 0 di semua representasi teks dan TF-IDF tersimpan identik dengan refit khusus train (vocab 16.266, maks selisih IDF 0,0). Gold subset 200 sampel (80/80/40) siap dianotasi manual di `dataset/gold/`.
**Finalisasi (Notebook 09, Tahap 4):** model final `LinearSVC_Word_Tuned` dipilih berdasarkan Macro-F1 tuned tertinggi (Acc 0,9318 | Macro-F1 0,8134 | Netral-F1 0,5616; mengungguli runner-up `MultinomialNB_Word_Tuned` +0,0041 Acc / +0,0021 Macro-F1). Keputusan bias OOF: pada OOF train 5-fold bias menaikkan Macro-F1 0,7996 → 0,8198; di test bias mengubah 44 baris (Accuracy 0,9318 vs 0,9291, Macro-F1 +0,0075). Artefak dibekukan: `models/classic/best_classic_pipeline.joblib` (1.049.180 byte; SHA-256 `39f2b7157962a398c922b604d4d2f761e8796c4fb0b805a326a412f00ec146cf`) dan `outputs/config/preprocessing_config.json` (30.520 byte; SHA-256 `23afb78f85340b45465f43ee205a74e6e6c26e7c19afec1c838dab9f6f27d6ff`); manifest lengkap di `outputs/metrics/final_artifact_manifest.json`. Verifikasi end-to-end: prediksi dari teks mentah identik **100%** dengan prediksi atas fitur training (`text_svm` + marker leksikon) pada 2.947/2.947 baris (0 ketidakcocokan representasi & prediksi); metrik test tereproduksi persis dari teks mentah; guard abstain 50 baris (1,70%).

## 5. Cara Menjalankan Secara Lokal
```bash
# 1. Aktifkan virtual environment & instal dependensi
pip install -r requirements.txt

# 2. Jalankan notebook berurutan dari folder notebooks/
#    01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09
#    (08 membaca artefak model klasik dari 04 dan threshold confidence untuk uji robustness di 06)
#    (09 hanya membaca artefak dari 04 + config dari 03, membekukan SHA-256, dan menulis manifest tanpa melatih ulang model)
#    (notebook 05 membutuhkan model indobenchmark/indobert-lite-base-p1 di cache Hugging Face lokal)
```

## 6. Alur Kode
- **Terjemahan EN→ID, labeling, dan preprocessing** (`translate_en`, `analyze_text`, `smart_sentiment_labeling`, `clean_text`, `normalize_text`, `remove_stopwords`, `light_stemming`, `preprocess_for_svm`) didefinisikan di `notebooks/03_preprocessing.ipynb`. Kamus/leksikon juga disimpan ke `outputs/config/preprocessing_config.json` sebagai sumber tunggal yang dipakai notebook 04 dan 06.
- **Training model klasik** ada di `notebooks/04_classic_models.ipynb` (fitur leksikon sebagai marker token, threshold bias OOF, analisis overfitting, menyimpan `models/classic/best_classic_pipeline.joblib`).
- **Training IndoBERT** ada di `notebooks/05_indobert.ipynb` (fine-tuning end-to-end `indobert-lite-base-p1` 4 epoch pada CPU dengan weighted CrossEntropyLoss, split validasi stratified 10%, pemilihan epoch terbaik berdasarkan Macro-F1 validasi, dan tuning bias kelas pada validasi; menyimpan `models/indobert/indobert_finetuned/` + metadata di `models/indobert/indobert_head.joblib`).
- **Evaluasi, error analysis, verifikasi inferensi end-to-end, dan uji robustness** ada di `notebooks/06_evaluation_error_analysis.ipynb` (memuat artefak model + bias, memastikan prediksi teks mentah identik 100% dengan prediksi atas fitur training, kategori error sarkasme eksplisit, serta uji konsistensi EN↔ID, input aneh/OOD, dan threshold confidence).
- **Penguatan evaluasi & robustness (Tahap 3)** ada di `notebooks/08_tahap3_evaluasi_robustness.ipynb` (learning curve, 5-fold CV mean±std, bootstrap 95% CI, ablation leksikon dengan vs tanpa token `zx_*`, audit 30 contoh confusion `positif → negatif`, error analysis sarkasme eksplisit v2, kalibrasi Brier/ECE + reliability diagram, threshold confidence `ragu_perlu_review`, serta uji robustness EN↔ID dan input OOD).
- **Audit kualitas label, anti-leakage, dan gold subset** ada di `notebooks/07_label_audit.ipynb` (distribusi confidence/mismatch, asal label netral, overlap train-test multi-representasi, verifikasi TF-IDF fit hanya pada train, serta pembuatan 200 sampel gold subset untuk anotasi manual dan template evaluasinya).
- **Finalisasi model & artefak (Tahap 4)** ada di `notebooks/09_tahap4_finalisasi.ipynb` (pemilihan model final, keputusan bias OOF vs baseline tanpa bias, freeze SHA-256 pipeline + config ke `outputs/metrics/final_artifact_manifest.json`, serta verifikasi prediksi teks mentah identik 100% dengan fitur training pada seluruh test set).
