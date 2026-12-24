# Analisis Sentimen Ulasan Aplikasi DANA (VoC Sentiment Intelligence)

Proyek Akhir Mata Kuliah **Natural Language Processing (NLP)** — S1 Teknik Informatika STT Cipasung.

## 1. Deskripsi Masalah & Tujuan
Ulasan pengguna aplikasi dompet digital **DANA** (`id.dana`) di Google Play Store mengandung ribuan masukan harian berupa keluhan transaksi, kendala login/OTP, bug aplikasi, hingga pujian fitur. Proyek ini membangun sistem analisis sentimen **3 kelas** (`negatif`, `netral`, `positif`) secara *end-to-end*—mulai dari akuisisi data, terjemahan EN→ID, *smart sentiment labeling* berbasis negasi, pemodelan klasik (Word + Char TF-IDF + fitur leksikon + threshold tuning) vs Transformer (IndoBERT Lite), hingga *error analysis* terstruktur. Seluruh kode berada di dalam notebook (tanpa modul `.py` terpisah) agar setiap tahap terdokumentasi dan dapat direproduksi.

## 2. Sumber Dataset
- **Sumber:** Google Play Store (`id.dana`, bahasa Indonesia `lang="id"`, `country="id"`) menggunakan `google-play-scraper`.
- **Volume Data:**
  - Data mentah penuh: **23.336 ulasan** (`dataset/raw/dana_reviews_1bulan_full.csv`).
  - Setelah pembersihan dan deduplikasi: **15.713 ulasan unik** (`dataset/processed/dana_reviews_preprocessed.csv`).
  - Dataset final siap latih (bebas duplikat `text_svm` & bebas *data leakage*): **14.774 ulasan** (`dataset/final/train.csv`: **11.819** | `dataset/final/test.csv`: **2.955**).
- **Distribusi label final (dataset processed 15.713 ulasan):** `negatif` 8.584, `positif` 6.615, `netral` 514 (train: 6.730 / 4.690 / 399; test: 1.683 / 1.172 / 100) setelah terjemahan EN→ID (kamus diperluas pada Tahap 3: 319 → 350 entri), labeling sadar-negasi, dan perbaikan audit label (kata `top`/`gelisah` dihapus dari `POSITIVE_WORDS`; *tie* `pos_count == neg_count` mengikuti rating).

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
├── presentation/             # Slide progres proyek (.pptx)
├── docs/                     # Spesifikasi tugas besar (.docx)
├── requirements.txt          # Dependensi dengan versi terkunci (pip install -r requirements.txt)
└── README.md
```

## 4. Ringkasan Performa Model (Test Set = 2.955 Ulasan)
| Model | Accuracy | Macro-F1 | Netral-F1 |
|---|---:|---:|---:|
| **`MultinomialNB_Word_Tuned`** (Tuned: TF-IDF Word + leksikon + bias OOF) | **0.9222** | **0.7760** | **0.4662** |
| `LogReg_Word_Tuned` (Tuned) | 0.9195 | 0.7734 | 0.4615 |
| `LinearSVC_Word_Tuned` (Tuned) | 0.9164 | 0.7645 | 0.4412 |
| `LogReg_WordChar_Tuned` (Tuned) | 0.9198 | 0.7603 | 0.4196 |
| `Ensemble_WordChar_SoftVoting` (Tuned) | 0.9188 | 0.7598 | 0.4196 |
| `MultinomialNB_Word_Tuned` (Baseline, tanpa threshold) | 0.9222 | 0.7771 | 0.4697 |
| `LinearSVC_Word_Tuned` (Baseline) | 0.9117 | 0.7542 | 0.4086 |
| `Ensemble_WordChar_SoftVoting` (Baseline) | 0.9063 | 0.7369 | 0.3578 |
| `LogReg_Word_Tuned` (Baseline) | 0.8978 | 0.7303 | 0.3431 |
| `LogReg_WordChar_Tuned` (Baseline) | 0.8917 | 0.7219 | 0.3213 |
| `IndoBERT_Finetuned` *(fine-tuned 4 epoch, CPU, tanpa bias; epoch terbaik 4)* | 0.8887 | 0.6948 | 0.2564 |
| `IndoBERT_Finetuned_Tuned` *(fine-tuned 4 epoch, CPU, + bias validasi)* | 0.8846 | 0.6925 | 0.2530 |
| `IndoBERT_MLP` *(frozen embedding, CPU — baseline lama)* | 0.6865 | 0.4681 | 0.0000 |
| `IndoBERT_LogReg_Balanced` *(frozen embedding, CPU — baseline lama)* | 0.5208 | 0.4397 | 0.1269 |

**Catatan Tahap 2–3:** setelah audit label (Notebook 07), aturan labeling diperbaiki (kata `top`/`gelisah` dihapus dari `POSITIVE_WORDS`; *tie* `pos_count == neg_count` mengikuti rating); pada Tahap 3 kamus EN→ID diperluas (319 → 350 entri) dan seluruh pipeline dijalankan ulang 03 → 08. Kelas `netral` menyusut menjadi 399 sampel latih / 100 sampel uji sehingga seluruh model memiliki Netral-F1 di bawah 0,5. Model klasik *tuned* terbaik `MultinomialNB_Word_Tuned` (Acc 0,9222 | Macro-F1 0,7760 | Netral-F1 0,4662), gap OOF-train vs test −0,0107 (seimbang). Fine-tuning IndoBERT Lite (CPU, 4 epoch, weighted CrossEntropyLoss, epoch terbaik 4, bias dari validasi) menaikkan Macro-F1 dari 0,4681 (frozen) menjadi 0,6948 (base) — masih di bawah model klasik (selisih ± 8,1 poin) karena keterbatasan model *lite*, pelatihan CPU 4 epoch, dan kelas `netral` yang minim (399 sampel latih).
**Penguatan evaluasi (Notebook 08):** 5-fold CV Macro-F1 0,7602 ± 0,0147; bootstrap 95% CI test [0,7389; 0,8116]; learning curve mulai plateau di 75–100% data; ablation leksikon Δ Macro-F1 +0,1927 (tanpa token `zx_*` jatuh ke 0,5844); kalibrasi raw Brier 0,1357 / ECE 0,0281; threshold confidence 0,75 → coverage test 91,51% (2.704/2.955; 251 baris perlu review) dengan Accuracy covered 0,9516 dan Macro-F1 covered 0,8245; setelah digabung guard anti-halusinasi (62 abstain) coverage efektif 89,41% (2.642 baris) dengan Accuracy 0,9508 dan Macro-F1 0,8238 (313 baris perlu review/abstain). Anti-leakage lulus: overlap train–test = 0 di semua representasi teks dan TF-IDF tersimpan identik dengan refit khusus train (vocab 16.261, maks selisih IDF 0,0). Gold subset 200 sampel (80/80/40) siap dianotasi manual di `dataset/gold/`.
**Finalisasi (Notebook 09, Tahap 4):** model final `MultinomialNB_Word_Tuned` dipilih berdasarkan Macro-F1 tuned tertinggi (Acc 0,9222 | Macro-F1 0,7760 | Netral-F1 0,4662; mengungguli runner-up `LogReg_Word_Tuned` +0,0027 Acc / +0,0026 Macro-F1 / +0,0046 Netral-F1). Keputusan bias OOF: pada OOF train 5-fold bias menaikkan Macro-F1 0,7570 → 0,7606; di test bias hanya mengubah 22 baris (Accuracy identik 0,9222, Macro-F1 −0,0011) sehingga artefak *tuned* dipertahankan karena dipilih dari OOF, bukan test. Artefak dibekukan: `models/classic/best_classic_pipeline.joblib` (1.439.256 byte; SHA-256 `38f33ea8df887f68a55fc729a185738a534da451437d6766dcf04515ab7c820a`) dan `outputs/config/preprocessing_config.json` (19.822 byte; SHA-256 `0bc68c3964d5813a00e7481bd62342b4d4af83296219807926d1d2c768eee2b7`); manifest lengkap di `outputs/metrics/final_artifact_manifest.json`. Verifikasi end-to-end: prediksi dari teks mentah identik **100%** dengan prediksi atas fitur training (`text_svm` + marker leksikon) pada 2.955/2.955 baris (0 ketidakcocokan representasi & prediksi); metrik test tereproduksi persis dari teks mentah; guard abstain 62 baris (2,10%). Notebook 06 dijalankan ulang setelah freeze dan tetap menghasilkan 92,22% / 0,7760.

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
