# Mice Protein Classifier Studio

Aplikasi web Streamlit untuk mini project Data Mining Bioinformatika: klasifikasi delapan kelompok eksperimen mencit berdasarkan 77 fitur ekspresi protein pada dataset **Mice Protein Expression** dari UCI Machine Learning Repository (ID 342).

## Algoritma yang digunakan

1. **Random Forest** — pipeline median imputation dan Random Forest.
2. **Support Vector Machine (SVM, RBF)** — pipeline median imputation, StandardScaler, dan SVC kernel RBF. Probabilitas keluaran dikalibrasi menggunakan `CalibratedClassifierCV` dengan split yang tetap group-aware.

Kedua algoritma dituning dengan `GridSearchCV` dan dibandingkan menggunakan **5-fold StratifiedGroupKFold** dengan grup **ID individu yang diturunkan dari prefiks `MouseID`**. Contoh: `309_1` sampai `309_15` dipetakan ke ID mencit `309`; setiap pengukuran dari individu yang sama berada dalam fold yang sama. Pemilihan parameter terbaik menggunakan Macro-F1.

## Isi folder

```text
Mice_Protein_Classifier_Final_Revisi/
├── app.py
├── predict.py
├── train_model.py
├── uji_model.py
├── jalankan_windows.bat
├── requirements.txt
├── README.md
├── MODEL_CARD.md
├── data/
│   └── mice_protein.csv
├── models/
│   └── model_bundle.joblib
├── hasil/
│   ├── summary.json
│   ├── evaluation.joblib
│   ├── perbandingan_model.csv
│   ├── hasil_5fold_group_cv.csv
│   ├── fold_assignment_mencit.csv
│   ├── pemisahan_holdout_per_mencit.csv
│   ├── permutation_importance_random_forest.csv
│   └── permutation_importance_svm_rbf.csv
├── contoh_input.csv
└── template_input.csv
```

## Menjalankan di Windows

**Persyaratan:** Python 3.13 dan koneksi internet pada instalasi pertama.

1. Ekstrak ZIP ke folder baru.
2. Buka folder `Mice_Protein_Classifier_Final_Revisi`.
3. Klik dua kali `jalankan_windows.bat`.
4. Skrip membuat virtual environment `.venv`, memasang dependensi, dan menjalankan Streamlit.
5. Browser dibuka otomatis. Jika tidak, buka alamat yang tercantum di terminal (umumnya `http://localhost:8501`).
6. Jangan tutup jendela terminal selama aplikasi digunakan. Tekan `Ctrl+C` untuk menghentikan server.

Jalankan folder final ini terpisah dari folder aplikasi versi sebelumnya. Bila port 8501 sedang dipakai, Streamlit dapat memilih port lain; gunakan alamat yang ditulis terminal.

## Fitur aplikasi

- **Beranda:** ringkasan dataset, distribusi kelas, tujuan proyek, alur kerja, dan ringkasan kinerja model.
- **Prediksi:** pemilihan Random Forest atau SVM; input manual satu sampel dengan format desimal koma; contoh holdout berlabel yang mencakup delapan kelas dari individu berbeda; prediksi banyak sampel melalui CSV; opsi membandingkan kedua algoritma; probabilitas delapan kelas; unduhan hasil; label aktual ditampilkan hanya untuk contoh/CSV yang memang memiliki label.
- **Eksplorasi Dataset:** distribusi pengukuran dan individu per kelas, missing values, histogram/boxplot protein, statistik, dan pratinjau data.
- **Evaluasi Model:** tabel metrik, perbandingan fold, confusion matrix per pengukuran maupun per mencit, ROC-AUC one-vs-rest pada tingkat pengukuran atau agregasi individu, classification report, dan permutation feature importance.
- **Metodologi:** pipeline praproses, pemisahan metadata, tuning, dan validasi grup.
- **Tentang Proyek:** latar belakang, rumusan masalah, tujuan, manfaat, delapan kelas, referensi, tim, dan batasan.

## Memeriksa model tanpa menjalankan web

```powershell
.\.venv\Scripts\python.exe uji_model.py
```

Skrip ini memeriksa prediksi dua model, probabilitas delapan kelas, missing value parsial, dan penanganan nilai negatif.

## Melatih ulang model

Model dan hasil eksperimen yang sudah dilatih disertakan agar aplikasi bisa langsung digunakan. Untuk melatih ulang dari dataset di folder `data`, buka terminal di folder proyek dan jalankan:

```powershell
.\.venv\Scripts\python.exe train_model.py
```

Proses ini menjalankan tuning ulang, evaluasi holdout berbasis individu, permutation importance, dan menyimpan ulang artefak pada folder `models/` dan `hasil/`. Pelatihan ulang memerlukan waktu lebih lama daripada sekadar membuka aplikasi.

## Data dan metode

- Sumber: UCI Machine Learning Repository — Mice Protein Expression, ID 342.
- Observasi: 1.080 pengukuran; 72 individu mencit; 15 pengukuran per individu.
- Prediktor: 77 kolom protein berakhiran `_N`.
- Target: kolom `class`, delapan label eksperimen.
- Metadata: `MouseID` adalah ID pengukuran (mis. `309_1`); ID individu untuk grouping diturunkan dari prefiks sebelum underscore terakhir (mis. `309`). `Genotype`, `Treatment`, `Behavior` tidak digunakan sebagai prediktor.
- Missing values: imputasi median dilakukan di dalam pipeline/fold.
- SVM: StandardScaler berada di dalam pipeline SVM; Random Forest tidak distandardisasi.
- Validasi utama: 5-fold StratifiedGroupKFold dan holdout 25% individu; tidak ada individu yang overlap antara train dan holdout. Rerata ± SD CV Macro-F1 menjadi skor seleksi model/parameter. Karena fold yang sama digunakan GridSearchCV untuk memilih hyperparameter, skor tersebut dapat sedikit optimistis; nested group CV diperlukan untuk estimasi performa yang lebih tidak bias. Holdout berisi 18 individu (270 pengukuran berulang), sehingga metrik holdout diperlakukan sebagai pemeriksaan tambahan dan bukan 270 subjek independen.
- ROC-AUC baris pengukuran dihitung pada 270 pengukuran dari 18 individu; pengukuran berulang berkorelasi. Aplikasi juga menyediakan kurva ROC setelah probabilitas dirata-ratakan per individu (n=18), yang tetap perlu ditafsirkan secara eksploratif karena ukuran sampel individu kecil.
- Tampilan angka di aplikasi menggunakan format Indonesia (koma desimal). CSV tetap mengikuti format numerik standar (titik desimal) agar mudah diproses dengan perangkat lunak lain.

## Interpretasi dan batasan

Aplikasi merupakan media eksplorasi dan pembelajaran berbasis dataset eksperimen mencit. Prediksi hanya memetakan profil masukan ke delapan kelas yang dipelajari. Hasil bukan diagnosis klinis, bukan prediksi untuk manusia, bukan bukti kausalitas biologis, serta tidak membuktikan efektivitas terapi. Performa perlu diuji secara eksternal sebelum digeneralisasi ke eksperimen atau populasi lain.

## Referensi utama

- Higuera, C., Gardiner, K. J., & Cios, K. J. (2015). *Self-Organizing Feature Maps Identify Proteins Critical to Learning in a Mouse Model of Down Syndrome*. PLOS ONE, 10(6), e0129126. https://doi.org/10.1371/journal.pone.0129126
- Furat, F. G., & Ibrikci, T. (2018). *Classification of Down Syndrome of Mice Protein Dataset on MongoDB Database*. Balkan Journal of Electrical and Computer Engineering, 6(2), 112–117. https://doi.org/10.17694/bajece.419553
- Bati, C. T., & Ser, G. (2021). *Evaluation of Machine Learning Hyperparameters Performance for Mice Protein Expression Data in Different Situations*. European Journal of Technique, 11(2), 255–263. https://doi.org/10.36222/ejt.869094
- Ahmed, M. M., et al. (2014). *Protein profiles associated with context fear conditioning and their modulation by memantine*. Molecular & Cellular Proteomics, 13(4), 919–937. https://doi.org/10.1074/mcp.M113.035568
