# Ringkasan Hasil Eksperimen — RF vs SVM

Build ini dilatih ulang dari dataset yang disertakan dengan seed 42. ID pengukuran `MouseID` (mis. `309_1` s.d. `309_15`) diturunkan menjadi ID individu `309` untuk semua pemisahan grup. Pembagian holdout dilakukan pada tingkat individu mencit (72 individu): 54 individu untuk pelatihan dan 18 individu untuk holdout test. Masing-masing pengukuran dari individu yang sama tetap berada di partisi yang sama.

## Validasi silang

| Algoritma | 5-fold CV Macro-F1 (mean ± SD) |
|---|---:|
| Random Forest | 0.466 ± 0.076 |
| SVM (RBF) | **0.497 ± 0.069** |

## Holdout test

| Metrik | Random Forest | SVM (RBF) |
|---|---:|---:|
| Accuracy | 0.704 | **0.785** |
| Balanced Accuracy | 0.714 | **0.788** |
| Precision macro | 0.766 | **0.826** |
| Recall macro | 0.714 | **0.788** |
| Macro-F1 | 0.691 | **0.759** |
| ROC-AUC OvR macro | 0.940 | **0.945** |
| Accuracy setelah agregasi per mencit | 0.778 | 0.778 |
| Macro-F1 setelah agregasi per mencit | 0.734 | 0.720 |

## Parameter terbaik

- Random Forest: `max_depth=None`, `max_features='sqrt'`, `min_samples_leaf=2`.
- SVM (RBF): `C=1`, `gamma='scale'`.

Model default aplikasi adalah SVM (RBF) karena memiliki rerata 5-fold CV Macro-F1 yang lebih tinggi pada build ini. Pengguna tetap dapat memilih Random Forest atau membandingkan kedua model ketika melakukan prediksi.

## Interpretasi hasil

**Interpretasi selisih CV dan holdout.** Macro-F1 CV merupakan rerata lima fold pada 54 individu data latih dan digunakan sebagai skor seleksi model/parameter. Fold yang sama juga digunakan GridSearchCV untuk memilih hyperparameter, sehingga skor CV tersebut dapat sedikit optimistis; nested group CV diperlukan untuk memperoleh estimasi performa yang lebih tidak bias. Holdout hanya terdiri dari 18 individu (270 pengukuran berulang). Pada tingkat baris, Macro-F1 holdout tampak lebih tinggi (RF 0.691; SVM 0.759), tetapi setelah probabilitas dirata-ratakan per individu, Macro-F1 menjadi 0.734 untuk RF dan 0.720 untuk SVM. Perbedaan antara CV dan holdout dapat dipengaruhi komposisi individu pada satu split holdout dan terbatasnya jumlah individu uji; nilai holdout karena itu diperlakukan sebagai pemeriksaan tambahan, bukan bukti bahwa kinerja generalisasi sesungguhnya lebih tinggi.

ROC-AUC OvR pada metrik holdout utama dihitung per baris pengukuran (270 baris dari 18 individu). Pengukuran berulang dari individu yang sama saling berkorelasi sehingga 270 baris tidak boleh diperlakukan sebagai 270 subjek independen. Aplikasi menyediakan kurva tambahan setelah probabilitas dirata-ratakan per individu (n=18), tetapi kurva ini juga eksploratif karena ukuran sampel biologis kecil.

Contoh demo diperbarui menjadi satu pengukuran holdout dari setiap kelas, masing-masing dari individu mencit berbeda. Contoh berlabel ini digunakan untuk transparansi demo; label aktual tidak tersedia untuk input baru yang tidak mempunyai label referensi.

Nilai di atas adalah hasil dari satu rancangan pembagian data dengan seed 42; hasil holdout bukan jaminan performa pada dataset eksternal. Lihat `perbandingan_model.csv`, `hasil_5fold_group_cv.csv`, `evaluation.joblib`, dan file permutation importance untuk rincian.
