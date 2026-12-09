# Model Card — Mice Protein Classifier

## Tujuan
Mengklasifikasikan satu baris profil ekspresi 77 protein ke salah satu dari delapan kelas eksperimen mencit pada dataset Mice Protein Expression.

## Data
Dataset publik UCI Mice Protein Expression (ID 342), berisi 1.080 pengukuran dari 72 individu mencit. Setiap individu memiliki 15 pengukuran. Target `class` terdiri atas delapan kombinasi genotipe, perilaku, dan perlakuan.

## Prediktor
Hanya 77 kolom protein numerik yang namanya berakhiran `_N`. `MouseID` mengidentifikasi pengukuran individual (mis. `309_1` sampai `309_15`). ID mencit untuk grouping diturunkan dari prefiks sebelum underscore terakhir (mis. `309`), sedangkan `Genotype`, `Treatment`, dan `Behavior` tidak masuk sebagai fitur karena membentuk target.

## Model dan praproses
- Random Forest: median imputation → Random Forest.
- SVM RBF: median imputation → StandardScaler → SVC RBF.
- Tuning: GridSearchCV, scoring utama Macro-F1.
- Validasi: 5-fold StratifiedGroupKFold berdasarkan individu mencit. Holdout 25% juga dibagi pada tingkat individu.
- Kalibrasi probabilitas SVM menggunakan pembagian grup yang sama agar pengukuran satu individu tidak tercampur antara bagian kalibrasi dan fitting.

## Hasil eksperimen pada build ini
Lihat `hasil/summary.json`, `hasil/perbandingan_model.csv`, dan `hasil/evaluation.joblib` untuk hasil lengkap serta parameter terbaik. Model default dipilih berdasarkan rerata 5-fold CV Macro-F1. Hasil holdout adalah estimasi pada satu pembagian data yang ditetapkan seed 42, bukan jaminan performa pada dataset eksternal.

## Penggunaan yang tidak dimaksudkan
- Diagnosis Down syndrome pada manusia.
- Menentukan efektivitas terapi/memantine pada pasien.
- Menafsirkan feature importance sebagai bukti sebab-akibat biologis.
- Generalisasi ke spesies, eksperimen, atau populasi di luar dataset tanpa validasi eksternal.


## Catatan interpretasi metrik dan contoh demo

- Skor seleksi model/parameter adalah rerata ± simpangan baku Macro-F1 dari 5-fold StratifiedGroupKFold berdasarkan ID individu yang diturunkan dari prefiks `MouseID`. Karena fold yang sama digunakan GridSearchCV untuk memilih hyperparameter, skor CV ini dapat sedikit optimistis; nested group CV diperlukan untuk estimasi performa yang lebih tidak bias.
- Holdout hanya memuat 18 individu mencit; masing-masing memiliki 15 pengukuran berulang (270 baris). Macro-F1 holdout pada tingkat baris adalah 0,691 (RF) dan 0,759 (SVM), sedangkan Macro-F1 setelah agregasi probabilitas per individu adalah 0,734 (RF) dan 0,720 (SVM). Metrik holdout baris tidak boleh ditafsirkan sebagai 270 subjek independen.
- ROC-AUC dapat dilihat pada tingkat pengukuran atau setelah probabilitas diagregasi per individu. Kedua tampilan tetap bersifat eksploratif karena jumlah individu holdout kecil.
- Contoh demo diperbarui menjadi satu contoh dari setiap kelas pada data holdout, dengan ID individu yang berbeda. Label aktual hanya ditampilkan jika nilai input masih sama dengan contoh berlabel tersebut.
- Angka pada antarmuka menggunakan koma desimal; CSV menggunakan titik desimal sebagai format pertukaran data.
