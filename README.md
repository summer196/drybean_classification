# Klasifikasi Dry Bean dengan SVM dan XGBoost

Tugas UTS Machine Learning (Supervised Learning). Model dibuat berdasarkan metode pada paper rujukan, menggunakan Jupyter Notebook.

## Ringkasan

Klasifikasi 7 varietas kacang kering dari 16 fitur morfologi menghasilkan akurasi sekitar 94 sampai 95 persen. Model terbaik adalah **SVM dengan PCA 10 komponen** (akurasi uji 0,9489; macro F1 0,9571), sedikit di atas XGBoost (0,9450; 0,9547). Kesalahan terbesar terpusat di pasangan **Dermason dan Sira**. Hasil konsisten dengan paper rujukan dalam hal urutan model dan besaran akurasi.

## Penggunaan AI dan cara menjalankan kode

- Kode pada notebook ini **disusun dengan bantuan AI**, bukan ditulis sepenuhnya dari nol oleh tim.
- Kode **tidak dijalankan oleh AI**. Seluruh sel dijalankan **secara manual di komputer lokal** menggunakan **Jupyter Notebook** (`jupyter notebook`, berjalan di `localhost:8888`).
- Semua angka hasil (baseline, nested CV, metrik per kelas, confusion matrix, jumlah outlier, ukuran split) diambil dari **output notebook yang dijalankan sendiri**. Bukti berupa tangkapan layar ada di folder `DryBeanOutput/` (16 gambar dokumentasi kode di subfolder `Dokumentasi Kode Dry Bean/` dan 8 gambar output).
- Analisis, perbandingan dengan paper, dugaan penyebab selisih, dan draf kesimpulan juga disusun dengan bantuan AI. Bagian dugaan yang belum diuji ditandai sebagai dugaan. Teks laporan atau paper wajib ditulis ulang dengan kata sendiri.
- Belum tercatat: versi library dan spesifikasi laptop. Jalankan `pip list` untuk melengkapinya bila diminta dosen.

## Dataset

- Sumber: UCI Machine Learning Repository, Dry Bean Dataset (id 602), lisensi CC BY 4.0. Data diambil dari citra butir kacang yang difoto dengan kamera resolusi tinggi lalu diekstrak fiturnya (Koklu & Ozkan, 2020).
- 13.611 baris, 16 fitur numerik (12 dimensi dan 4 bentuk) ditambah 1 kolom target `Class`
- 7 kelas: Seker, Barbunya, Bombay, Cali, Dermason, Horoz, Sira
- Tidak ada missing value, terdapat 68 baris duplikat
- Link: https://archive.ics.uci.edu/dataset/602/dry+bean

### Temuan EDA

- **Skala fitur sangat berbeda.** `Area` rata-rata sekitar 53.048 (rentang 20.420 sampai 254.616), sedangkan `ShapeFactor1` rata-rata sekitar 0,0066. Karena itu `StandardScaler` diperlukan, terutama untuk SVM dan PCA.
- **Kelas tidak seimbang.** Dermason terbanyak (3.546) dan Bombay paling sedikit (522), rasio sekitar 6,8 banding 1. Konsekuensinya dipakai split stratified dan macro F1 di samping akurasi.
- **Banyak fitur berkorelasi sangat tinggi** (heatmap korelasi):
  - `Area` dengan `ConvexArea`: 1,00; `Area` dengan `EquivDiameter`: 0,98; `Area` dengan `Perimeter`: 0,97
  - `Compactness` dengan `ShapeFactor3`: 1,00
  - `AspectRation` dengan `Compactness`: -0,99; `AspectRation` dengan `Eccentricity`: 0,92
  - `Extent` hampir tidak berkorelasi dengan fitur ukuran (0,05 dengan `Area`)
- Korelasi setinggi ini menjadi dasar pemakaian PCA untuk reduksi dimensi.

## Paper rujukan

- Ardeshirifar, R. (2024). Automated classification of dry bean varieties using XGBoost and SVM models. arXiv:2408.01244. https://arxiv.org/abs/2408.01244. Metode pada notebook ini mengacu pada paper ini.
- Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture, 174*, 105507. https://doi.org/10.1016/j.compag.2020.105507 (paper asal dataset)
- Koklu, M., & Ozkan, I. A. (2020). Dry Bean [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50S4B

## Metode

1. **EDA:** struktur data, missing value, duplikat, distribusi kelas, korelasi antar fitur.
2. **Pembuangan outlier** dengan Z-score yang dihitung **per kelas** (`ddof=0`, bukan global). Baris dipertahankan jika semua fitur berada pada rentang -3 sampai +3. Hasilnya 702 baris dibuang, 13.611 menjadi 12.909 baris, sama persis dengan paper arXiv. Duplikat tidak dibuang.
3. **Pembagian data:** label di-encode dengan `LabelEncoder`, lalu split 80:20 dengan `stratify` dan `random_state=42` (10.327 latih, 2.582 uji).
4. **Baseline tanpa PCA:** `StandardScaler` (fit hanya pada data latih), lalu Logistic Regression (`max_iter=1000`), Random Forest (100 pohon), dan SVM RBF dengan parameter default.
5. **Model utama:** semua tahap dalam satu `Pipeline` agar scaler dan PCA hanya belajar dari data latih pada setiap fold (mencegah data leakage): `StandardScaler`, `PCA(n_components=10)`, lalu klasifier.
   - SVM (kernel RBF): grid `C = [1, 10, 100]` dan `gamma = [scale, 0,01, 0,1]`
   - XGBoost (`objective=multi:softprob`, `eval_metric=mlogloss`): grid `max_depth = [3, 5]` dan `n_estimators = [100, 300]`
6. **Evaluasi:** nested cross-validation pada data latih, 3-fold di dalam (tuning dengan `GridSearchCV`) dan 5-fold di luar (estimasi performa), `scoring=accuracy`, `StratifiedKFold` dengan shuffle dan seed 42. Setelah itu model final dilatih ulang dengan `GridSearchCV` pada seluruh data latih dan diuji pada data uji. Metrik: akurasi, macro F1, precision dan recall per kelas, confusion matrix.

Jumlah data per kelas sebelum dan sesudah pembuangan outlier:

| Kelas | Sebelum | Sesudah | Dibuang |
|---|---|---|---|
| Dermason | 3.546 | 3.382 | 164 |
| Sira | 2.636 | 2.519 | 117 |
| Seker | 2.027 | 1.901 | 126 |
| Horoz | 1.928 | 1.799 | 129 |
| Cali | 1.630 | 1.565 | 65 |
| Barbunya | 1.322 | 1.248 | 74 |
| Bombay | 522 | 495 | 27 |

### Perbedaan dengan paper rujukan

Sama dengan Ardeshirifar (2024): Z-score per kelas (batas -3 sampai +3), `StandardScaler`, PCA ke 10 komponen, nested CV 3-fold dalam dan 5-fold luar.

Berbeda:

1. Jumlah komponen PCA ditetapkan 10 di notebook, sedangkan paper memilihnya lewat varians kumulatif 99,99%.
2. Grid hyperparameter.

| | Grid paper | Grid notebook ini |
|---|---|---|
| SVM | C [0,1; 1; 10], kernel [linear, rbf], gamma [scale, auto] | C [1, 10, 100], gamma [scale, 0,01, 0,1], kernel RBF saja |
| XGBoost | n_estimators [50, 100, 150], learning_rate [0,1; 0,3], colsample_bytree [0,3; 0,7; 1], max_depth [10] | max_depth [3, 5], n_estimators [100, 300] |

Hyperparameter terbaik menurut paper: SVM C=10, gamma scale, kernel RBF; XGBoost colsample_bytree 0,7, learning_rate 0,1, n_estimators 100.

## Hasil

### Baseline tanpa PCA (data uji)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0,9431 | 0,9536 |
| Random Forest | 0,9435 | 0,9517 |
| SVM (RBF) | 0,9469 | 0,9572 |

### Model utama dengan PCA 10 komponen

| Model | Best params | Nested CV acc | Test acc | Test macro F1 |
|---|---|---|---|---|
| SVM | C=10, gamma=0,1 | 0,9415 (+/- 0,0034) | 0,9489 | 0,9571 |
| XGBoost | max_depth=3, n_estimators=100 | 0,9329 (+/- 0,0033) | 0,9450 | 0,9547 |

Skor per fold nested CV (5 fold luar):

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| SVM | 0,9434 | 0,9443 | 0,9390 | 0,9448 | 0,9361 |
| XGBoost | 0,9371 | 0,9337 | 0,9283 | 0,9356 | 0,9298 |

SVM unggul di kelima fold. Itu dasar yang lebih kuat daripada selisih akurasi uji 0,0039, yang setara 10 sampel dari 2.582 (SVM benar 2.450, XGBoost benar 2.440). Kemenangan ini **belum diuji secara statistik**, jadi tulis "cenderung lebih baik".

### Metrik per kelas pada data uji

| Kelas | Support | SVM P | SVM R | SVM F1 | XGB P | XGB R | XGB F1 |
|---|---|---|---|---|---|---|---|
| Barbunya | 250 | 0,95 | 0,94 | 0,95 | 0,96 | 0,95 | 0,95 |
| Bombay | 99 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| Cali | 313 | 0,96 | 0,95 | 0,96 | 0,96 | 0,94 | 0,95 |
| Dermason | 676 | 0,94 | 0,94 | 0,94 | 0,95 | 0,92 | 0,93 |
| Horoz | 360 | 0,97 | 0,98 | 0,98 | 0,95 | 0,98 | 0,97 |
| Seker | 380 | 0,97 | 0,97 | 0,97 | 0,97 | 0,97 | 0,97 |
| Sira | 504 | 0,91 | 0,92 | 0,91 | 0,89 | 0,92 | 0,91 |

Titik terlemah XGBoost: precision Sira (0,89) dan recall Dermason (0,92), sejalan dengan 45 Dermason yang salah dikira Sira.

### Confusion matrix (baris = aktual, kolom = prediksi)

**SVM (PCA 10)**

| Aktual \ Prediksi | Barbunya | Bombay | Cali | Dermason | Horoz | Seker | Sira |
|---|---|---|---|---|---|---|---|
| Barbunya | 236 | 0 | 9 | 0 | 1 | 0 | 4 |
| Bombay | 0 | 99 | 0 | 0 | 0 | 0 | 0 |
| Cali | 9 | 0 | 297 | 0 | 5 | 0 | 2 |
| Dermason | 0 | 0 | 0 | 637 | 0 | 6 | 33 |
| Horoz | 1 | 0 | 2 | 0 | 352 | 0 | 5 |
| Seker | 1 | 0 | 0 | 8 | 0 | 367 | 4 |
| Sira | 1 | 0 | 0 | 31 | 4 | 6 | 462 |

**XGBoost (PCA 10)**

| Aktual \ Prediksi | Barbunya | Bombay | Cali | Dermason | Horoz | Seker | Sira |
|---|---|---|---|---|---|---|---|
| Barbunya | 237 | 0 | 7 | 0 | 1 | 1 | 4 |
| Bombay | 0 | 99 | 0 | 0 | 0 | 0 | 0 |
| Cali | 8 | 0 | 295 | 0 | 8 | 0 | 2 |
| Dermason | 0 | 0 | 0 | 624 | 1 | 6 | 45 |
| Horoz | 0 | 0 | 4 | 0 | 352 | 0 | 4 |
| Seker | 1 | 0 | 0 | 8 | 0 | 368 | 3 |
| Sira | 1 | 0 | 0 | 27 | 7 | 4 | 465 |

## Perbandingan dengan paper rujukan

Pembanding yang sepadan adalah **nested CV hasil sendiri** dengan angka Ardeshirifar, karena paper itu melaporkan rata-rata fold luar nested CV. Akurasi data uji sendiri tidak dibandingkan langsung dengan paper, karena paper tidak melaporkan data uji terpisah.

| Sumber | Skema evaluasi | SVM | XGBoost |
|---|---|---|---|
| Koklu & Ozkan (2020) | 10-fold CV, SVM kernel kubik, tanpa PCA | 93,13% | tidak diuji |
| Ardeshirifar (2024, arXiv) | nested CV (5-fold luar, 3-fold dalam), Z-score per kelas, PCA 10 komponen | 94,39% | 94,00% |
| Hasil sendiri | nested CV (5-fold luar, 3-fold dalam) pada data latih | 94,15% | 93,29% |
| Hasil sendiri | data uji 20% (tidak ada padanannya di paper) | 94,89% | 94,50% |

- SVM sendiri 0,24 poin di bawah paper (94,15% vs 94,39%) dan XGBoost 0,71 poin di bawah (93,29% vs 94,00%). Urutan model sama: SVM di atas XGBoost.
- Terhadap Koklu & Ozkan (93,13%), nested CV sendiri lebih tinggi sekitar 1 poin. Skema evaluasi, preprocessing, dan kernel berbeda, sehingga perbandingan ini kasar. Ardeshirifar sendiri melaporkan selisih sekitar 1 sampai 3 persen terhadap paper asli dan mengaitkannya dengan pemakaian nested CV.
- **Dugaan (belum diuji):** XGBoost sendiri hanya mencoba `max_depth` 3 dan 5 sedangkan paper memakai 10, dan hasil terbaik sendiri jatuh di nilai terkecil grid. Ini kemungkinan penyebab XGBoost sendiri lebih rendah dari paper.
- Paper memilih jumlah komponen PCA lewat varians kumulatif 99,99% (`n_components=0,9999`) yang menghasilkan 10 komponen. Di notebook ini jumlahnya langsung ditetapkan 10 dan varians yang dijelaskannya belum dihitung, jadi angka 99,99% hanya berlaku untuk paper.

## Pembahasan

### Analisis kesalahan

Total kesalahan pada data uji: 132 (SVM) dan 142 (XGBoost) dari 2.582 sampel.

- Pasangan **Dermason dan Sira** menyumbang sekitar separuh kesalahan: 64 dari 132 untuk SVM (33 Dermason menjadi Sira dan 31 Sira menjadi Dermason) dan 72 dari 142 untuk XGBoost (45 dan 27).
- Pasangan kedua adalah **Barbunya dan Cali** (SVM: 9 dan 9; XGBoost: 7 dan 8).
- **Bombay** terklasifikasi sempurna (99 dari 99) pada kedua model. Koklu & Ozkan juga melaporkan Bombay 100% oleh SVM mereka dan mencatat biji Bombay berukuran sangat besar (bobot rata-rata sekitar 1,92 gram per biji, tertinggi di antara tujuh varietas).
- Koklu & Ozkan menyebut Sira sebagai varietas dengan kinerja terendah dan Dermason dengan Sira sulit dibedakan, dengan alasan kemiripan fitur kepipihan dan kebulatan. Ini sejalan dengan hasil sendiri: F1 Sira terendah (0,91) dan kesalahan terbanyak ada di pasangan tersebut.

Akurasi per kelas SVM pada Koklu & Ozkan: Barbunya 92,36%; Bombay 100%; Cali 95,03%; Dermason 94,36%; Horoz 94,92%; Seker 94,67%; Sira 86,84%. Recall per kelas SVM hasil sendiri: 0,94; 1,00; 0,95; 0,94; 0,98; 0,97; 0,92. Skema evaluasi berbeda dan definisi metrik belum tentu identik, jadi bandingkan secara kasar.

### Efek PCA

SVM tanpa PCA (baseline, tanpa tuning) memperoleh akurasi 0,9469 dan F1 0,9572. SVM dengan PCA 10 komponen dan tuning memperoleh 0,9489 dan 0,9571. Akurasi naik 0,2 poin dan F1 praktis tidak berubah, padahal fitur dipangkas dari 16 menjadi 10.

Kesimpulan yang aman: **PCA tidak menurunkan performa dan menyederhanakan data.** Jangan tulis bahwa PCA yang meningkatkan akurasi, karena perbedaan tersebut mencakup PCA dan tuning sekaligus.

### Poin pembahasan

1. Reduksi fitur dengan PCA beralasan karena banyak fitur ukuran saling berkorelasi hampir sempurna, dan hasil tidak turun setelah fitur dipangkas.
2. SVM cenderung lebih baik daripada XGBoost pada data ini: menang di kelima fold nested CV, meski selisih akurasi uji sangat kecil.
3. Ketidakseimbangan kelas (Dermason 6,8 kali lebih banyak dari Bombay) membuat macro F1 relevan, dan kelas minoritas Bombay tetap terklasifikasi sempurna.
4. Kesalahan terkonsentrasi pada pasangan kelas tertentu (Dermason dengan Sira, Barbunya dengan Cali), sehingga perbaikan model perlu menyasar pasangan tersebut.

## Kesimpulan

1. Klasifikasi 7 varietas dry bean dari fitur morfologi dapat dilakukan dengan akurasi sekitar 94 sampai 95%.
2. SVM dengan PCA 10 komponen menjadi model terbaik (akurasi uji 0,9489; macro F1 0,9571) dan unggul atas XGBoost pada seluruh fold nested CV.
3. Hasil sejalan dengan paper rujukan dalam urutan model dan besaran akurasi.
4. Pembuangan outlier Z-score per kelas dan reduksi dimensi dengan PCA menghasilkan model yang ringkas tanpa kehilangan performa berarti.
5. Dermason dan Sira merupakan pasangan yang paling sulit dibedakan dan menjadi titik perbaikan utama.

## Keterbatasan dan saran

Keterbatasan:

- Outlier dibuang sebelum split (mengikuti paper), sehingga informasi seluruh data ikut menentukan baris yang dibuang.
- Duplikat (68 baris) tidak dibuang, sehingga sebagian kecil baris identik dapat berada di data latih dan uji sekaligus.
- Grid hyperparameter berbeda dari paper dan lebih kecil. Parameter terbaik XGBoost berada di nilai terkecil grid, dan SVM hanya memakai kernel RBF. Grid lebih luas mungkin menghasilkan hasil berbeda.
- Perbedaan SVM dan XGBoost belum diuji signifikansinya secara statistik.
- Data berasal dari satu sistem pengambilan citra, sehingga generalisasi ke kondisi lain belum teruji.

Saran lanjutan: ablation tanpa PCA dengan pipeline yang sama, uji tanpa Z-score, uji dengan dan tanpa duplikat, variasi jumlah komponen PCA, grid lebih luas, feature importance atau loading PCA, grafik skor per fold, uji signifikansi antar model, serta penambahan model lain (misalnya MLP).

## Catatan penulisan paper

- Nama kolom di file data (dan di paper arXiv) adalah `AspectRation`, sedangkan tabel variabel di halaman UCI menulis `AspectRatio`. Di paper tulis "aspect ratio" dan sebutkan nama kolom di data satu kali.
- Kelas ditulis "Dermosan" di halaman UCI dan di sebagian teks Koklu & Ozkan (yang juga memakai "Dermason"), sedangkan data berisi "DERMASON". Pakai satu ejaan secara konsisten.
- Angka paper (93,13%; 94,39%; 94,00%; 99,99% varians; 702 baris dibuang) dicek ke teks paper arXiv dan ke teks Koklu & Ozkan (salinan di Academia.edu). Halaman jurnal Elsevier belum dibuka, jadi kutip sesuai versi yang dibaca.

Saran struktur paper: (1) Abstrak, (2) Pendahuluan, (3) Metode, (4) Hasil, (5) Pembahasan, (6) Kesimpulan dan saran, (7) Daftar pustaka.

## Sumber tiap bagian

| Bagian | Sumber |
|---|---|
| Angka hasil model (baseline, nested CV, per kelas, confusion matrix), jumlah outlier, ukuran split | Output notebook sendiri (dijalankan manual di Jupyter lokal; tangkapan layar di `DryBeanOutput/`) |
| Statistik dataset (13.611 baris, 17 kolom, 68 duplikat, korelasi, statistik deskriptif, distribusi kelas) | Output notebook sendiri |
| Deskripsi dataset (kamera resolusi tinggi, 12 dimensi dan 4 bentuk, lisensi CC BY 4.0, ejaan kelas) | Halaman UCI Dry Bean dan Koklu & Ozkan (2020) |
| Metode rujukan (Z-score per kelas, PCA, nested CV, grid paper, hyperparameter terbaik paper, 94,39%, 94,00%, 99,99% varians) | Ardeshirifar (2024), arXiv 2408.01244 |
| 93,13%, 10-fold CV, kernel kubik, akurasi per kelas SVM, Sira sulit dibedakan, Bombay 100%, bobot biji | Koklu & Ozkan (2020) |
| Interpretasi, perbandingan, dugaan penyebab selisih, draf kesimpulan | Analisis dengan bantuan AI atas hasil di atas, bukan klaim dari paper |

## Pembagian tugas (2 orang)

Ganti `[Nama Anggota 1]` dan `[Nama Anggota 2]` dengan nama asli. Seluruh bagian praktik (menjalankan kode) dipegang **satu orang saja**, yaitu Anggota 1. Anggota 2 tidak menjalankan kode dan fokus pada penyusunan jurnal dan presentasi.

| Peran | Tugas |
|---|---|
| **Muhammad Ikhsan Azis - 251572010014** (praktik) | Menjalankan seluruh kode di notebook secara manual di komputer lokal dengan Jupyter; mengambil tangkapan layar sebagai bukti; mencatat versi library dan spesifikasi laptop; membuat repo dan push ke GitHub; memasukkan dataset (database) ke repo; mengambil kesimpulan dari hasil yang keluar; menyerahkan angka hasil ke Anggota 2 |
| **Muhammad Ihsan Adz-Dzikra - 251552010007** (laporan) | Menyusun jurnal/paper (abstrak, pendahuluan, metode, hasil, pembahasan, kesimpulan, daftar pustaka APA) dan membuat PPT presentasi, memakai angka dan kesimpulan dari Anggota 1 serta bahan di README ini |

Alur kerja:

1. Anggota 1 menjalankan notebook sampai selesai, lalu memastikan angka di README cocok dengan output notebook.
2. Anggota 1 push hasilnya ke GitHub dan mengirim tautan repo, angka hasil, dan kesimpulan ke Anggota 2.
3. Anggota 2 menyusun jurnal dan PPT dari bahan tersebut, menulis ulang teks yang berasal dari bantuan AI dengan kata sendiri.
4. Anggota 1 memeriksa jurnal dan PPT agar semua angka sesuai output notebook; Anggota 2 memeriksa README agar sesuai dengan jurnal.

Catatan: karena yang menjalankan kode hanya Anggota 1, Anggota 2 perlu memahami alur metode (outlier Z-score per kelas, pipeline scaler, PCA dan klasifier, nested CV) dari bagian Metode di atas agar bisa menjelaskannya saat presentasi.

## Struktur repo

```
dry-bean-classification/
  DryBean_Classification.ipynb      notebook utama (sudah dijalankan, output tampil)
  DryBeanDataset/
    Dry_Bean_Dataset.xlsx           data dari UCI
  DryBeanOutput/                    bukti hasil menjalankan notebook di Jupyter lokal
    Dokumentasi Kode Dry Bean/      16 tangkapan layar dokumentasi kode
    Screenshot 2026-12-08 ....png   8 tangkapan layar output (tanggal 8 Desember 2026)
  requirements.txt
  README.md
```

## Cara menjalankan

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Buka `DryBean_Classification.ipynb` lalu jalankan semua cell secara manual di komputer lokal. Bagian nested CV memakan waktu beberapa menit.

##LINK

Journal terkait Ozkan : https://www.sciencedirect.com/science/article/abs/pii/S0168169919311573?via%3Dihub
Link download Data Set : https://archive.ics.uci.edu/dataset/602/dry+bean
Salinan Jurnal Kokla & Ozkan : https://id.scribd.com/document/519892237/10-1016-j-compag-2020-105507
