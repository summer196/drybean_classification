# Klasifikasi Dry Bean dengan SVM dan XGBoost

Tugas UTS Machine Learning (Supervised Learning). Model dibuat berdasarkan metode pada paper rujukan, menggunakan Jupyter Notebook.

## Dataset

- Sumber: UCI Machine Learning Repository, Dry Bean Dataset (id 602), lisensi CC BY 4.0
- 13.611 baris, 16 fitur numerik (12 dimensi dan 4 bentuk) ditambah 1 kolom target `Class`
- 7 kelas: Seker, Barbunya, Bombay, Cali, Dermason, Horoz, Sira
- Tidak ada missing value, terdapat 68 baris duplikat
- Link: https://archive.ics.uci.edu/dataset/602/dry+bean

## Paper rujukan

- Ardeshirifar, R. (2024). Automated classification of dry bean varieties using XGBoost and SVM models. arXiv:2408.01244. Metode pada notebook ini mengacu pada paper ini.
- Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture, 174*, 105507. https://doi.org/10.1016/j.compag.2020.105507 (paper asal dataset)

## Metode

1. EDA: struktur data, missing value, duplikat, distribusi kelas, korelasi antar fitur.
2. Pembuangan outlier dengan Z-score yang dihitung per kelas (batas -3 sampai +3). Hasilnya 702 baris dibuang, tersisa 12.909 baris, sama dengan paper.
3. Label encoding pada target, lalu split 80% latih dan 20% uji dengan `stratify` (10.327 latih, 2.582 uji).
4. Baseline tanpa PCA: Logistic Regression, Random Forest, SVM.
5. Model utama mengikuti paper: `StandardScaler`, PCA 10 komponen, lalu SVM (RBF) atau XGBoost, semuanya dalam satu `Pipeline` agar tidak terjadi data leakage.
6. Tuning dengan `GridSearchCV` (3-fold) di dalam nested cross-validation (5-fold luar) pada data latih, lalu evaluasi akhir pada data uji.

## Hasil

Baseline tanpa PCA (data uji):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0,9431 | 0,9536 |
| Random Forest | 0,9435 | 0,9517 |
| SVM (RBF) | 0,9469 | 0,9572 |

Model utama dengan PCA 10 komponen:

| Model | Best params | Nested CV acc | Test acc | Test macro F1 | Akurasi di paper |
|---|---|---|---|---|---|
| SVM | C=10, gamma=0,1 | 0,9415 (+/- 0,0034) | 0,9489 | 0,9571 | 0,9439 |
| XGBoost | max_depth=3, n_estimators=100 | 0,9329 (+/- 0,0033) | 0,9450 | 0,9547 | 0,9400 |

## Pembahasan

- SVM mengungguli XGBoost pada kelima fold nested CV, urutan yang sama dengan paper. Selisih akurasi pada data uji (0,9489 vs 0,9450) hanya sekitar 10 sampel dari 2.582, jadi bukti yang lebih kuat ada pada nested CV.
- Akurasi data uji kedua model sedikit di atas angka paper, sedangkan nested CV sedikit di bawahnya. Selisih sekecil ini dapat disebabkan perbedaan pembagian data, random seed, dan grid hyperparameter, sehingga tidak disimpulkan bahwa hasil ini lebih baik dari paper.
- Performa tidak menurun setelah fitur direduksi dari 16 menjadi 10 komponen PCA. Reduksi ini beralasan karena banyak fitur ukuran saling berkorelasi sangat tinggi (misalnya Area, Perimeter, ConvexArea, EquivDiameter, korelasi 0,97 sampai 1,00). Perbedaan dengan baseline mencakup PCA sekaligus tuning, sehingga peningkatan tidak dapat dikaitkan hanya pada PCA.
- Kelas Bombay terklasifikasi sempurna. Kesalahan terbanyak terjadi antara Dermason dan Sira (Dermason salah menjadi Sira: 33 untuk SVM dan 45 untuk XGBoost; Sira salah menjadi Dermason: 31 dan 27), dengan F1 Sira sekitar 0,91 pada kedua model.

## Keterbatasan

- Parameter terbaik XGBoost berada di nilai terkecil grid, sehingga grid yang lebih luas mungkin menghasilkan hasil yang berbeda.
- Pembuangan outlier dilakukan pada seluruh data sebelum split, mengikuti paper. Duplikat tidak dibuang sehingga sebagian kecil baris identik dapat berada di data latih dan uji sekaligus.
- Dataset berasal dari satu sistem pengambilan citra, sehingga generalisasi ke kondisi lain belum teruji.

## Struktur repo

```
dry-bean-classification/
  DryBean_Classification.ipynb   notebook utama (sudah dijalankan, output tampil)
  DryBeanDataset/
    Dry_Bean_Dataset.xlsx        data dari UCI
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

Buka `DryBean_Classification.ipynb` lalu jalankan semua cell. Bagian nested CV memakan waktu beberapa menit.
