# UJIAN AKHIR SEMESTER (UAS) – MACHINE LEARNING

## 1. Identitas Mahasiswa

- Nama: Kawindra Tegar Sastra Carlolintar
- NIM: 241011400554
- Kelas: Reg B
- Mata Kuliah: Machine Learning
- Random State: 54

## 2. Deskripsi Proyek

Proyek UAS ini menerapkan tiga pendekatan pembelajaran mesin: K-Means Clustering, Principal Component Analysis (PCA) yang dikombinasikan dengan K-Means, dan Reinforcement Learning menggunakan Q-Learning. Pengerjaan mencakup pemuatan dan pemeriksaan dataset, scaling, pemilihan parameter, pelatihan model, evaluasi, visualisasi, profiling cluster, prediksi data baru, serta eksperimen parameter.

Seluruh proses dan output pengujian terdapat pada `tugas_UAS.ipynb`. Angka dan tabel pada README ini dirangkum dari output notebook yang disertakan dalam arsip proyek.

## 3. Dataset

| Dataset               | Ukuran             | Penggunaan                                     |
| :--- | :--- | :--- |
| `Kopi_Data.csv`       | 120 baris, 2 fitur | Segmentasi pelanggan kedai kopi dengan K-Means |
| `Smartphone_Data.csv` | 120 baris, 7 fitur | PCA dan K-Means untuk segmentasi smartphone    |
| `Maze_Map.csv`        | 7 × 9 sel          | Lingkungan labirin untuk Q-Learning            |

### Ringkasan data kopi

| Statistik       | Kunjungan | Belanja |
| :--- | ---: | ---: |
| Jumlah data     |       120 |     120 |
| Rata-rata       |    13.125 |  63.925 |
| Standar deviasi |     7.023 |  35.248 |
| Minimum         |         2 |      15 |
| Median          |        12 |      56 |
| Maksimum        |        30 |     145 |

### Ringkasan data smartphone

Dataset memiliki 120 baris dan 7 fitur: Harga, RAM, Storage, Kamera, Baterai, Berat, dan Layar.

| Statistik |  Harga |    RAM |  Storage | Kamera |   Baterai |    Berat |  Layar |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| Rata-rata | 7.1525 | 9.9417 | 255.7333 | —      | 5259.5833 | 203.3833 | 6.5965 |
| Minimum   |   1.00 |      2 |       32 | —      |      3950 |      161 |   6.01 |
| Maksimum  |  21.20 |     16 |      512 | —      |      6850 |      254 |   7.06 |

Catatan: tanda “—” berarti nilai statistik Kamera tidak dicantumkan pada ringkasan README ini; data lengkapnya tetap tersedia pada CSV dan output notebook.

## 4. Bagian A – K-Means Clustering pada Data Kopi

K-Means digunakan untuk mengelompokkan pelanggan berdasarkan dua fitur, yaitu jumlah kunjungan dan nilai belanja. Data distandardisasi sebelum proses clustering.

### Pemilihan jumlah cluster

Pengujian silhouette untuk K = 2 sampai K = 8 menghasilkan:

| Jumlah cluster (K) | Silhouette Score |
| ---: | ---: |
|                  2 |            0.517 |
|                  3 |            0.589 |
|                  4 |            0.633 |
|                  5 |            0.563 |
|                  6 |            0.495 |
|                  7 |            0.516 |
|                  8 |            0.438 |

K terbaik berdasarkan silhouette adalah **4**. Inertia untuk K = 1 sampai K = 8 berturut-turut adalah 240.000, 111.964, 50.162, 23.691, 18.727, 16.693, 13.309, dan 11.834.

### Sensitivitas inisialisasi centroid

Dengan K = 4, pengujian random state 54–63 menghasilkan:

| Random State | Inertia | Iterasi |
| ---: | ---: | ---: |
|           54 |  23.691 |       5 |
|           55 |  45.792 |      15 |
|           56 | 105.248 |       4 |
|           57 |  23.691 |       5 |
|           58 |  23.691 |      11 |
|           59 |  23.691 |       9 |
|           60 |  23.691 |      12 |
|           61 |  23.691 |       6 |
|           62 |  23.691 |       4 |
|           63 |  45.792 |      10 |

Inertia terendah adalah 23.691 dan tertinggi 105.248. Hasil ini memperlihatkan bahwa pemilihan centroid awal dapat memengaruhi hasil akhir K-Means.

### Profil hasil cluster pelanggan

| Cluster | Rata-rata kunjungan | Rata-rata belanja | Jumlah pelanggan | Nama segmen                        |
| ---: | ---: | ---: | ---: | :--- |
|       0 |               10.33 |            121.79 |               24 | Pelanggan sesekali bernilai tinggi |
|       1 |                4.47 |             47.37 |               30 | Pelanggan perlu aktivasi           |
|       2 |               21.80 |             27.91 |               35 | Pelanggan aktif hemat              |
|       3 |               13.87 |             75.81 |               31 | Pelanggan aktif bernilai tinggi    |

Program promosi yang disarankan oleh hasil profiling notebook:
- Cluster 0: voucher pembelian berikutnya.
- Cluster 1: promo kunjungan pertama atau reaktivasi.
- Cluster 2: paket kunjungan hemat.
- Cluster 3: program loyalitas dan bundling premium.

### Prediksi pelanggan baru

| Pelanggan | Kunjungan | Belanja | Cluster | Nama cluster                       |
| :--- | ---: | ---: | ---: | :--- |
| P1        |        25 |      30 |       2 | Pelanggan aktif hemat              |
| P2        |         3 |      50 |       1 | Pelanggan perlu aktivasi           |
| P3        |        11 |     125 |       0 | Pelanggan sesekali bernilai tinggi |
| P4        |        15 |      72 |       3 | Pelanggan aktif bernilai tinggi    |
| P5        |         8 |      95 |       0 | Pelanggan sesekali bernilai tinggi |

Pelanggan yang paling meragukan adalah **P5**, karena selisih dua jarak centroid terdekat sebesar 0.1689.

**Hasil akhir Bagian A:** K = 4, inertia model akhir = 23.6910, dan Silhouette Score = **0.6325**.

## 5. Bagian B – PCA dan K-Means pada Data Smartphone

PCA diterapkan setelah standardisasi untuk mengurangi dimensi tujuh fitur smartphone menjadi komponen utama.

### Explained variance PCA

| Komponen | Explained Variance Ratio | Kumulatif |
| :--- | ---: | ---: |
| PC1      |                   0.4452 |    0.4452 |
| PC2      |                   0.3443 |    0.7895 |
| PC3      |                   0.0686 |    0.8581 |
| PC4      |                   0.0543 |    0.9124 |
| PC5      |                   0.0460 |    0.9584 |
| PC6      |                   0.0228 |    0.9812 |
| PC7      |                   0.0188 |    1.0000 |

Dua komponen menjelaskan sekitar **78.95%** variasi data. Tiga komponen diperlukan untuk melewati ambang 80%, dengan kumulatif sekitar **85.81%**.

### Reduksi dimensi dan loading

Jumlah dimensi berubah dari 7 fitur menjadi 2 komponen pada visualisasi PCA dua dimensi.

| Fitur   | Loading PC1 | Loading PC2 |
| :--- | ---: | ---: |
| Harga   |      0.5018 |      0.0558 |
| RAM     |      0.4941 |      0.2421 |
| Storage |      0.4566 |      0.2233 |
| Kamera  |      0.4428 |     -0.1757 |
| Baterai |     -0.2287 |      0.5321 |
| Berat   |      0.0786 |      0.5895 |
| Layar   |     -0.2025 |      0.4763 |

Pada PC1, kontribusi loading terbesar berasal dari Harga, RAM, Storage, dan Kamera. Pada PC2, kontribusi yang menonjol berasal dari Berat, Baterai, dan Layar.

### Hasil K-Means pada ruang PCA

- Jumlah cluster terpilih: **K = 4**
- Inertia: **57.9624**
- Silhouette Score: **0.7101**

Tabel silang cluster PCA terhadap cluster hasil pengelompokan tujuh fitur (setelah label yang bersesuaian ditampilkan) adalah:

| Cluster PCA | Cluster 0 | Cluster 1 | Cluster 2 | Cluster 3 |
| ---: | ---: | ---: | ---: | ---: |
|           0 |         2 |        30 |         0 |         0 |
|           1 |         0 |         0 |        30 |         0 |
|           2 |        28 |         0 |         0 |         0 |
|           3 |         0 |         0 |         0 |        30 |

Setelah penyelarasan label cluster, terdapat **2 smartphone** yang berbeda penempatan cluster dibandingkan hasil clustering menggunakan tujuh fitur.

### Profil cluster smartphone

Nilai berikut merupakan rata-rata fitur asli pada setiap cluster.

| Cluster | Harga |   RAM | Storage | Kamera | Baterai |  Berat | Layar | Jumlah |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|       0 |  5.06 |  8.38 |  228.00 |  85.12 | 4657.81 | 178.09 |  6.45 |     32 |
|       1 |  7.92 | 14.13 |  384.00 |  56.53 | 6228.33 | 233.97 |  6.79 |     30 |
|       2 | 14.71 | 14.43 |  374.86 | 130.36 | 4521.43 | 203.36 |  6.46 |     28 |
|       3 |  1.56 |  3.23 |   45.87 |  10.50 | 5621.67 | 199.80 |  6.69 |     30 |

Nama segmen deskriptif yang dihasilkan notebook:
- Cluster 0: Segmen ekonomis.
- Cluster 1: Segmen premium/performa tinggi.
- Cluster 2: Segmen premium/performa tinggi.
- Cluster 3: Segmen ekonomis.

### Prediksi smartphone baru

| Smartphone | Harga | RAM | Storage | Kamera | Baterai | Berat | Layar | Cluster |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H1         |   1.7 |   3 |      64 |     13 |    5500 |   190 |   6.7 |       3 |
| H2         |    14 |  12 |     512 |    200 |    4600 |   210 |   6.6 |       2 |
| H3         |     9 |  16 |     256 |     50 |    6500 |   220 |   6.8 |       1 |
| H4         |     5 |   8 |     256 |    108 |    4800 |   180 |   6.4 |       0 |

Nama segmen prediksi:
- H1: Segmen ekonomis.
- H2: Segmen premium/performa tinggi.
- H3: Segmen premium/performa tinggi.
- H4: Segmen ekonomis.

## 6. Bagian C – Q-Learning pada Maze

Q-Learning digunakan untuk melatih agen mencari jalan dari titik awal S menuju tujuan G. Peta labirin memiliki ukuran **7 × 9** dengan komposisi sel:

| Jenis sel        | Jumlah |
| :--- | ---: |
| Jalur kosong (.) |     39 |
| W                |     17 |
| H                |      4 |
| S                |      1 |
| M                |      1 |
| G                |      1 |

### Perbandingan jalur terpendek

| Jenis jalur        | Jumlah langkah | Total reward |
| :--- | ---: | ---: |
| Melalui lumpur     |              8 |            4 |
| Menghindari lumpur |             10 |           11 |

Jalur melalui lumpur lebih pendek, tetapi reward totalnya lebih rendah karena penalti lumpur. Pada pengujian aksi turun dari sel tepat di atas lumpur, agen berpindah ke posisi lumpur, menerima reward -10, dan episode belum berakhir.

### Parameter utama Q-Learning

| Parameter                    | Nilai |
| :--- | ---: |
| Alpha                        |   0.1 |
| Gamma                        |   0.9 |
| Epsilon awal                 |   1.0 |
| Epsilon decay                |  0.99 |
| Epsilon minimum              |  0.05 |
| Episode                      |   500 |
| Maksimum langkah per episode |   100 |
| Random state                 |    54 |

### Hasil random agent

| Hasil akhir episode | Jumlah |
| :--- | ---: |
| Goal                |     52 |
| Hole                |    931 |
| Time out            |     17 |

Rata-rata langkah random agent adalah 30.671 dan rata-rata total reward adalah -56.223.

### Hasil training Q-Learning

| Indikator                                       | Hasil       |
| :--- | :--- |
| Rata-rata reward 50 episode pertama             | -50.40      |
| Rata-rata reward 50 episode terakhir            | 9.24        |
| Awal jendela 50 episode dengan minimal 90% goal | Episode 133 |

Hasil per blok 50 episode:

| Blok episode | Goal | Hole | Time out |
| ---: | ---: | ---: | ---: |
|            1 |    3 |   46 |        1 |
|            2 |   18 |   30 |        2 |
|            3 |   37 |   13 |        0 |
|            4 |   46 |    4 |        0 |
|            5 |   43 |    7 |        0 |
|            6 |   49 |    1 |        0 |
|            7 |   50 |    0 |        0 |
|            8 |   50 |    0 |        0 |
|            9 |   47 |    3 |        0 |
|           10 |   49 |    1 |        0 |

Hasil tersebut memperlihatkan peningkatan keberhasilan mencapai tujuan dibandingkan pada awal training.

### Policy dan jalur yang dipelajari

Policy memilih aksi dengan nilai Q tertinggi pada setiap keadaan. Pada posisi awal, nilai Q untuk urutan aksi [up, right, down, left] adalah [-1.194, -4.759, 1.623, -2.663], sehingga aksi terbaik adalah turun.

Jalur policy yang diperoleh:
`(0,0) → (1,0) → (2,0) → (2,1) → (2,2) → (3,2) → (4,2) → (4,1) → (4,0) → (5,0) → (6,0)`

Hasil policy:
- Langkah: 10
- Reward: 11
- Outcome: goal
- Melewati lumpur: tidak

### Eksperimen reward lumpur

| Reward lumpur | Langkah | Melewati lumpur | Total reward | Outcome |
| ---: | ---: | :--- | ---: | :--- |
|            -1 |       8 | Ya              |           13 | goal    |
|            -2 |       8 | Ya              |           12 | goal    |
|            -5 |      10 | Tidak           |           11 | goal    |
|           -10 |      10 | Tidak           |           11 | goal    |

Reward jalur melalui lumpur berdasarkan nilai reward lumpur adalah 13, 12, 9, dan 4. Reward jalur tanpa lumpur adalah 11. Pada nilai penalti -1 dan -2, jalur lumpur memberikan reward lebih tinggi; pada -5 dan -10, jalur tanpa lumpur menjadi pilihan yang lebih baik.

### Eksperimen random state

| Random State | Langkah | Melewati lumpur | Reward | Outcome |
| ---: | ---: | :--- | ---: | :--- |
|           54 |      10 | Tidak           |     11 | goal    |
|           55 |      10 | Tidak           |     11 | goal    |
|           56 |       8 | Ya              |     11 | goal    |
|           57 |      10 | Tidak           |     11 | goal    |
|           58 |      10 | Tidak           |     11 | goal    |

### Eksperimen hyperparameter

| Eksperimen    | Nilai | Rata-rata reward 50 akhir | Jatuh lubang | Langkah policy | Reward policy | Outcome  |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Alpha         | 0.010 |                    -14.68 |          206 |            100 |          -100 | time out |
| Alpha         | 0.100 |                      9.24 |          105 |             10 |            11 | goal     |
| Alpha         | 0.500 |                      8.00 |           74 |             10 |            11 | goal     |
| Epsilon decay | 0.900 |                      8.68 |           43 |             10 |            11 | goal     |
| Epsilon decay | 0.990 |                      9.24 |          105 |             10 |            11 | goal     |
| Epsilon decay | 0.999 |                    -18.96 |          343 |             10 |            11 | goal     |

Dalam eksperimen ini, alpha 0.01 belum menghasilkan policy yang mencapai tujuan dalam batas 100 langkah. Alpha 0.1 dan 0.5 menghasilkan policy yang mencapai goal dalam 10 langkah. Seluruh variasi epsilon decay menghasilkan policy akhir yang mencapai goal, tetapi performa selama training berbeda.

## 7. Bagian D – Pemahaman Konsep

Bagian D berisi jawaban konseptual mengenai materi Machine Learning sesuai pertanyaan pada notebook. Jawaban lengkap terdapat pada bagian D di `tugas_UAS.ipynb`.

## 8. Bonus – Perbandingan dengan Scikit-Learn

Implementasi manual dibandingkan dengan library Scikit-Learn pada dataset yang sama.

### Perbandingan Bagian A

| Metrik           | Implementasi sendiri |  Scikit-Learn |
| :--- | ---: | ---: |
| Inertia          |        23.6910073444 | 23.6910073444 |
| Silhouette Score |         0.6325173732 |  0.6325173732 |

Hasil inertia dan silhouette pada Bagian A hampir identik.

### Perbandingan Bagian B

| Metrik                 | Implementasi sendiri | Scikit-Learn |
| :--- | ---: | ---: |
| Inertia PCA K-Means    |            57.962429 |    57.985300 |
| Silhouette PCA K-Means |             0.710144 |     0.709143 |

Explained variance ratio PCA pada implementasi sendiri dan Scikit-Learn sama hingga angka yang ditampilkan:

| Komponen | Implementasi sendiri | Scikit-Learn |
| :--- | ---: | ---: |
| PC1      |              0.44521 |      0.44521 |
| PC2      |              0.34427 |      0.34427 |
| PC3      |              0.06861 |      0.06861 |
| PC4      |              0.05431 |      0.05431 |
| PC5      |              0.04601 |      0.04601 |
| PC6      |              0.02283 |      0.02283 |
| PC7      |              0.01877 |      0.01877 |

Perbedaan kecil pada inertia dan silhouette Bagian B dapat terjadi karena proses inisialisasi dan implementasi algoritma. Secara umum, hasil kedua pendekatan menunjukkan pola yang sangat berdekatan.

## 9. Teknologi dan Library

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn

## 10. Struktur File Proyek

- `tugas_UAS.ipynb` – notebook utama berisi kode, proses, visualisasi, dan output pengerjaan.
- `Kopi_Data.csv` – dataset pelanggan kopi.
- `Smartphone_Data.csv` – dataset smartphone.
- `Maze_Map.csv` – dataset labirin.
- `README.md` – dokumentasi dan ringkasan hasil.
- `requirements.txt` – daftar dependensi Python.

## 11. Kesimpulan

Berdasarkan hasil pengerjaan, K-Means pada dataset kopi menghasilkan empat cluster dengan Silhouette Score 0.6325. Profiling cluster memperlihatkan empat kelompok pelanggan dengan karakteristik kunjungan dan belanja yang berbeda.

Pada dataset smartphone, PCA mereduksi tujuh fitur menjadi dua komponen untuk visualisasi dengan explained variance 78.95%. Tiga komponen mampu menjelaskan sekitar 85.81% variasi data. K-Means pada ruang PCA menghasilkan empat cluster dengan Silhouette Score 0.7101.

Pada eksperimen Q-Learning, agen berhasil mempelajari policy yang mencapai tujuan dalam 10 langkah tanpa melewati lumpur, dengan reward 11. Rata-rata reward 50 episode terakhir meningkat menjadi 9.24 dibandingkan -50.40 pada 50 episode pertama. Eksperimen parameter juga menunjukkan bahwa perubahan alpha, epsilon decay, dan reward lumpur memengaruhi proses pembelajaran serta jalur yang dipilih.

Perbandingan dengan Scikit-Learn menunjukkan bahwa hasil implementasi manual dan library memberikan hasil yang sangat berdekatan pada pengujian yang dilakukan.

## 12. Penutup

README ini merangkum hasil pengolahan dan evaluasi dari notebook UAS. Rincian kode, tabel tambahan, dan visualisasi dapat dilihat langsung pada `tugas_UAS.ipynb`.

