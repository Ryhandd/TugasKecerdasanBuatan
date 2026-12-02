# SPK Maverick Kost

Sistem Pendukung Keputusan untuk mitra **Maverick Kost** (dekat Politeknik Negeri Manado).

| Modul | Algoritma | Kegunaan |
|---|---|---|
| Seleksi Calon Penghuni | SAW (Simple Additive Weighting) | Merangking calon penghuni saat peminat lebih banyak dari kamar kosong |
| Prediksi Pembayaran | Naive Bayes (kategorikal, Laplace smoothing) | Memprediksi penghuni cenderung **Tepat Waktu** / **Terlambat** bayar |
| Pohon Keputusan | C4.5 (entropy, gain, split info, gain ratio) | Membangun pohon keputusan dan aturan IF-THEN status pembayaran, lalu dibandingkan akurasinya dengan Naive Bayes |

Data yang dipakai adalah data dummy yang mendekati kondisi nyata di mitra (`data/`).

## Kriteria SAW

| Kode | Kriteria | Jenis | Bobot |
|---|---|---|---|
| C1 | Kemampuan Bayar (juta/bln) | Benefit | 30% |
| C2 | Rencana Lama Sewa (bulan) | Benefit | 25% |
| C3 | Skor Riwayat Sewa (1-5) | Benefit | 20% |
| C4 | Jumlah Penghuni Kamar | Cost | 10% |
| C5 | Kelengkapan Dokumen (1-5) | Benefit | 15% |

## Atribut Naive Bayes dan C4.5

Status, Sumber Dana, Tipe Kamar, Lama Tinggal, Asal Daerah → label **Status Pembayaran**.

Pada C4.5, atribut dipilih berdasarkan **Gain Ratio** (bisa diganti ke **Gain** di menu Pengaturan pohon). Kedalaman maksimum dan minimal data untuk dipecah juga bisa diatur.

## Cara Menjalankan

1. Install Python 3.9 atau lebih baru.
2. Buka terminal di folder `maverick_kost`, lalu install library:
   ```
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```
   streamlit run app.py
   ```
4. Browser akan terbuka di `http://localhost:8501`.

## Cara Memakai

- **Beranda**: latar belakang masalah di mitra.
- **Seleksi Calon Penghuni (SAW)**: atur bobot dan jenis kriteria, lihat matriks keputusan, normalisasi, matriks terbobot, dan hasil ranking. Isi jumlah kamar kosong untuk menentukan siapa yang diterima.
- **Prediksi Pembayaran (Naive Bayes)**:
  - *Prediksi Penghuni Baru*: pilih atribut lalu klik **Prediksi**; langkah perhitungan ditampilkan.
  - *Model*: tabel prior dan likelihood.
  - *Evaluasi Akurasi*: akurasi dan confusion matrix dari pembagian data latih/uji.
- **Pohon Keputusan (C4.5)**: lihat pohon dan aturan IF-THEN, tabel perhitungan entropy/gain/gain ratio setiap node, prediksi penghuni baru beserta jalur keputusannya, serta evaluasi dan perbandingan akurasi dengan Naive Bayes.
- **Kelola Data**: tambah, ubah, atau hapus data, lalu unduh CSV.

## Deploy Online (opsional, untuk link software di laporan)

1. Upload folder ini ke repository GitHub.
2. Buka https://share.streamlit.io, login dengan GitHub, pilih repository, file utama `app.py`.
3. Klik **Deploy**; link aplikasi bisa dimasukkan ke laporan.

## Struktur File

```
maverick_kost/
├── app.py                   # aplikasi utama
├── requirements.txt
├── generate_data_dummy.py   # pembuat data dummy
└── data/
    ├── data_calon_penghuni.csv
    └── data_penghuni.csv
```
