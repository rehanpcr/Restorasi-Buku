# Restorasi Buku

Aplikasi Gradio untuk memperbaiki kualitas visual hasil pindai buku lama menggunakan generator RRDB. Pengguna dapat memilih bobot hasil pelatihan L1 atau GAN, membandingkan gambar sebelum dan sesudah, serta menilai hasilnya dengan PIQE dan DeQA-Doc.

## Fitur

- Menerima gambar seperti PNG dan JPG/JPEG serta PDF multi-halaman.
- Mendukung pemilihan halaman PDF, misalnya `1, 3-5`. Kolom kosong memproses semua halaman.
- Menampilkan slider perbandingan untuk tiap halaman dan ringkasan skor sebelum dan sesudah.
- Mengekspor PDF dan ZIP berisi halaman hasil restorasi dalam format PNG.
- Menjalankan restorasi dan penilaian lokal setelah dependensi dan bobot model disiapkan.

## Mulai cepat

Dari direktori yang berisi `app.py`, gunakan lingkungan Python yang sudah disiapkan.

```bash
python app.py
```

Buka **http://127.0.0.1:7862**. Unggah file, pilih L1 atau GAN, lalu klik **Restorasi dan nilai kualitas**. Buka tab **Perbandingan** atau **Penilaian kualitas** untuk melihat hasil. Tekan **Ctrl+C** di terminal untuk menghentikan server.

## Dokumentasi

| Dokumen | Isi |
| --- | --- |
| [Instalasi dan penggunaan](docs/INSTALASI.md) | Dependensi, model lokal, penyiapan DeQA-Doc, dan penggunaan offline |
| [Arsitektur](docs/ARSITEKTUR.md) | Alur aplikasi, tugas tiap modul, dan peran RRDB, L1, serta GAN |
| [Pelatihan dan evaluasi](docs/PELATIHAN_DAN_EVALUASI.md) | Cara menyiapkan data, melatih ulang, dan membaca hasil uji |
| [Laporan pengujian PDF](Laporan_Pengujian_Restorasi_Buku.pdf) | Contoh pengujian restorasi dan penilaian pada gambar serta PDF |

## Kredit

Penilaian kualitas menggunakan [IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) dan [DeQA-Doc](https://github.com/Junjie-Gao19/DeQA-Doc), dengan [checkpoint Overall dari ModelScope](https://www.modelscope.cn/models/zhalala/DeQA-Doc).
