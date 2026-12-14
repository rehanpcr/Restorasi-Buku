# Instalasi dan penggunaan

Jalankan perintah dari direktori yang berisi `app.py`. Langkah penyiapan paket dan bobot memerlukan internet. Setelah semua aset tersedia, pemrosesan bisa dilakukan secara lokal.

## Aplikasi dan PIQE

Siapkan Python dengan PyTorch dan torchvision yang kompatibel. Untuk GPU, sesuaikan build keduanya dengan lingkungan CUDA. Restorasi juga memiliki fallback CPU.

```bash
python -m pip install gradio==6.32.0 numpy pillow pymupdf scikit-image pyiqa==0.1.17
```

Siapkan minimal satu checkpoint generator di `checkpoints/`. File `G_psnr.pth` menampilkan pilihan **L1** dan `G_gan.pth` menampilkan pilihan **GAN**. Simpan keduanya jika ingin membandingkan hasil.

## DeQA-Doc Overall

Proyek menjalankan DeQA-Doc dalam proses Python terpisah agar dependensi lama model tidak bertabrakan dengan aplikasi Gradio. Konfigurasi yang berhasil diuji memakai Linux, GPU NVIDIA CUDA, dan inferensi 4-bit. Runtime DeQA-Doc pengujian menggunakan Python 3.10, PyTorch 2.2.2+cu118, Transformers 4.36.1, Tokenizers 0.15.0, Accelerate 0.28.0, dan bitsandbytes 0.44.1.

1. Siapkan kode resmi [DeQA-Doc](https://github.com/Junjie-Gao19/DeQA-Doc) di `models/DeQA-Doc/`. Aplikasi memakai subdirektori `DeQA-Score/`, termasuk `preprocessor/` dan `src/evaluate/iqa_eval.py`.
2. Ikuti petunjuk instalasi upstream di lingkungan Python terpisah. Pastikan runtime dapat menjalankan `src/evaluate/iqa_eval.py --help` dan mendeteksi CUDA. Lokasi Python bawaan adalah `models/deqa-env/bin/python`.
3. Unduh checkpoint resmi. Skrip berikut memakai `curl`, melanjutkan unduhan parsial, dan memeriksa ukuran serta SHA-256. Siapkan ruang sekitar 16 GB untuk bobot.

```bash
python download_deqa.py
```

Jika aset disimpan di lokasi lain, atur variabel lingkungan berikut sebelum memulai aplikasi.

| Variabel | Nilai bawaan relatif terhadap proyek |
| --- | --- |
| `DEQA_SOURCE` | `models/DeQA-Doc/DeQA-Score` |
| `DEQA_PYTHON` | `models/deqa-env/bin/python` |
| `DEQA_MODEL` | `models/deqa_0618_overall_norm_pair_1024` |
| `DEQA_DEVICE` | `cuda:0` |

## Menjalankan aplikasi

```bash
python app.py
```

Buka **http://127.0.0.1:7862**. Mulai dengan satu gambar atau pilih beberapa halaman PDF. Gunakan skala 1× untuk mempertahankan dimensi piksel hasil render. Skala 2× atau 3× memperbesar lebar dan tinggi sebelum restorasi. DPI hanya mengatur render PDF. Menaikkan skala atau DPI menambah kebutuhan waktu dan memori.

Jika skor DeQA-Doc kosong, baca status di tab **Penilaian kualitas** dan log terminal. Periksa bahwa indeks bobot dan semua shard tersedia serta Python DeQA-Doc dapat mengakses CUDA. Aplikasi masih dapat menampilkan hasil restorasi dan PIQE jika hanya DeQA-Doc yang gagal.

## Menyiapkan isi GitHub

Sertakan kode, dokumentasi, dan contoh evaluasi yang boleh dibagikan. Untuk aset besar seperti bobot DeQA-Doc, sediakan langkah unduhan atau tautan resmi. Direktori virtual environment, cache Python, berkas unduhan parsial, dan berkas `Zone.Identifier` berasal dari lingkungan lokal. Periksa izin redistribusi dataset, scan buku, dan bobot sebelum memasukkannya ke repo.
