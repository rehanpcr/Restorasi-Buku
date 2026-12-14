# Arsitektur

```mermaid
flowchart TD
    A["Gradio · unggah dan pilih pengaturan"] --> B["app.py · baca gambar atau render halaman PDF"]
    B --> C["Gambar asli"]
    C --> D["restore.py · inferensi generator RRDB per petak"]
    D --> E["Gambar hasil"]
    C --> F["quality.py · PIQE dan DeQA-Doc"]
    E --> F
    F --> G["Ringkasan dan skor per halaman"]
    C --> H["Slider perbandingan"]
    E --> H
    E --> I["Ekspor PDF dan ZIP PNG"]
```

## Peran tiap bagian

| Berkas | Tanggung jawab |
| --- | --- |
| [app.py](../app.py) dan [studio.css](../studio.css) | Antarmuka Gradio, pilihan halaman PDF, pemrosesan, pratinjau, dan unduhan |
| [restore.py](../restore.py) | Memuat bobot generator, memproses gambar per petak dengan konteks tepi, dan menyusun hasil |
| [model.py](../model.py) | Generator RRDB, discriminator, dan perceptual loss VGG |
| [quality.py](../quality.py) | Penilaian sebelum dan sesudah, interpretasi skor, dan tampilan ringkasan |

Aplikasi merender PDF menjadi gambar RGB karena generator menerima piksel. Tiling mengurangi ukuran data yang diproses model sekaligus. Generator RRDB memproses fitur dan menambahkan koreksi piksel pada input. Generator mempertahankan dimensi gambarnya. Opsi pembesaran dikerjakan di aplikasi sebelum inferensi.

**L1 dan GAN memuat arsitektur generator yang sama dengan bobot berbeda.** Pilihan L1 memakai bobot latihan awal. Pilihan GAN memakai bobot dari pelatihan lanjutan dengan discriminator. Selama inferensi, generator yang memproses gambar.

## Penilaian kualitas

- **PIQE**, skala 0–100, memperkirakan gangguan visual. Skor turun menunjukkan perbaikan menurut PIQE.
- **DeQA-Doc Overall**, skala 1–5, memperkirakan kualitas visual dokumen secara keseluruhan. Skor naik menunjukkan perbaikan menurut DeQA-Doc.

Tabel menghitung perubahan sebagai skor sesudah dikurangi skor sebelum. Kedua metode dapat berbeda arah karena fokus penilaiannya berbeda. Periksa bentuk huruf dan ilustrasi lewat slider jika penilaian berbeda.
