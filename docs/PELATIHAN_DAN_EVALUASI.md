# Pelatihan dan evaluasi

Pelatihan memerlukan GPU CUDA, gambar bersih DIV2K dalam format PNG, dan paket `matplotlib` untuk persiapan data serta grafik latihan. Tahap GAN memakai bobot VGG19 dari torchvision. Siapkan bobot VGG19 dalam cache lokal sebelum menjalankan pelatihan tanpa internet.

## Melatih ulang

Dari direktori aplikasi, sesuaikan path DIV2K dengan lokasi dataset lokal.

```bash
python -m pip install matplotlib
python prepare_data.py --image_dir /path/ke/DIV2K_valid_HR
python train.py --image_dir /path/ke/DIV2K_train_HR --out eksperimen/percobaan-01
```

`prepare_data.py` membuat ulang halaman teks sintetis dan pasangan uji pada path bawaan di `data/`. Simpan salinan data uji lama jika diperlukan untuk perbandingan. `train.py` memakai potongan teks dan foto yang diberi kerusakan sintetis melalui [degradation.py](../degradation.py), seperti tinta pudar, blur, dan noise.

Secara bawaan, tahap awal menjalankan 4.000 iterasi dengan L1 dan menghasilkan `G_psnr.pth`. Tahap GAN meneruskan generator itu selama 4.000 iterasi dengan kombinasi L1, perceptual loss VGG, dan adversarial loss, lalu menghasilkan `G_gan.pth`. Folder eksperimen menyimpan bobot, log, dan contoh keluaran.

## Evaluasi

```bash
python evaluate.py
```

Skrip membaca pasangan di `data/test/` dan checkpoint aktif di `checkpoints/`. Untuk menilai bobot eksperimen, gunakan salinan kerja dengan checkpoint eksperimen di folder tersebut agar bobot aktif tetap bisa dipakai. Skrip menulis ulang tabel dan gambar perbandingan di `hasil_evaluasi/`.

Hasil yang tercatat pada [metrik.csv](../hasil_evaluasi/metrik.csv):

| Data | Input PSNR / SSIM | L1 PSNR / SSIM | GAN PSNR / SSIM |
| --- | ---: | ---: | ---: |
| Teks | 12,03 / 0,6358 | 21,02 / 0,8688 | 19,73 / 0,8174 |
| Gambar | 15,28 / 0,5601 | 19,29 / 0,6240 | 19,07 / 0,6249 |

PSNR dan SSIM membandingkan hasil dengan gambar bersih pada data uji sintetis. Nilai ini berbeda dari PIQE dan DeQA-Doc di UI, yang dapat menilai gambar tanpa target bersih. L1 unggul pada kedua metrik untuk teks dalam pengujian ini. Hasil tersebut belum mengukur akurasi karakter atau kualitas pada koleksi scan buku asli.

[Laporan pengujian PDF](../Laporan_Pengujian_Restorasi_Buku.pdf) mencatat pengujian alur aplikasi dan skor PIQE serta DeQA-Doc pada PNG, JPEG, dan PDF multi-halaman.
