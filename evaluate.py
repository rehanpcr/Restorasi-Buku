"""Evaluasi performa model pada test set tetap (teks & gambar): PSNR dan SSIM."""
import csv, glob, os, time
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from restore import get_device, load_model, restore_image


def score(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return psnr(b, a, data_range=255), ssim(b, a, channel_axis=2, data_range=255)


def main():
    dev = get_device()
    models = {"Model L1 (tahap 1)": load_model("G_psnr.pth", dev), "Model GAN": load_model("G_gan.pth", dev)}
    models = {k: v for k, v in models.items() if v is not None}
    assert models, "Belum ada model di checkpoints/. Jalankan train.py dulu."
    os.makedirs("hasil_evaluasi", exist_ok=True)
    rows = []
    for kind, label in (("text", "Teks"), ("image", "Gambar")):
        files = sorted(glob.glob(f"data/test/{kind}/degraded/*.png"))
        res = {"Input rusak (tanpa model)": []} | {k: [] for k in models}
        t_all = {k: 0.0 for k in models}
        for f in files:
            deg = Image.open(f).convert("RGB")
            cln = Image.open(f.replace("degraded", "clean")).convert("RGB")
            res["Input rusak (tanpa model)"].append(score(deg, cln))
            row_imgs = [deg]
            for name, G in models.items():
                t = time.time(); out = restore_image(G, deg, dev); t_all[name] += time.time() - t
                res[name].append(score(out, cln)); row_imgs.append(out)
            row_imgs.append(cln)
            w, h = deg.size
            grid = Image.new("RGB", (w * len(row_imgs), h), "white")
            for i, im in enumerate(row_imgs):
                grid.paste(im, (i * w, 0))
            grid.save(f"hasil_evaluasi/{kind}_{os.path.basename(f)}")
        print(f"\n=== {label} ({len(files)} sampel) ===")
        print(f"{'Metode':<28}{'PSNR (dB)':>10}{'SSIM':>9}{'Waktu/img':>12}")
        for name, v in res.items():
            p, s = np.mean([a for a, _ in v]), np.mean([b for _, b in v])
            ms = t_all.get(name, 0) / max(len(files), 1) * 1000
            print(f"{name:<28}{p:>10.2f}{s:>9.4f}{(f'{ms:.0f} ms' if name in t_all else '-'):>12}")
            rows.append([label, name, f"{p:.2f}", f"{s:.4f}"])
    with open("hasil_evaluasi/metrik.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([["Kategori", "Metode", "PSNR", "SSIM"]] + rows)
    print("\nGambar perbandingan (Rusak | Model... | Asli) & metrik.csv tersimpan di folder hasil_evaluasi/")


if __name__ == "__main__":
    main()
