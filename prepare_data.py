"""Siapkan dataset (cukup sekali, offline):
1) Halaman teks sintetis (dirender dengan font lokal) -> data/text_pages
2) Test set tetap (teks & gambar) berisi pasangan bersih vs rusak -> data/test/{text,image}/{clean,degraded}
"""
import argparse, glob, os, random
import matplotlib
from PIL import Image, ImageDraw, ImageFont
from degradation import old_book_degrade

WORDS = ("dan yang di ini itu dengan untuk dari dalam tidak akan pada juga ke karena oleh sebagai "
         "kerajaan raja negeri rakyat kitab hikayat sejarah bangsa pulau sungai laut kapal pedagang "
         "tahun masa zaman orang besar kecil tanah air kota desa istana surat perjanjian Belanda "
         "Melayu Riau Siak Pekanbaru Bengkalis Sumatra Nusantara bahasa adat budaya agama ilmu "
         "pengetahuan buku halaman bab cerita syair pantun gurindam the of and in to was which "
         "history kingdom island river ancient chapter volume printed anno 1823 1867 1901 III XIV").split()


def fonts():
    fs = glob.glob(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVu*.ttf"))
    fs += glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)[:40]
    return [f for f in fs if "Display" not in f]


def render_page(rng, size=768, fl=None):
    ink = rng.randint(0, 50)
    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    y = rng.randint(10, 40)
    while y < size - 20:
        fsize = rng.choice([14, 16, 18, 20, 22, 26, 30, 36])
        font = ImageFont.truetype(rng.choice(fl), fsize)
        x = rng.randint(10, 50)
        for _ in range(rng.randint(3, 12)):          # satu paragraf
            line, xx = [], x
            while True:
                w = rng.choice(WORDS)
                if rng.random() < 0.1:
                    w = w.capitalize()
                tw = d.textlength(w + " ", font=font)
                if xx + tw > size - 15:
                    break
                line.append(w); xx += tw
            d.text((x, y), " ".join(line), fill=(ink, ink, ink), font=font)
            y += int(fsize * rng.uniform(1.2, 1.6))
            if y > size - 20:
                break
        y += rng.randint(5, 30)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", default="../SuperResolution/data/DIV2K_valid_HR",
                    help="gambar bersih untuk test set gambar")
    ap.add_argument("--n_pages", type=int, default=400)
    ap.add_argument("--n_test", type=int, default=10)
    args = ap.parse_args()
    fl = fonts()
    print("Jumlah font:", len(fl))

    os.makedirs("data/text_pages", exist_ok=True)
    rng = random.Random(0)
    for i in range(args.n_pages):
        render_page(rng, fl=fl).save(f"data/text_pages/page_{i:04d}.png")
    print("Halaman teks sintetis:", args.n_pages)

    # test set (seed tetap -> bisa dibandingkan antar model / antar mahasiswa)
    rng = random.Random(12345)
    for kind in ("text", "image"):
        for sub in ("clean", "degraded"):
            os.makedirs(f"data/test/{kind}/{sub}", exist_ok=True)
    for i in range(args.n_test):
        clean = render_page(rng, size=512, fl=fl)
        clean.save(f"data/test/text/clean/{i:03d}.png")
        old_book_degrade(clean, rng).save(f"data/test/text/degraded/{i:03d}.png")
    imgs = sorted(glob.glob(os.path.join(args.image_dir, "*.png")))[:args.n_test]
    for i, f in enumerate(imgs):
        im = Image.open(f).convert("RGB")
        l, t = (im.width - 512) // 2, (im.height - 512) // 2
        clean = im.crop((l, t, l + 512, t + 512))
        clean.save(f"data/test/image/clean/{i:03d}.png")
        old_book_degrade(clean, rng).save(f"data/test/image/degraded/{i:03d}.png")
    print("Test set: teks", args.n_test, "| gambar", len(imgs))


if __name__ == "__main__":
    main()
