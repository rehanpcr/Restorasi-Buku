"""Simulasi kerusakan buku kuno: kertas menguning, tinta pudar, noda, tembus halaman,
pencahayaan tidak rata, buram, noise scan, dan kompresi JPEG."""
import io
import random
import numpy as np
from PIL import Image, ImageFilter


def _smooth_noise(h, w, rng, cells=8):
    small = np.array([[rng.random() for _ in range(cells)] for _ in range(cells)], np.float32)
    return np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC),
                      np.float32) / 255.0


def old_book_degrade(img, rng=None):
    """img: PIL RGB (bersih) -> PIL RGB (rusak seperti buku kuno)."""
    rng = rng or random.Random()
    x = np.asarray(img.convert("RGB"), np.float32) / 255.0
    h, w = x.shape[:2]

    # 1) tinta pudar (kontras turun ke arah putih)
    fade = rng.uniform(0.45, 1.0)
    x = 1 - (1 - x) * fade

    # 2) tembus halaman (bleed-through): bayangan halaman sebaliknya
    if rng.random() < 0.4:
        ghost = np.roll(x[:, ::-1], (rng.randint(-h // 4, h // 4), rng.randint(-w // 4, w // 4)), (0, 1))
        a = rng.uniform(0.05, 0.25)
        x = x * (1 - a * (1 - ghost))

    # 3) kertas menguning + pencahayaan tidak rata
    tint = np.array([1.0, rng.uniform(0.88, 0.98), rng.uniform(0.62, 0.85)], np.float32)
    light = 1 - rng.uniform(0.0, 0.25) * _smooth_noise(h, w, rng, cells=3)
    x = x * tint * light[..., None]

    # 4) noda / foxing (bercak coklat)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(rng.randint(0, 5)):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ry, rx = rng.uniform(3, h / 3), rng.uniform(3, w / 3)
        m = np.exp(-(((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2))
        s = rng.uniform(0.1, 0.45)
        color = np.array([0.15, 0.3, 0.5], np.float32) * rng.uniform(0.6, 1.2)
        x = x * (1 - s * m[..., None] * color)

    # 5) tekstur serat kertas
    x = x * (1 - rng.uniform(0, 0.08) * _smooth_noise(h, w, rng, cells=rng.choice([16, 32])))[..., None]

    out = Image.fromarray((np.clip(x, 0, 1) * 255).round().astype(np.uint8))

    # 6) buram (fokus scanner / tinta melebar)
    if rng.random() < 0.8:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.6)))
    # 7) resolusi scan rendah
    if rng.random() < 0.5:
        f = rng.uniform(1.3, 2.5)
        out = out.resize((max(1, int(w / f)), max(1, int(h / f))), Image.BILINEAR).resize((w, h), Image.BICUBIC)
    # 8) noise sensor
    arr = np.asarray(out, np.float32) / 255.0
    arr = arr + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(0, 0.05), arr.shape)
    out = Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8))
    # 9) kompresi JPEG
    if rng.random() < 0.7:
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=rng.randint(30, 90))
        out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return out
