"""Fungsi inferensi bersama (dipakai app.py dan evaluate.py): load model + restorasi per-tile."""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from model import Generator

HERE = os.path.dirname(os.path.abspath(__file__))


def get_device():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    print("PERINGATAN: GPU tidak terdeteksi, memakai CPU (lebih lambat).")
    return torch.device("cpu")


def load_model(name, dev):
    path = os.path.join(HERE, "checkpoints", name)
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location=dev)
    g = Generator(nb=ck["args"]["nb"]).to(dev).eval()
    g.load_state_dict(ck["model"])
    return g


@torch.inference_mode()
def restore_image(G, img, dev, tile=512, overlap=32):
    """Restorasi gambar ukuran bebas dengan tiling (hemat memori GPU)."""
    x = torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
    H, W = x.shape[-2:]
    ph, pw = (-H) % 4, (-W) % 4
    x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    Hp, Wp = x.shape[-2:]
    out = torch.zeros_like(x)
    use_amp = dev.type == "cuda"
    for y0 in range(0, Hp, tile):
        for x0 in range(0, Wp, tile):
            y1, x1 = min(y0 + tile, Hp), min(x0 + tile, Wp)
            ya, xa = max(y0 - overlap, 0), max(x0 - overlap, 0)
            yb, xb = min(y1 + overlap, Hp), min(x1 + overlap, Wp)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                o = G(x[..., ya:yb, xa:xb]).float()
            out[..., y0:y1, x0:x1] = o[..., y0 - ya:y1 - ya, x0 - xa:x1 - xa]
    out = out[..., :H, :W].clamp(0, 1)
    return Image.fromarray((out[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
