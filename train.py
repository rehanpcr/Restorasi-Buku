"""Training GAN restorasi buku kuno (GPU).
Tahap 1: pretrain Generator dengan L1 loss
Tahap 2: GAN (L1 + Perceptual VGG + Adversarial RaGAN)
Data: halaman teks sintetis + foto DIV2K, dirusak otomatis dengan degradation.py
"""
import argparse, csv, glob, os, random, time
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision.utils import save_image
from PIL import Image
from model import Generator, Discriminator, VGGPerceptualLoss
from degradation import old_book_degrade


def get_device():
    if not torch.cuda.is_available():
        raise SystemExit("GPU (CUDA) tidak terdeteksi! Training wajib memakai GPU.")
    torch.backends.cudnn.benchmark = True
    print("Training memakai GPU:", torch.cuda.get_device_name(0))
    return torch.device("cuda")


class BookPatches(Dataset):
    def __init__(self, text_dir, image_dir, patch=128, ppi=4, p_text=0.6, length=100000):
        self.text = sorted(glob.glob(os.path.join(text_dir, "*.png")))
        self.imgs = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        assert self.text, f"Tidak ada halaman teks di {text_dir}. Jalankan prepare_data.py dulu."
        assert self.imgs, f"Tidak ada gambar di {image_dir}"
        self.patch, self.ppi, self.p_text, self.length = patch, ppi, p_text, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random()
        is_text = rng.random() < self.p_text
        img = Image.open(rng.choice(self.text if is_text else self.imgs)).convert("RGB")
        if not is_text and rng.random() < 0.3:       # ilustrasi lama sering hitam-putih
            img = img.convert("L").convert("RGB")
        p, cl, dg = self.patch, [], []
        for _ in range(self.ppi):
            x, y = rng.randint(0, img.width - p), rng.randint(0, img.height - p)
            clean = img.crop((x, y, x + p, y + p))
            if not is_text and rng.random() < 0.5:
                clean = clean.transpose(Image.FLIP_LEFT_RIGHT)
            cl.append(TF.to_tensor(clean))
            dg.append(TF.to_tensor(old_book_degrade(clean, rng)))
        return torch.stack(dg), torch.stack(cl)


def load_test(n=4):
    deg, cln = [], []
    for kind in ("text", "image"):
        for f in sorted(glob.glob(f"data/test/{kind}/degraded/*.png"))[:n]:
            deg.append(TF.to_tensor(TF.center_crop(Image.open(f).convert("RGB"), [256, 256])))
            cln.append(TF.to_tensor(TF.center_crop(Image.open(f.replace("degraded", "clean")).convert("RGB"), [256, 256])))
    return torch.stack(deg), torch.stack(cln)


def psnr(a, b):
    return (10 * torch.log10(1.0 / F.mse_loss(a.clamp(0, 1), b.clamp(0, 1)))).item()


def infinite(loader):
    while True:
        for b in loader:
            yield b


@torch.no_grad()
def validate(G, deg, cln, it, tag, out):
    G.eval()
    res = G(deg).clamp(0, 1)
    G.train()
    grid = torch.stack([deg, res, cln], 1).flatten(0, 1)   # kolom: Rusak | Restorasi | Asli
    save_image(grid, os.path.join(out, "samples", f"{tag}_{it:06d}.png"), nrow=3)
    return psnr(res, cln), psnr(deg, cln)


def plot_log(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(os.path.join(out, "log.csv"))))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    pre = [r for r in rows if r["stage"] == "pretrain"]
    gan = [r for r in rows if r["stage"] == "gan"]
    if pre:
        ax[0].plot([int(r["iter"]) for r in pre], [float(r["l1"]) for r in pre])
    ax[0].set_title("Tahap 1: L1 loss"); ax[0].set_xlabel("iter")
    if gan:
        it = [int(r["iter"]) for r in gan]
        ax[1].plot(it, [float(r["g_loss"]) for r in gan], label="G loss")
        ax[1].plot(it, [float(r["d_loss"]) for r in gan], label="D loss"); ax[1].legend()
    ax[1].set_title("Tahap 2: GAN loss"); ax[1].set_xlabel("iter")
    v = [r for r in rows if r["val_psnr"]]
    lab = [f'{r["stage"][0].upper()}{r["iter"]}' for r in v]
    ax[2].plot(lab, [float(r["val_psnr"]) for r in v], marker="o", label="Hasil restorasi")
    ax[2].plot(lab, [float(r["input_psnr"]) for r in v], "--", label="Input rusak")
    ax[2].set_title("PSNR validasi (dB)"); ax[2].legend(); ax[2].tick_params(axis="x", rotation=90)
    plt.tight_layout(); plt.savefig(os.path.join(out, "training_curve.png"), dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text_dir", default="data/text_pages")
    ap.add_argument("--image_dir", default="../SuperResolution/data/DIV2K_train_HR")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--ppi", type=int, default=4)
    ap.add_argument("--nb", type=int, default=8)
    ap.add_argument("--pretrain_iters", type=int, default=4000)
    ap.add_argument("--gan_iters", type=int, default=4000)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip_pretrain", action="store_true")
    args = ap.parse_args()

    dev = get_device()
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    loader = DataLoader(BookPatches(args.text_dir, args.image_dir, args.patch, args.ppi),
                        batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                        drop_last=True, persistent_workers=args.workers > 0)
    data = infinite(loader)
    deg_v, cln_v = [t.to(dev) for t in load_test()]
    G = Generator(nb=args.nb).to(dev)
    print(f"Parameter Generator: {sum(p.numel() for p in G.parameters())/1e6:.2f} M")

    log_path = os.path.join(args.out, "log.csv")
    log = open(log_path, "a" if args.skip_pretrain and os.path.exists(log_path) else "w", newline="")
    wr = csv.writer(log)
    if log.tell() == 0:
        wr.writerow(["stage", "iter", "g_loss", "l1", "percep", "adv", "d_loss", "val_psnr", "input_psnr"])

    def batch():
        d, c = next(data)
        return d.flatten(0, 1).to(dev, non_blocking=True), c.flatten(0, 1).to(dev, non_blocking=True)

    ck_psnr = os.path.join(args.out, "G_psnr.pth")
    if args.skip_pretrain and os.path.exists(ck_psnr):
        G.load_state_dict(torch.load(ck_psnr, map_location=dev)["model"])
        print("Lewati pretrain, memuat", ck_psnr)
    else:
        opt = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.9, 0.99))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.pretrain_iters, eta_min=1e-6)
        t0 = time.time()
        for it in range(1, args.pretrain_iters + 1):
            d, c = batch()
            loss = F.l1_loss(G(d), c)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            vp = ip = ""
            if it % args.val_every == 0 or it == args.pretrain_iters:
                vp, ip = validate(G, deg_v, cln_v, it, "psnr", args.out)
                torch.save({"model": G.state_dict(), "args": vars(args)}, ck_psnr)
                print(f"[Pretrain {it}/{args.pretrain_iters}] L1={loss.item():.4f} "
                      f"PSNR restorasi={vp:.2f} dB (input rusak {ip:.2f}) | {time.time()-t0:.0f}s")
            if it % 50 == 0 or vp != "":
                wr.writerow(["pretrain", it, loss.item(), loss.item(), "", "", "", vp, ip]); log.flush()
        print("Tersimpan:", ck_psnr)

    D = Discriminator().to(dev)
    vgg = VGGPerceptualLoss().to(dev)
    bce = torch.nn.BCEWithLogitsLoss()
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.9, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.9, 0.99))
    W_L1, W_PER, W_ADV = 1.0, 0.2, 0.01    # L1 besar agar huruf tetap akurat (tidak "dikarang")
    t0 = time.time()
    for it in range(1, args.gan_iters + 1):
        d, c = batch()
        r = G(d)
        for p in D.parameters():
            p.requires_grad = False
        real, fake = D(c).detach(), D(r)
        ones, zeros = torch.ones_like(fake), torch.zeros_like(fake)
        l_adv = (bce(real - fake.mean(), zeros) + bce(fake - real.mean(), ones)) / 2
        l_l1, l_per = F.l1_loss(r, c), vgg(r, c)
        g_loss = W_L1 * l_l1 + W_PER * l_per + W_ADV * l_adv
        opt_g.zero_grad(set_to_none=True); g_loss.backward(); opt_g.step()

        for p in D.parameters():
            p.requires_grad = True
        real, fake = D(c), D(r.detach())
        d_loss = (bce(real - fake.mean(), ones) + bce(fake - real.mean(), zeros)) / 2
        opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()

        vp = ip = ""
        if it % args.val_every == 0 or it == args.gan_iters:
            vp, ip = validate(G, deg_v, cln_v, it, "gan", args.out)
            torch.save({"model": G.state_dict(), "args": vars(args)}, os.path.join(args.out, "G_gan.pth"))
            print(f"[GAN {it}/{args.gan_iters}] G={g_loss.item():.4f} (L1 {l_l1.item():.4f}, VGG {l_per.item():.4f}, "
                  f"adv {l_adv.item():.3f}) D={d_loss.item():.3f} PSNR restorasi={vp:.2f} dB | {time.time()-t0:.0f}s")
        if it % 50 == 0 or vp != "":
            wr.writerow(["gan", it, g_loss.item(), l_l1.item(), l_per.item(), l_adv.item(), d_loss.item(), vp, ip])
            log.flush()

    log.close()
    plot_log(args.out)
    print("Selesai. Model: checkpoints/G_psnr.pth & checkpoints/G_gan.pth")


if __name__ == "__main__":
    main()
