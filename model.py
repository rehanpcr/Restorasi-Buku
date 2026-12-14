"""Model GAN untuk restorasi halaman buku kuno (teks + gambar).
Generator: RRDB (gaya Real-ESRGAN x1) -> input dan output berukuran sama.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19, VGG19_Weights


class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.c1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.c2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.c3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.c4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.c5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.act(self.c1(x))
        x2 = self.act(self.c2(torch.cat([x, x1], 1)))
        x3 = self.act(self.c3(torch.cat([x, x1, x2], 1)))
        x4 = self.act(self.c4(torch.cat([x, x1, x2, x3], 1)))
        return x + 0.2 * self.c5(torch.cat([x, x1, x2, x3, x4], 1))


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.b1, self.b2, self.b3 = ResidualDenseBlock(nf, gc), ResidualDenseBlock(nf, gc), ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return x + 0.2 * self.b3(self.b2(self.b1(x)))


class Generator(nn.Module):
    """Gambar rusak [0,1] -> gambar bersih [0,1] (ukuran sama, kelipatan 4).
    Pixel-unshuffle /4 supaya RRDB bekerja di resolusi kecil (cepat), lalu di-upsample lagi x4."""
    def __init__(self, nf=64, nb=8, gc=32):
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(4)
        self.conv_first = nn.Conv2d(3 * 16, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        fea = self.conv_first(self.unshuffle(x))
        fea = fea + self.conv_body(self.body(fea))
        fea = self.act(self.up1(F.interpolate(fea, scale_factor=2, mode="nearest")))
        fea = self.act(self.up2(F.interpolate(fea, scale_factor=2, mode="nearest")))
        return x + self.conv_last(self.act(self.conv_hr(fea)))   # residual global


class Discriminator(nn.Module):
    """Discriminator VGG-style + spectral norm."""
    def __init__(self, nf=64):
        super().__init__()
        sn = nn.utils.spectral_norm

        def block(i, o, s):
            return [sn(nn.Conv2d(i, o, 3, s, 1)), nn.LeakyReLU(0.2, True)]

        self.features = nn.Sequential(
            *block(3, nf, 1), *block(nf, nf, 2),
            *block(nf, nf * 2, 1), *block(nf * 2, nf * 2, 2),
            *block(nf * 2, nf * 4, 1), *block(nf * 4, nf * 4, 2),
            *block(nf * 4, nf * 8, 1), *block(nf * 8, nf * 8, 2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  sn(nn.Linear(nf * 8, 100)), nn.LeakyReLU(0.2, True), sn(nn.Linear(100, 1)))

    def forward(self, x):
        return self.head(self.features(x))


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35].eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, a, b):
        return F.l1_loss(self.vgg((a - self.mean) / self.std), self.vgg((b - self.mean) / self.std))
