"""
model.py — Arsitektur UAV-IRE
==============================
Sesuai Section 2.11 Proposal Tesis (Muhamad Syaiful Huda, ITS 2025)

Generator UAV-IRE:
  Conv → NRDB → [BasicBlock(Att) branch || MBCM branch] → Fusion
       → Conv → EGA → Upsampling × scale → Conv → Conv → Output SR

Discriminator:
  PatchGAN (global) + VSD (Vegetation Similarity Discriminator)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import MODEL


# ══════════════════════════════════════════════════════
#  1. NRDB — Noise-Aware Residual Denoising Block
#     Sesuai Section 2.11.1 (Persamaan 2.10 – 2.13)
# ══════════════════════════════════════════════════════
class NRDB(nn.Module):
    """
    Memodelkan noise sebagai residu yang dipelajari:
        x = xclean + n
        n_hat = FNRDB(x; θ)   [Persamaan 2.11]
        y = x - n_hat          [Persamaan 2.12]
    Struktur internal: W2 σ(W1 x + b1) + b2  [Persamaan 2.13]
    """
    def __init__(self, channels, n_layers=2):
        super().__init__()
        layers = []
        for i in range(n_layers):
            layers += [
                nn.Conv2d(channels, channels, 3, padding=1, bias=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        # Output layer (W2, b2) — tanpa aktivasi
        layers.append(nn.Conv2d(channels, channels, 3, padding=1, bias=True))
        self.noise_net = nn.Sequential(*layers)

    def forward(self, x):
        n_hat = self.noise_net(x)   # estimasi residu noise
        return x - n_hat            # residual subtraction (Pers. 2.12)


# ══════════════════════════════════════════════════════
#  2. BasicBlock dengan Channel Attention (Branch Atas)
#     Terinspirasi IRE (Zhu dkk., 2023)
# ══════════════════════════════════════════════════════
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.fc(self.avg(x).view(b, c)).view(b, c, 1, 1)
        return x * w


class BasicBlockAtt(nn.Module):
    """Basic Block dengan channel attention (branch atas generator)"""
    def __init__(self, channels, growth=32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.ca    = ChannelAttention(channels)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.scale = 0.2

    def forward(self, x):
        res = self.lrelu(self.conv1(x))
        res = self.conv2(res)
        res = self.ca(res)
        return x + res * self.scale


# ══════════════════════════════════════════════════════
#  3. MBCM — Motion-Blur Compensation Module (Branch Bawah)
#     Sesuai Section 2.11.2 (Persamaan 2.14 – 2.19)
# ══════════════════════════════════════════════════════
class MBCM(nn.Module):
    """
    Direction-aware convolution untuk blur non-uniform UAV:
      F0 = φ(Iin)                       [Pers. 2.14]
      Fdir = Σ wi * F0                  [Pers. 2.15]
      B_hat = R(Fdir)                   [Pers. 2.16]
      Fdeb = F0 - B_hat                 [Pers. 2.17]
      A = σ(C(Fdeb))                    [Pers. 2.18]
      Fout = A ⊙ Fdeb                   [Pers. 2.19]
    """
    def __init__(self, channels, n_directions=4):
        super().__init__()
        self.n_dir = n_directions

        # Direction-aware convolutions (wi)
        # Arah: horizontal, vertikal, diagonal ↗, diagonal ↘
        self.dir_convs = nn.ModuleList([
            nn.Conv2d(channels, channels, 3, padding=1, bias=False)
            for _ in range(n_directions)
        ])

        # Residual deblurring R(·)
        self.deblur = nn.Sequential(
            nn.Conv2d(channels * n_directions, channels, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

        # Motion-aware attention C(·)
        self.attn_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels // 4, 1, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Direction-aware features [Pers. 2.15]
        dir_feats = torch.cat([c(x) for c in self.dir_convs], dim=1)

        # Residu blur [Pers. 2.16]
        b_hat = self.deblur(dir_feats)

        # Koreksi residual [Pers. 2.17]
        fdeb = x - b_hat

        # Motion-aware attention [Pers. 2.18]
        a = self.sigmoid(self.attn_conv(fdeb))

        # Output [Pers. 2.19]
        return a * fdeb


# ══════════════════════════════════════════════════════
#  4. EGA — Edge-Guided Attention Mechanism
#     Sesuai Section 2.11.3 (Persamaan 2.20 – 2.23)
# ══════════════════════════════════════════════════════
class EGA(nn.Module):
    """
    Ekstraksi tepi berbasis Sobel + spatial attention:
      Gx = F * Kx, Gy = F * Ky          [Pers. 2.20]
      G = sqrt(Gx² + Gy²)               [Pers. 2.21]
      A = σ(Conv1x1(Conv3x3(G)))        [Pers. 2.22]
      FEGA = F ⊙ (1 + A)               [Pers. 2.23]
    """
    def __init__(self, channels):
        super().__init__()
        # Sobel kernels (depth-wise, per channel)
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.expand(channels, 1, 3, 3))
        self.register_buffer("ky", ky.expand(channels, 1, 3, 3))
        self.channels = channels

        # Attention head [Pers. 2.22]
        self.attn = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Sobel gradients (depth-wise) [Pers. 2.20]
        gx = F.conv2d(x, self.kx, padding=1, groups=self.channels)
        gy = F.conv2d(x, self.ky, padding=1, groups=self.channels)

        # Magnitudo gradien [Pers. 2.21]
        edge_map = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

        # Attention map [Pers. 2.22]
        a = self.attn(edge_map)

        # Residual attention [Pers. 2.23]
        return x * (1 + a)


# ══════════════════════════════════════════════════════
#  5. Generator UAV-IRE (Dual Branch)
#     Sesuai Gambar 3.1 & Section 3.2 proposal
# ══════════════════════════════════════════════════════
class UAVIREGenerator(nn.Module):
    """
    Arsitektur:
      Conv → NRDB → ┌─ BasicBlock(Att) × N ─┐
                     │                        Fusion → Conv → EGA
                     └─ MBCM Block   × N ─┘
      → Upsampling × scale → Conv → Conv → Output SR
    """
    def __init__(self):
        super().__init__()
        nf    = MODEL["num_features"]
        scale = MODEL["scale"]
        nb    = MODEL["num_basic_blocks"]

        # Konvolusi awal
        self.conv_first = nn.Conv2d(MODEL["in_channels"], nf, 3, padding=1)

        # NRDB — pra-proses noise [Section 2.11.1]
        self.nrdb = NRDB(nf, MODEL["nrdb_layers"]) if MODEL["use_nrdb"] else nn.Identity()

        # Branch atas: Basic Block (Att) [Gambar 3.1 bawah]
        self.branch_basic = nn.Sequential(
            *[BasicBlockAtt(nf) for _ in range(nb)]
        )

        # Branch bawah: MBCM Block [Gambar 3.1 bawah]
        self.branch_mbcm = nn.Sequential(
            *[MBCM(nf, MODEL["mbcm_directions"]) for _ in range(nb)]
        ) if MODEL["use_mbcm"] else nn.Sequential(
            *[BasicBlockAtt(nf) for _ in range(nb)]
        )

        # Fusion — menggabungkan kedua branch [Gambar 3.1: "Fusion"]
        self.fusion = nn.Sequential(
            nn.Conv2d(nf * 2, nf, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Conv setelah fusion
        self.conv_body = nn.Conv2d(nf, nf, 3, padding=1)

        # EGA — sebelum upsampling [Section 2.11.3]
        self.ega = EGA(nf) if MODEL["use_ega"] else nn.Identity()

        # Upsampling × scale
        ups = []
        n_up = {2: 1, 4: 2, 8: 3}[scale]
        for _ in range(n_up):
            ups += [
                nn.Conv2d(nf, nf * 4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.upsample = nn.Sequential(*ups)

        # Konvolusi output
        self.conv_hr   = nn.Conv2d(nf, nf, 3, padding=1)
        self.conv_last = nn.Conv2d(nf, MODEL["in_channels"], 3, padding=1)
        self.lrelu     = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        # Ekstraksi fitur awal
        feat = self.conv_first(x)

        # NRDB: denoising noise UAV
        feat = self.nrdb(feat)
        feat_input = feat   # simpan untuk skip connection

        # Dual branch
        b_basic = self.branch_basic(feat)   # Basic Block (Att)
        b_mbcm  = self.branch_mbcm(feat)    # MBCM Block

        # Fusion kedua branch
        fused = self.fusion(torch.cat([b_basic, b_mbcm], dim=1))
        fused = self.conv_body(fused) + feat_input   # residual global

        # EGA: edge-guided attention sebelum upsampling
        fused = self.ega(fused)

        # Upsampling & output
        fused = self.upsample(fused)
        out   = self.conv_last(self.lrelu(self.conv_hr(fused)))
        return out


# ══════════════════════════════════════════════════════
#  6. PatchGAN Discriminator (Global)
#     Sesuai Section 2.11.4 & Section 2.10 proposal
# ══════════════════════════════════════════════════════
class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN — lebih ringan dari U-Net discriminator Real-ESRGAN,
    efektif menangkap detail lokal. (Zhu dkk., 2023)
    """
    def __init__(self, in_ch=3, nf=64):
        super().__init__()
        def block(ci, co, stride=2):
            return nn.Sequential(
                nn.Conv2d(ci, co, 4, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(co),
                nn.LeakyReLU(0.2, inplace=True),
            )
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, nf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            block(nf,      nf * 2),
            block(nf * 2,  nf * 4),
            block(nf * 4,  nf * 8, stride=1),
            nn.Conv2d(nf * 8, 1, 4, stride=1, padding=1),   # patch output
        )

    def forward(self, x):
        return self.net(x)


# ══════════════════════════════════════════════════════
#  7. VSD — Vegetation Similarity Discriminator
#     Sesuai Section 2.11.4 (Persamaan 2.24 – 2.29)
# ══════════════════════════════════════════════════════
class VegetationEncoder(nn.Module):
    """φ(·) — feature extractor untuk struktur vegetasi [Pers. 2.28]"""
    def __init__(self, in_ch=3, nf=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, nf, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf, nf * 2, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf * 2, nf * 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.enc(x)


class WeedDiscriminator(nn.Module):
    """
    DVSD-W — discriminator khusus area gulma [Pers. 2.26–2.27]
    Menerima citra yang sudah di-mask dengan Mweed
    """
    def __init__(self, in_ch=3, nf=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, nf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf, nf * 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(nf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf * 2, 1, 4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.net(x)


class VSD(nn.Module):
    """
    Vegetation Similarity Discriminator — gabungan:
      Dglobal (PatchGAN) + DVSD-W (weed-specific) + Lveg
    Loss total: LVSD = λg·Lglobal + λw·Lweed + λv·Lveg [Pers. 2.29]
    """
    def __init__(self):
        super().__init__()
        self.d_global  = PatchGANDiscriminator()
        self.d_weed    = WeedDiscriminator()
        self.veg_enc   = VegetationEncoder()

    def forward_global(self, x):
        return self.d_global(x)

    def forward_weed(self, sr, hr, mask=None):
        """
        Jika mask tersedia: I_weed = I ⊙ Mweed [Pers. 2.26]
        Jika tidak: gunakan seluruh citra
        """
        if mask is not None:
            sr_m = sr * mask
            hr_m = hr * mask
        else:
            sr_m, hr_m = sr, hr
        return self.d_weed(sr_m), self.d_weed(hr_m)

    def veg_loss(self, sr, hr, mask=None):
        """Lveg = ||φ(I_weed_SR) - φ(I_weed_HR)||²  [Pers. 2.28]"""
        if mask is not None:
            sr = sr * mask
            hr = hr * mask
        return F.mse_loss(self.veg_enc(sr), self.veg_enc(hr).detach())


# ══════════════════════════════════════════════════════
#  Test arsitektur
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    G   = UAVIREGenerator().to(dev)
    D   = PatchGANDiscriminator().to(dev)
    vsd = VSD().to(dev)

    lr    = torch.randn(2, 3, 64, 64).to(dev)
    dummy_hr = torch.randn(2, 3, 256, 256).to(dev)

    sr = G(lr)
    patch_real = D(dummy_hr)
    patch_fake = D(sr)
    veg_l = vsd.veg_loss(sr, dummy_hr)

    print(f"LR input  : {lr.shape}")
    print(f"SR output : {sr.shape}")
    print(f"PatchGAN  : {patch_fake.shape}")
    print(f"Veg loss  : {veg_l.item():.4f}")
    params_g = sum(p.numel() for p in G.parameters()) / 1e6
    print(f"Generator params: {params_g:.2f}M")
