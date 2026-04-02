"""
losses.py — Fungsi Loss UAV-IRE
================================
Sesuai Section 2.11.6 proposal (Persamaan 2.37 – 2.43):

  Ltotal = λ1·Lrec + λ2·Lperc + λ3·Ladv + λ4·Ledge + λ5·LVSD
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from config import TRAIN


# ══════════════════════════════════════════════════════
#  1. SmoothL1 Reconstruction Loss
#     Persamaan 2.37 – 2.38
# ══════════════════════════════════════════════════════
class ReconstructionLoss(nn.Module):
    """
    Lrec = (1/N) Σ SmoothL1(G(ILR)_i, IHR_i)
    Lebih robust dari L2, lebih stabil dari L1 (Zhu dkk., 2023)
    """
    def __init__(self):
        super().__init__()
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(self, sr, hr):
        return self.smooth_l1(sr, hr)


# ══════════════════════════════════════════════════════
#  2. Perceptual Loss (VGG)
#     Persamaan 2.39
# ══════════════════════════════════════════════════════
class PerceptualLoss(nn.Module):
    """
    Lperc = (1 / ClHlWl) ||φl(G(ILR)) - φl(IHR)||₁
    Menggunakan fitur VGG pre-activation (layer relu3_4 dan relu5_4)
    """
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        self.slice1 = nn.Sequential(*list(vgg)[:18]).eval()   # relu3_4
        self.slice2 = nn.Sequential(*list(vgg)[:36]).eval()   # relu5_4
        for p in self.parameters():
            p.requires_grad = False

        # ImageNet normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm(self, x):
        return (x.clamp(0, 1) - self.mean) / self.std

    def forward(self, sr, hr):
        sr_n, hr_n = self._norm(sr), self._norm(hr)
        loss  = F.l1_loss(self.slice1(sr_n), self.slice1(hr_n).detach())
        loss += F.l1_loss(self.slice2(sr_n), self.slice2(hr_n).detach())
        return loss


# ══════════════════════════════════════════════════════
#  3. Adversarial Loss (PatchGAN)
#     Persamaan 2.40
# ══════════════════════════════════════════════════════
class AdversarialLoss(nn.Module):
    """
    Generator: Ladv = -E[log D(G(ILR))]  [Pers. 2.40]
    Discriminator: loss BCE standar
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward_g(self, fake_logits):
        """Generator berusaha 'menipu' discriminator"""
        return self.bce(fake_logits, torch.ones_like(fake_logits))

    def forward_d(self, real_logits, fake_logits):
        """Discriminator membedakan real vs fake"""
        loss_real = self.bce(real_logits, torch.ones_like(real_logits))
        loss_fake = self.bce(fake_logits, torch.zeros_like(fake_logits))
        return (loss_real + loss_fake) * 0.5


# ══════════════════════════════════════════════════════
#  4. Edge-Guided Loss
#     Persamaan 2.41
# ══════════════════════════════════════════════════════
class EdgeGuidedLoss(nn.Module):
    """
    Ledge = ||∇G(ILR) - ∇IHR||₁
    ∇ = operator Sobel (gradien horizontal + vertikal)
    Bersifat auxiliary, bobot kecil (λ4 kecil per proposal)
    """
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _sobel(self, x):
        # Grayscale [Pers. 2.41]
        gray = 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
        gx = F.conv2d(gray, self.kx, padding=1)
        gy = F.conv2d(gray, self.ky, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    def forward(self, sr, hr):
        return F.l1_loss(self._sobel(sr), self._sobel(hr).detach())


# ══════════════════════════════════════════════════════
#  5. VSD Loss
#     Persamaan 2.42 & 2.29
# ══════════════════════════════════════════════════════
class VSDLoss(nn.Module):
    """
    LVSD = λg·Lglobal_adv + λw·Lweed_adv + λv·Lveg  [Pers. 2.29]
    Dveg loss: ||Dveg(G(ILR)) - Dveg(IHR)||₁         [Pers. 2.42]
    """
    def __init__(self, lambda_g=1.0, lambda_w=0.5, lambda_v=0.5):
        super().__init__()
        self.lambda_g = lambda_g
        self.lambda_w = lambda_w
        self.lambda_v = lambda_v
        self.bce = nn.BCEWithLogitsLoss()

    def global_adv_loss_g(self, fake_logits):
        return self.bce(fake_logits, torch.ones_like(fake_logits))

    def global_adv_loss_d(self, real_logits, fake_logits):
        lr = self.bce(real_logits, torch.ones_like(real_logits))
        lf = self.bce(fake_logits, torch.zeros_like(fake_logits))
        return (lr + lf) * 0.5

    def weed_adv_loss_g(self, fake_weed_logits):
        if fake_weed_logits is None:
            return torch.tensor(0.0)
        return self.bce(fake_weed_logits, torch.ones_like(fake_weed_logits))

    def total_g(self, global_fake, weed_fake, veg_loss_val):
        l_global = self.global_adv_loss_g(global_fake)
        l_weed   = self.weed_adv_loss_g(weed_fake)
        return (self.lambda_g * l_global +
                self.lambda_w * l_weed +
                self.lambda_v * veg_loss_val)


# ══════════════════════════════════════════════════════
#  6. Combined Loss (Persamaan 2.43)
# ══════════════════════════════════════════════════════
class UAVIRELoss(nn.Module):
    """
    Ltotal = λ1·Lrec + λ2·Lperc + λ3·Ladv + λ4·Ledge + λ5·LVSD
    """
    def __init__(self, device):
        super().__init__()
        self.rec   = ReconstructionLoss()
        self.perc  = PerceptualLoss().to(device)
        self.adv   = AdversarialLoss()
        self.edge  = EdgeGuidedLoss()
        self.vsd_l = VSDLoss()

        # λ sesuai config (λ4 dan λ5 kecil per proposal)
        self.l1 = TRAIN["lambda_rec"]
        self.l2 = TRAIN["lambda_perc"]
        self.l3 = TRAIN["lambda_adv"]
        self.l4 = TRAIN["lambda_edge"]
        self.l5 = TRAIN["lambda_vsd"]

    def generator_loss(self, sr, hr, fake_patch, real_patch,
                       vsd_model=None, mask=None):
        """
        Hitung total generator loss + log tiap komponen
        """
        l_rec  = self.rec(sr, hr)
        l_perc = self.perc(sr, hr)
        l_adv  = self.adv.forward_g(fake_patch)
        l_edge = self.edge(sr, hr)

        # VSD loss
        l_vsd = torch.tensor(0.0, device=sr.device)
        if vsd_model is not None:
            global_fake = vsd_model.forward_global(sr)
            weed_sr, weed_hr = vsd_model.forward_weed(sr, hr, mask)
            veg_loss = vsd_model.veg_loss(sr, hr, mask)
            l_vsd = self.vsd_l.total_g(global_fake, weed_sr, veg_loss)

        total = (self.l1 * l_rec  +
                 self.l2 * l_perc +
                 self.l3 * l_adv  +
                 self.l4 * l_edge +
                 self.l5 * l_vsd)

        log = {
            "rec"  : l_rec.item(),
            "perc" : l_perc.item(),
            "adv"  : l_adv.item(),
            "edge" : l_edge.item(),
            "vsd"  : l_vsd.item() if isinstance(l_vsd, torch.Tensor) else l_vsd,
        }
        return total, log

    def discriminator_loss(self, real_patch, fake_patch):
        return self.adv.forward_d(real_patch, fake_patch)
