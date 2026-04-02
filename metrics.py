"""
metrics.py — Metrik Evaluasi UAV-IRE
======================================
Sesuai Section 3.4.1 proposal (Persamaan 3.1–3.5):
  - PSNR  (Pers. 3.1–3.2): Peak Signal-to-Noise Ratio
  - SSIM  (Pers. 3.3)    : Structural Similarity Index
  - mIoU  (Pers. 3.4–3.5): untuk evaluasi segmentasi (via YOLOv8-Seg)
"""

import torch
import torch.nn.functional as F
import numpy as np


def to_y_channel(img):
    """Konversi RGB [B,3,H,W] ke luminance Y"""
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def psnr(sr, hr, max_val=1.0, on_y=True):
    """
    PSNR = 10 · log10(MAX² / MSE)  [Persamaan 3.1]
    MSE = (1/HW) Σ Σ (I(i,j) - Î(i,j))²  [Persamaan 3.2]
    Lebih tinggi = lebih baik (unit: dB)
    """
    if on_y:
        sr, hr = to_y_channel(sr), to_y_channel(hr)
    mse = F.mse_loss(sr, hr)
    if mse == 0:
        return float("inf")
    return (10 * torch.log10(torch.tensor(max_val ** 2) / mse)).item()


def ssim(sr, hr, window_size=11, on_y=True):
    """
    SSIM(x, y) = (2µxµy + C1)(2σxy + C2) / ((µx²+µy²+C1)(σx²+σy²+C2))
    [Persamaan 3.3] — Wang dkk., 2004
    Rentang: [0, 1], lebih tinggi = lebih baik
    """
    if on_y:
        sr, hr = to_y_channel(sr), to_y_channel(hr)

    C1 = (0.01 * 1.0) ** 2   # C1 untuk MAX=1
    C2 = (0.03 * 1.0) ** 2

    # Gaussian window
    coords = torch.arange(window_size, dtype=torch.float32,
                          device=sr.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = g / g.sum()
    win = g.outer(g).unsqueeze(0).unsqueeze(0)
    win = win.expand(sr.shape[1], -1, -1, -1)

    pad = window_size // 2
    mu_x  = F.conv2d(sr, win, padding=pad, groups=sr.shape[1])
    mu_y  = F.conv2d(hr, win, padding=pad, groups=hr.shape[1])
    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2
    mu_xy = mu_x * mu_y

    sig_x  = F.conv2d(sr*sr, win, padding=pad, groups=sr.shape[1]) - mu_x2
    sig_y  = F.conv2d(hr*hr, win, padding=pad, groups=hr.shape[1]) - mu_y2
    sig_xy = F.conv2d(sr*hr, win, padding=pad, groups=sr.shape[1]) - mu_xy

    num = (2 * mu_xy + C1) * (2 * sig_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sig_x + sig_y + C2)
    return (num / den).mean().item()


def compute_miou(pred_masks, gt_masks, num_classes=2):
    """
    mIoU = (1/K) Σ IoUk  [Persamaan 3.5]
    IoUk = TPk / (TPk + FPk + FNk)  [Persamaan 3.4]

    pred_masks, gt_masks: numpy array [H, W], nilai 0 atau 1
    num_classes: biasanya 2 (padi=0, gulma=1)
    """
    ious = []
    for cls in range(num_classes):
        pred_c = (pred_masks == cls)
        gt_c   = (gt_masks == cls)
        tp = (pred_c & gt_c).sum()
        fp = (pred_c & ~gt_c).sum()
        fn = (~pred_c & gt_c).sum()
        denom = tp + fp + fn
        iou = tp / denom if denom > 0 else 0.0
        ious.append(iou)
    return float(np.mean(ious))


class MetricTracker:
    """Akumulator metrik untuk rata-rata di seluruh dataset"""

    def __init__(self, device="cpu"):
        self.device = device
        self.reset()

    def reset(self):
        self.psnr_vals = []
        self.ssim_vals = []

    def update(self, sr, hr):
        with torch.no_grad():
            self.psnr_vals.append(psnr(sr, hr))
            self.ssim_vals.append(ssim(sr, hr))

    def summary(self):
        return {
            "psnr": float(np.mean(self.psnr_vals)),
            "ssim": float(np.mean(self.ssim_vals)),
        }
