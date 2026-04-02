"""
dataset.py — Dataset WeedyRice-RGBMS-DB + UAV-Specific Degradation
====================================================================
Sesuai Section 3.1 & 2.11.5 proposal (Persamaan 2.30–2.36):
  ILR = CJPEG( Rθ( ((IHR ⊗ kmotion) · α) ↓s + nUAV ) )

Dataset: WeedyRice-RGBMS-DB (Nguyen dkk., 2025)
  - 734 citra UAV RGB beresolusi tinggi + anotasi polygon gulma
  - Split: 438 latih | 148 validasi | 148 uji
  - Area cakupan gulma: 5%–90%
"""

import os
import math
import random
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from config import DATA, DEGRADATION, TRAIN, MODEL


# ══════════════════════════════════════════════════════
#  UAV-Specific Degradation Pipeline
#  Sesuai Persamaan 2.30–2.36
# ══════════════════════════════════════════════════════
class UAVDegradation:

    @staticmethod
    def motion_blur(img, kernel_size=None, angle=None):
        """kmotion: kernel blur non-isotropik acak [Pers. 2.31]"""
        if kernel_size is None:
            kernel_size = random.choice(
                range(DEGRADATION["motion_blur_kernel"][0],
                      DEGRADATION["motion_blur_kernel"][1], 2)
            )
        if kernel_size % 2 == 0:
            kernel_size += 1
        if angle is None:
            angle = random.uniform(0, 360)

        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2
        cv2.line(kernel, (0, center), (kernel_size - 1, center), 1, 1)
        M = cv2.getRotationMatrix2D((center, center), angle, 1)
        kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        s = kernel.sum()
        if s > 0:
            kernel /= s
        return cv2.filter2D(img, -1, kernel)

    @staticmethod
    def exposure_flicker(img, alpha=None):
        """α ~ U(αmin, αmax): skala intensitas global [Pers. 2.32]"""
        if alpha is None:
            alpha = random.uniform(DEGRADATION["alpha_min"], DEGRADATION["alpha_max"])
        return np.clip(img.astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    @staticmethod
    def downsample(img, scale, mode=None):
        """↓s: downsampling [Pers. 2.33]"""
        if mode is None:
            mode = random.choice(DEGRADATION["downsample_modes"])
        h, w = img.shape[:2]
        lh, lw = h // scale, w // scale
        interp = {"bicubic": cv2.INTER_CUBIC,
                  "bilinear": cv2.INTER_LINEAR,
                  "nearest": cv2.INTER_NEAREST}[mode]
        return cv2.resize(img, (lw, lh), interpolation=interp)

    @staticmethod
    def add_noise_uav(img):
        """nUAV = nGauss + nPoisson [Pers. 2.34]"""
        img_f = img.astype(np.float32)

        # Gaussian noise
        sigma = random.uniform(*DEGRADATION["gaussian_sigma"])
        n_gauss = np.random.normal(0, sigma, img_f.shape).astype(np.float32)

        # Poisson noise
        if random.random() < DEGRADATION["poisson_prob"]:
            n_poisson = np.random.poisson(img_f / 255.0 * 30) / 30 * 255
            n_poisson = n_poisson.astype(np.float32) - img_f
        else:
            n_poisson = np.zeros_like(img_f)

        noisy = img_f + n_gauss + n_poisson
        return np.clip(noisy, 0, 255).astype(np.uint8)

    @staticmethod
    def rotate_small(img, theta=None):
        """Rθ: rotasi kamera kecil, θ ~ U(-θmax, θmax) [Pers. 2.35]"""
        if theta is None:
            theta = random.uniform(-DEGRADATION["theta_max"],
                                    DEGRADATION["theta_max"])
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), theta, 1.0)
        return cv2.warpAffine(img, M, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

    @staticmethod
    def jpeg_compress(img, quality=None):
        """CJPEG: kompresi JPEG [Pers. 2.36]"""
        if quality is None:
            quality = random.randint(*DEGRADATION["jpeg_quality"])
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)

    @staticmethod
    def haze(img, density=None):
        """Haze ringan: kelembaban tinggi area persawahan"""
        if density is None:
            density = random.uniform(*DEGRADATION["haze_density"])
        haze_val = np.ones_like(img, dtype=np.float32) * 220
        out = img.astype(np.float32) * (1 - density) + haze_val * density
        return np.clip(out, 0, 255).astype(np.uint8)

    @classmethod
    def apply(cls, img_hr, scale):
        """
        Pipeline lengkap UAV-Specific Degradation [Pers. 2.30]:
          ILR = CJPEG( Rθ( ((IHR ⊗ kmotion) · α) ↓s + nUAV ) )
        """
        img = img_hr.copy()

        # Step 1: Motion blur (IHR ⊗ kmotion)
        if random.random() < DEGRADATION["motion_blur_prob"]:
            img = cls.motion_blur(img)

        # Step 2: Exposure flicker (· α)
        if random.random() < DEGRADATION["exposure_prob"]:
            img = cls.exposure_flicker(img)

        # Step 3: Downsampling (↓s)
        img = cls.downsample(img, scale)

        # Step 4: Noise UAV (+ nUAV)
        if random.random() < DEGRADATION["noise_prob"]:
            img = cls.add_noise_uav(img)

        # Step 5: Haze ringan (opsional)
        if random.random() < DEGRADATION["haze_prob"]:
            img = cls.haze(img)

        # Step 6: Rotasi kamera kecil (Rθ)
        if random.random() < DEGRADATION["rotation_prob"]:
            img = cls.rotate_small(img)

        # Step 7: Kompresi JPEG (CJPEG)
        if random.random() < DEGRADATION["jpeg_prob"]:
            img = cls.jpeg_compress(img)

        return img


# ══════════════════════════════════════════════════════
#  Dataset Training
# ══════════════════════════════════════════════════════
class WeedyRiceDataset(Dataset):
    """
    Dataset WeedyRice-RGBMS-DB untuk training UAV-IRE.
    LR dibuat on-the-fly dari HR menggunakan UAV degradation pipeline.
    Mendukung mask gulma untuk VSD (jika tersedia).
    """

    def __init__(self, hr_dir, lr_dir=None, mask_dir=None,
                 scale=4, patch_size=128, augment=True):
        self.hr_dir     = hr_dir
        self.lr_dir     = lr_dir
        self.mask_dir   = mask_dir
        self.scale      = scale
        self.patch_size = patch_size
        self.lr_patch   = patch_size // scale
        self.augment    = augment

        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        self.files = sorted([
            f for f in os.listdir(hr_dir)
            if f.lower().endswith(exts)
        ])

    def __len__(self):
        return len(self.files)

    def _load_bgr2rgb(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Tidak dapat membaca: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _load_mask(self, fname):
        if self.mask_dir is None:
            return None
        mask_path = os.path.join(self.mask_dir, fname)
        # Coba format mask umum
        for ext in [".png", ".jpg", ".tif"]:
            p = mask_path.rsplit(".", 1)[0] + ext
            if os.path.exists(p):
                m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                return (m > 127).astype(np.float32)[..., np.newaxis]
        return None

    def _random_crop_pair(self, hr, lr):
        """Crop sinkron HR dan LR"""
        h, w = hr.shape[:2]
        ph, pw = self.patch_size, self.patch_size

        if h < ph or w < pw:
            hr = cv2.resize(hr, (max(w, pw), max(h, ph)))
            h, w = hr.shape[:2]

        top  = random.randint(0, h - ph)
        left = random.randint(0, w - pw)
        hr_c = hr[top:top+ph, left:left+pw]

        lt, ll = top // self.scale, left // self.scale
        lph, lpw = self.lr_patch, self.lr_patch
        if lr.shape[0] < lt + lph or lr.shape[1] < ll + lpw:
            lr_c = cv2.resize(hr_c, (lpw, lph), interpolation=cv2.INTER_CUBIC)
        else:
            lr_c = lr[lt:lt+lph, ll:ll+lpw]
        return hr_c, lr_c

    def _augment(self, hr, lr):
        """Random flip dan rotasi 90°"""
        if random.random() > 0.5:
            hr, lr = np.fliplr(hr).copy(), np.fliplr(lr).copy()
        if random.random() > 0.5:
            hr, lr = np.flipud(hr).copy(), np.flipud(lr).copy()
        k = random.randint(0, 3)
        return np.rot90(hr, k).copy(), np.rot90(lr, k).copy()

    def _to_tensor(self, img):
        return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)

    def __getitem__(self, idx):
        fname = self.files[idx]
        hr    = self._load_bgr2rgb(os.path.join(self.hr_dir, fname))

        # Buat LR dari HR menggunakan UAV degradation pipeline
        lr = UAVDegradation.apply(hr, self.scale)

        # Crop
        hr, lr = self._random_crop_pair(hr, lr)

        # Augmentasi
        if self.augment:
            hr, lr = self._augment(hr, lr)

        # Mask gulma (untuk VSD, opsional)
        mask = self._load_mask(fname)
        if mask is not None:
            mask = torch.from_numpy(mask).permute(2, 0, 1)

        lr_t = self._to_tensor(lr)
        hr_t = self._to_tensor(hr)

        if mask is not None:
            # Resize mask ke ukuran HR patch
            mask_patch = F.interpolate(
                mask.unsqueeze(0), size=(self.patch_size, self.patch_size),
                mode="nearest"
            ).squeeze(0)
            return lr_t, hr_t, mask_patch

        return lr_t, hr_t, torch.zeros(1, self.patch_size, self.patch_size)


# ══════════════════════════════════════════════════════
#  Dataset Test/Evaluasi
# ══════════════════════════════════════════════════════
class WeedyRiceTestDataset(Dataset):
    """
    Dataset test — gambar full tanpa crop.
    Untuk eksperimen SEG1–SEG5 (Tabel 3.2 proposal).
    """

    def __init__(self, hr_dir, lr_dir, scale=4):
        self.hr_dir = hr_dir
        self.lr_dir = lr_dir
        self.scale  = scale
        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        self.files  = sorted([
            f for f in os.listdir(hr_dir) if f.lower().endswith(exts)
        ])

    def __len__(self):
        return len(self.files)

    def _load(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)

    def __getitem__(self, idx):
        fname = self.files[idx]
        hr    = self._load(os.path.join(self.hr_dir, fname))
        lr_p  = os.path.join(self.lr_dir, fname)
        if os.path.exists(lr_p):
            lr = self._load(lr_p)
        else:
            # Buat LR dari HR jika tidak ada
            hr_np = (hr.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            lr_np = UAVDegradation.apply(hr_np, self.scale)
            lr    = torch.from_numpy(lr_np.astype(np.float32) / 255.0).permute(2, 0, 1)
        return lr, hr, fname
