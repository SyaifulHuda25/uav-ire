"""
evaluate.py — Evaluasi Kinerja UAV-IRE
=========================================
Sesuai Section 3.4 proposal (Tabel 3.1 & 3.2)

Cara pakai:
  # Evaluasi satu model
  python evaluate.py --ablation SR6 --scale 4

  # Seluruh ablation (Tabel 3.1: SR1–SR6)
  python evaluate.py --all_ablation

  # Ringkasan tabel hasil (untuk tulis di tesis)
  python evaluate.py --summary
"""

import os
import csv
import argparse
import logging
import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader

from config import DATA, MODEL, EVAL, SYSTEM
from model import UAVIREGenerator
from dataset import WeedyRiceTestDataset
from metrics import MetricTracker, psnr as calc_psnr, ssim as calc_ssim
from train import ABLATION_CONFIG, apply_ablation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


def load_generator(checkpoint_path, ablation, scale, device):
    apply_ablation(ablation)
    MODEL["scale"] = scale
    G = UAVIREGenerator().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    G.load_state_dict(state)
    G.eval()
    return G


def save_comparison(lr, sr, hr, fname, out_dir, scale, ablation):
    """Simpan LR (upscaled) | SR | HR untuk visualisasi tesis"""
    def to_np(t):
        img = t.squeeze().permute(1, 2, 0).cpu().numpy()
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    lr_np = to_np(lr)
    sr_np = to_np(sr)
    hr_np = to_np(hr)
    h, w  = hr_np.shape[:2]

    lr_up = cv2.resize(lr_np, (w, h), interpolation=cv2.INTER_NEAREST)

    def add_label(img, text):
        img = img.copy()
        cv2.rectangle(img, (0, 0), (w, 35), (0, 0, 0), -1)
        cv2.putText(img, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        return img

    row = np.hstack([
        add_label(lr_up, f"LR (x{scale})"),
        add_label(sr_np, f"SR ({ablation})"),
        add_label(hr_np, "HR (GT)"),
    ])
    os.makedirs(out_dir, exist_ok=True)
    stem = fname.rsplit(".", 1)[0]
    cv2.imwrite(os.path.join(out_dir, f"{stem}_{ablation}_x{scale}.png"), row)


@torch.no_grad()
def evaluate_one(ablation, scale, device):
    """Evaluasi satu konfigurasi ablation → PSNR, SSIM"""
    ckpt = f"checkpoints/{ablation}/best_G.pth"
    if not os.path.exists(ckpt):
        log.warning(f"Checkpoint tidak ditemukan: {ckpt} — skip")
        return None

    G = load_generator(ckpt, ablation, scale, device)
    tracker = MetricTracker(device)

    hr_dir = DATA.get("test_hr", DATA["val_hr"])
    lr_dir = DATA.get("test_lr", DATA["val_lr"])
    out_dir = os.path.join(DATA["output_dir"], ablation, f"x{scale}")

    dataset = WeedyRiceTestDataset(hr_dir, lr_dir, scale=scale)
    loader  = DataLoader(dataset, batch_size=1, shuffle=False)

    per_img = []
    for lr_img, hr_img, fname in loader:
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)
        sr = G(lr_img).clamp(0, 1)
        tracker.update(sr, hr_img)

        p = calc_psnr(sr, hr_img)
        s = calc_ssim(sr, hr_img)
        per_img.append((fname[0], round(p, 2), round(s, 4)))
        log.info(f"  {fname[0]:30s}  PSNR={p:.2f}  SSIM={s:.4f}")

        if EVAL["save_images"]:
            save_comparison(lr_img, sr, hr_img, fname[0], out_dir, scale, ablation)

    summary = tracker.summary()
    log.info(
        f"\n[{ablation}] x{scale} Rata-rata — "
        f"PSNR={summary['psnr']:.2f} dB | SSIM={summary['ssim']:.4f}"
    )
    return summary, per_img


def run_all_ablation(scale, device):
    """Jalankan SR1–SR6 dan cetak tabel ringkasan (Tabel 3.1)"""
    results = {}
    for exp in ABLATION_CONFIG:
        log.info(f"\n{'='*50}\nEksperimen: {exp} — {ABLATION_CONFIG[exp]['desc']}")
        out = evaluate_one(exp, scale, device)
        if out:
            results[exp] = out[0]

    # Tabel ringkasan sesuai format Tabel 3.1
    log.info("\n" + "=" * 55)
    log.info(f"{'Eksperimen':<8} {'Deskripsi':<30} {'PSNR':>8} {'SSIM':>8}")
    log.info("-" * 55)
    for exp, sm in results.items():
        desc = ABLATION_CONFIG[exp]["desc"]
        log.info(f"{exp:<8} {desc:<30} {sm['psnr']:>8.2f} {sm['ssim']:>8.4f}")

    # Simpan CSV
    csv_path = os.path.join(DATA["output_dir"], f"ablation_results_x{scale}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Eksperimen", "Deskripsi", "PSNR_dB", "SSIM"])
        for exp, sm in results.items():
            w.writerow([exp, ABLATION_CONFIG[exp]["desc"],
                        round(sm["psnr"], 2), round(sm["ssim"], 4)])
    log.info(f"\nHasil disimpan ke {csv_path}")
    return results


def run_multi_scale(ablation, device):
    """Evaluasi satu model pada x2, x4, x8"""
    for scale in EVAL["test_scales"]:
        MODEL["scale"] = scale
        evaluate_one(ablation, scale, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", type=str, default="SR6",
                        choices=list(ABLATION_CONFIG.keys()))
    parser.add_argument("--scale", type=int, default=MODEL["scale"],
                        choices=[2, 4, 8])
    parser.add_argument("--all_ablation", action="store_true",
                        help="Jalankan SR1–SR6 sekaligus (Tabel 3.1)")
    parser.add_argument("--multi_scale", action="store_true",
                        help="Evaluasi x2, x4, x8 untuk satu ablation")
    args = parser.parse_args()

    os.makedirs(DATA["output_dir"], exist_ok=True)
    device = torch.device(SYSTEM["device"])

    if args.all_ablation:
        run_all_ablation(args.scale, device)
    elif args.multi_scale:
        run_multi_scale(args.ablation, device)
    else:
        evaluate_one(args.ablation, args.scale, device)
