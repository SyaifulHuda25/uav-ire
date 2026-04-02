"""
train.py — Training Loop UAV-IRE
==================================
Sesuai Section 3.2 proposal tesis

Cara pakai:
  # Training normal (SR6 — model lengkap)
  python train.py

  # Ablation study (Tabel 3.1)
  python train.py --ablation SR2   # tanpa NRDB
  python train.py --ablation SR3   # tanpa MBCM
  python train.py --ablation SR4   # tanpa EGA
  python train.py --ablation SR5   # tanpa VSD
  python train.py --ablation SR1   # IRE baseline
"""

import os
import csv
import random
import logging
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from config import DATA, TRAIN, SYSTEM, MODEL
from model import UAVIREGenerator, PatchGANDiscriminator, VSD
from dataset import WeedyRiceDataset
from losses import UAVIRELoss
from metrics import MetricTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("outputs/train.log"),
    ]
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════
#  Konfigurasi Ablation Study (Tabel 3.1)
# ══════════════════════════════════════════════════════
ABLATION_CONFIG = {
    "SR1": dict(use_nrdb=False, use_mbcm=False, use_ega=False, use_vsd=False,
                desc="IRE Baseline"),
    "SR2": dict(use_nrdb=False, use_mbcm=True,  use_ega=True,  use_vsd=True,
                desc="UAV-IRE tanpa NRDB"),
    "SR3": dict(use_nrdb=True,  use_mbcm=False, use_ega=True,  use_vsd=True,
                desc="UAV-IRE tanpa MBCM"),
    "SR4": dict(use_nrdb=True,  use_mbcm=True,  use_ega=False, use_vsd=True,
                desc="UAV-IRE tanpa EGA"),
    "SR5": dict(use_nrdb=True,  use_mbcm=True,  use_ega=True,  use_vsd=False,
                desc="UAV-IRE tanpa VSD"),
    "SR6": dict(use_nrdb=True,  use_mbcm=True,  use_ega=True,  use_vsd=True,
                desc="UAV-IRE Lengkap"),
}


def apply_ablation(config_key):
    """Terapkan konfigurasi ablation ke MODEL dict"""
    cfg = ABLATION_CONFIG[config_key]
    MODEL["use_nrdb"] = cfg["use_nrdb"]
    MODEL["use_mbcm"] = cfg["use_mbcm"]
    MODEL["use_ega"]  = cfg["use_ega"]
    MODEL["use_vsd"]  = cfg["use_vsd"]
    log.info(f"Ablation: {config_key} — {cfg['desc']}")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_dirs(exp_name):
    for d in [DATA["output_dir"], SYSTEM["log_dir"],
              f"checkpoints/{exp_name}"]:
        os.makedirs(d, exist_ok=True)


def save_checkpoint(state, path):
    torch.save(state, path)
    log.info(f"Checkpoint: {path}")


def load_checkpoint(path, model, optimizer=None):
    ckpt = torch.load(path, map_location=SYSTEM["device"])
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt.get("epoch", 0)


def build_dataloaders(scale):
    train_ds = WeedyRiceDataset(
        hr_dir    = DATA["train_hr"],
        lr_dir    = DATA.get("train_lr"),
        mask_dir  = DATA.get("train_mask"),
        scale     = scale,
        patch_size = TRAIN["patch_size"],
        augment   = True,
    )
    val_ds = WeedyRiceDataset(
        hr_dir    = DATA["val_hr"],
        lr_dir    = DATA.get("val_lr"),
        mask_dir  = DATA.get("val_mask"),
        scale     = scale,
        patch_size = TRAIN["patch_size"] * 2,
        augment   = False,
    )
    train_loader = DataLoader(
        train_ds, batch_size=TRAIN["batch_size"],
        shuffle=True, num_workers=TRAIN["num_workers"],
        pin_memory=False, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=TRAIN["num_workers"],
    )
    return train_loader, val_loader


def pretrain_generator(G, train_loader, device, epochs):
    """Pre-train generator dengan SmoothL1 saja (tanpa adversarial)"""
    log.info(f"Pre-training generator {epochs} epoch...")
    opt = torch.optim.Adam(G.parameters(), lr=TRAIN["lr_g"])
    scaler = GradScaler(enabled=SYSTEM["amp"])

    for ep in range(1, epochs + 1):
        G.train(); total = 0
        for lr_img, hr_img, _ in train_loader:
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            opt.zero_grad()
            with autocast(enabled=SYSTEM["amp"]):
                sr = G(lr_img)
                loss = F.smooth_l1_loss(sr, hr_img)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            total += loss.item()
        log.info(f"[Pretrain {ep}/{epochs}] SmoothL1={total/len(train_loader):.4f}")


def train_one_epoch(epoch, G, D, vsd_model, train_loader,
                    opt_g, opt_d, criterion, scaler, device, use_vsd):
    G.train(); D.train()
    if vsd_model: vsd_model.train()
    m = {"g_total": 0, "rec": 0, "perc": 0, "adv": 0, "edge": 0, "vsd": 0, "d_loss": 0}

    for i, batch in enumerate(train_loader):
        lr_img, hr_img, mask = batch
        lr_img = lr_img.to(device)
        hr_img = hr_img.to(device)
        mask   = mask.to(device) if mask is not None else None
        if mask is not None and mask.sum() < 10:
            mask = None   # abaikan mask kosong

        # ── Train Discriminator ──────────────────────
        opt_d.zero_grad()
        with autocast(enabled=SYSTEM["amp"]):
            sr = G(lr_img)
            real_patch = D(hr_img)
            fake_patch = D(sr.detach())
            d_loss = criterion.discriminator_loss(real_patch, fake_patch)

            if use_vsd and vsd_model:
                real_vsd = vsd_model.forward_global(hr_img)
                fake_vsd = vsd_model.forward_global(sr.detach())
                from losses import VSDLoss
                vsd_l_fn = VSDLoss()
                d_loss = d_loss + 0.1 * vsd_l_fn.global_adv_loss_d(real_vsd, fake_vsd)

        scaler.scale(d_loss).backward()
        scaler.step(opt_d)

        # ── Train Generator ──────────────────────────
        opt_g.zero_grad()
        with autocast(enabled=SYSTEM["amp"]):
            sr = G(lr_img)
            fake_patch = D(sr)
            real_patch = D(hr_img)
            g_loss, g_log = criterion.generator_loss(
                sr, hr_img, fake_patch, real_patch,
                vsd_model=vsd_model if use_vsd else None,
                mask=mask,
            )
        scaler.scale(g_loss).backward()
        scaler.step(opt_g)
        scaler.update()

        m["g_total"] += g_loss.item()
        m["d_loss"]  += d_loss.item()
        for k, v in g_log.items():
            m[k] += v

        if (i + 1) % 50 == 0:
            log.info(
                f"[Ep{epoch} | {i+1}/{len(train_loader)}] "
                f"G={g_loss.item():.4f} D={d_loss.item():.4f} "
                f"rec={g_log['rec']:.4f} edge={g_log['edge']:.4f}"
            )

    n = len(train_loader)
    return {k: v / n for k, v in m.items()}


@torch.no_grad()
def validate(G, val_loader, device):
    G.eval()
    tracker = MetricTracker(device)
    for lr_img, hr_img, _ in val_loader:
        lr_img, hr_img = lr_img.to(device), hr_img.to(device)
        sr = G(lr_img).clamp(0, 1)
        tracker.update(sr, hr_img)
    return tracker.summary()


def main(ablation="SR6"):
    set_seed(SYSTEM["seed"])
    apply_ablation(ablation)
    make_dirs(ablation)

    device = torch.device(SYSTEM["device"])
    scale  = MODEL["scale"]
    use_vsd = MODEL["use_vsd"]

    log.info(f"=== UAV-IRE Training | Ablation={ablation} | Scale=x{scale} | Device={device} ===")

    # Build model
    G   = UAVIREGenerator().to(device)
    D   = PatchGANDiscriminator().to(device)
    vsd = VSD().to(device) if use_vsd else None

    # Optimizers
    vsd_params = list(vsd.parameters()) if vsd else []
    opt_g = torch.optim.Adam(
        list(G.parameters()) + vsd_params,
        lr=TRAIN["lr_g"], betas=TRAIN["betas"]
    )
    opt_d = torch.optim.Adam(D.parameters(), lr=TRAIN["lr_d"], betas=TRAIN["betas"])
    sched_g = torch.optim.lr_scheduler.MultiStepLR(
        opt_g, milestones=TRAIN["milestones"], gamma=TRAIN["gamma"]
    )
    sched_d = torch.optim.lr_scheduler.MultiStepLR(
        opt_d, milestones=TRAIN["milestones"], gamma=TRAIN["gamma"]
    )

    start_epoch = 1
    if TRAIN["resume_g"]:
        start_epoch = load_checkpoint(TRAIN["resume_g"], G, opt_g) + 1

    train_loader, val_loader = build_dataloaders(scale)
    criterion = UAVIRELoss(device)
    scaler    = GradScaler(enabled=SYSTEM["amp"])

    # Pre-training
    if start_epoch == 1 and TRAIN["pretrain_epochs"] > 0:
        pretrain_generator(G, train_loader, device, TRAIN["pretrain_epochs"])
        save_checkpoint({"model": G.state_dict(), "epoch": 0},
                        f"checkpoints/{ablation}/pretrained_G.pth")

    # CSV log
    csv_path = f"outputs/train_{ablation}.csv"
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "g_loss", "d_loss", "rec", "perc", "adv", "edge", "vsd", "psnr", "ssim"]
        )

    best_psnr = 0
    for epoch in range(start_epoch, TRAIN["epochs"] + 1):
        train_m = train_one_epoch(
            epoch, G, D, vsd, train_loader,
            opt_g, opt_d, criterion, scaler, device, use_vsd
        )
        sched_g.step(); sched_d.step()

        if epoch % TRAIN["val_every"] == 0:
            val_m = validate(G, val_loader, device)
            log.info(
                f"[Val Ep{epoch}] PSNR={val_m['psnr']:.2f} SSIM={val_m['ssim']:.4f}"
            )
            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow([
                    epoch,
                    round(train_m["g_total"], 4), round(train_m["d_loss"], 4),
                    round(train_m["rec"],   4), round(train_m["perc"],  4),
                    round(train_m["adv"],   4), round(train_m["edge"],  4),
                    round(train_m["vsd"],   4),
                    round(val_m["psnr"], 2), round(val_m["ssim"], 4),
                ])

            if val_m["psnr"] > best_psnr:
                best_psnr = val_m["psnr"]
                save_checkpoint(
                    {"model": G.state_dict(), "epoch": epoch, "psnr": best_psnr},
                    f"checkpoints/{ablation}/best_G.pth"
                )

        if epoch % TRAIN["save_every"] == 0:
            save_checkpoint(
                {"model": G.state_dict(), "optimizer": opt_g.state_dict(), "epoch": epoch},
                f"checkpoints/{ablation}/G_ep{epoch}.pth"
            )

    log.info(f"Selesai! Best PSNR={best_psnr:.2f} dB | Ablation={ablation}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ablation", type=str, default="SR6",
        choices=list(ABLATION_CONFIG.keys()),
        help="Pilih eksperimen ablation (Tabel 3.1): SR1–SR6"
    )
    args = parser.parse_args()
    main(args.ablation)
