"""
inference.py — Inferensi + Segmentasi Gulma (YOLOv8-Seg)
==========================================================
Sesuai Section 3.3 proposal (Eksperimen SEG1–SEG5, Tabel 3.2)

Cara pakai:
  # SR saja (tanpa segmentasi)
  python inference.py --input foto_uav.jpg --ablation SR6 --scale 4

  # SR + Segmentasi YOLOv8-Seg (SEG4)
  python inference.py --input foto_uav.jpg --ablation SR6 --scale 4 --segment

  # Seluruh eksperimen SEG1–SEG5 sekaligus
  python inference.py --input folder_uav/ --all_seg --scale 4

  # Gambar besar dengan tiling (hemat VRAM)
  python inference.py --input foto_besar.tif --ablation SR6 --scale 4 --tile 256
"""

import os
import argparse
import torch
import cv2
import numpy as np
from pathlib import Path

from config import MODEL, SYSTEM, EVAL
from model import UAVIREGenerator
from train import ABLATION_CONFIG, apply_ablation


# ══════════════════════════════════════════════════════
#  Load Model
# ══════════════════════════════════════════════════════
def load_model(ablation, scale, device):
    apply_ablation(ablation)
    MODEL["scale"] = scale
    G = UAVIREGenerator().to(device)
    ckpt_path = f"checkpoints/{ablation}/best_G.pth"
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {ckpt_path}\n"
            f"Jalankan: python train.py --ablation {ablation}"
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    G.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    G.eval()
    print(f"[{ablation}] Model x{scale} dimuat dari {ckpt_path}")
    return G


# ══════════════════════════════════════════════════════
#  Inference
# ══════════════════════════════════════════════════════
def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


def save_image(tensor, path):
    img = tensor.squeeze().permute(1, 2, 0).cpu().numpy()
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, img)
    print(f"  Disimpan: {path}")


@torch.no_grad()
def super_resolve(G, lr_tensor, device, tile=None, scale=4):
    lr = lr_tensor.to(device)
    if tile:
        sr = tiled_inference(G, lr, tile, scale)
    else:
        sr = G(lr)
    return sr.clamp(0, 1)


def tiled_inference(G, lr, tile_size, scale, overlap=32):
    """Tiled inference untuk gambar besar (hemat VRAM)"""
    b, c, h, w = lr.shape
    sr = torch.zeros(b, c, h * scale, w * scale, device=lr.device)
    count = torch.zeros(b, 1, h * scale, w * scale, device=lr.device)
    step = tile_size - overlap

    for top in range(0, h, step):
        for left in range(0, w, step):
            t0 = min(top, h - tile_size)
            l0 = min(left, w - tile_size)
            patch = lr[:, :, t0:t0+tile_size, l0:l0+tile_size]
            sp = G(patch).clamp(0, 1)
            t_o, l_o = t0 * scale, l0 * scale
            ts = tile_size * scale
            sr[:, :, t_o:t_o+ts, l_o:l_o+ts]    += sp
            count[:, :, t_o:t_o+ts, l_o:l_o+ts] += 1

    return sr / count.clamp(min=1)


# ══════════════════════════════════════════════════════
#  Segmentasi YOLOv8-Seg (SEG1–SEG5)
# ══════════════════════════════════════════════════════
def run_segmentation(img_path, yolo_model_path, output_path):
    """
    Jalankan YOLOv8-Seg pada citra SR.
    Sesuai Section 3.3 proposal (Yang dkk., 2025).
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Install ultralytics: pip install ultralytics")
        return None

    model = YOLO(yolo_model_path)
    results = model(img_path, save=False, verbose=False)

    for r in results:
        img_annotated = r.plot()
        cv2.imwrite(output_path, img_annotated)
        print(f"  Segmentasi: {output_path}")

        # Hitung mIoU jika mask tersedia
        if r.masks is not None:
            n_weed = len(r.masks)
            print(f"  Gulma terdeteksi: {n_weed} instance")
        return results
    return None


# ══════════════════════════════════════════════════════
#  Eksperimen SEG1–SEG5 (Tabel 3.2)
# ══════════════════════════════════════════════════════
def run_seg_experiments(input_path, scale, device, yolo_path, out_base):
    """
    SEG1: LR → Segmentasi (baseline)
    SEG2: IRE (SR1) → Segmentasi
    SEG3: UAV-IRE ablasi → Segmentasi
    SEG4: UAV-IRE lengkap (SR6) → Segmentasi
    SEG5: HR → Segmentasi (upper bound)
    """
    p = Path(input_path)
    files = list(p.glob("*.jpg")) + list(p.glob("*.png")) + \
            list(p.glob("*.tif")) if p.is_dir() else [p]

    seg_map = {
        "SEG1": ("LR",  None),      # LR langsung
        "SEG2": ("SR2", "SR1"),     # IRE baseline
        "SEG4": ("SR6", "SR6"),     # UAV-IRE lengkap
        "SEG5": ("HR",  None),      # HR upper bound
    }

    for f in files:
        print(f"\n>>> {f.name}")
        lr_t = load_image(str(f))

        for seg_exp, (label, ablation) in seg_map.items():
            out_dir = os.path.join(out_base, seg_exp)
            os.makedirs(out_dir, exist_ok=True)
            stem = f.stem

            if label == "LR":
                # SEG1: segmentasi langsung pada LR
                lr_path = os.path.join(out_dir, f"{stem}_LR.png")
                save_image(lr_t, lr_path)
                input_for_seg = lr_path
            elif label == "HR":
                # SEG5: gunakan gambar original sebagai HR
                input_for_seg = str(f)
            else:
                # SR model
                G = load_model(ablation, scale, device)
                sr = super_resolve(G, lr_t, device, scale=scale)
                sr_path = os.path.join(out_dir, f"{stem}_{ablation}_x{scale}.png")
                save_image(sr, sr_path)
                input_for_seg = sr_path

            # Jalankan YOLOv8-Seg
            seg_out = os.path.join(out_dir, f"{stem}_{seg_exp}_seg.png")
            run_segmentation(input_for_seg, yolo_path, seg_out)


# ══════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inferensi UAV-IRE + Segmentasi Gulma YOLOv8-Seg"
    )
    parser.add_argument("--input",      type=str, required=True)
    parser.add_argument("--ablation",   type=str, default="SR6",
                        choices=list(ABLATION_CONFIG.keys()))
    parser.add_argument("--scale",      type=int, default=4, choices=[2, 4, 8])
    parser.add_argument("--output_dir", type=str, default="outputs/inference")
    parser.add_argument("--tile",       type=int, default=None,
                        help="Ukuran tile untuk gambar besar (px LR). Default=None")
    parser.add_argument("--segment",    action="store_true",
                        help="Jalankan YOLOv8-Seg setelah SR")
    parser.add_argument("--all_seg",    action="store_true",
                        help="Jalankan semua eksperimen SEG1–SEG5 (Tabel 3.2)")
    parser.add_argument("--yolo",       type=str, default=EVAL["yolo_model"])
    args = parser.parse_args()

    device = torch.device(SYSTEM["device"])
    os.makedirs(args.output_dir, exist_ok=True)

    if args.all_seg:
        run_seg_experiments(args.input, args.scale, device,
                            args.yolo, args.output_dir)
    else:
        # Inference SR biasa
        p = Path(args.input)
        files = list(p.glob("*.jpg")) + list(p.glob("*.png")) + \
                list(p.glob("*.tif")) if p.is_dir() else [p]

        G = load_model(args.ablation, args.scale, device)

        for f in files:
            print(f">>> {f.name}")
            lr_t = load_image(str(f))
            sr   = super_resolve(G, lr_t, device, args.tile, args.scale)

            out_path = os.path.join(
                args.output_dir,
                f"{f.stem}_{args.ablation}_x{args.scale}_SR.png"
            )
            save_image(sr, out_path)

            if args.segment:
                seg_path = out_path.replace("_SR.png", "_SEG.png")
                run_segmentation(out_path, args.yolo, seg_path)
