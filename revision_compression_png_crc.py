#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import json
import math
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms

from pytorch_msssim import ms_ssim
import imagecodecs

# ---- your model import ----
from newvariabletcm import GPT_TCMDarker

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

to_tensor = transforms.ToTensor()


# -------------------------
# Root resolving (nested folder fix)
# -------------------------
def looks_like_imagefolder_root(root: Path) -> bool:
    if not root.exists() or not root.is_dir():
        return False
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if len(subdirs) < 2:
        return False

    def has_img(d: Path) -> bool:
        for fp in d.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                return True
        return False

    return sum(has_img(d) for d in subdirs) >= 2


def resolve_root_auto_nested(root: Path) -> Path:
    """Handle root/root_name/... nesting or single inner folder."""
    root = Path(root)
    if looks_like_imagefolder_root(root):
        return root

    cand = root / root.name
    if cand.exists() and looks_like_imagefolder_root(cand):
        print(f"[auto_root] nested detected, use: {cand}")
        return cand

    subs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    if len(subs) == 1 and looks_like_imagefolder_root(subs[0]):
        print(f"[auto_root] single inner detected, use: {subs[0]}")
        return subs[0]

    raise RuntimeError(f"Cannot resolve ImageFolder root under: {root}")


# -------------------------
# Metrics (PSNR / MS-SSIM)
# -------------------------
def psnr(a: torch.Tensor, b: torch.Tensor, max_val: int = 255, eps: float = 1e-8) -> float:
    """
    a,b: (1,C,H,W) float tensor in [0, max_val]
    """
    mse = (a - b).pow(2).mean()
    v = 20 * math.log10(max_val) - 10 * torch.log10(mse + eps)
    return float(v.item())


def compute_metrics(org01: torch.Tensor, rec01: torch.Tensor, max_val: int = 255) -> Dict[str, float]:
    """
    org01, rec01: (1,C,H,W) float in [0,1]
    output: psnr-rgb, ms-ssim-rgb
    """
    org = (org01 * max_val).clamp(0, max_val).round()
    rec = (rec01 * max_val).clamp(0, max_val).round()

    if not torch.isfinite(org).all() or not torch.isfinite(rec).all():
        return {"psnr-rgb": 0.0, "ms-ssim-rgb": 0.0}

    p = psnr(org, rec, max_val)

    try:
        m = ms_ssim(org, rec, data_range=max_val, size_average=True)
        m = float(m.item())
        if not math.isfinite(m):
            m = 0.0
    except Exception as e:
        print(f"[MS-SSIM ERROR] {e}")
        m = 0.0

    return {"psnr-rgb": p, "ms-ssim-rgb": m}


# -------------------------
# bpp helpers
# -------------------------
def bytes_len_of_strings(strings_obj) -> int:
    """
    Robustly sum byte lengths from out['strings'].
    Supports bytes / list[bytes] / list[list[bytes]] / tuple...
    """
    if strings_obj is None:
        return 0
    if isinstance(strings_obj, (bytes, bytearray, memoryview)):
        return len(strings_obj)
    if isinstance(strings_obj, (list, tuple)):
        return sum(bytes_len_of_strings(x) for x in strings_obj)
    raise TypeError(f"Unsupported strings type: {type(strings_obj)}")


# -------------------------
# PIL/Tensor conversion
# -------------------------
def pil_to_tensor01(pil_img: Image.Image, device: str) -> torch.Tensor:
    x = to_tensor(pil_img).unsqueeze(0).to(device=device, dtype=torch.float32)
    return x.clamp(0, 1)


# -------------------------
# JPEG / JPEG2000 encode/decode (bytes + recon)
# -------------------------
def jpeg_encode_bytes(pil_img: Image.Image, quality: int) -> bytes:
    import io
    quality = int(max(1, min(95, quality)))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    b = buf.getvalue()
    buf.close()
    return b


def jpeg_decode_bytes(b: bytes) -> Image.Image:
    import io
    buf = io.BytesIO(b)
    img = Image.open(buf).convert("RGB")
    img.load()
    buf.close()
    return img


def jp2_encode_bytes(pil_img: Image.Image, level: int) -> bytes:
    np_img = np.array(pil_img).astype(np.uint8)
    return imagecodecs.jpeg2k_encode(np_img, reversible=False, level=int(level))


def jp2_decode_bytes(b: bytes) -> Image.Image:
    dec = imagecodecs.jpeg2k_decode(b)
    return Image.fromarray(dec).convert("RGB")


# -------------------------
# MODEL compress/decompress (return recon + bytes + padded_shape)
# -------------------------
@torch.no_grad()
def compress_model_recon_and_bytes(
    model: GPT_TCMDarker,
    pil_img: Image.Image,
    lam: float,
    pad_multiple: int = 256
) -> Tuple[Image.Image, int, Tuple[int, int]]:
    """
    Returns:
      rec_pil: reconstructed image cropped to original size
      bit_bytes: total bitstream bytes from out['strings']
      padded_hw: (H_pad, W_pad)
    """
    w, h = pil_img.size
    pad_w = (pad_multiple - w % pad_multiple) % pad_multiple
    pad_h = (pad_multiple - h % pad_multiple) % pad_multiple
    padded = ImageOps.expand(pil_img, border=(0, 0, pad_w, pad_h), fill=0)
    Wp, Hp = padded.size

    x = to_tensor(padded).to(DEVICE).unsqueeze(0)

    def lambda_to_entropy(lam,
                          min_x=0, max_x=24,
                          min_val=0.005, max_val=0.5,
                          gamma=1.2):
        lam_t = torch.tensor(float(lam), dtype=torch.float32, device=DEVICE)
        lam_t = torch.clamp(lam_t, min_val, max_val)
        log_ratio = torch.log(lam_t / min_val)
        base = torch.log(torch.tensor(max_val / min_val, device=DEVICE))
        r = (log_ratio / base).clamp(min=0) ** (1.0 / gamma)
        x = r * (max_x - min_x) + min_x
        return x

    level = torch.ones(1, 1, device=DEVICE) * lambda_to_entropy(lam)
    out = model.compress(x, None, level)
    bit_bytes = bytes_len_of_strings(out["strings"])

    x_hat = model.decompress(out["strings"], out["shape"],
                             torch.tensor(out["level"]).to(x.device))["x_hat"]
    rec = x_hat[0].clamp(0, 1)
    rec_pil = Image.fromarray((rec.detach().cpu().numpy().transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8))
    if rec_pil.mode != "RGB":
        rec_pil = rec_pil.convert("RGB")

    rec_pil = rec_pil.crop((0, 0, w, h))
    return rec_pil, bit_bytes, (Hp, Wp)


# -------------------------
# iteration (keep nested subfolders under each class)
# -------------------------
def iter_images(src_root: Path):
    """
    yields: class_name, class_dir, file_path, rel_path_under_class_dir
    """
    for cls_dir in sorted([p for p in src_root.iterdir() if p.is_dir()]):
        for fp in cls_dir.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                rel = fp.relative_to(cls_dir)
                yield cls_dir.name, cls_dir, fp, rel


# -------------------------
# running stats
# -------------------------
def stat_init():
    return {"count": 0, "sum_bpp": 0.0, "sum_bpp_padded": 0.0, "sum_psnr": 0.0, "sum_ms_ssim": 0.0, "sum_bytes": 0.0}

def stat_update(st, bpp, bpp_padded, psnr_v, ms_v, nbytes):
    st["count"] += 1
    st["sum_bpp"] += float(bpp)
    st["sum_bpp_padded"] += float(bpp_padded)
    st["sum_psnr"] += float(psnr_v)
    st["sum_ms_ssim"] += float(ms_v)
    st["sum_bytes"] += float(nbytes)

def stat_finalize(st):
    c = max(1, st["count"])
    return {
        "count": int(st["count"]),
        "avg_bpp": st["sum_bpp"] / c,
        "avg_bpp_padded": st["sum_bpp_padded"] / c,
        "avg_psnr": st["sum_psnr"] / c,
        "avg_ms_ssim": st["sum_ms_ssim"] / c,
        "avg_bytes": st["sum_bytes"] / c,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", type=str, required=True, help="ImageFolder root (class subfolders)")
    ap.add_argument("--dst_root", type=str, required=True, help="Output ImageFolder root")
    ap.add_argument("--compression_type", type=str, required=True, choices=["MODEL", "JPEG", "JPEG2000"])
    ap.add_argument("--out_ext", type=str, default=".png", help="Output extension, default .png (lossless container)")

    ap.add_argument("--ckpt", type=str, default="", help="MODEL ckpt path (required if MODEL)")
    ap.add_argument("--lam", type=float, default=0.4, help="MODEL lambda")
    ap.add_argument("--jpeg_quality", type=int, default=95)
    ap.add_argument("--jp2_level", type=int, default=1)

    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max_images", type=int, default=0, help="Debug: limit number of processed images (0=all)")
    ap.add_argument("--report_name", type=str, default="compression_report.json")
    ap.add_argument("--per_image_csv", type=str, default="compression_per_image.csv")
    args = ap.parse_args()

    src_root = resolve_root_auto_nested(Path(args.src_root))
    dst_root = Path(args.dst_root)

    if dst_root.exists():
        if args.overwrite:
            import shutil
            shutil.rmtree(dst_root)
        else:
            raise RuntimeError(f"dst_root exists: {dst_root} (use --overwrite)")
    dst_root.mkdir(parents=True, exist_ok=True)

    # load model if needed
    model = None
    if args.compression_type == "MODEL":
        if not args.ckpt:
            raise ValueError("--ckpt is required for compression_type=MODEL")
        print("[MODEL] loading ...")
        model = GPT_TCMDarker().to(DEVICE)
        ckpt = torch.load(args.ckpt, map_location=DEVICE)
        sd = ckpt.get("state_dict", ckpt)
        compat = {k: v for k, v in sd.items()
                  if k in model.state_dict() and v.shape == model.state_dict()[k].shape}
        model.load_state_dict({**model.state_dict(), **compat})
        model.update(force=True)
        model.eval()
        print(f"[MODEL] loaded params: {len(compat)}")
        ckpt = None

    out_ext = args.out_ext if args.out_ext.startswith(".") else ("." + args.out_ext)

    # prepare per-image CSV
    csv_path = dst_root / args.per_image_csv
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_f)
    csv_w.writerow([
        "class", "src_path", "dst_path",
        "W", "H", "W_pad", "H_pad",
        "bytes", "bpp", "bpp_padded",
        "psnr", "ms_ssim"
    ])

    overall = stat_init()
    per_class: Dict[str, dict] = {}

    n = 0
    for cls_name, cls_dir, fp, rel in iter_images(src_root):
        # stop if max_images
        if args.max_images and n >= args.max_images:
            break

        # output path: keep nested rel structure inside each class
        out_dir = dst_root / cls_name / rel.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_fp = (out_dir / rel.name).with_suffix(out_ext)

        im = Image.open(fp).convert("RGB")
        W, H = im.size

        # compress -> get recon + bitstream bytes
        if args.compression_type == "JPEG":
            b = jpeg_encode_bytes(im, quality=args.jpeg_quality)
            rec = jpeg_decode_bytes(b)
            bit_bytes = len(b)
            Wp, Hp = W, H
        elif args.compression_type == "JPEG2000":
            b = jp2_encode_bytes(im, level=args.jp2_level)
            rec = jp2_decode_bytes(b)
            bit_bytes = len(b)
            Wp, Hp = W, H
        else:
            rec, bit_bytes, (Hp, Wp) = compress_model_recon_and_bytes(model, im, lam=args.lam)

        # save recon
        rec.save(out_fp)

        # metrics on ORIGINAL size (no padding)
        org_t = pil_to_tensor01(im, DEVICE)     # (1,3,H,W)
        rec_t = pil_to_tensor01(rec, DEVICE)    # (1,3,H,W)
        m = compute_metrics(org_t, rec_t, max_val=255)
        p_val = m["psnr-rgb"]
        ms_val = m["ms-ssim-rgb"]

        # bpp: by original pixels (common) + by padded pixels (for MODEL padding overhead visibility)
        bpp = (bit_bytes * 8.0) / (W * H)
        bpp_padded = (bit_bytes * 8.0) / (Wp * Hp)

        # update stats
        if cls_name not in per_class:
            per_class[cls_name] = stat_init()
        stat_update(overall, bpp, bpp_padded, p_val, ms_val, bit_bytes)
        stat_update(per_class[cls_name], bpp, bpp_padded, p_val, ms_val, bit_bytes)

        # write per-image
        csv_w.writerow([
            cls_name, str(fp), str(out_fp),
            W, H, Wp, Hp,
            int(bit_bytes), f"{bpp:.6f}", f"{bpp_padded:.6f}",
            f"{p_val:.4f}", f"{ms_val:.6f}"
        ])

        n += 1
        if n % 2000 == 0:
            print(f"[{args.compression_type}] processed {n} images | "
                  f"avg_bpp={stat_finalize(overall)['avg_bpp']:.4f} | "
                  f"avg_psnr={stat_finalize(overall)['avg_psnr']:.3f} | "
                  f"avg_ms-ssim={stat_finalize(overall)['avg_ms_ssim']:.4f}")

    csv_f.close()

    report = {
        "codec": args.compression_type,
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "params": {
            "lam": float(args.lam),
            "jpeg_quality": int(args.jpeg_quality),
            "jp2_level": int(args.jp2_level),
            "out_ext": out_ext,
            "device": DEVICE,
        },
        "overall": stat_finalize(overall),
        "per_class": {k: stat_finalize(v) for k, v in per_class.items()},
        "files": {
            "per_image_csv": str(csv_path),
        }
    }

    report_path = dst_root / args.report_name
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Done.")
    print(f"Total images: {n}")
    print(f"Report: {report_path}")
    print(f"Per-image CSV: {csv_path}")
    print(f"Overall: bpp={report['overall']['avg_bpp']:.4f}, "
          f"psnr={report['overall']['avg_psnr']:.3f}, "
          f"ms-ssim={report['overall']['avg_ms_ssim']:.4f}")


if __name__ == "__main__":
    main()
