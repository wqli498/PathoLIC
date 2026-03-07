#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nnU-Net dataset compression (ONE full variant per codec, no 2/3/4):
- compress imagesTr + imagesTs (full)
- copy labelsTr + labelsTs
- write compression_per_image.csv + compression_report.json
- report per-split (imagesTr/imagesTs) + overall

Supports:
  - MODEL (PathoLIC): --compression_type MODEL --ckpt ... --lam 0.4
  - JPEG:             --compression_type JPEG  --jpeg_quality 95

Example:
  python -u revision_nnunet_compress_png.py \
    --data_dirs /public_bme2/bme-dgshen/WeiqiLi/nnunet_raw/Dataset057_PanNuke \
               /public_bme2/bme-dgshen/WeiqiLi/nnunet_raw/Dataset058_OtherNucleiSegMerged \
    --output_base /public_bme2/bme-dgshen/WeiqiLi/nnunet_raw \
    --compression_type MODEL --lam 0.4 --ckpt /path/to/checkpoint.pth.tar --overwrite

  python -u revision_nnunet_compress_png.py \
    --data_dirs ... \
    --output_base ... \
    --compression_type JPEG --jpeg_quality 95 --overwrite
"""

import os
import csv
import json
import math
import time
import shutil
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
from PIL import Image, ImageOps, ImageFile, PngImagePlugin
import torch
from torchvision import transforms
from pytorch_msssim import ms_ssim

# ---- your model ----
from newvariabletcm import GPT_TCMDarker

# PIL safety
ImageFile.LOAD_TRUNCATED_IMAGES = True
PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
to_tensor = transforms.ToTensor()


# -------------------------
# stats
# -------------------------
def stat_init() -> Dict[str, Any]:
    return {
        "count": 0,
        "sum_bytes": 0.0,
        "sum_bpp": 0.0,
        "sum_bpp_padded": 0.0,
        "sum_psnr": 0.0,
        "sum_ms_ssim": 0.0,
    }

def stat_update(st: Dict[str, Any], nbytes: int, bpp: float, bpp_padded: float, psnr_v: float, ms_v: float):
    st["count"] += 1
    st["sum_bytes"] += float(nbytes)
    st["sum_bpp"] += float(bpp)
    st["sum_bpp_padded"] += float(bpp_padded)
    st["sum_psnr"] += float(psnr_v)
    st["sum_ms_ssim"] += float(ms_v)

def stat_finalize(st: Dict[str, Any]) -> Dict[str, Any]:
    c = max(1, int(st["count"]))
    return {
        "count": int(st["count"]),
        "avg_bytes": st["sum_bytes"] / c,
        "avg_bpp": st["sum_bpp"] / c,
        "avg_bpp_padded": st["sum_bpp_padded"] / c,
        "avg_psnr": st["sum_psnr"] / c,
        "avg_ms_ssim": st["sum_ms_ssim"] / c,
    }


# -------------------------
# metrics: PSNR / MS-SSIM
# -------------------------
def psnr(a255: torch.Tensor, b255: torch.Tensor, max_val: int = 255, eps: float = 1e-8) -> float:
    mse = (a255 - b255).pow(2).mean()
    v = 20 * math.log10(max_val) - 10 * torch.log10(mse + eps)
    return float(v.item())

def compute_metrics(org01: torch.Tensor, rec01: torch.Tensor, max_val: int = 255) -> Dict[str, float]:
    """
    org01, rec01: (1,3,H,W) float in [0,1]
    """
    org = (org01 * max_val).clamp(0, max_val).round()
    rec = (rec01 * max_val).clamp(0, max_val).round()
    if not torch.isfinite(org).all() or not torch.isfinite(rec).all():
        return {"psnr-rgb": 0.0, "ms-ssim-rgb": 0.0}

    p = psnr(org, rec, max_val=max_val)
    try:
        m = ms_ssim(org, rec, data_range=max_val, size_average=True)
        m = float(m.item())
        if not math.isfinite(m):
            m = 0.0
    except Exception:
        m = 0.0
    return {"psnr-rgb": p, "ms-ssim-rgb": m}


# -------------------------
# helpers
# -------------------------
def iter_images_flat(src_dir: Path):
    """nnU-Net imagesTr/imagesTs usually flat; still allow recursion safely."""
    for fp in src_dir.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
            yield fp, fp.relative_to(src_dir)

def bytes_len_of_strings(obj) -> int:
    if obj is None:
        return 0
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)
    if isinstance(obj, (list, tuple)):
        return sum(bytes_len_of_strings(x) for x in obj)
    raise TypeError(f"Unsupported strings type: {type(obj)}")

def lam_tag(lam: float) -> str:
    # 0.4 -> 0p4 ; 0.02 -> 0p02
    s = f"{lam:.6f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


# -------------------------
# JPEG codec (bytes + recon)
# -------------------------
def jpeg_encode_bytes(pil_img: Image.Image, quality: int) -> bytes:
    import io
    q = int(max(1, min(95, quality)))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=q)
    b = buf.getvalue()
    buf.close()
    return b

def jpeg_decode_bytes(b: bytes) -> Image.Image:
    import io
    buf = io.BytesIO(b)
    im = Image.open(buf).convert("RGB")
    im.load()
    buf.close()
    return im


# -------------------------
# MODEL codec (bytes + recon)
# -------------------------
def lambda_to_entropy(lam: float,
                      min_x=0, max_x=24,
                      min_val=0.005, max_val=0.5,
                      gamma=1.2) -> torch.Tensor:
    lam_t = torch.tensor(float(lam), dtype=torch.float32, device=DEVICE)
    lam_t = torch.clamp(lam_t, min_val, max_val)
    log_ratio = torch.log(lam_t / min_val)
    base = torch.log(torch.tensor(max_val / min_val, device=DEVICE))
    r = (log_ratio / base).clamp(min=0) ** (1.0 / gamma)
    x = r * (max_x - min_x) + min_x
    return x

@torch.no_grad()
def model_compress_recon_and_bytes(model: GPT_TCMDarker,
                                  padded_rgb: Image.Image,
                                  lam: float) -> Tuple[Image.Image, int]:
    """
    padded_rgb: already padded PIL RGB
    returns: (recon_padded_rgb, bitstream_bytes)
    """
    x = to_tensor(padded_rgb).unsqueeze(0).to(device=DEVICE, dtype=torch.float32)
    level = torch.ones(1, 1, device=DEVICE) * lambda_to_entropy(lam)

    out = model.compress(x, None, level)
    bit_bytes = bytes_len_of_strings(out["strings"])

    x_hat = model.decompress(out["strings"], out["shape"],
                             torch.tensor(out["level"]).to(x.device))["x_hat"]
    rec = x_hat[0].clamp(0, 1).detach().cpu()
    arr = (rec.numpy().transpose(1, 2, 0) * 255.0).round().clip(0, 255).astype(np.uint8)
    rec_pil = Image.fromarray(arr).convert("RGB")
    return rec_pil, int(bit_bytes)


# -------------------------
# core: compress one dir + metrics
# -------------------------
def compress_split_with_metrics(
    src_dir: Path,
    dst_dir: Path,
    *,
    codec: str,
    model: Optional[GPT_TCMDarker],
    lam: float,
    jpeg_quality: int,
    pad_multiple: int,
    per_image_csv_path: Path,
    split_name: str,
    overwrite: bool,
    log_every: int = 2000,
) -> Dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)

    # prepare CSV
    per_image_csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not per_image_csv_path.exists()
    fcsv = open(per_image_csv_path, "a", newline="", encoding="utf-8")
    wcsv = csv.writer(fcsv)
    if write_header:
        wcsv.writerow([
            "variant", "split", "codec",
            "src_path", "dst_path",
            "W", "H", "W_pad", "H_pad",
            "bytes", "bpp", "bpp_padded",
            "psnr", "ms_ssim"
        ])

    st = stat_init()
    cnt = 0
    variant_name = dst_dir.parent.name

    for src_fp, rel_fp in iter_images_flat(src_dir):
        dst_fp = dst_dir / rel_fp
        dst_fp.parent.mkdir(parents=True, exist_ok=True)

        if dst_fp.exists() and not overwrite:
            # still count metrics? (skip for speed)
            continue

        try:
            org_im = Image.open(src_fp).convert("RGB")
        except Exception as e:
            print(f"[WARN] cannot open {src_fp}: {e}", flush=True)
            continue

        W, H = org_im.size
        pad_w = (pad_multiple - W % pad_multiple) % pad_multiple
        pad_h = (pad_multiple - H % pad_multiple) % pad_multiple
        padded = ImageOps.expand(org_im, border=(0, 0, pad_w, pad_h), fill=0)
        Wp, Hp = padded.size

        if codec == "JPEG":
            b = jpeg_encode_bytes(padded, quality=jpeg_quality)
            rec_padded = jpeg_decode_bytes(b)
            bit_bytes = len(b)
        elif codec == "MODEL":
            if model is None:
                raise RuntimeError("MODEL codec requires loaded model.")
            rec_padded, bit_bytes = model_compress_recon_and_bytes(model, padded, lam=lam)
        else:
            raise ValueError(f"Unsupported codec: {codec}")

        rec_im = rec_padded.crop((0, 0, W, H))
        # save recon (keep original suffix)
        rec_im.save(dst_fp)

        # metrics on original size
        org_t = to_tensor(org_im).unsqueeze(0).to(device=DEVICE, dtype=torch.float32).clamp(0, 1)
        rec_t = to_tensor(rec_im).unsqueeze(0).to(device=DEVICE, dtype=torch.float32).clamp(0, 1)
        m = compute_metrics(org_t, rec_t, max_val=255)
        ps = m["psnr-rgb"]
        ms = m["ms-ssim-rgb"]

        bpp = (bit_bytes * 8.0) / (W * H)
        bpp_padded = (bit_bytes * 8.0) / (Wp * Hp)

        stat_update(st, bit_bytes, bpp, bpp_padded, ps, ms)

        wcsv.writerow([
            variant_name, split_name, codec,
            str(src_fp), str(dst_fp),
            W, H, Wp, Hp,
            int(bit_bytes), f"{bpp:.6f}", f"{bpp_padded:.6f}",
            f"{ps:.4f}", f"{ms:.6f}",
        ])

        cnt += 1
        if cnt % log_every == 0:
            cur = stat_finalize(st)
            print(f"[{variant_name}][{split_name}][{codec}] {cnt} imgs | "
                  f"avg_bpp={cur['avg_bpp']:.4f} | avg_psnr={cur['avg_psnr']:.3f} | avg_ms-ssim={cur['avg_ms_ssim']:.4f}",
                  flush=True)

    fcsv.close()
    out = stat_finalize(st)
    out["mode"] = "compressed"
    return out


def copy_dir(src_dir: Path, dst_dir: Path):
    if not src_dir.exists():
        return
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


def build_variant_name(src_name: str, codec: str, lam: float, jpeg_quality: int,
                       pan_model_id: int, pan_jpeg_id: int,
                       other_model_id: int, other_jpeg_id: int) -> str:
    """
    Use args-defined IDs. Default keeps your old IDs (702/712 for JPEG; 625/635 for MODEL).
    Name includes quality/lam to avoid confusion.
    """
    if "PanNuke" in src_name:
        if codec == "JPEG":
            return f"Dataset{pan_jpeg_id}_PanNukeJPEG{jpeg_quality}"
        else:
            return f"Dataset{pan_model_id}_PanNukeMODEL{lam_tag(lam)}"
    if ("OtherNucleiSegMerged" in src_name) or ("NucleiSegMerged" in src_name):
        if codec == "JPEG":
            return f"Dataset{other_jpeg_id}_OtherNucleiSegMergedJPEG{jpeg_quality}"
        else:
            return f"Dataset{other_model_id}_OtherNucleiSegMergedMODEL{lam_tag(lam)}"
    # Fallback naming for datasets that do not match the expected patterns.
    base = src_name.replace("Dataset", "")
    if codec == "JPEG":
        return f"Dataset999_{base}_JPEG{jpeg_quality}"
    return f"Dataset999_{base}_MODEL{lam_tag(lam)}"


def process_one_dataset(src_root: Path, dst_root: Path, *, codec: str,
                        model: Optional[GPT_TCMDarker], lam: float, jpeg_quality: int,
                        pad_multiple: int, overwrite: bool):


    # Prepare destination directories.
    if dst_root.exists() and overwrite:
        shutil.rmtree(dst_root)

    # When overwrite is disabled, keep the existing destination and skip files
    # whose reconstructed outputs are already present.
    (dst_root / "imagesTr").mkdir(parents=True, exist_ok=True)
    (dst_root / "imagesTs").mkdir(parents=True, exist_ok=True)

    # Copy labels without modification.
    if (src_root / "labelsTr").exists():
        copy_dir(src_root / "labelsTr", dst_root / "labelsTr")
    if (src_root / "labelsTs").exists():
        copy_dir(src_root / "labelsTs", dst_root / "labelsTs")

    # Metrics outputs
    per_image_csv = dst_root / "compression_per_image.csv"
    # if per_image_csv.exists():
    #     per_image_csv.unlink()

    report = {
        "src_root": str(src_root),
        "dst_root": str(dst_root),
        "codec": codec,
        "params": {
            "lam": float(lam),
            "jpeg_quality": int(jpeg_quality),
            "pad_multiple": int(pad_multiple),
            "device": DEVICE,
            "note": "bytes/bpp are measured on the compressed bitstream (JPEG bytes or model strings), "
                    "while stored images are reconstructions (e.g., PNG)."
        },
        "splits": {},
        "overall_compressed": None,
        "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }

    overall = stat_init()
    has_any = False

    # imagesTr
    if (src_root / "imagesTr").exists():
        out_tr = compress_split_with_metrics(
            src_root / "imagesTr", dst_root / "imagesTr",
            codec=codec, model=model, lam=lam, jpeg_quality=jpeg_quality,
            pad_multiple=pad_multiple,
            per_image_csv_path=per_image_csv,
            split_name="imagesTr",
            overwrite=overwrite,  # within a fresh dst, always overwrite
        )
        report["splits"]["imagesTr"] = out_tr
        if out_tr["count"] > 0:
            has_any = True
            c = int(out_tr["count"])
            overall["count"] += c
            overall["sum_bytes"] += float(out_tr["avg_bytes"]) * c
            overall["sum_bpp"] += float(out_tr["avg_bpp"]) * c
            overall["sum_bpp_padded"] += float(out_tr["avg_bpp_padded"]) * c
            overall["sum_psnr"] += float(out_tr["avg_psnr"]) * c
            overall["sum_ms_ssim"] += float(out_tr["avg_ms_ssim"]) * c
    else:
        report["splits"]["imagesTr"] = {"mode": "missing", "count": 0}

    # imagesTs
    if (src_root / "imagesTs").exists():
        out_ts = compress_split_with_metrics(
            src_root / "imagesTs", dst_root / "imagesTs",
            codec=codec, model=model, lam=lam, jpeg_quality=jpeg_quality,
            pad_multiple=pad_multiple,
            per_image_csv_path=per_image_csv,
            split_name="imagesTs",
            overwrite=overwrite,
        )
        report["splits"]["imagesTs"] = out_ts
        if out_ts["count"] > 0:
            has_any = True
            c = int(out_ts["count"])
            overall["count"] += c
            overall["sum_bytes"] += float(out_ts["avg_bytes"]) * c
            overall["sum_bpp"] += float(out_ts["avg_bpp"]) * c
            overall["sum_bpp_padded"] += float(out_ts["avg_bpp_padded"]) * c
            overall["sum_psnr"] += float(out_ts["avg_psnr"]) * c
            overall["sum_ms_ssim"] += float(out_ts["avg_ms_ssim"]) * c
    else:
        report["splits"]["imagesTs"] = {"mode": "missing", "count": 0}

    report["overall_compressed"] = stat_finalize(overall) if has_any else None
    (dst_root / "compression_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] {dst_root} | wrote compression_per_image.csv + compression_report.json", flush=True)


def load_model_if_needed(codec: str, ckpt_path: str) -> Optional[GPT_TCMDarker]:
    if codec != "MODEL":
        return None
    print("[MODEL] loading ...", flush=True)
    model = GPT_TCMDarker().to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    sd = ckpt.get("state_dict", ckpt)
    compat = {k: v for k, v in sd.items()
              if k in model.state_dict() and v.shape == model.state_dict()[k].shape}
    model.load_state_dict({**model.state_dict(), **compat})
    model.update(force=True)
    model.eval()
    print(f"[MODEL] loaded params: {len(compat)}", flush=True)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dirs', type=str, nargs='+', required=True,
                   help='nnU-Net raw dataset roots, e.g., Dataset057_PanNuke Dataset058_OtherNucleiSegMerged')
    p.add_argument('--output_base', type=str, required=True,
                   help='output parent dir, e.g., /public_bme2/bme-dgshen/WeiqiLi/nnunet_raw')

    p.add_argument('--compression_type', type=str, required=True, choices=['MODEL', 'JPEG'],
                   help='MODEL or JPEG')

    # params
    p.add_argument('--ckpt', type=str,
                   default='/public_bme2/Share200T/liwq2024/save/Inhouse_WSI_30/experiments/TCMGPTDarker_2_20250409173017/checkpoints/checkpoint_005-9.pth.tar')
    p.add_argument('--lam', type=float, default=0.4)
    p.add_argument('--jpeg_quality', type=int, default=95)
    p.add_argument('--pad_multiple', type=int, default=256)

    # ids via args (no macros)
    p.add_argument('--pan_model_id', type=int, default=625)
    p.add_argument('--pan_jpeg_id', type=int, default=702)
    p.add_argument('--other_model_id', type=int, default=635)
    p.add_argument('--other_jpeg_id', type=int, default=712)

    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    output_base = Path(args.output_base)
    output_base.mkdir(parents=True, exist_ok=True)

    codec = args.compression_type.upper()

    # load model once if needed
    compression_model = load_model_if_needed(codec, args.ckpt)

    for src_str in args.data_dirs:
        src_root = Path(src_str).resolve()
        if not src_root.exists():
            print(f"[SKIP] src not found: {src_root}", flush=True)
            continue

        dst_name = build_variant_name(
            src_root.name, codec, args.lam, args.jpeg_quality,
            args.pan_model_id, args.pan_jpeg_id,
            args.other_model_id, args.other_jpeg_id
        )
        dst_root = output_base / dst_name

        print(f"\n=== {codec} | {src_root.name} -> {dst_root.name} ===", flush=True)
        if dst_root.exists() and not args.overwrite:
            print(f"[SKIP] exists (no overwrite): {dst_root}", flush=True)
            continue

        process_one_dataset(
            src_root=src_root,
            dst_root=dst_root,
            codec=codec,
            model=compression_model,
            lam=args.lam,
            jpeg_quality=args.jpeg_quality,
            pad_multiple=args.pad_multiple,
            overwrite=args.overwrite
        )

        # copy top-level files (must include dataset.json for nnU-Net)
        for fp in src_root.iterdir():
            if fp.is_file():
                shutil.copy2(fp, dst_root / fp.name)

        # Update dataset.json so the dataset name matches the generated directory.
        import json
        dj_path = dst_root / "dataset.json"
        dj = json.loads(dj_path.read_text(encoding="utf-8"))
        dj["name"] = dst_root.name
        dj_path.write_text(json.dumps(dj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\nAll nnU-Net variants generated.", flush=True)


if __name__ == "__main__":
    main()
