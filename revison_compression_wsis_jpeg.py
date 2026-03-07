#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import io
import gc
import math
import time
import struct
import argparse
from glob import glob
from typing import Any, Dict, Generator, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
import h5py
import openslide
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

from clam_utils.file_utils import save_hdf5
from clam_models import get_encoder
from clam_dataset_modules.dataset_h5 import Whole_Slide_Image_Compression_WithoutFeature_Dataset

# ✅ TITAN
from mytitan.modeling_titan import Titan


# ============================================================
# 0) Basic utils
# ============================================================

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p


def tensor_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    """
    img_tensor: (3,H,W) float tensor, usually in [0,1]
    """
    arr = img_tensor.detach().cpu().numpy()
    arr = np.clip(arr, 0.0, None)
    arr = arr.transpose(1, 2, 0)
    if arr.max() <= 1.0:
        arr = (arr * 255.0).round()
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    return pil_img


def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    arr = np.array(pil_img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3,H,W)


# ============================================================
# 1) JPEG / JPEG2000 codec (fixed quality)
# ============================================================

def compress_jpeg(img_tensor: torch.Tensor, quality: int) -> bytes:
    quality = int(max(1, min(95, quality)))
    pil_img = tensor_to_pil(img_tensor)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    b = buf.getvalue()
    buf.close()
    return b


def decompress_jpeg(b: bytes) -> Image.Image:
    buf = io.BytesIO(b)
    img = Image.open(buf)
    img = img.convert("RGB")
    img.load()
    buf.close()
    return img


def compress_jpeg2000(img_tensor: torch.Tensor, quality: int, reversible: bool = False) -> bytes:
    """
    Pillow JPEG2000:
      - reversible=True: lossless
      - else: quality_layers=[quality] (1~100, bigger=better)
    """
    quality = int(max(1, min(100, quality)))
    pil_img = tensor_to_pil(img_tensor)
    buf = io.BytesIO()
    if reversible:
        pil_img.save(buf, format="JPEG2000", reversible=True)
    else:
        pil_img.save(buf, format="JPEG2000", quality_layers=[quality])
    b = buf.getvalue()
    buf.close()
    return b


def decompress_jpeg2000(b: bytes) -> Image.Image:
    buf = io.BytesIO(b)
    img = Image.open(buf)
    img = img.convert("RGB")
    img.load()
    buf.close()
    return img


# ============================================================
# 2) BIN format I/O (same as your neural compression .bin)
# ============================================================

def write_level_data(f, level):
    """
    level is 1D list -> flag=1, write [len][floats]
    level is nested list -> flag=0, write [outer_len][sub_len][floats...]
    """
    if (not level) or (not isinstance(level[0], list)):
        f.write(struct.pack('B', 1))
        f.write(struct.pack('I', len(level)))
        for v in level:
            f.write(struct.pack('f', float(v)))
    else:
        f.write(struct.pack('B', 0))
        f.write(struct.pack('I', len(level)))
        for sub in level:
            if not isinstance(sub, list):
                raise ValueError("Expected nested level elements to be list")
            f.write(struct.pack('I', len(sub)))
            for v in sub:
                f.write(struct.pack('f', float(v)))


def iter_load_batches(bin_path: str) -> Generator[Dict[str, Any], None, None]:
    """
    Streaming reader: yield one batch_data at a time (memory-friendly).
    Returned batch_data schema matches your previous code:
      - shape, level, strings, coord_list, coord_index_list, attention_value_list
    """
    with open(bin_path, "rb") as f:
        total_batches = struct.unpack('I', f.read(4))[0]
        for _ in range(total_batches):
            batch_data = {}

            batch_size = struct.unpack('I', f.read(4))[0]

            H, W = struct.unpack('II', f.read(8))
            batch_data["shape"] = (H, W)

            level_flag = struct.unpack('B', f.read(1))[0]
            if level_flag == 1:
                L = struct.unpack('I', f.read(4))[0]
                level = [struct.unpack('f', f.read(4))[0] for _ in range(L)]
            elif level_flag == 0:
                outer = struct.unpack('I', f.read(4))[0]
                level = []
                for _ in range(outer):
                    subL = struct.unpack('I', f.read(4))[0]
                    sub = [struct.unpack('f', f.read(4))[0] for _ in range(subL)]
                    level.append(sub)
            else:
                raise ValueError("Unknown level flag")
            batch_data["level"] = level

            # y_strings
            y_count = struct.unpack('I', f.read(4))[0]
            y_strings = []
            for _ in range(y_count):
                ln = struct.unpack('I', f.read(4))[0]
                y_strings.append(f.read(ln))

            # z_strings
            z_count = struct.unpack('I', f.read(4))[0]
            z_strings = []
            for _ in range(z_count):
                ln = struct.unpack('I', f.read(4))[0]
                z_strings.append(f.read(ln))

            batch_data["strings"] = (y_strings, z_strings)
            # coord_list
            coord_count = struct.unpack('I', f.read(4))[0]
            coord_list = []
            for _ in range(coord_count):
                Hb, Wb = struct.unpack('II', f.read(8))
                img_coords = []
                for i in range(Hb):
                    row = []
                    for j in range(Wb):
                        x, y = struct.unpack('ii', f.read(8))
                        row.append([x, y])
                    img_coords.append(row)
                coord_list.append(img_coords)
            batch_data["coord_list"] = coord_list

            # coord_index_list
            idx_count = struct.unpack('I', f.read(4))[0]
            coord_index_list = []
            for _ in range(idx_count):
                Hb, Wb = struct.unpack('II', f.read(8))
                img_idxs = []
                for i in range(Hb):
                    row = []
                    for j in range(Wb):
                        v = struct.unpack('i', f.read(4))[0]
                        row.append(v)
                    img_idxs.append(row)
                coord_index_list.append(img_idxs)
            batch_data["coord_index_list"] = coord_index_list

            # attention_value_list
            att_count = struct.unpack('I', f.read(4))[0]
            attention_value_list = []
            for _ in range(att_count):
                Hb, Wb = struct.unpack('II', f.read(8))
                img_atts = []
                for i in range(Hb):
                    row = []
                    for j in range(Wb):
                        v = struct.unpack('f', f.read(4))[0]
                        row.append(v)
                    img_atts.append(row)
                attention_value_list.append(img_atts)
            batch_data["attention_value_list"] = attention_value_list

            yield batch_data


@torch.no_grad()
def save_all_batches_streaming(
    bin_path: str,
    data_loader,
    codec: str,
    quality: int,
    device: torch.device,
):
    """
    Streaming writer: write .bin in EXACT SAME wire format as your neural save_all_batches,
    but without holding all batches in RAM.
    """
    ensure_dir(os.path.dirname(bin_path))
    total_batches = len(data_loader)  # dataset implements __len__ in your project
    with open(bin_path, "wb") as f:
        f.write(struct.pack('I', total_batches))

        for _, data in enumerate(tqdm(data_loader, desc=f"[STORE BIN] {os.path.basename(bin_path)}", leave=False)):
            imgs = data["img"].to(device, non_blocking=True)  # (B,3,Hfull,Wfull)
            B, C, H, W = imgs.shape

            # fixed quality per image in this batch
            level = [float(quality)] * B

            # compress each image -> bytes list
            z_strings = []
            for i in range(B):
                if codec == "jpeg":
                    b = compress_jpeg(imgs[i], quality=quality)
                elif codec == "jpeg2000":
                    b = compress_jpeg2000(imgs[i], quality=quality, reversible=False)
                else:
                    raise ValueError(codec)
                z_strings.append(b)

            # y_strings empty
            y_strings = []

            # write batch_size
            f.write(struct.pack('I', B))
            # write shape
            f.write(struct.pack('II', int(H), int(W)))
            # write level (flat list)
            write_level_data(f, level)

            # write y_strings
            f.write(struct.pack('I', len(y_strings)))
            # (none)

            # write z_strings
            f.write(struct.pack('I', len(z_strings)))
            for zs in z_strings:
                f.write(struct.pack('I', len(zs)))
                f.write(zs)

            # ---- coord_list ----
            coords = data["coord_list"].numpy().tolist()              # len=B, each [Hb][Wb][2]
            coord_count = len(coords)
            f.write(struct.pack('I', coord_count))
            for img_coords in coords:
                Hb = len(img_coords)
                Wb = len(img_coords[0])
                f.write(struct.pack('II', Hb, Wb))
                for i in range(Hb):
                    for j in range(Wb):
                        x, y = img_coords[i][j]
                        f.write(struct.pack('ii', int(x), int(y)))

            # ---- coord_index_list ----
            idxs = data["coord_index_list"].numpy().tolist()          # len=B, each [Hb][Wb]
            idx_count = len(idxs)
            f.write(struct.pack('I', idx_count))
            for img_idxs in idxs:
                Hb = len(img_idxs)
                Wb = len(img_idxs[0])
                f.write(struct.pack('II', Hb, Wb))
                for i in range(Hb):
                    for j in range(Wb):
                        v = img_idxs[i][j]
                        f.write(struct.pack('i', int(v)))  # signed

            # ---- attention_value_list ----
            atts = data["attention_value_list"].numpy().tolist()      # len=B, each [Hb][Wb]
            att_count = len(atts)
            f.write(struct.pack('I', att_count))
            for img_atts in atts:
                Hb = len(img_atts)
                Wb = len(img_atts[0])
                f.write(struct.pack('II', Hb, Wb))
                for i in range(Hb):
                    for j in range(Wb):
                        v = img_atts[i][j]
                        f.write(struct.pack('f', float(v)))

            del imgs
            torch.cuda.empty_cache()


# ============================================================
# 3) TITAN helpers
# ============================================================

def load_titan_model(titan_model_dir: str, device: torch.device) -> Titan:
    print(f"[TITAN] Loading model from {titan_model_dir} ...")
    titan = Titan.from_pretrained(
        titan_model_dir,
        local_files_only=True,
        enable_text_tower=False,
    )
    titan = titan.to(device).eval()
    return titan


def apply_temperature_and_normalize(attn_grid: np.ndarray, temperature: float = 4.0, clip_percentile: float = 100.0):
    eps = 1e-10
    if temperature != 1.0:
        attn_grid = np.power(attn_grid + eps, 1.0 / temperature)

    mask = attn_grid > eps
    if mask.sum() > 0:
        attn_grid[mask] /= (attn_grid[mask].sum() + eps)

    valid_vals = attn_grid[mask]
    if valid_vals.size > 0:
        vmin = float(valid_vals.min())
        vmax = float(np.percentile(valid_vals, clip_percentile))
        attn_grid = np.clip(attn_grid, vmin, vmax)
        attn_grid = (attn_grid - vmin) / (vmax - vmin + 1e-8)
        attn_grid[~mask] = 0.0
    return attn_grid


# ============================================================
# 4) Eight logic (your order + real 8-way non-overlap split)
# ============================================================

def compute_bag_candidate_idx(kkk: int, total: int, eight: int) -> int:
    """
    Exactly follow your provided ordering snippet:
      - 4: reverse
      - 5: mid backward
      - 6: mid forward
      - else: forward
    """
    mid = (total - 1) // 2
    if eight == 4:
        return total - 1 - kkk
    elif eight == 5:
        return (mid - kkk) % total
    elif eight == 6:
        return (mid + kkk) % total
    else:
        return kkk


def shard_take(bag_candidate_idx: int, eight: int) -> bool:
    """
    Real 8-way sharding:
      eight in {1..8} means take slides where idx % 8 == eight-1
    """
    if eight <= 0:
        return True
    if eight < 1 or eight > 8:
        raise ValueError("--eight must be 1..8 (or 0/negative to disable)")
    return (bag_candidate_idx % 8) == (eight - 1)


# ============================================================
# 5) Decode one batch -> x_hat tensor
# ============================================================

def decode_batch_images_to_tensor(batch_data: Dict[str, Any], codec: str) -> torch.Tensor:
    """
    Return x_hat: (B,3,H,W) float in [0,1]
    """
    H, W = batch_data["shape"]
    _, z_strings = batch_data["strings"]
    imgs = []
    for b in z_strings:
        if codec == "jpeg":
            pil = decompress_jpeg(b)
        elif codec == "jpeg2000":
            pil = decompress_jpeg2000(b)
        else:
            raise ValueError(codec)

        # ensure size
        if pil.size != (W, H):
            pil = pil.resize((W, H), resample=Image.BILINEAR)
        imgs.append(pil_to_tensor(pil))

    return torch.stack(imgs, dim=0)  # (B,3,H,W)


# ============================================================
# 6) Extract features from .bin (decompress -> reshape -> valid patches)
# ============================================================

@torch.no_grad()
def extract_features_from_bin(
    bin_path: str,
    codec: str,
    encoder: torch.nn.Module,
    device: torch.device,
    target_img_size: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    feats_list, coords_list, idxs_list = [], [], []

    for batch_data in tqdm(iter_load_batches(bin_path), desc="[EXTRACT] batches", leave=False):
        x_hat = decode_batch_images_to_tensor(batch_data, codec).to(device, non_blocking=True)  # (B,3,Hfull,Wfull)

        coord_idx_mat = np.array(batch_data["coord_index_list"])  # (B,Hb,Wb)
        coords_mat = np.array(batch_data["coord_list"])           # (B,Hb,Wb,2)
        B, Hb, Wb = coord_idx_mat.shape

        _, C, Hfull, Wfull = x_hat.shape
        ph = Hfull // Hb
        pw = Wfull // Wb

        patches = (
            x_hat
            .reshape(B, C, Hb, ph, Wb, pw)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, C, ph, pw)
        )
        coords_flat = coords_mat.reshape(-1, 2)
        idx_flat = coord_idx_mat.reshape(-1)

        mask = idx_flat >= 0
        if mask.sum() == 0:
            del x_hat, patches
            torch.cuda.empty_cache()
            continue

        valid_patches = patches[mask].to(device, non_blocking=True)
        valid_coords = coords_flat[mask].astype(np.int64)
        valid_idxs = idx_flat[mask].astype(np.int32)

        if valid_patches.shape[-1] != target_img_size:
            valid_patches = F.interpolate(valid_patches, size=target_img_size, mode="bicubic", align_corners=False)

        feats = encoder(valid_patches).detach().cpu().numpy().astype(np.float32)

        order = np.argsort(valid_idxs)
        feats_list.append(feats[order])
        coords_list.append(valid_coords[order])
        idxs_list.append(valid_idxs[order])

        del x_hat, patches, valid_patches
        torch.cuda.empty_cache()

    return feats_list, coords_list, idxs_list


def save_globally_sorted_hdf5(output_h5_path: str, feats_list, coords_list, idxs_list) -> Tuple[np.ndarray, np.ndarray]:
    all_feats = np.concatenate(feats_list, axis=0)
    all_coords = np.concatenate(coords_list, axis=0)
    all_idxs = np.concatenate(idxs_list, axis=0)

    global_order = np.argsort(all_idxs)
    feats_final = all_feats[global_order]
    coords_final = all_coords[global_order]

    pt_path = output_h5_path.replace("h5_files", "pt_files").replace(".h5", ".pt")
    ensure_dir(os.path.dirname(pt_path))
    torch.save(torch.from_numpy(feats_final), pt_path)

    asset_dict = {"features": feats_final, "coords": coords_final}
    ensure_dir(os.path.dirname(output_h5_path))
    save_hdf5(output_h5_path, asset_dict, attr_dict=None, mode="w")

    return feats_final, coords_final


# ============================================================
# 7) TITAN slide embedding + patch attention writeback
# ============================================================

@torch.no_grad()
def titan_slide_embedding_and_writeback(
    titan_model: Titan,
    out_h5: str,
    slide_pt_dir: str,
    slide_name: str,
    feats_final: np.ndarray,
    coords_final: np.ndarray,
    patch_size_lv0: int,
    titan_layer: int,
    titan_head: int,
    head_one_based: bool,
    save_attn_png: bool,
    vis_temp: float,
    clip_pct: float,
    device: torch.device,
):
    patch_feats = torch.from_numpy(feats_final).to(device, dtype=torch.float32)
    patch_coords = torch.from_numpy(coords_final).to(device, dtype=torch.int64)

    slide_emb, attn_per_patch = titan_model.vision_encoder.forward_with_last_attn(
        patch_feats.unsqueeze(0),
        patch_coords.unsqueeze(0),
        patch_size_lv0=int(patch_size_lv0),
        head_no=int(titan_head),
        head_is_one_based=bool(head_one_based),
        layer=int(titan_layer),
        no_proj=True,
    )

    ensure_dir(slide_pt_dir)
    torch.save(slide_emb.detach().cpu(), os.path.join(slide_pt_dir, f"{slide_name}.pt"))

    tag = f"L{titan_layer}_H{titan_head}{'1b' if head_one_based else '0b'}"
    h5_key = f"titan_patch_attention_{tag}"
    attn_np = attn_per_patch.detach().float().cpu().numpy().astype(np.float32)

    with h5py.File(out_h5, "a") as f0:
        if h5_key in f0:
            del f0[h5_key]
        f0.create_dataset(h5_key, data=attn_np)
        f0[h5_key].attrs["patch_size_lv0"] = int(patch_size_lv0)
        f0[h5_key].attrs["head_no"] = int(titan_head)
        f0[h5_key].attrs["layer"] = int(titan_layer)
        f0[h5_key].attrs["one_based"] = int(head_one_based)

    if save_attn_png:
        max_x, max_y = np.max(coords_final, axis=0)
        scaled_h = (max_x // patch_size_lv0) + 2
        scaled_w = (max_y // patch_size_lv0) + 2
        attention_image = np.zeros((scaled_h, scaled_w), dtype=np.float32)

        for i in range(len(coords_final)):
            x, y = coords_final[i]
            sx, sy = int(x // patch_size_lv0), int(y // patch_size_lv0)
            if 0 <= sx < scaled_h and 0 <= sy < scaled_w:
                attention_image[sx, sy] = float(attn_np[i])

        opt = apply_temperature_and_normalize(attention_image, temperature=float(vis_temp), clip_percentile=float(clip_pct))
        png_path = out_h5.replace(".h5", f"_titan_{tag}_t{vis_temp}_p{clip_pct}.png")
        plt.imsave(png_path, opt.T, cmap="jet")

    del slide_emb, attn_per_patch, patch_feats, patch_coords
    torch.cuda.empty_cache()


# ============================================================
# 8) Main: one command handles ONE dataset+split+codec+feature+eight
# ============================================================

def main():
    parser = argparse.ArgumentParser("JPEG/JPEG2000 -> store .bin (neural format) -> decompress -> valid patches -> extract TITAN/ProvGigapath features (and TITAN slide emb).")

    # ----- core task selection (one command = one combo) -----
    parser.add_argument("--dataset", type=str, required=True, choices=["BRCA", "LUNG"])
    parser.add_argument("--split", type=str, required=True, choices=["train", "val", "test"])
    parser.add_argument("--codec", type=str, required=True, choices=["jpeg", "jpeg2000"])
    parser.add_argument("--cluster_feature", type=str, required=True, choices=["TITAN", "ProvGigapath"])
    parser.add_argument("--eight", type=int, default=1, help="1..8 for 8-way sharding (non-overlap). Uses your 4/5/6 ordering too.")

    # ----- paths (match your existing conventions) -----
    parser.add_argument("--wsi_root", type=str, default="/public_bme/home/liwq2024", help="{wsi_root}/{BRCA|LUNG}/{train|val|test}/*.svs")
    parser.add_argument("--save_root", type=str, default="/public_bme2/Share200T/liwq2024/save", help="{save_root}/{BRCA|LUNG}/{train|val|test}/patches/...")
    parser.add_argument("--wsi_ext", type=str, default=".svs")

    # ----- experiment naming (match your compressed/.../bytes path) -----
    parser.add_argument("--experiment", type=str, required=True)
    parser.add_argument("--attention_type", type=str, default="auto_titan", choices=["auto_titan", "chief"])

    # ----- fixed quality: jpeg=75, jpeg2000=98 (you can still override explicitly) -----
    parser.add_argument("--quality", type=int, default=-1, help="jpeg default 75; jpeg2000 default 98; override by setting >0")

    # ----- dataset block settings (same as your WSI compression dataset) -----
    parser.add_argument("--num_block", type=int, default=16)
    parser.add_argument("--patch_size", type=int, default=256)  # small patch size inside block
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--normalization", action="store_true")
    parser.add_argument("--randstainna", action="store_true")

    # ----- which existing feature h5 provides coord/indices -----
    parser.add_argument("--base_feature_name", type=str, default="ProvGigapath",
                        help="coords/index source: patches/{base_feature_name}_features/h5_files/{slide}.h5")

    # ----- output tag (match your time_str_continue style) -----
    parser.add_argument("--time_str_continue", type=str, default="", help="if empty, use current timestamp")

    # ----- stages -----
    parser.add_argument("--do_store", action="store_true", help="store .bin")
    parser.add_argument("--do_extract", action="store_true", help="extract features from .bin")
    parser.add_argument("--overwrite_bin", action="store_true")
    parser.add_argument("--overwrite_feat", action="store_true")

    # ----- TITAN settings -----
    parser.add_argument("--titan_dir", type=str, default="/public_bme/home/liwq2024/pretrained_encoder")
    parser.add_argument("--conch_bin", type=str, default="/public_bme/home/liwq2024/pretrained_encoder/conch_v1_5_pytorch_model.bin")
    parser.add_argument("--max_alibi_tokens", type=int, default=None)

    parser.add_argument("--patch_size_lv0", type=int, default=256)
    parser.add_argument("--titan_layer", type=int, default=-1)
    parser.add_argument("--titan_head", type=int, default=10)
    parser.add_argument("--titan_head_one_based", action="store_true", default=True)

    parser.add_argument("--titan_save_attn_png", action="store_true")
    parser.add_argument("--titan_vis_temp", type=float, default=4.0)
    parser.add_argument("--titan_clip_percentile", type=float, default=100.0)

    args = parser.parse_args()

    if not args.do_store and not args.do_extract:
        args.do_store = True
        args.do_extract = True

    # ----- resolve quality -----
    if args.quality <= 0:
        args.quality = 40 if args.codec == "jpeg" else 98

    # ----- resolve time tag -----
    if args.time_str_continue:
        time_tag = "_" + args.time_str_continue
    else:
        time_tag = "_" + time.strftime("%Y%m%d%H%M%S")

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # ----- list slides using your patch_folder convention -----
    patch_dir = os.path.join(args.save_root, args.dataset, args.split, "patches")
    patch_folder = sorted(glob(os.path.join(patch_dir, "*.h5")))
    total = len(patch_folder)
    if total == 0:
        raise RuntimeError(f"No patch h5 found in: {patch_dir}")

    # ----- bytes dir: EXACT style as your neural compression -----
    byte_file_dir = os.path.join(
        patch_dir,
        "compressed",
        args.experiment,
        "bytes",
        "TITAN" if args.attention_type == "auto_titan" else "CHIEF"
    )
    ensure_dir(byte_file_dir)

    # ----- feature output dir: match your previous extraction style -----
    compressed_features_save_path = os.path.join(
        patch_dir,
        f"compressed_{args.cluster_feature}_features_{args.codec}_q{args.quality}{time_tag}"
    )
    ensure_dir(compressed_features_save_path)
    ensure_dir(os.path.join(compressed_features_save_path, "pt_files"))
    ensure_dir(os.path.join(compressed_features_save_path, "h5_files"))
    slide_pt_dir = None
    if args.cluster_feature == "TITAN":
        slide_pt_dir = ensure_dir(os.path.join(compressed_features_save_path, "TITAN_slide_pt"))

    # ----- build encoder -----
    titan_model = None
    encoder = None
    target_img_size = 224  # TITAN/CONCH fixed 224

    if args.cluster_feature == "TITAN":
        titan_model = load_titan_model(args.titan_dir, device)
        if args.max_alibi_tokens is not None:
            titan_model.vision_encoder.max_alibi_tokens = int(args.max_alibi_tokens)

        print("[TITAN] Extracting CONCH patch encoder ...")
        encoder, _ = titan_model.return_conch(pretrained_model_path=args.conch_bin)
        encoder = encoder.eval().to(device)
        target_img_size = 224

    elif args.cluster_feature == "ProvGigapath":
        encoder, _, img_transforms = get_encoder("ProvGigapath", target_img_size=args.patch_size)
        encoder = encoder.eval().to(device)
        # ProvGigapath一般也能吃224/256，你这里原来patch_size=256就保持256
        target_img_size = 224

    else:
        raise ValueError("Unsupported cluster_feature")

    # ----- per slide loop (YOUR ordering + true 8-way shard) -----
    for kkk in tqdm(range(total), desc=f"[{args.dataset}/{args.split}][{args.codec}][{args.cluster_feature}][eight={args.eight}] slides"):
        bag_candidate_idx = compute_bag_candidate_idx(kkk, total, args.eight)

        # ✅ real 8-way split (non-overlap)
        if not shard_take(bag_candidate_idx, args.eight):
            continue

        orig_patch_h5 = patch_folder[bag_candidate_idx]
        slide_name = os.path.basename(orig_patch_h5).replace(".h5", "")

        # wsi path
        wsi_path = os.path.join(args.wsi_root, args.dataset, args.split, slide_name + args.wsi_ext)
        if not os.path.isfile(wsi_path):
            # fallback: any extension
            cands = glob(os.path.join(args.wsi_root, args.dataset, args.split, slide_name + ".*"))
            if len(cands) == 0:
                print(f"[WARN] WSI not found, skip: {slide_name}")
                continue
            wsi_path = cands[0]

        # coords/index source h5 (ProvGigapath_features/h5_files/{slide}.h5)
        feat_h5_path = os.path.join(
            patch_dir,
            f"{args.base_feature_name}_features",
            "h5_files",
            slide_name + ".h5"
        )
        if not os.path.isfile(feat_h5_path):
            print(f"[WARN] coord/index feature h5 missing, skip: {feat_h5_path}")
            continue

        # bin filename (keep inside bytes/TITAN|CHIEF like your neural style)
        bin_path = os.path.join(byte_file_dir, f"{slide_name}_{args.codec}_q{args.quality}.bin")

        # output feature paths
        out_h5 = os.path.join(compressed_features_save_path, "h5_files", slide_name + ".h5")
        out_pt = os.path.join(compressed_features_save_path, "pt_files", slide_name + ".pt")

        # skip if done
        if (not args.overwrite_feat) and os.path.isfile(out_h5) and os.path.isfile(out_pt):
            continue

        # ---------------- Stage 1: STORE BIN ----------------
        if args.do_store:
            if (args.overwrite_bin is False) and os.path.isfile(bin_path):
                pass
            else:
                try:
                    wsi = openslide.open_slide(wsi_path)
                    dataset = Whole_Slide_Image_Compression_WithoutFeature_Dataset(
                        file_path=feat_h5_path,
                        wsi=wsi,
                        compression_file_path=None,
                        num_block=args.num_block,
                        normalization=args.normalization,
                        randstainna=args.randstainna,
                        is_train=False,
                        img_size=args.patch_size,
                    )
                    loader_kwargs = {"num_workers": args.num_workers, "pin_memory": (device.type == "cuda")}
                    data_loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, **loader_kwargs)

                    save_all_batches_streaming(
                        bin_path=bin_path,
                        data_loader=data_loader,
                        codec=args.codec,
                        quality=args.quality,
                        device=device,
                    )
                finally:
                    try:
                        wsi.close()
                    except Exception:
                        pass
                gc.collect()
                torch.cuda.empty_cache()

        # ---------------- Stage 2: EXTRACT FEATURES ----------------
        if args.do_extract:
            if not os.path.isfile(bin_path):
                print(f"[WARN] bin missing, skip extract: {bin_path}")
                continue

            feats_list, coords_list, idxs_list = extract_features_from_bin(
                bin_path=bin_path,
                codec=args.codec,
                encoder=encoder,
                device=device,
                target_img_size=target_img_size,
            )
            if len(feats_list) == 0:
                print(f"[WARN] no valid patches for {slide_name}")
                continue

            feats_final, coords_final = save_globally_sorted_hdf5(out_h5, feats_list, coords_list, idxs_list)

            # TITAN slide embedding + attention writeback
            if args.cluster_feature == "TITAN" and titan_model is not None:
                titan_slide_embedding_and_writeback(
                    titan_model=titan_model,
                    out_h5=out_h5,
                    slide_pt_dir=slide_pt_dir,
                    slide_name=slide_name,
                    feats_final=feats_final,
                    coords_final=coords_final,
                    patch_size_lv0=args.patch_size_lv0,
                    titan_layer=args.titan_layer,
                    titan_head=args.titan_head,
                    head_one_based=args.titan_head_one_based,
                    save_attn_png=args.titan_save_attn_png,
                    vis_temp=args.titan_vis_temp,
                    clip_pct=args.titan_clip_percentile,
                    device=device,
                )

            del feats_list, coords_list, idxs_list, feats_final, coords_final
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
