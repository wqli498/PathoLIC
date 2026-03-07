from __future__ import print_function
from create_patches_fp import seg_and_patch

import os
import argparse

import pandas as pd

from PIL import Image
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from CHIEF import CHIEF

Image.MAX_IMAGE_PIXELS = None
import torch.nn as nn
from torchvision import transforms
from ctranspath import ctranspath
from clam_dataset_modules.dataset_h5 import Whole_Slide_Bag_FP
from clam_utils.file_utils import save_hdf5

from mytitan.modeling_titan import Titan
import gc
import numpy as np
import h5py
import torch
from glob import glob
from tqdm import tqdm
import openslide
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from patch_labeling import feature_extraction_by_pretrained_model



parser = argparse.ArgumentParser(description='main arguments')

parser.add_argument('--source', type=str, help='path to folder containing raw wsi image files')
parser.add_argument('--save_dir', type=str, help='directory to save processed data')
parser.add_argument('--process_list', type=str, default=None,
                    help='name of list of images to process with parameters (.csv)')
parser.add_argument('--preset', default=None, type=str,
                    help='predefined profile of default segmentation and filter parameters (.csv)')
parser.add_argument('--step_size', type=int, default=256, help='step_size')
parser.add_argument('--patch_size', type=int, default=256, help='patch_size')
parser.add_argument('--patch', default=False, action='store_true')
parser.add_argument('--use_otsu', default=False, action='store_true')
parser.add_argument('--seg', default=False, action='store_true')
parser.add_argument('--stitch', default=False, action='store_true')
parser.add_argument('--save_patch_img', default=False, action='store_true')
parser.add_argument('--no_auto_skip', default=True, action='store_false')
parser.add_argument('--patch_level', type=int, default=0, help='downsample level at which to patch')
parser.add_argument('--downsample', type=int, default=64)


parser.add_argument('--cluster_feature', type=str,
                    choices=['hist', 'UNI', 'CONCH', 'ProvGigapath', 'Virchow', 'Virchow2', 'Quilt1m_clip', 'TITAN', 'None'],
                    help='type of feature to cluster')

parser.add_argument('--test_save_num', type=int, default=-1)
parser.add_argument('--num_pca_components', type=int, default=0)
parser.add_argument('--num_clusters', type=int, default=8)
parser.add_argument('--patch_keep_ratio', type=float, default=0.1)
parser.add_argument('--adjust_clusters', type=bool, default=False)
parser.add_argument("--feature_extraction_batch_size", type=int, default=8, help="Batch size (default: %(default)s)")

parser.add_argument('--compression_save', default=True, help='Save model to disk')


parser.add_argument("--compression_batch_size", type=int, default=128, help="Batch size (default: %(default)s)")

parser.add_argument("--extract_compressed_feature", type=bool, default=False,
                    help="Extract features of compression images")



# which attention to compute/save
parser.add_argument(
    "--attn_backend",
    type=str,
    default="titan",
    choices=["None", "chief", "titan", "both"],
    help="which attention to compute/save"
)

# external checkpoint/model paths
parser.add_argument(
    "--titan_folder",
    type=str,
    default=None,
    help="folder for TITAN pretrained assets (used by Titan.from_pretrained)"
)
parser.add_argument(
    "--conch_bin_path",
    type=str,
    default=None,
    help="path to CONCH v1.5 pytorch_model.bin"
)
parser.add_argument(
    "--chief_weights_path",
    type=str,
    default=None,
    help="path to CHIEF pretrained weights"
)
parser.add_argument(
    "--ctranspath_weights_path",
    type=str,
    default=None,
    help="path to ctranspath pretrained weights"
)

# TITAN attention extraction config
parser.add_argument("--titan_head", type=int, default=10,
                    help="TITAN attention head index (default 10)")

g = parser.add_mutually_exclusive_group()
g.add_argument("--titan_head_one_based", dest="titan_head_one_based",
               action="store_true", default=True,
               help="treat titan_head as 1-based (default)")
g.add_argument("--titan_head_zero_based", dest="titan_head_one_based",
               action="store_false",
               help="treat titan_head as 0-based")

parser.add_argument("--titan_layer", type=int, default=-1,
                    help="which layer to extract attention from (default -1 = last)")

parser.add_argument(
    "--titan_stage",
    type=str,
    default="both",
    choices=["none", "conch", "slide", "both"],
    help="conch: compute CONCH patch features; slide: run TITAN slide encoder; both: run both"
)


parser.add_argument(
    "--max_alibi_tokens",
    type=int,
    default=256,
    help="for B==1 WSI: if #foreground tokens > this, auto-disable ALiBi to avoid OOM (default 256)"
)

parser.add_argument(
    "--titan_grid",
    type=int,
    default=0,
    help="[DEPRECATED] no longer used. kept for compatibility only. always treated as 0 (no pooling)."
)

# save options
parser.add_argument("--titan_save_slide_emb", dest="titan_save_slide_emb",
                    action="store_true", default=True,
                    help="save TITAN slide embedding .pt (default)")
parser.add_argument("--no_titan_save_slide_emb", dest="titan_save_slide_emb",
                    action="store_false",
                    help="do not save slide embedding pt")

parser.add_argument("--titan_save_attn_png", dest="titan_save_attn_png",
                    action="store_true", default=True,
                    help="save attention png (default)")
parser.add_argument("--no_titan_save_attn_png", dest="titan_save_attn_png",
                    action="store_false",
                    help="do not save attention png")






def data_prepocessing(args, mode):
    original_source = args.source
    original_save_dir = args.save_dir
    args.source = os.path.join(original_source, mode)
    args.save_dir = os.path.join(original_save_dir, mode)

    patch_save_dir = os.path.join(args.save_dir, 'patches')
    mask_save_dir = os.path.join(args.save_dir, 'masks')
    stitch_save_dir = os.path.join(args.save_dir, 'stitches')

    if args.process_list:
        process_list = os.path.join(args.save_dir, args.process_list)
    else:
        process_list = None

    print('source: ', args.source)
    print('patch_save_dir: ', patch_save_dir)
    print('mask_save_dir: ', mask_save_dir)
    print('stitch_save_dir: ', stitch_save_dir)

    directories = {'source': args.source,
                   'save_dir': args.save_dir,
                   'patch_save_dir': patch_save_dir,
                   'mask_save_dir': mask_save_dir,
                   'stitch_save_dir': stitch_save_dir}

    for key, val in directories.items():
        print("{} : {}".format(key, val))
        if key not in ['source']:
            os.makedirs(val, exist_ok=True)

    seg_params = {'seg_level': -1, 'sthresh': 8, 'mthresh': 7, 'close': 4, 'use_otsu': args.use_otsu,
                  'keep_ids': 'none', 'exclude_ids': 'none'}
    filter_params = {'a_t': 100, 'a_h': 16, 'max_n_holes': 8}
    vis_params = {'vis_level': -1, 'line_thickness': 250}
    patch_params = {'use_padding': True, 'contour_fn': 'four_pt'}
    if args.preset:
        preset_df = pd.read_csv(os.path.join('presets', args.preset))
        for key in seg_params.keys():
            seg_params[key] = preset_df.loc[0, key]

        for key in filter_params.keys():
            filter_params[key] = preset_df.loc[0, key]

        for key in vis_params.keys():
            vis_params[key] = preset_df.loc[0, key]

        for key in patch_params.keys():
            patch_params[key] = preset_df.loc[0, key]

    parameters = {'seg_params': seg_params,
                  'filter_params': filter_params,
                  'patch_params': patch_params,
                  'vis_params': vis_params}

    print(parameters)

    _, _ = seg_and_patch(**directories, **parameters,
                         patch_size=args.patch_size, step_size=args.step_size,
                         seg=args.seg, use_default_params=False, save_mask=True,
                         stitch=args.stitch,
                         patch_level=args.patch_level, patch=args.patch,
                         process_list=process_list, auto_skip=args.no_auto_skip, args=args)

    if args.cluster_feature not in [None, "None"]:
        feature_extraction_by_pretrained_model(args.source, args.save_dir, patch_save_dir, args.cluster_feature,
                                               args.patch_size,
                                               args.feature_extraction_batch_size)
        
    if args.attn_backend in [None, "None", "none"]:
        print("No attention backend selected, skipping attention extraction.")
        args.source = original_source
        args.save_dir = original_save_dir
        return
    
    if args.attn_backend in ["chief", "both"]:
        get_chief_attention(args.source, args.save_dir, args)

    if args.attn_backend in ["titan", "both"]:
        get_titan_attention(args.source, args.save_dir, args, torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    args.source = original_source
    args.save_dir = original_save_dir


def load_titan_only_local(titan_model_dir: str, device: torch.device):
    titan = Titan.from_pretrained(
        titan_model_dir,
        local_files_only=True,
        enable_text_tower=False,
    )
    titan = titan.to(device).eval()
    return titan


def _require_arg_path(value: str, arg_name: str):
    if not value:
        raise ValueError(f"{arg_name} is required for this operation.")
    return value


def load_conch_only_via_titan(titan: Titan, conch_bin_path: str, device: torch.device):
    conch, eval_transform = titan.return_conch(pretrained_model_path=conch_bin_path)
    conch = conch.to(device).eval()
    return conch, eval_transform


def _is_feat_h5_complete(feat_h5_path: str, expected_n: int) -> bool:
    if not os.path.exists(feat_h5_path):
        return False
    try:
        with h5py.File(feat_h5_path, "r") as f:
            if "features" not in f or "coords" not in f:
                return False
            n1 = int(f["features"].shape[0])
            n2 = int(f["coords"].shape[0])
        return (n1 == expected_n) and (n2 == expected_n)
    except Exception:
        return False


def _compute_conch_features_atomic(
    orig_patch_h5: str,
    wsi,
    out_h5_path: str,
    expected_n: int,
    conch,
    eval_transform,
    batch_size: int,
    device: torch.device,
):
    tmp_path = out_h5_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    dataset = Whole_Slide_Bag_FP(
        file_path=orig_patch_h5,
        wsi=wsi,
        img_transforms=eval_transform,
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=True,
    )

    mode = "w"
    conch.eval()
    with torch.inference_mode():
        for data in tqdm(loader, desc=f"[CONCH] {os.path.basename(orig_patch_h5)}", leave=False):
            batch = data["img"].to(device, non_blocking=True)
            coords = data["coord"].numpy().astype(np.int32)

            feats = conch(batch)  # [B,D]
            feats = feats.detach().float().cpu().numpy().astype(np.float32)

            asset_dict = {"features": feats, "coords": coords}
            save_hdf5(tmp_path, asset_dict, attr_dict=None, mode=mode)
            mode = "a"

    # completeness check
    with h5py.File(tmp_path, "r") as f:
        n1 = int(f["features"].shape[0])
        n2 = int(f["coords"].shape[0])
    if n1 != expected_n or n2 != expected_n:
        os.remove(tmp_path)
        raise RuntimeError(f"[CONCH] mismatch: features={n1}, coords={n2}, expected={expected_n} for {orig_patch_h5}")

    os.replace(tmp_path, out_h5_path)





def get_titan_attention(source, save_dir, args, device: torch.device):
    """
    CHIEF-style TITAN attention (NO titan_grid pooling):
      - feature h5: patches/CONCH_features/custom-conch-v1_5/{slide}.h5
      - attention png: feature_h5.replace('.h5', f'_titan_{tag}_attention.png')
      - slide embedding: patches/TITAN_slide_pt/{slide}.pt
      - attention vector writeback into original patch h5 with key titan_patch_attention_{tag}
      - heatmap layout: exactly like CHIEF (padding + scaled_h/w + attention_image.T)
    """

    # ---------- stage compatibility ----------
    stage = getattr(args, "titan_stage", None)
    if stage is not None:
        want_conch = stage in ("conch", "both")
        want_slide = stage in ("slide", "both")
    else:
        # legacy flags compatibility
        want_conch = not bool(getattr(args, "titan_only_slide", False))
        want_slide = bool(getattr(args, "titan_compute_slide", True))

    if not want_conch and not want_slide:
        print("[TITAN] nothing to do (both stages disabled).")
        return

    # ---------- naming ----------
    tag = f"L{args.titan_layer}_H{args.titan_head}{'1b' if args.titan_head_one_based else '0b'}"
    h5_key = f"titan_patch_attention_{tag}"
    print(f"[TITAN] stage={stage}, tag={tag}")

    titan_dir = _require_arg_path(args.titan_folder, "--titan_folder")
    conch_bin = _require_arg_path(args.conch_bin_path, "--conch_bin_path")

    # ---------- load titan (needed for slide and/or to build conch) ----------
    titan = load_titan_only_local(titan_dir, device) if (want_slide or want_conch) else None
    # titan.vision_encoder is your VisionTransformer
    titan.vision_encoder.max_alibi_tokens = int(args.max_alibi_tokens)

    conch, eval_transform = (None, None)
    if want_conch:
        conch, eval_transform = load_conch_only_via_titan(titan, conch_bin, device)

    # If only conch stage, free titan after conch constructed (save GPU mem)
    if want_conch and (not want_slide):
        try:
            del titan
        except Exception:
            pass
        titan = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

    patch_save_dir = os.path.join(save_dir, "patches")
    patch_folder = sorted([p for p in glob(os.path.join(patch_save_dir, "*.h5"))])
    total = len(patch_folder)
    if total == 0:
        print(f"[TITAN] no patch h5 found in {patch_save_dir}")
        return

    feat_dir = os.path.join(patch_save_dir, "CONCH_features", "custom-conch-v1_5")
    os.makedirs(feat_dir, exist_ok=True)

    slide_pt_dir = os.path.join(patch_save_dir, "TITAN_slide_pt")
    os.makedirs(slide_pt_dir, exist_ok=True)

    for bag_candidate_idx in tqdm(range(total), desc=f"[TITAN:{stage}] slides"):
        orig_patch_h5 = patch_folder[bag_candidate_idx]
        slide_name = os.path.basename(orig_patch_h5).replace(".h5", "")


        feat_h5_path = os.path.join(feat_dir, slide_name + ".h5")
        attention_png = feat_h5_path.replace(".h5", f"_titan_{tag}_attention.png")

        slide_emb_pt = os.path.join(slide_pt_dir, f"{slide_name}.pt")

        # read orig coords
        with h5py.File(orig_patch_h5, "r") as f0:
            patch_level = int(f0["coords"].attrs["patch_level"])
            patch_size_lvl = int(f0["coords"].attrs["patch_size"])
            coords_np = f0["coords"][:].astype(np.int64)
        expected_n = int(coords_np.shape[0])

        # slide-stage skip
        if want_slide:
            ok_writeback = False
            with h5py.File(orig_patch_h5, "r") as fcheck:
                ok_writeback = (h5_key in fcheck)
            ok_pt = (True if not getattr(args, "titan_save_slide_emb", True) else os.path.exists(slide_emb_pt))
            ok_png = (True if not getattr(args, "titan_save_attn_png", True) else os.path.exists(attention_png))

            if ok_writeback and ok_pt and ok_png:
                continue

        slide_file_path = os.path.join(source, slide_name + ".svs")
        if not os.path.exists(slide_file_path):
            print(f"[TITAN][skip] slide not found: {slide_file_path}")
            continue

        wsi = openslide.open_slide(slide_file_path)
        try:
            # patch_size_lv0 for titan grid mapping
            try:
                ds = float(wsi.level_downsamples[patch_level])
            except Exception:
                ds = 1.0
            patch_size_lv0 = int(round(patch_size_lvl * ds))

            # ---------- CONCH stage ----------
            if want_conch:
                if not _is_feat_h5_complete(feat_h5_path, expected_n):
                    if os.path.exists(feat_h5_path):
                        os.remove(feat_h5_path)
                    _compute_conch_features_atomic(
                        orig_patch_h5=orig_patch_h5,
                        wsi=wsi,
                        out_h5_path=feat_h5_path,
                        expected_n=expected_n,
                        conch=conch,
                        eval_transform=eval_transform,
                        batch_size=int(getattr(args, "feature_extraction_batch_size", 8)),
                        device=device,
                    )

            if not want_slide:
                continue

            # ---------- SLIDE stage ----------
            if not _is_feat_h5_complete(feat_h5_path, expected_n):
                print(f"[TITAN][skip] missing/incomplete CONCH feature h5: {feat_h5_path}")
                continue

            with h5py.File(feat_h5_path, "r") as ff:
                feats_np = ff["features"][:].astype(np.float32)

            if feats_np.shape[0] != expected_n:
                print(f"[TITAN][skip] bad feature count {feats_np.shape[0]} vs {expected_n} for {slide_name}")
                continue

            patch_feats = torch.from_numpy(feats_np).to(device=device, dtype=torch.float32)  # keep fp32 for stability
            patch_coords = torch.from_numpy(coords_np).to(device=device, dtype=torch.int64)

            with torch.inference_mode():
                # ✅ 最稳：直接调用 vision_encoder.forward_with_last_attn（不依赖 wrapper）
                slide_emb, attn_per_patch = titan.vision_encoder.forward_with_last_attn(
                    patch_feats.unsqueeze(0),
                    patch_coords.unsqueeze(0),
                    patch_size_lv0=int(patch_size_lv0),
                    head_no=int(args.titan_head),
                    head_is_one_based=bool(args.titan_head_one_based),
                    layer=int(args.titan_layer),
                    no_proj=True,  # 保持和你之前 no_proj 逻辑一致（需要 proj 再改 False）
                )

            # save slide embedding
            if getattr(args, "titan_save_slide_emb", True) and (not os.path.exists(slide_emb_pt)):
                torch.save(slide_emb.detach().cpu(), slide_emb_pt)

            # writeback attention to original patch h5
            attn_np = attn_per_patch.detach().float().cpu().numpy().astype(np.float32)
            with h5py.File(orig_patch_h5, "a") as f0:
                if h5_key in f0:
                    del f0[h5_key]
                f0.create_dataset(h5_key, data=attn_np)
                f0[h5_key].attrs["patch_size_lv0"] = int(patch_size_lv0)
                f0[h5_key].attrs["patch_level"] = int(patch_level)
                f0[h5_key].attrs["patch_size_lvl"] = int(patch_size_lvl)
                f0[h5_key].attrs["head_no"] = int(args.titan_head)
                f0[h5_key].attrs["head_is_one_based"] = bool(args.titan_head_one_based)
                f0[h5_key].attrs["layer"] = int(args.titan_layer)
                f0[h5_key].attrs["max_alibi_tokens"] = int(getattr(titan.vision_encoder, "max_alibi_tokens", -1))

            att = attn_np.astype(np.float32)
            print(f"{orig_patch_h5} ... TITAN att: min/max/mean/std/sum =",
                  float(att.min()), float(att.max()),
                  float(att.mean()), float(att.std()),
                  float(att.sum()))

            # heatmap (CHIEF style)
            if getattr(args, "titan_save_attn_png", True):
                image_shape = wsi.level_dimensions[0]  # (W,H)
                padding_h = image_shape[0] + (patch_size_lv0 - image_shape[0] % patch_size_lv0)
                padding_w = image_shape[1] + (patch_size_lv0 - image_shape[1] % patch_size_lv0)
                scaled_h = padding_h // patch_size_lv0
                scaled_w = padding_w // patch_size_lv0

                attention_image = np.zeros((scaled_h, scaled_w), dtype=np.float32)
                for i in range(expected_n):
                    x, y = coords_np[i]
                    sx, sy = int(x // patch_size_lv0), int(y // patch_size_lv0)
                    if 0 <= sx < scaled_h and 0 <= sy < scaled_w:
                        attention_image[sx, sy] = float(attn_np[i])

                plt.imsave(attention_png, attention_image.T, cmap="jet")


            # cleanup
            del patch_feats, patch_coords, slide_emb, attn_per_patch
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        finally:
            try:
                wsi.close()
            except Exception:
                pass





def fix_bn(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.eval()

def compute_w_loader(output_path, loader, model, verbose = 0, pretrained_model=None):
    """
    args:
        output_path: directory to save computed features (.h5 file)
        model: pytorch model
        verbose: level of feedback
    """
    if verbose > 0:
        print(f'processing a total of {len(loader)} batches'.format(len(loader)))

    mode = 'w'
    for count, data in enumerate(tqdm(loader)):
        with torch.inference_mode(mode=True):
            model.apply(fix_bn)
            batch = data['img']
            coords = data['coord'].numpy().astype(np.int32)
            batch = batch.to(device, non_blocking=True)

            # ====== 仅新增：TITAN/CONCH 分支 ======
            if pretrained_model in ["TITAN", "CONCH"]:
                # CONCH v1.5：常用关闭对比投影头/归一化（你也可按自己需求开）
                feats = model(batch)  # [B, embed_dim]

                features = feats
            else:
                # 你原来的逻辑
                model.apply(fix_bn)
                _, features = model.forward_features(batch)

            features = features.detach().cpu().numpy().astype(np.float32)
            asset_dict = {'features': features, 'coords': coords}
            save_hdf5(output_path, asset_dict, attr_dict=None, mode=mode)
            mode = 'a'

    return output_path


def load_chief_model(device, chief_weights_path):
    """Load the CHIEF model for attention extraction."""
    model = CHIEF(size_arg="small", dropout=True, n_classes=2)
    td = torch.load(chief_weights_path, map_location=device)
    if "organ_embedding" in td:
        del td["organ_embedding"]
    model.load_state_dict(td, strict=True)
    model.eval().to(device)
    return model

def get_attention(model, h5_file_path, model_name=None):
    with h5py.File(h5_file_path, "r") as f:
        feats = torch.tensor(f["features"][:], dtype=torch.float32).to(device)
        print(feats.shape)
    if model_name == 'CHIEF':
        with torch.no_grad():
            result = model(feats)
            attention_raw = result["attention_raw"].squeeze(0).cpu()
            return attention_raw
    else:
        with torch.no_grad():
            result = model(feats)
            attention_raw = result["attention_raw"].squeeze(0).cpu()
            return attention_raw



def get_chief_attention(source, save_dir, args):
    print('get chief attention')
    model = ctranspath()
    model.head = nn.Identity()
    ctranspath_weights_path = _require_arg_path(args.ctranspath_weights_path, "--ctranspath_weights_path")
    td = torch.load(ctranspath_weights_path)
    model.load_state_dict(td['model'], strict=True)
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    chief_weights_path = _require_arg_path(args.chief_weights_path, "--chief_weights_path")
    chief_model = load_chief_model(device, chief_weights_path)
    patch_save_dir = os.path.join(save_dir, 'patches')
    patch_folder = glob(os.path.join(patch_save_dir, rf'*.h5'))
    feat_dir = os.path.join(patch_save_dir, 'ctranspath_features', 'custom-ctranspath-02627079')
    os.makedirs(feat_dir, exist_ok=True)

    total = len(patch_folder)
    for bag_candidate_idx in tqdm(range(total)):
        slide_name = patch_folder[bag_candidate_idx].split(os.sep)[-1].replace('.h5', '')
        bag_name = slide_name + '.h5'
        print(bag_name)
        h5_file_path = os.path.join(feat_dir, bag_name)
        attention_png = h5_file_path.replace('.h5', '_attention.png')

        # ─── NEW: skip if attention image already exists ───
        if os.path.exists(attention_png):
            print(f"[skip] {slide_name}: '{attention_png}' found")
            continue
        # ────────────────────────────────────────────────

        slide_file_path = os.path.join(source, slide_name + '.svs')
        wsi = openslide.open_slide(slide_file_path)

        with h5py.File(patch_folder[bag_candidate_idx], "r") as f:
            patch_size = f['coords'].attrs['patch_size']
            dset = f['coords'][:]
            print(dset.shape)

        image_shape = wsi.level_dimensions[0]
        padding_h = image_shape[0] + (patch_size - image_shape[0] % patch_size)
        padding_w = image_shape[1] + (patch_size - image_shape[1] % patch_size)
        scaled_h = padding_h // patch_size
        scaled_w = padding_w // patch_size

        if not os.path.exists(attention_png):
            mean = (0.485, 0.456, 0.406)
            std = (0.229, 0.224, 0.225)
            trnsfrms_val = transforms.Compose(
                [
                    transforms.Resize(224),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std)
                ]
            )

            dataset = Whole_Slide_Bag_FP(
                file_path=patch_folder[bag_candidate_idx],
                wsi=wsi,
                img_transforms=trnsfrms_val
            )

            loader = DataLoader(dataset=dataset, batch_size=args.feature_extraction_batch_size)
            rgb2gray = transforms.Grayscale(num_output_channels=1)
            _ = compute_w_loader(h5_file_path, loader=loader, model=model, verbose=1)

        patch_attention = get_attention(chief_model, h5_file_path, model_name='CHIEF')
        print(patch_attention.shape)
        with h5py.File(patch_folder[bag_candidate_idx], "a") as f:
            if "patch_attention" in f:  # 检查数据集是否已存在
                del f["patch_attention"]  # 删除已有的数据集
            f.create_dataset("patch_attention", data=patch_attention.numpy())  # 重新创建

        attention_image = np.zeros((scaled_h, scaled_w), dtype=int)
        valid_coords = []  # 存储合法坐标及其原始坐标
        # print(dset)
        for i in range(len(dset)):
            # print(dset.shape, dset.dtype)
            # coord = dset[:][i]
            coord = dset[i]
            scale_coord = (coord[0] // patch_size, coord[1] // patch_size)
            # 检查坐标是否在有效范围内
            if 0 <= scale_coord[0] < scaled_h and 0 <= scale_coord[1] < scaled_w:
                attention_image[scale_coord[0], scale_coord[1]] = patch_attention[i]
                valid_coords.append((scale_coord, coord))  # 保存缩放坐标和原始坐标
            else:
                # 可选：记录越界坐标或抛出警告
                pass
        plt.imsave(h5_file_path.replace(".h5", "_attention.png"), attention_image.T, cmap='jet')


if __name__ == '__main__':
    if torch.cuda.device_count() > 1:  # 检查多卡
        import torch.distributed as dist

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        # 设置设备
        local_rank = int(os.environ["LOCAL_RANK"])  # 从环境变量中获取 local_rank
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(device)
    args = parser.parse_args()

    print(args)



    print('data processing for val')
    data_prepocessing(args, 'val')

    print('data preprocessing for test')
    data_prepocessing(args, 'test')

    print('data processing for train')
    data_prepocessing(args, 'train')

    print('data preprocessing done')







