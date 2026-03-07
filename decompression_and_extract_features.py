import struct
import torch
from swin_compression_model import AdaptiveCompressionSwinTChARM
from new_swin_compression_model import NewAdaptiveCompressionSwinTChARM
import torch.optim as optim
import json
import argparse
from glob import glob
import os
from torchvision.transforms import ToPILImage
import PIL.Image as Image
import openslide
import h5py
import numpy as np
from torchvision import transforms
from clam_utils.file_utils import save_hdf5
from clam_models import get_encoder
from tqdm import tqdm
import re
import gc
import matplotlib.pyplot as plt
from mytitan.modeling_titan import Titan


def write_level_data(f, level):
    """
    Serialize level metadata.
    Write flag=0 for nested lists and flag=1 for flat lists.
    """
    if not level or not isinstance(level[0], list):
        f.write(struct.pack('B', 1))
        f.write(struct.pack('I', len(level)))
        for value in level:
            f.write(struct.pack('f', float(value)))
    else:
        f.write(struct.pack('B', 0))
        f.write(struct.pack('I', len(level)))
        for sublist in level:
            if isinstance(sublist, list):
                f.write(struct.pack('I', len(sublist)))
                for value in sublist:
                    f.write(struct.pack('f', float(value)))
            else:
                raise ValueError("Expected each element of level to be a list")

def save_all_batches(file_path, all_batches_data, all_coord_list, all_coord_index_list, all_attention_value_list):
    with open(file_path, "wb") as f:
        # Total number of batches
        total_batches = len(all_batches_data)
        f.write(struct.pack('I', total_batches))

        for idx, batch_data in enumerate(all_batches_data):
            batch_size = len(batch_data["strings"][1])
            f.write(struct.pack('I', batch_size))

            height, width = batch_data["shape"]
            f.write(struct.pack('II', height, width))

            # Level metadata
            write_level_data(f, batch_data["level"])

            y_strings = batch_data["strings"][0]
            y_strings_count = len(y_strings)
            f.write(struct.pack('I', y_strings_count))

            for y_string in y_strings:
                f.write(struct.pack('I', len(y_string)))
                f.write(y_string)

            z_strings = batch_data["strings"][1]
            z_strings_count = len(z_strings)
            f.write(struct.pack('I', z_strings_count))

            for z_string in z_strings:
                f.write(struct.pack('I', len(z_string)))
                f.write(z_string)

            # coord_list
            coords = all_coord_list[idx]
            f.write(struct.pack('I', len(coords)))
            for img_coords in coords:
                H = len(img_coords)
                W = len(img_coords[0])
                f.write(struct.pack('II', H, W))
                for i in range(H):
                    for j in range(W):
                        x, y = img_coords[i][j]
                        f.write(struct.pack('ii', int(x), int(y)))

            # coord_index_list
            idxs = all_coord_index_list[idx]
            f.write(struct.pack('I', len(idxs)))
            for img_idxs in idxs:
                H = len(img_idxs)
                W = len(img_idxs[0])
                f.write(struct.pack('II', H, W))
                for i in range(H):
                    for j in range(W):
                        v = img_idxs[i][j]
                        f.write(struct.pack('i', int(v)))

            # attention_value_list
            atts = all_attention_value_list[idx]
            f.write(struct.pack('I', len(atts)))
            for img_atts in atts:
                H = len(img_atts)
                W = len(img_atts[0])
                f.write(struct.pack('II', H, W))
                for i in range(H):
                    for j in range(W):
                        v = img_atts[i][j]
                        f.write(struct.pack('f', float(v)))


def load_all_batches(file_path):
    all_batches_data = []
    with open(file_path, "rb") as f:
        # Total number of batches
        total_batches = struct.unpack('I', f.read(4))[0]

        for _ in range(total_batches):
            batch_data = {}

            batch_size = struct.unpack('I', f.read(4))[0]

            height, width = struct.unpack('II', f.read(8))
            batch_data["shape"] = (height, width)

            # Level metadata
            level_flag = struct.unpack('B', f.read(1))[0]
            if level_flag == 1:
                list_length = struct.unpack('I', f.read(4))[0]
                level = [struct.unpack('f', f.read(4))[0] for _ in range(list_length)]
            elif level_flag == 0:
                outer_length = struct.unpack('I', f.read(4))[0]
                level = []
                for _ in range(outer_length):
                    sublist_length = struct.unpack('I', f.read(4))[0]
                    sublist = [struct.unpack('f', f.read(4))[0] for _ in range(sublist_length)]
                    level.append(sublist)
            else:
                raise ValueError("Unknown level flag value")
            batch_data["level"] = level

            y_strings_count = struct.unpack('I', f.read(4))[0]
            y_strings = []
            for _ in range(y_strings_count):
                y_string_length = struct.unpack('I', f.read(4))[0]
                y_string = f.read(y_string_length)
                y_strings.append(y_string)

            z_strings_count = struct.unpack('I', f.read(4))[0]
            z_strings = []
            for _ in range(z_strings_count):
                z_string_length = struct.unpack('I', f.read(4))[0]
                z_string = f.read(z_string_length)
                z_strings.append(z_string)

            batch_data["strings"] = (y_strings, z_strings)

            # coord_list
            coord_count = struct.unpack('I', f.read(4))[0]
            coord_list = []
            for _ in range(coord_count):
                H, W = struct.unpack('II', f.read(8))
                img_coords = []
                for i in range(H):
                    row = []
                    for j in range(W):
                        x, y = struct.unpack('ii', f.read(8))
                        row.append([x, y])
                    img_coords.append(row)
                coord_list.append(img_coords)
            batch_data["coord_list"] = coord_list

            # coord_index_list
            idx_count = struct.unpack('I', f.read(4))[0]
            coord_index_list = []
            for _ in range(idx_count):
                H, W = struct.unpack('II', f.read(8))
                img_idxs = []
                for i in range(H):
                    row = []
                    for j in range(W):
                        v = struct.unpack('i', f.read(4))[0]
                        row.append(v)
                    img_idxs.append(row)
                coord_index_list.append(img_idxs)
            batch_data["coord_index_list"] = coord_index_list

            # attention_value_list
            att_count = struct.unpack('I', f.read(4))[0]
            attention_value_list = []
            for _ in range(att_count):
                H, W = struct.unpack('II', f.read(8))
                img_atts = []
                for i in range(H):
                    row = []
                    for j in range(W):
                        v = struct.unpack('f', f.read(4))[0]
                        row.append(v)
                    img_atts.append(row)
                attention_value_list.append(img_atts)
            batch_data["attention_value_list"] = attention_value_list

            all_batches_data.append(batch_data)

    return all_batches_data



def torch2img(x: torch.Tensor) -> Image.Image:
    return ToPILImage()(x.clamp_(0, 1).squeeze()) if x.dim() == 4 else ToPILImage()(x.clamp_(0, 1))


class Config(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__

    @classmethod
    def load(cls, file):
        with open(file, 'r') as f:
            config = json.loads(f.read())
            return Config(config)


def model_config():
    config = Config({
        "N": 192,
    })
    return config


def load_titan_model(titan_model_dir, device):
    print(f"[TITAN] Loading model from {titan_model_dir}...")
    titan = Titan.from_pretrained(
        titan_model_dir,
        local_files_only=True,
        enable_text_tower=False,  # Only the vision tower is needed here.
    )
    titan = titan.to(device).eval()
    return titan


def apply_temperature_and_normalize(attn_grid, temperature=2.0, clip_percentile=99.5):
    eps = 1e-10
    if temperature != 1.0:
        attn_grid = np.power(attn_grid + eps, 1.0 / temperature)

    mask = attn_grid > eps
    if mask.sum() > 0:
        attn_grid[mask] /= attn_grid[mask].sum()

    valid_vals = attn_grid[mask]
    if len(valid_vals) > 0:
        vmin = valid_vals.min()
        vmax = np.percentile(valid_vals, clip_percentile)
        attn_grid = np.clip(attn_grid, vmin, vmax)
        attn_grid = (attn_grid - vmin) / (vmax - vmin + 1e-8)
        attn_grid[~mask] = 0
    return attn_grid


def extract_and_accumulate(all_wsi_data, compression_model, model, img_transforms, device):
    """
    Decompress each batch, recover valid patches, extract patch features,
    and sort them by the original patch index.
    """
    feats_list = []
    coords_list = []
    idxs_list = []

    for batch_data in tqdm(all_wsi_data, desc="Extracting features"):
        # 1) Decompress and reshape to patch tensors.
        out_dec = compression_model.decompress(
            batch_data["strings"],
            batch_data["shape"],
            torch.tensor(batch_data["level"]).to(device)
        )
        x_hat = out_dec['x_hat']  # (bs, C, H_full, W_full)

        coord_idx_mat = np.array(batch_data["coord_index_list"])
        _, Hb, Wb = coord_idx_mat.shape
        C = x_hat.shape[1]
        ph, pw = x_hat.shape[2] // Hb, x_hat.shape[3] // Wb

        patches = (
            x_hat
            .reshape(x_hat.shape[0], C, Hb, ph, Wb, pw)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(-1, C, ph, pw)
        )

        # 2) Flatten coordinates and patch indices.
        coords_mat = np.array(batch_data["coord_list"])
        coords_flat = coords_mat.reshape(-1, 2)
        idx_flat = coord_idx_mat.reshape(-1)

        # 3) Keep valid patches and extract features.
        mask = idx_flat >= 0
        valid_patches = patches[mask]
        valid_coords = coords_flat[mask]
        valid_idxs = idx_flat[mask]

        if len(valid_patches) > 0:
            valid_patches = valid_patches.to(device, non_blocking=True)

            # Resize to 224x224 when required by the feature extractor.
            if valid_patches.shape[-1] != 224:
                valid_patches = torch.nn.functional.interpolate(valid_patches, size=224, mode='bicubic',
                                                                align_corners=False)

            # Run the patch encoder.
            feats_valid = model(valid_patches)
            feats_valid = feats_valid.detach().cpu().numpy().astype(np.float32)

            # 4) Sort within the current batch.
            order = np.argsort(valid_idxs)
            feats_sorted = feats_valid[order]
            coords_sorted = valid_coords[order]
            idxs_sorted = valid_idxs[order].astype(np.int32)

            # Accumulate per-batch outputs.
            feats_list.append(feats_sorted)
            coords_list.append(coords_sorted)
            idxs_list.append(idxs_sorted)

    return feats_list, coords_list, idxs_list


def save_globally_sorted_hdf5(output_path, feats_list, coords_list, idxs_list):
    """
    Merge all batch outputs, apply a global sort, save HDF5/PT files,
    and return the final arrays for optional slide encoding.
    """
    # 1) Merge all batch outputs.
    all_feats = np.concatenate(feats_list, axis=0)
    all_coords = np.concatenate(coords_list, axis=0)
    all_idxs = np.concatenate(idxs_list, axis=0)

    # 2) Apply a global sort by patch index.
    global_order = np.argsort(all_idxs)
    feats_final = all_feats[global_order]
    coords_final = all_coords[global_order]

    # 3) Save PT features using the Prov-GigaPath naming convention.
    pt_path = output_path.replace('h5_files', 'pt_files').replace('.h5', '.pt')
    features = torch.from_numpy(feats_final)
    torch.save(features, pt_path)

    # 4) Save HDF5 features.
    asset_dict = {
        'features': feats_final,
        'coords': coords_final,
    }
    save_hdf5(output_path, asset_dict, attr_dict=None, mode='w')

    # Return the globally ordered features for optional slide-level encoding.
    return feats_final, coords_final


def extract_compressed_features(args, compression_model=None, current_time_str=None):
    # Select which split to process.
    if args.eight == 1:
        mode_list = ['val']
    elif args.eight == 2:
        mode_list = ['test']
    elif args.eight == 3:
        mode_list = ['train']
    elif args.eight == 4:
        mode_list = ['train']
    else:
        mode_list = ['train']

    print('Decoding compressed features')
    print(mode_list)
    print('Loading model')

    titan_dir = getattr(args, "titan_folder", None)
    conch_bin = getattr(args, "conch_bin_path", None)

    if not titan_dir:
        raise ValueError("--titan_folder is required when extracting compressed features.")
    if not conch_bin:
        raise ValueError("--conch_bin_path is required when extracting compressed features.")

    for mode in mode_list:
        if current_time_str is None:
            current_time_str = '_' + args.time_str_continue

        # Build input and output paths for the current split.
        original_source = args.source
        original_save_dir = args.save_dir
        args.source = os.path.join(original_source, mode)
        args.save_dir = os.path.join(original_save_dir, mode)

        patch_dir = os.path.join(args.save_dir, 'patches')
        file_dir = os.path.join(args.save_dir, 'patches', 'compressed', args.experiment, 'bytes', 'TITAN' if args.attention_type == 'auto_titan' else 'CHIEF')

        # Keep only compressed files that contain attention metadata.
        file_folder = [f for f in glob(os.path.join(file_dir, '*.bin')) if 'attention' in os.path.basename(f)]

        # Create output directories for compressed features.
        compressed_features_save_path = os.path.join(patch_dir,
                                                     f'compressed_{args.cluster_feature}_features{current_time_str}')
        os.makedirs(compressed_features_save_path, exist_ok=True)
        os.makedirs(os.path.join(compressed_features_save_path, 'pt_files'), exist_ok=True)
        os.makedirs(os.path.join(compressed_features_save_path, 'h5_files'), exist_ok=True)

        # TITAN-specific slide embedding directory.
        slide_pt_dir = None
        if args.cluster_feature == 'TITAN':
            slide_pt_dir = os.path.join(compressed_features_save_path, 'TITAN_slide_pt')
            os.makedirs(slide_pt_dir, exist_ok=True)

        # Skip processing if all outputs already exist.
        dest_dir = os.path.join(compressed_features_save_path, 'pt_files')
        dest_folder = glob(os.path.join(dest_dir, '*.pt'))

        if len(dest_folder) == len(file_folder):
            print(rf"Condition met, skipped")
            args.source = original_source
            args.save_dir = original_save_dir
            return

        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        # Load the feature extractor and optional TITAN slide encoder.
        titan_model = None
        feature_extractor = None
        img_transforms = None

        if args.cluster_feature == 'TITAN':
            # 1) Load TITAN for slide-level embeddings.
            titan_model = load_titan_model(titan_dir, device)
            if hasattr(args, 'max_alibi_tokens'):
                titan_model.vision_encoder.max_alibi_tokens = int(args.max_alibi_tokens)

            # 2) Extract the CONCH encoder for patch-level features.
            print("[TITAN] Extracting CONCH encoder...")
            feature_extractor, img_transforms = titan_model.return_conch(pretrained_model_path=conch_bin)

        elif args.cluster_feature == 'ProvGigapath':
            feature_extractor, _, img_transforms = get_encoder(args.cluster_feature, target_img_size=args.patch_size)
        else:
            feature_extractor, img_transforms = get_encoder(args.cluster_feature, target_img_size=args.patch_size)

        _ = feature_extractor.eval()
        feature_extractor = feature_extractor.to(device)

        # Process slides one by one.
        with torch.no_grad():
            for bag_candidate_idx in tqdm(range(len(file_folder))):
                if args.eight == 4:
                    curr_idx = len(file_folder) - bag_candidate_idx - 1
                else:
                    curr_idx = bag_candidate_idx

                file_path = file_folder[curr_idx]
                slide_name = os.path.splitext(os.path.basename(file_path))[0].split('_', 1)[0]

                output_h5_path = os.path.join(compressed_features_save_path, 'h5_files', f"{slide_name}.h5")
                pt_file_path = output_h5_path.replace('h5_files', 'pt_files').replace('.h5', '.pt')

                # Skip slides whose PT file already exists.
                if os.path.isfile(pt_file_path):
                    continue

                print(f'\nProcessing: {slide_name}')
                all_wsi_data = load_all_batches(file_path)

                # 1) Extract compressed patch features.
                feats_list, coords_list, idxs_list = extract_and_accumulate(
                    all_wsi_data,
                    compression_model,
                    feature_extractor,
                    img_transforms,
                    device
                )

                # 2) Save globally sorted patch features.
                feats_final, coords_final = save_globally_sorted_hdf5(output_h5_path, feats_list, coords_list,
                                                                      idxs_list)

                # 3) Compute TITAN slide embeddings when requested.
                if args.cluster_feature == 'TITAN' and titan_model is not None:
                    print(f"[TITAN] Computing Slide Embedding for {slide_name}...")

                    # Read TITAN attention configuration.
                    titan_layer = getattr(args, 'titan_layer', -1)
                    titan_head = getattr(args, 'titan_head', 10)
                    one_based = getattr(args, 'titan_head_one_based', True)

                    # Prepare model inputs.
                    patch_feats = torch.from_numpy(feats_final).to(device, dtype=torch.float32)
                    patch_coords = torch.from_numpy(coords_final).to(device, dtype=torch.int64)
                    patch_size_lv0 = args.patch_size

                    # Run the slide encoder.
                    slide_emb, attn_per_patch = titan_model.vision_encoder.forward_with_last_attn(
                        patch_feats.unsqueeze(0),
                        patch_coords.unsqueeze(0),
                        patch_size_lv0=int(patch_size_lv0),
                        head_no=int(titan_head),
                        head_is_one_based=bool(one_based),
                        layer=int(titan_layer),
                        no_proj=True,
                    )

                    # Save the slide embedding.
                    slide_emb_path = os.path.join(slide_pt_dir, f"{slide_name}.pt")
                    torch.save(slide_emb.detach().cpu(), slide_emb_path)

                    # Write patch attention back to the HDF5 feature file.
                    tag = f"L{titan_layer}_H{titan_head}{'1b' if one_based else '0b'}"
                    h5_key = f"titan_patch_attention_{tag}"
                    attn_np = attn_per_patch.detach().float().cpu().numpy().astype(np.float32)

                    with h5py.File(output_h5_path, "a") as f0:
                        if h5_key in f0: del f0[h5_key]
                        f0.create_dataset(h5_key, data=attn_np)
                        # Store minimal metadata for downstream use.
                        f0[h5_key].attrs["patch_size_lv0"] = int(patch_size_lv0)
                        f0[h5_key].attrs["head_no"] = int(titan_head)

                    # Optionally save an attention heatmap.
                    if getattr(args, 'titan_save_attn_png', True):
                        # Estimate the canvas size from patch coordinates.
                        max_x, max_y = np.max(coords_final, axis=0)
                        scaled_h = (max_x // patch_size_lv0) + 2
                        scaled_w = (max_y // patch_size_lv0) + 2

                        attention_image = np.zeros((scaled_h, scaled_w), dtype=np.float32)
                        for i in range(len(coords_final)):
                            x, y = coords_final[i]
                            sx, sy = int(x // patch_size_lv0), int(y // patch_size_lv0)
                            if sx < scaled_h and sy < scaled_w:
                                attention_image[sx, sy] = float(attn_np[i])

                        # Apply post-processing before visualization.
                        vis_temp = 4
                        clip_pct = getattr(args, 'titan_clip_percentile', 100)

                        opt_heatmap = apply_temperature_and_normalize(attention_image, vis_temp, clip_pct)

                        png_path = output_h5_path.replace(".h5", f"_titan_{tag}_attention_t{vis_temp}_p{clip_pct}.png")
                        plt.imsave(png_path, opt_heatmap.T, cmap="jet")

                    # Release per-slide tensors.
                    del slide_emb, attn_per_patch, patch_feats, patch_coords
                    torch.cuda.empty_cache()

        # Restore split-independent arguments.
        args.source = original_source
        args.save_dir = original_save_dir
