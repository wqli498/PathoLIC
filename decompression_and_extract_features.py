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
# ✅ 引入 TITAN
from mytitan.modeling_titan import Titan


def write_level_data(f, level):
    """
    写入 level 数据。level 为嵌套列表时写入 flag=0，否则写入 flag=1。
    """
    # 判断是否为一维列表（均值处理后）
    if not level or not isinstance(level[0], list):
        # 写入 flag = 1 表示 flat 一维列表
        f.write(struct.pack('B', 1))
        # 写入列表长度
        f.write(struct.pack('I', len(level)))
        for value in level:
            f.write(struct.pack('f', float(value)))
    else:
        # 写入 flag = 0 表示嵌套列表
        f.write(struct.pack('B', 0))
        # 写入外层列表长度
        f.write(struct.pack('I', len(level)))
        for sublist in level:
            if isinstance(sublist, list):
                # 写入子列表长度
                f.write(struct.pack('I', len(sublist)))
                for value in sublist:
                    f.write(struct.pack('f', float(value)))
            else:
                raise ValueError("Expected each element of level to be a list")


# 在 save_all_batches 中调用：
def save_all_batches(file_path, all_batches_data, all_coord_list, all_coord_index_list, all_attention_value_list):
    with open(file_path, "wb") as f:
        # 写入总 batch 数量
        total_batches = len(all_batches_data)
        f.write(struct.pack('I', total_batches))  # 'I' for unsigned int (4 bytes)

        for idx, batch_data in enumerate(all_batches_data):
            # 写入当前 batch 的大小
            batch_size = len(batch_data["strings"][1])  # 以 z_strings 数量作为 batch_size
            f.write(struct.pack('I', batch_size))  # 4 bytes for batch size

            # 写入 shape
            height, width = batch_data["shape"]
            f.write(struct.pack('II', height, width))  # each is 4 bytes

            # 写入 level 部分，使用兼容函数处理
            write_level_data(f, batch_data["level"])

            # 写入 y_strings 的长度
            y_strings = batch_data["strings"][0]
            y_strings_count = len(y_strings)
            f.write(struct.pack('I', y_strings_count))

            # 依次写入每个 y_string
            for y_string in y_strings:
                f.write(struct.pack('I', len(y_string)))  # 写入 y_string 的长度
                f.write(y_string)  # 写入 y_string 的数据

            # 写入 z_strings 的长度
            z_strings = batch_data["strings"][1]
            z_strings_count = len(z_strings)
            f.write(struct.pack('I', z_strings_count))

            # 依次写入每个 z_string
            for z_string in z_strings:
                f.write(struct.pack('I', len(z_string)))  # 写入 z_string 的长度
                f.write(z_string)  # 写入 z_string 的数据

            # —— 写入 coord_list ——
            coords = all_coord_list[idx]
            # 外层：batch_size
            f.write(struct.pack('I', len(coords)))
            for img_coords in coords:
                H = len(img_coords)
                W = len(img_coords[0])
                f.write(struct.pack('II', H, W))
                for i in range(H):
                    for j in range(W):
                        x, y = img_coords[i][j]
                        f.write(struct.pack('ii', int(x), int(y)))

            # —— 写入 coord_index_list ——
            idxs = all_coord_index_list[idx]
            f.write(struct.pack('I', len(idxs)))
            for img_idxs in idxs:
                H = len(img_idxs)
                W = len(img_idxs[0])
                f.write(struct.pack('II', H, W))
                for i in range(H):
                    for j in range(W):
                        v = img_idxs[i][j]
                        f.write(struct.pack('i', int(v)))  # 使用 signed 格式 'i' 来处理负值

            # —— 写入 attention_value_list ——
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
        # 读取总 batch 数量
        total_batches = struct.unpack('I', f.read(4))[0]

        for _ in range(total_batches):
            batch_data = {}

            # 读取当前 batch 的大小
            batch_size = struct.unpack('I', f.read(4))[0]

            # 读取 shape
            height, width = struct.unpack('II', f.read(8))
            batch_data["shape"] = (height, width)

            # 读取 level 部分
            # 先读取一个 flag，判断是 flat 还是嵌套列表
            level_flag = struct.unpack('B', f.read(1))[0]
            if level_flag == 1:
                # flat 一维列表
                list_length = struct.unpack('I', f.read(4))[0]
                level = [struct.unpack('f', f.read(4))[0] for _ in range(list_length)]
            elif level_flag == 0:
                # 嵌套列表
                outer_length = struct.unpack('I', f.read(4))[0]
                level = []
                for _ in range(outer_length):
                    sublist_length = struct.unpack('I', f.read(4))[0]
                    sublist = [struct.unpack('f', f.read(4))[0] for _ in range(sublist_length)]
                    level.append(sublist)
            else:
                raise ValueError("Unknown level flag value")
            batch_data["level"] = level

            # 读取 y_strings
            y_strings_count = struct.unpack('I', f.read(4))[0]
            y_strings = []
            for _ in range(y_strings_count):
                y_string_length = struct.unpack('I', f.read(4))[0]
                y_string = f.read(y_string_length)
                y_strings.append(y_string)

            # 读取 z_strings
            z_strings_count = struct.unpack('I', f.read(4))[0]
            z_strings = []
            for _ in range(z_strings_count):
                z_string_length = struct.unpack('I', f.read(4))[0]
                z_string = f.read(z_string_length)
                z_strings.append(z_string)

            batch_data["strings"] = (y_strings, z_strings)

            # —— 读 coord_list ——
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

            # —— 读 coord_index_list ——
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

            # —— 读 attention_value_list ——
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


# ✅ 辅助函数：加载 TITAN
def load_titan_model(titan_model_dir, device):
    print(f"[TITAN] Loading model from {titan_model_dir}...")
    titan = Titan.from_pretrained(
        titan_model_dir,
        local_files_only=True,
        enable_text_tower=False,  # 只需要 Vision 部分
    )
    titan = titan.to(device).eval()
    return titan


# ✅ 辅助函数：热力图归一化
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
    对每个 batch 做 decompress、reshape、mask、提特征、排序。
    如果 model 是 TITAN 的 CONCH encoder，用法和普通 encoder 一样。
    """
    feats_list = []
    coords_list = []
    idxs_list = []

    for batch_data in tqdm(all_wsi_data, desc="Extracting features"):
        # 1) Decompress & reshape → patches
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

        # 2) 准备扁平 coords 和 indices
        coords_mat = np.array(batch_data["coord_list"])
        coords_flat = coords_mat.reshape(-1, 2)
        idx_flat = coord_idx_mat.reshape(-1)

        # 3) mask & 提特征
        mask = idx_flat >= 0
        valid_patches = patches[mask]
        valid_coords = coords_flat[mask]
        valid_idxs = idx_flat[mask]

        if len(valid_patches) > 0:
            valid_patches = valid_patches.to(device, non_blocking=True)

            # ✅ 确保尺寸为 224 (TITAN/CONCH 需要)
            if valid_patches.shape[-1] != 224:
                valid_patches = torch.nn.functional.interpolate(valid_patches, size=224, mode='bicubic',
                                                                align_corners=False)

            # ✅ 推理 (CONCH 或其他模型)
            feats_valid = model(valid_patches)
            feats_valid = feats_valid.detach().cpu().numpy().astype(np.float32)

            # 4) batch 内部排序
            order = np.argsort(valid_idxs)
            feats_sorted = feats_valid[order]
            coords_sorted = valid_coords[order]
            idxs_sorted = valid_idxs[order].astype(np.int32)

            # 累积
            feats_list.append(feats_sorted)
            coords_list.append(coords_sorted)
            idxs_list.append(idxs_sorted)

    return feats_list, coords_list, idxs_list


def save_globally_sorted_hdf5(output_path, feats_list, coords_list, idxs_list):
    """
    合并、全局排序、保存 H5/PT，并返回最终数据供 Slide Encoder 使用。
    """
    # 1) 合并
    all_feats = np.concatenate(feats_list, axis=0)  # (N_total, D)
    all_coords = np.concatenate(coords_list, axis=0)  # (N_total, 2)
    all_idxs = np.concatenate(idxs_list, axis=0)  # (N_total,)

    # 2) 全局排序
    global_order = np.argsort(all_idxs)
    feats_final = all_feats[global_order]
    coords_final = all_coords[global_order]

    # 3) 保存 PT 文件 (ProvGigapath 风格)
    pt_path = output_path.replace('h5_files', 'pt_files').replace('.h5', '.pt')
    features = torch.from_numpy(feats_final)
    torch.save(features, pt_path)

    # 调试信息 (保留你原本的逻辑)
    # original_path = re.sub(r"compressed_ProvGigapath_features_\d+/h5_files", "ProvGigapath_features/pt_files", output_path)
    # ... (print statements)

    # 4) 保存 HDF5
    asset_dict = {
        'features': feats_final,
        'coords': coords_final,
    }
    save_hdf5(output_path, asset_dict, attr_dict=None, mode='w')

    # ✅ 返回数据给 TITAN Slide Encoder
    return feats_final, coords_final


def extract_compressed_features(args, compression_model=None, current_time_str=None):
    # 1. 设置处理模式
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

        # 路径处理
        original_source = args.source
        original_save_dir = args.save_dir
        args.source = os.path.join(original_source, mode)
        args.save_dir = os.path.join(original_save_dir, mode)

        patch_dir = os.path.join(args.save_dir, 'patches')
        file_dir = os.path.join(args.save_dir, 'patches', 'compressed', args.experiment, 'bytes', 'TITAN' if args.attention_type == 'auto_titan' else 'CHIEF')

        # 找到包含 attention 的压缩文件
        file_folder = [f for f in glob(os.path.join(file_dir, '*.bin')) if 'attention' in os.path.basename(f)]

        # 创建保存目录
        compressed_features_save_path = os.path.join(patch_dir,
                                                     f'compressed_{args.cluster_feature}_features{current_time_str}')
        os.makedirs(compressed_features_save_path, exist_ok=True)
        os.makedirs(os.path.join(compressed_features_save_path, 'pt_files'), exist_ok=True)
        os.makedirs(os.path.join(compressed_features_save_path, 'h5_files'), exist_ok=True)

        # ✅ TITAN 专用 Slide Embedding 目录
        slide_pt_dir = None
        if args.cluster_feature == 'TITAN':
            slide_pt_dir = os.path.join(compressed_features_save_path, 'TITAN_slide_pt')
            os.makedirs(slide_pt_dir, exist_ok=True)

        # 跳过检查
        dest_dir = os.path.join(compressed_features_save_path, 'pt_files')
        dest_folder = glob(os.path.join(dest_dir, '*.pt'))

        if len(dest_folder) == len(file_folder):
            print(rf"Condition met, skipped")
            args.source = original_source
            args.save_dir = original_save_dir
            return

        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

        # ✅ 模型加载逻辑
        titan_model = None
        feature_extractor = None
        img_transforms = None

        if args.cluster_feature == 'TITAN':
            # 1. 加载 TITAN (用于 Slide PT)
            titan_model = load_titan_model(titan_dir, device)
            if hasattr(args, 'max_alibi_tokens'):
                titan_model.vision_encoder.max_alibi_tokens = int(args.max_alibi_tokens)

            # 2. 提取 CONCH (用于 Patch Feature)
            print("[TITAN] Extracting CONCH encoder...")
            feature_extractor, img_transforms = titan_model.return_conch(pretrained_model_path=conch_bin)

        elif args.cluster_feature == 'ProvGigapath':
            feature_extractor, _, img_transforms = get_encoder(args.cluster_feature, target_img_size=args.patch_size)
        else:
            feature_extractor, img_transforms = get_encoder(args.cluster_feature, target_img_size=args.patch_size)

        _ = feature_extractor.eval()
        feature_extractor = feature_extractor.to(device)

        # ✅ 开始处理每个 Slide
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

                # 检查是否已存在
                if os.path.isfile(pt_file_path):
                    continue

                print(f'\nProcessing: {slide_name}')
                all_wsi_data = load_all_batches(file_path)

                # 1️⃣ 提取压缩后的 Patch 特征 (使用 CONCH 或其他)
                feats_list, coords_list, idxs_list = extract_and_accumulate(
                    all_wsi_data,
                    compression_model,
                    feature_extractor,  # 这里如果是 TITAN，传入的就是 conch encoder
                    img_transforms,
                    device
                )

                # 2️⃣ 保存全局排序后的 Patch Features (H5 和 PT)
                # feats_final: (N, 512), coords_final: (N, 2)
                feats_final, coords_final = save_globally_sorted_hdf5(output_h5_path, feats_list, coords_list,
                                                                      idxs_list)

                # 3️⃣ ✅ 如果是 TITAN，立即计算 Slide Embedding (slide_pt)
                if args.cluster_feature == 'TITAN' and titan_model is not None:
                    print(f"[TITAN] Computing Slide Embedding for {slide_name}...")

                    # 获取 TITAN 参数
                    titan_layer = getattr(args, 'titan_layer', -1)
                    titan_head = getattr(args, 'titan_head', 10)  # 默认 Head 10
                    one_based = getattr(args, 'titan_head_one_based', True)

                    # 准备数据
                    patch_feats = torch.from_numpy(feats_final).to(device, dtype=torch.float32)
                    patch_coords = torch.from_numpy(coords_final).to(device, dtype=torch.int64)
                    patch_size_lv0 = args.patch_size  # 假设压缩时的 patch size

                    # 运行 Slide Encoder
                    # 输入: [1, N, D], [1, N, 2]
                    slide_emb, attn_per_patch = titan_model.vision_encoder.forward_with_last_attn(
                        patch_feats.unsqueeze(0),
                        patch_coords.unsqueeze(0),
                        patch_size_lv0=int(patch_size_lv0),
                        head_no=int(titan_head),
                        head_is_one_based=bool(one_based),
                        layer=int(titan_layer),
                        no_proj=True,
                    )

                    # A. 保存 Slide Embedding (.pt)
                    slide_emb_path = os.path.join(slide_pt_dir, f"{slide_name}.pt")
                    torch.save(slide_emb.detach().cpu(), slide_emb_path)

                    # B. 保存 Attention 到 H5 (写回)
                    tag = f"L{titan_layer}_H{titan_head}{'1b' if one_based else '0b'}"
                    h5_key = f"titan_patch_attention_{tag}"
                    attn_np = attn_per_patch.detach().float().cpu().numpy().astype(np.float32)

                    with h5py.File(output_h5_path, "a") as f0:
                        if h5_key in f0: del f0[h5_key]
                        f0.create_dataset(h5_key, data=attn_np)
                        # 补充元数据
                        f0[h5_key].attrs["patch_size_lv0"] = int(patch_size_lv0)
                        f0[h5_key].attrs["head_no"] = int(titan_head)

                    # C. 生成并保存热力图 (可选)
                    if getattr(args, 'titan_save_attn_png', True):
                        # 估算 WSI 尺寸用于绘图
                        max_x, max_y = np.max(coords_final, axis=0)
                        scaled_h = (max_x // patch_size_lv0) + 2
                        scaled_w = (max_y // patch_size_lv0) + 2

                        attention_image = np.zeros((scaled_h, scaled_w), dtype=np.float32)
                        for i in range(len(coords_final)):
                            x, y = coords_final[i]
                            sx, sy = int(x // patch_size_lv0), int(y // patch_size_lv0)
                            if sx < scaled_h and sy < scaled_w:
                                attention_image[sx, sy] = float(attn_np[i])

                        # 应用优化 (Temp=0.5, P=99.95 适合 TITAN)
                        vis_temp = 4
                        clip_pct = getattr(args, 'titan_clip_percentile', 100)

                        opt_heatmap = apply_temperature_and_normalize(attention_image, vis_temp, clip_pct)

                        png_path = output_h5_path.replace(".h5", f"_titan_{tag}_attention_t{vis_temp}_p{clip_pct}.png")
                        plt.imsave(png_path, opt_heatmap.T, cmap="jet")

                    # 清理显存
                    del slide_emb, attn_per_patch, patch_feats, patch_coords
                    torch.cuda.empty_cache()

        # 还原 Args
        args.source = original_source
        args.save_dir = original_save_dir

#
# # def save_all_batches(file_path, all_batches_data):
# #     with open(file_path, "wb") as f:
# #         # 写入总 batch 数量
# #         total_batches = len(all_batches_data)
# #         f.write(struct.pack('I', total_batches))  # 'I' for unsigned int (4 bytes)
# #         # f.write(struct.pack('I', batch_size))  # 4 bytes for batch size
# #         for batch_data in all_batches_data:
# #             # # 写入当前 batch 的大小
# #             batch_size = len(batch_data)
# #             f.write(struct.pack('I', batch_size))  # 4 bytes for batch size
# #
# #             height, width = batch_data["shape"]
# #             f.write(struct.pack('II', height, width))  # each is 4 bytes
# #
# #             # 写入 y_strings 的长度
# #             y_strings = batch_data["strings"][0]  # y_strings 是一个 list
# #             y_strings_count = len(y_strings)
# #             f.write(struct.pack('I', y_strings_count))
# #
# #             # 依次写入每个 y_string
# #             for y_string in y_strings:
# #                 f.write(struct.pack('I', len(y_string)))  # 写入 y_string 的长度
# #                 f.write(y_string)  # 写入 y_string 的数据
# #
# #             # 写入 z_strings 的长度
# #             z_strings = batch_data["strings"][1]  # z_strings 是 batch size 个 list
# #             z_strings_count = len(z_strings)
# #             f.write(struct.pack('I', z_strings_count))
# #
# #             # 依次写入每个 z_string
# #             for z_string in z_strings:
# #                 f.write(struct.pack('I', len(z_string)))  # 写入 z_string 的长度
# #                 f.write(z_string)  # 写入 z_string 的数据
#
#
# # def load_all_batches(file_path):
# #     with open(file_path, "rb") as f:
# #         # 读取总 batch 数量
# #         total_batches = struct.unpack('I', f.read(4))[0]
# #
# #         all_batches_data = []
# #
# #         for _ in range(total_batches):
# #             # 读取 batch 大小
# #             batch_size = struct.unpack('I', f.read(4))[0]
# #             # batch_size = 144
# #             batch_data = []
# #             # for _ in range(batch_size):
# #             # 读取 shape
# #             height, width = struct.unpack('II', f.read(8))
# #             shape = (height, width)
# #
# #             # 读取 y_strings 的数量
# #             y_strings_count = struct.unpack('I', f.read(4))[0]
# #             y_strings = []
# #
# #             # 读取每个 y_string
# #             for _ in range(y_strings_count):
# #                 y_string_len = struct.unpack('I', f.read(4))[0]
# #                 y_string = f.read(y_string_len)
# #                 y_strings.append(y_string)
# #
# #             # 读取 z_strings 的数量
# #             z_strings_count = struct.unpack('I', f.read(4))[0]
# #             z_strings = []
# #
# #             # 读取每个 z_string
# #             for _ in range(z_strings_count):
# #                 z_string_len = struct.unpack('I', f.read(4))[0]
# #                 z_string = f.read(z_string_len)
# #                 z_strings.append(z_string)
# #
# #             # 重新组织数据格式
# #             batch_data.append({
# #                 "strings": [y_strings, z_strings],
# #                 "shape": shape
# #             })
# #             all_batches_data.append(batch_data)
# #
# #     return all_batches_data
# def save_all_batches(file_path, all_batches_data):
#     with open(file_path, "wb") as f:
#         # 写入总 batch 数量
#         total_batches = len(all_batches_data)
#         f.write(struct.pack('I', total_batches))  # 'I' for unsigned int (4 bytes)
#
#         for batch_data in all_batches_data:
#             # 写入当前 batch 的大小
#             batch_size = len(batch_data["strings"][1])  # 以 z_strings 数量作为 batch_size
#             f.write(struct.pack('I', batch_size))  # 4 bytes for batch size
#
#             # 写入 shape
#             height, width = batch_data["shape"]
#             f.write(struct.pack('II', height, width))  # each is 4 bytes
#
#             # # 写入 level
#             level = batch_data["level"]
#
#             if isinstance(level, list):  # 处理嵌套列表的情况
#                 f.write(struct.pack('I', len(level)))  # 写入外层列表长度
#                 for sublist in level:  # 遍历每个子列表
#                     if isinstance(sublist, list):  # 确保子元素是列表
#                         f.write(struct.pack('I', len(sublist)))  # 写入子列表长度
#                         for value in sublist:
#                             f.write(struct.pack('i', int(value)))  # 使用 'i' 来支持负数
#                     else:
#                         raise ValueError("Expected each element of level to be a list")
#             else:
#                 raise ValueError("Expected level to be a list of lists")
#
#             # 写入 y_strings 的长度
#             y_strings = batch_data["strings"][0]
#             y_strings_count = len(y_strings)
#             f.write(struct.pack('I', y_strings_count))
#
#             # 依次写入每个 y_string
#             for y_string in y_strings:
#                 f.write(struct.pack('I', len(y_string)))  # 写入 y_string 的长度
#                 f.write(y_string)  # 写入 y_string 的数据
#
#             # 写入 z_strings 的长度
#             z_strings = batch_data["strings"][1]
#             z_strings_count = len(z_strings)
#             f.write(struct.pack('I', z_strings_count))
#
#             # 依次写入每个 z_string
#             for z_string in z_strings:
#                 f.write(struct.pack('I', len(z_string)))  # 写入 z_string 的长度
#                 f.write(z_string)  # 写入 z_string 的数据
#
#
# # def load_all_batches(file_path):
# #     with open(file_path, "rb") as f:
# #         # 读取总 batch 数量
# #         total_batches = struct.unpack('I', f.read(4))[0]
# #
# #         all_batches_data = []
# #
# #         for _ in range(total_batches):
# #             # 读取 batch 大小
# #             batch_size = struct.unpack('I', f.read(4))[0]
# #
# #             # 读取 shape
# #             height, width = struct.unpack('II', f.read(8))
# #             shape = (height, width)
# #
# #             # 读取 level
# #             level_count = struct.unpack('I', f.read(4))[0]  # level 的数量
# #             levels = [struct.unpack('I', f.read(4))[0] for _ in range(level_count)]
# #
# #             # 如果只有一个 level，解包为单个值
# #             level = levels[0] if level_count == 1 else levels
# #
# #             # 读取 y_strings 的数量
# #             y_strings_count = struct.unpack('I', f.read(4))[0]
# #             y_strings = []
# #
# #             # 读取每个 y_string
# #             for _ in range(y_strings_count):
# #                 y_string_len = struct.unpack('I', f.read(4))[0]
# #                 y_string = f.read(y_string_len)
# #                 y_strings.append(y_string)
# #
# #             # 读取 z_strings 的数量
# #             z_strings_count = struct.unpack('I', f.read(4))[0]
# #             z_strings = []
# #
# #             # 读取每个 z_string
# #             for _ in range(z_strings_count):
# #                 z_string_len = struct.unpack('I', f.read(4))[0]
# #                 z_string = f.read(z_string_len)
# #                 z_strings.append(z_string)
# #
# #             # 重新组织数据格式
# #             batch_data = {
# #                 "strings": [y_strings, z_strings],
# #                 "shape": shape,
# #                 "level": level
# #             }
# #             all_batches_data.append(batch_data)
# #
# #     return all_batches_data
#
# def load_all_batches(file_path):
#     all_batches_data = []
#     with open(file_path, "rb") as f:
#         # 读取总 batch 数量
#         total_batches = struct.unpack('I', f.read(4))[0]
#
#         for _ in range(total_batches):
#             batch_data = {}
#
#             # 读取当前 batch 的大小
#             batch_size = struct.unpack('I', f.read(4))[0]
#
#             # 读取 shape
#             height, width = struct.unpack('II', f.read(8))
#             batch_data["shape"] = (height, width)
#
#             # 读取 level
#             level_length = struct.unpack('I', f.read(4))[0]
#             level = []
#             for _ in range(level_length):
#                 sublist_length = struct.unpack('I', f.read(4))[0]
#                 sublist = [struct.unpack('i', f.read(4))[0] for _ in range(sublist_length)]
#                 level.append(sublist)
#             batch_data["level"] = level
#
#             # 读取 y_strings
#             y_strings_count = struct.unpack('I', f.read(4))[0]
#             y_strings = []
#             for _ in range(y_strings_count):
#                 y_string_length = struct.unpack('I', f.read(4))[0]
#                 y_string = f.read(y_string_length)
#                 y_strings.append(y_string)
#
#             # 读取 z_strings
#             z_strings_count = struct.unpack('I', f.read(4))[0]
#             z_strings = []
#             for _ in range(z_strings_count):
#                 z_string_length = struct.unpack('I', f.read(4))[0]
#                 z_string = f.read(z_string_length)
#                 z_strings.append(z_string)
#
#             batch_data["strings"] = (y_strings, z_strings)
#             all_batches_data.append(batch_data)
#
#     return all_batches_data
# def extract_and_accumulate(all_wsi_data, compression_model, model, img_transforms, device):
#     """
#     对每个 batch 做 decompress、reshape、mask、提特征、排序，
#     并把结果累积到 Python 列表里返回。
#     """
#     feats_list = []
#     coords_list = []
#     idxs_list  = []
#
#     for batch_data in tqdm(all_wsi_data, desc="Extracting features"):
#         # 1) Decompress & reshape → patches
#         out_dec = compression_model.decompress(
#             batch_data["strings"],
#             batch_data["shape"],
#             torch.tensor(batch_data["level"]).to(device)
#         )
#         x_hat = out_dec['x_hat']  # (bs, C, H_full, W_full)
#
#         coord_idx_mat = np.array(batch_data["coord_index_list"])  # (H, W)
#         # print(coord_idx_mat.shape)
#         _, Hb, Wb = coord_idx_mat.shape
#         C = x_hat.shape[1]
#         ph, pw = x_hat.shape[2] // Hb, x_hat.shape[3] // Wb
#
#         patches = (
#             x_hat
#             .reshape(x_hat.shape[0], C, Hb, ph, Wb, pw)
#             .permute(0, 2, 4, 1, 3, 5)
#             .reshape(-1, C, ph, pw)  # (N_all, C,ph,pw)
#         )
#
#         # 2) 准备扁平 coords 和 indices
#         coords_mat    = np.array(batch_data["coord_list"])       # (H, W, 2)
#         coords_flat   = coords_mat.reshape(-1, 2)                # (N_all, 2)
#         idx_flat      = coord_idx_mat.reshape(-1)               # (N_all,)
#
#         # 3) mask & 提特征
#         mask          = idx_flat >= 0
#         valid_patches = patches[mask]
#         valid_coords  = coords_flat[mask]
#         valid_idxs    = idx_flat[mask]
#
#         valid_patches = valid_patches.to(device, non_blocking=True)
#         # valid_patches = img_transforms(valid_patches)
#         valid_patches = torch.nn.functional.interpolate(valid_patches, size=224, mode='bicubic', align_corners=False)
#         feats_valid   = model(valid_patches)                     # (N_valid, D)
#         feats_valid   = feats_valid.cpu().numpy().astype(np.float32)
#
#         # 4) batch 内部排序（可选，这里先排 batch 内部）
#         order         = np.argsort(valid_idxs)
#         feats_sorted  = feats_valid[order]
#         coords_sorted = valid_coords[order]
#         idxs_sorted   = valid_idxs[order].astype(np.int32)
#
#         # 累积
#         feats_list.append(feats_sorted)
#         coords_list.append(coords_sorted)
#         idxs_list.append(idxs_sorted)
#
#     return feats_list, coords_list, idxs_list
# ✅ 修改：extract_and_accumulate (兼容 TITAN/CONCH)

# def save_globally_sorted_hdf5(output_path, feats_list, coords_list, idxs_list):
#     """
#     合并所有 batch，做一次全局排序后，单次写入 HDF5。
#     """
#     # 1) 合并
#     all_feats  = np.concatenate(feats_list,  axis=0)  # (N_total, D)
#     all_coords = np.concatenate(coords_list, axis=0)  # (N_total, 2)
#     all_idxs   = np.concatenate(idxs_list,   axis=0)  # (N_total,)
#
#     # 2) 全局排序
#     global_order = np.argsort(all_idxs)
#     feats_final  = all_feats[global_order]
#     coords_final = all_coords[global_order]
#     # idxs_final   = all_idxs[global_order].astype(np.int32)
#
#     # 3) 写入 HDF5，一次性完成
#     asset_dict = {
#         'features': feats_final,   # (N_total, D)
#         'coords':   coords_final,  # (N_total, 2)
#         # 'indices':  idxs_final,    # (N_total,)
#     }
#     features = torch.from_numpy(feats_final)
#     torch.save(features, output_path.replace('h5_files', 'pt_files').replace('.h5', '.pt'))
#
#     original_path = re.sub(r"compressed_ProvGigapath_features_\d+/h5_files", "ProvGigapath_features/pt_files", output_path)
#     original_path = os.path.join(os.path.dirname(original_path), os.path.basename(original_path).split('_')[0] + '.pt')
#     original_features = torch.load(original_path)
#     print("原始特征 shape:", original_features.shape if hasattr(original_features, 'shape') else type(original_features))
#     print("压缩特征 shape:", features.shape if hasattr(features, 'shape') else type(features))
#     # mode='w' 覆盖写入
#     save_hdf5(output_path, asset_dict, attr_dict=None, mode='w')
# ✅ 修改：save_globally_sorted_hdf5 返回数据以便后续使用

# def extract_compressed_features(args, compression_model=None, current_time_str=None):
#     if args.eight == 1:
#         mode_list = ['val']
#     elif args.eight == 2:
#         mode_list = ['test']
#     elif args.eight == 3:
#         mode_list = ['train']
#     elif args.eight == 4:
#         mode_list = ['val']
#     else:
#         # mode_list = ['train', 'val', 'test']
#         mode_list = ['train']
#         # mode_list = ['val', 'test']
#     print('Decoding compressed features')
#     print(mode_list)
#     print('Loading model')
#     for mode in mode_list:
#     # for mode in ['val', 'test']:
#     # for mode in ['val']:
#         if current_time_str is None:
#             current_time_str = '_'+args.time_str_continue
#         original_source = args.source
#         original_save_dir = args.save_dir
#         args.source = os.path.join(original_source, mode)
#         args.save_dir = os.path.join(original_save_dir, mode)
#
#         patch_dir = os.path.join(args.save_dir, 'patches')
#         file_dir = os.path.join(args.save_dir, 'patches', 'compressed', args.experiment, 'bytes')
#         # file_folder = glob(os.path.join(file_dir, '*.bin'))
#         file_folder = [f for f in glob(os.path.join(file_dir, '*.bin')) if 'attention' in os.path.basename(f)]
#         # os.makedirs(os.path.join(file_dir, 'compressed_patches'), exist_ok=True)
#         compressed_features_save_path = os.path.join(patch_dir, f'compressed_{args.cluster_feature}_features{current_time_str}')
#         os.makedirs(compressed_features_save_path, exist_ok=True)
#         os.makedirs(os.path.join(compressed_features_save_path, 'pt_files'), exist_ok=True)
#         os.makedirs(os.path.join(compressed_features_save_path, 'h5_files'), exist_ok=True)
#         dest_dir = os.path.join(patch_dir, rf'compressed_{args.cluster_feature}_features{current_time_str}', rf'pt_files')
#         dest_folder = glob(os.path.join(dest_dir, '*.pt'))
#         args.source = original_source
#         args.save_dir = original_save_dir
#         if len(dest_folder) == len(file_folder):
#             print(rf"Condition met, all compressed_{args.cluster_feature}_features already exist in destination location, skipped")
#             return
#         device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
#         # compression_model_checkpoint = args.compression_model_checkpoint
#         # checkpoint = torch.load(compression_model_checkpoint)
#         # if compression_model is None:
#         #     if 'NewSwin' in args.experiment:
#         #         compression_model = NewAdaptiveCompressionSwinTChARM(model_config())
#         #     else:
#         #         compression_model = AdaptiveCompressionSwinTChARM(model_config())
#         #     compression_model = compression_model.to(device)
#         #
#         #     compression_model.load_state_dict(checkpoint["state_dict"])
#         #     checkpoint = None
#         #     compression_model.update(force=True)
#         #     compression_model.eval()
#
#         if args.cluster_feature == 'ProvGigapath':
#             feature_extractor, _, img_transforms = get_encoder(args.cluster_feature, target_img_size=args.patch_size)
#         else:
#             feature_extractor, img_transforms = get_encoder(args.cluster_feature, target_img_size=args.patch_size)
#
#         _ = feature_extractor.eval()
#         feature_extractor = feature_extractor.to(device)
#
#         with torch.no_grad():
#             for bag_candidate_idx in tqdm(range(len(file_folder))):
#             # for bag_candidate_idx, file_path in enumerate(file_folder):
#                 if args.eight == 4:
#                     bag_candidate_idx = len(file_folder) - bag_candidate_idx - 1
#                 else:
#                     bag_candidate_idx = bag_candidate_idx
#                 file_path = file_folder[bag_candidate_idx]
#                 # if bag_candidate_idx != 5:
#                 #     continue
#                 # slide_name = os.path.basename(file_path).replace('.bin', '')
#                 slide_name = os.path.splitext(os.path.basename(file_path))[0].split('_', 1)[0]
#                 bag_name = slide_name + '.h5'
#                 if os.path.isfile(
#                         os.path.join(patch_dir, rf'compressed_{args.cluster_feature}_features{current_time_str}', rf'pt_files', rf'{os.path.splitext(os.path.basename(file_path))[0]}.pt')):
#                     tmp_path = os.path.join(patch_dir, rf'compressed_{args.cluster_feature}_features{current_time_str}', rf'pt_files', rf'{os.path.splitext(os.path.basename(file_path))[0]}.pt')
#                     print(
#                         rf'{bag_candidate_idx}/{len(file_folder)}, compressed_{args.cluster_feature}_features{current_time_str} already exist in destination location {tmp_path}, skipped')
#                     continue
#                 # patch_file_path = os.path.join(patch_dir, slide_name + '.h5')
#                 # with h5py.File(patch_file_path, 'r') as f:
#                 #     coords = f['coords'][:]
#                 print(rf'\n feature extraction progress: {bag_candidate_idx}/{len(file_folder)} by feature_extractor: compressed_{args.cluster_feature}')
#                 print(slide_name)
#                 all_wsi_data = load_all_batches(file_path)
#                 count = 0
#                 output_path = os.path.join(compressed_features_save_path, 'h5_files', os.path.splitext(os.path.basename(file_path))[0] + '.h5')
#                 # mode = 'w'
#                 # for batch_data in tqdm(all_wsi_data):
#                 #     out_dec = compression_model.decompress(batch_data["strings"], batch_data["shape"], torch.tensor(batch_data["level"], dtype=torch.int32).to('cuda'))
#                 #     indices = torch.tensor(batch_data["level"], dtype=torch.int32).to('cuda') > 0
#                 #     batch = out_dec['x_hat']
#                 #
#                 #     batch = batch.reshape(batch.shape[0],batch.shape[1], batch.shape[2]//224, 224, batch.shape[3]//224, 224).permute(0,2,4,1,3,5).reshape(-1,batch.shape[1],224,224)
#                 #     batch = batch[indices.reshape(-1)]
#                 #     coord = coords[count:count+len(batch)].astype(np.int32)
#                 #     batch = batch.to(device, non_blocking=True)
#                 #     features = feature_extractor(batch)
#                 #     features = features.cpu().numpy().astype(np.float32)
#                 #     # whole_features = feature_extractor.forward_features(batch)
#                 #     # whole_features = whole_features.cpu().numpy().astype(np.float32)
#                 #     asset_dict = {'features': features, 'coords': coord}
#                 #     # asset_dict = {'whole_features': whole_features, 'coords': coords}
#                 #     save_hdf5(output_path, asset_dict, attr_dict=None, mode=mode)
#                 #     mode = 'a'
#
#                 # 1) 遍历所有 batch，累积 (feats, coords, idxs)
#                 feats_list, coords_list, idxs_list = extract_and_accumulate(
#                     all_wsi_data,
#                     compression_model,
#                     feature_extractor,
#                     img_transforms,
#                     device
#                 )
#
#                 # 2) 合并、全局排序并写入 HDF5
#                 save_globally_sorted_hdf5(output_path, feats_list, coords_list, idxs_list)
# ✅ 主函数修改
