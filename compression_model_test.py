import torch
import os
from typing import Tuple, Union
from pytorch_msssim import ms_ssim
import numpy as np
from torchvision.transforms import ToPILImage
import PIL.Image as Image
import time
import struct
import torch.nn.functional as F
import openslide
from glob import glob
from tqdm import tqdm
from clam_dataset_modules.dataset_h5 import Whole_Slide_Image_Compression_WithoutFeature_Dataset
from torch.utils.data import DataLoader
from typing import Any, Dict, List
import math
from torchvision import transforms
import struct
import time

import struct
from compressai.losses import RateDistortionLoss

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
                        # f.write(struct.pack('I', int(v)))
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
                        # v = struct.unpack('I', f.read(4))[0]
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



    all_batches_data = []
    with open(file_path, "rb") as f:
        # 读取总 batch 数量
        total_batches = struct.unpack('I', f.read(4))[0]

        for _ in range(total_batches):
            batch_data = {}

            # 读取 z_shape
            z_height, z_width = struct.unpack('II', f.read(8))
            batch_data["z_shape"] = (z_height, z_width)

            # # 读取 y_size
            # y_h, y_w = struct.unpack('II', f.read(8))
            # batch_data["y_size"] = (y_h, y_w)

            # 读取 minmax
            minmax_val = struct.unpack('I', f.read(4))
            batch_data["minmax"] = minmax_val

            # 读取 level
            level_length = struct.unpack('I', f.read(4))[0]
            level = []
            for _ in range(level_length):
                sublist_length = struct.unpack('I', f.read(4))[0]
                sublist = [struct.unpack('f', f.read(4))[0] for _ in range(sublist_length)]
                level.append(sublist)
            batch_data["level"] = level

            # 读取 z_strings
            z_strings_count = struct.unpack('I', f.read(4))[0]
            z_strings = []
            for _ in range(z_strings_count):
                z_str_length = struct.unpack('I', f.read(4))[0]
                z_str = f.read(z_str_length)
                z_strings.append(z_str)
            batch_data["z_strings"] = z_strings

            all_batches_data.append(batch_data)

    return all_batches_data

def mypsnr(a: torch.Tensor, b: torch.Tensor, max_val: int = 255) -> float:
    return 20 * math.log10(max_val) - 10 * torch.log10((a - b).pow(2).mean())


def compute_metrics(
        org: torch.Tensor, rec: torch.Tensor, max_val: int = 255
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    org = (org * max_val).clamp(0, max_val).round()
    rec = (rec * max_val).clamp(0, max_val).round()
    metrics["psnr-rgb"] = mypsnr(org, rec).item()
    metrics["ms-ssim-rgb"] = ms_ssim(org, rec, data_range=max_val).item()
    return metrics


def torch2img(x: torch.Tensor) -> Image.Image:
    return ToPILImage()(x.clamp_(0, 1).squeeze()) if x.dim() == 4 else ToPILImage()(x.clamp_(0, 1))


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def entropy_map_to_lambda(x, min_x=0, max_x=24, min_val=0.0025, max_val=0.05, gamma=1.2):
    """
    将输入 x（假设在 [min_x, max_x] 内）映射到 [min_val, max_val] 的 λ 值，
    采用指数映射：

      λ = min_val * (max_val / min_val) ** ( ((x - min_x) / (max_x - min_x)) ** gamma )

    参数说明：
      x: 输入的质量值（例如一个标量或张量，范围在 0～24）
      min_x: 质量输入下界，默认为 0
      max_x: 质量输入上界，默认为 24
      min_val: 对应最低质量时的 λ，默认为 0.0025
      max_val: 对应最高质量时的 λ，默认为 0.05
      gamma: 非线性调节参数，建议初始设为 1.2

    返回：
      映射后的 λ 值，与 x 的形状一致
    """
    # 限制输入范围
    x = torch.clamp(x, min=min_x, max=max_x)
    # 归一化到 [0, 1]
    scale = (x - min_x) / (max_x - min_x)
    # 使用指数映射进行非线性转换
    lambda_val = min_val * (max_val / min_val) ** (scale ** gamma)
    return lambda_val


def compute_entropy_per_batch(images):
    """
    输入：
    - images (torch.Tensor): 大小为 (bs, 3, 896, 896) 的批量图像张量

    输出：
    - entropy_tensor (torch.Tensor): 大小为 (bs, 16) 的熵向量，每张图像对应一个长度为 16 的熵向量
    """
    assert images.dim() == 4 and images.shape[1:] == (3, 896, 896), "输入图像大小必须为 (bs, 3, 896, 896)"

    bs = images.shape[0]  # 批量大小

    # 切分为小块 (bs, 3, 4, 4, 224, 224)
    patches = images.unfold(2, 224, 224).unfold(3, 224, 224)
    # 调整为 (bs, 16, 3, 224, 224)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(bs, 16, 3, 224, 224)

    # 展平每个小块的空间维度，形状为 (bs, 16, 3, 224*224)
    patches_flat = patches.reshape(bs, 16, 3, -1)

    bins = 256
    # 将像素值映射到整数 bins，范围 [0, 255]
    patches_quantized = (patches_flat * (bins - 1)).long()  # (bs, 16, 3, 224*224)

    # 初始化直方图张量
    histograms = torch.zeros(bs, 16, 3, bins, device=images.device)
    # print(patches_quantized)
    # 使用 one-hot 编码和 sum 操作来计算直方图
    one_hot = torch.nn.functional.one_hot(patches_quantized, num_classes=bins).float()  # (bs, 16, 3, 224*224, 256)
    histograms = one_hot.sum(dim=3)  # 按像素维度求和，得到 (bs, 16, 3, 256)

    # 计算概率分布
    histograms = histograms + 1e-10  # 防止 log(0)
    probs = histograms / histograms.sum(dim=3, keepdim=True)  # (bs, 16, 3, 256)

    # 计算熵
    entropy = -torch.sum(probs * torch.log2(probs), dim=3)  # (bs, 16, 3)

    # 对每个小块的三通道熵求和，得到 (bs, 16)
    entropy_total = entropy.sum(dim=2)

    return entropy_total

def test_one_epoch(mode, data_loader, model, logger_test, save_dir, epoch, wsi_num, original_wsi_path, args,
                   test_type, device, tb_logger):
    loss = AverageMeter()
    bpp_loss = AverageMeter()
    mse_loss = AverageMeter()
    ms_ssim_loss = AverageMeter()
    aux_loss = AverageMeter()
    psnr = AverageMeter()
    ms_ssim = AverageMeter()
    enc_time = 0
    dec_time = 0
    out_enc_list = []
    out_dec_list = []
    all_coord_list = []
    all_coord_index_list = []
    all_attention_value_list = []
    byte_file_dir = os.path.join(args.save_dir, mode, 'patches', 'compressed', args.experiment, 'bytes', 'TITAN' if args.attention_type == 'auto_titan' else 'CHIEF')
    os.makedirs(byte_file_dir, exist_ok=True)

    slide_name = glob(os.path.join(args.save_dir, mode, 'patches', rf'*.h5'))[wsi_num].split(os.sep)[-1].replace('.h5', '')


    target_file = os.path.join(byte_file_dir,
                                rf'{slide_name}_attention_{min(args.lmbda)}_{max(args.lmbda)}.bin')

    if target_file and os.path.exists(target_file):
        print(f"Skipping {slide_name}, file already exists: {target_file}")
        return  # 直接结束函数，处理下一张 slide
    # -----------------------------------
    with (torch.no_grad()):
        model.eval()
        for count, data in enumerate(tqdm(data_loader)):

            imgs = data['img']

            imgs = imgs.to(device, non_blocking=True)

            imgs_indice = data['block_internal_label']
            imgs_indice = imgs_indice.to(device, non_blocking=True)
            coords = data["coord_list"].numpy().tolist()
            coords_index = data["coord_index_list"].numpy().tolist()
            attention_values = data['attention_value_list'].numpy().tolist()
            all_coord_list.append(coords)
            all_coord_index_list.append(coords_index)
            all_attention_value_list.append(attention_values)

            attn = data['attention_value_list'].to(device, non_blocking=True)
            mask = attn != -1
            sum_valid = (attn * mask).sum(dim=(1, 2))
            count_valid = mask.sum(dim=(1, 2))
            compression_level_labels = sum_valid / count_valid.clamp(min=1)*23.15

            compression_lambda = entropy_map_to_lambda(compression_level_labels, min_val=min(args.lmbda), max_val=max(args.lmbda))
            compression_lambda_mean = compression_lambda.mean()
            start = time.time()
            out_enc = model.compress(imgs, imgs_indice, compression_level_labels)


            out_enc_list.append(out_enc)
            enc_time += time.time() - start
            start = time.time()
            out_dec = model.decompress(out_enc["strings"], out_enc["shape"], compression_level_labels)
            dec_time += time.time() - start
            Criterion = RateDistortionLoss(lmbda=compression_lambda, beta=args.beta,
                                           n_block=int(math.sqrt(args.compression_block_num_patch)), args=args)

            outputs = model(imgs, imgs_indice, compression_level_labels)
            out_criterion = Criterion(outputs, imgs, None)

            
            aux_loss.update(model.aux_loss())
            bpp_loss.update(out_criterion["bpp_loss"].mean())
            loss.update(out_criterion["loss"])
            if out_criterion["mse_loss"] is not None:
                mse_loss.update(out_criterion["mse_loss"].mean())
            if out_criterion["ms_ssim_loss"] is not None:
                ms_ssim_loss.update(out_criterion["ms_ssim_loss"])

            
            metrics = compute_metrics(imgs, outputs["x_hat"], 255)
            p, m = metrics["psnr-rgb"], metrics["ms-ssim-rgb"]
            psnr.update(p)
            ms_ssim.update(m)

            num_pixels = imgs.size(0) * imgs.size(2) * imgs.size(3)
            bpp = sum(len(s[0]) for s in out_enc["strings"]) * 8.0 / num_pixels
            logger_test.info(
                f"WSI[{wsi_num} | "
                f"Batch[{count}] | "
                f"Bpp loss: {bpp:.4f} | "
                f"PSNR: {p:.4f} | "
                f"MS-SSIM: {m:.4f} | "
                f"Encoding Latency: {enc_time:.4f} | "
                f"Decoding latency: {dec_time:.4f}"
            )

        save_all_batches(os.path.join(byte_file_dir, rf'{slide_name}_attention_{min(args.lmbda)}_{max(args.lmbda)}.bin'), out_enc_list, all_coord_list, all_coord_index_list, all_attention_value_list)

        print(rf'{slide_name} enc time: {enc_time} s dec: {dec_time} s')

 

def test_model(args, mode, model, logger, tb_logger, epoch, device, test_type=0, attention_type=None):

    model.eval()
    test_patch_save_dir = os.path.join(args.save_dir, mode, 'patches')
    test_patch_folder = glob(os.path.join(test_patch_save_dir, rf'*.h5'))
    for bag_candidate_idx in tqdm(range(len(test_patch_folder))):
        slide_name = test_patch_folder[bag_candidate_idx].split(os.sep)[-1].replace('.h5', '')
        bag_name = slide_name + '.h5'

        if test_type==-1 and os.path.isfile(os.path.join(args.save_dir, mode, 'patches', 'compressed', args.experiment, 'bytes', 'TITAN' if args.attention_type == 'auto_titan' else 'CHIEF', rf'{slide_name}_attention_{min(args.lmbda)}_{max(args.lmbda)}.bin')):
            print(
                rf'{bag_candidate_idx}/{len(test_patch_folder)}, compressed_bin already exist in destination location, skipped.')
            continue

        h5_file_path = os.path.join(test_patch_save_dir, args.cluster_feature + '_features', 'h5_files', bag_name)
        slide_file_path = os.path.join(args.source, mode, slide_name + '.svs')
        compression_file_path = os.path.join(test_patch_save_dir, 'entropy', rf'{slide_name}_final_total.h5')
        print(slide_name)
        wsi = openslide.open_slide(slide_file_path)

        dataset = Whole_Slide_Image_Compression_WithoutFeature_Dataset(
            file_path=h5_file_path,
            wsi=wsi,
            compression_file_path=compression_file_path,
            num_block=args.compression_block_num_patch,
            normalization=args.normalization,
            randstainna=args.randstainna,
            is_train=False,
            img_size=256 if ('TCMGPT' in args.experiment) else 224,
            attention_h5_key=attention_type
        )

        loader_kwargs = {'num_workers': 8, 'pin_memory': True} if device.type == "cuda" else {}
        test_dataloader = DataLoader(dataset=dataset, batch_size=args.compression_batch_size*int(16/args.compression_block_num_patch), **loader_kwargs)

        model.to(device)
        test_one_epoch(mode=mode, model=model, data_loader=test_dataloader, logger_test=logger,
                       save_dir=os.path.join(test_patch_save_dir, 'compressed_images'), epoch=epoch,
                       wsi_num=bag_candidate_idx, original_wsi_path=slide_file_path, args=args, test_type=test_type, device=device, tb_logger=tb_logger)


