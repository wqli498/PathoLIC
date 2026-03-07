import torch
from tqdm import tqdm
from compressai.losses import RateDistortionLoss
import os
from typing import Any, Dict, List
from pytorch_msssim import ms_ssim
import numpy as np
from torchvision.transforms import ToPILImage
import PIL.Image as Image
import openslide
from glob import glob
from tqdm import tqdm
from clam_dataset_modules.dataset_h5 import Whole_Slide_Image_Compression_WithoutFeature_Dataset
from torch.utils.data import DataLoader
import math
import struct
import time
import torch.nn.functional as F
from torchvision import transforms

import struct
import cv2
import io


def tensor_to_pil(img_tensor):
    arr = img_tensor.cpu().detach().numpy()
    arr = np.clip(arr, 0.0, None)
    arr = arr.transpose(1, 2, 0)
    maxv = arr.max()
    if maxv <= 1.0:
        arr = (arr * 255.0).round()
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    return pil_img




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
def save_all_batches(file_path, all_batches_data):
    with open(file_path, "wb") as f:
        # 写入总 batch 数量
        total_batches = len(all_batches_data)
        f.write(struct.pack('I', total_batches))  # 'I' for unsigned int (4 bytes)

        for batch_data in all_batches_data:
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
            all_batches_data.append(batch_data)

    return all_batches_data



def psnr(a: torch.Tensor, b: torch.Tensor, max_val: int = 255) -> float:
    return 20 * math.log10(max_val) - 10 * torch.log10((a - b).pow(2).mean())


def compute_metrics(
    org: torch.Tensor, rec: torch.Tensor, max_val: int = 255
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    org = (org * max_val).clamp(0, max_val).round()
    rec = (rec * max_val).clamp(0, max_val).round()
    metrics["psnr-rgb"] = psnr(org, rec).item()
    metrics["ms-ssim-rgb"] = ms_ssim(org, rec, data_range=max_val).item()
    return metrics


def torch2img(x: torch.Tensor) -> Image.Image:
    return ToPILImage()(x.clamp_(0, 1)) if x.dim() == 4 else ToPILImage()(x.clamp_(0, 1))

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



def eval_one_epoch(mode, model, device, epoch, args, data_loader, logger_val, tb_logger, wsi_num):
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
    byte_file_dir = os.path.join(args.save_dir, mode, 'patches', 'compressed', args.experiment, 'bytes')
    os.makedirs(byte_file_dir, exist_ok=True)

    slide_name = glob(os.path.join(args.save_dir, mode, 'patches', rf'*.h5'))[wsi_num].split(os.sep)[-1].replace('.h5', '')

    with torch.no_grad():
        model.eval()
        for count, data in enumerate(tqdm(data_loader)):
            imgs = data['img']
            imgs = imgs.to(device, non_blocking=True)

            imgs_indice = data['block_internal_label']
            imgs_indice = imgs_indice.to(device, non_blocking=True)

            compression_level_labels = torch.ones(len(imgs), args.compression_block_num_patch).cuda() * 24 * args.compression_loss_cal_type / 10
            compression_level_labels = torch.mean(compression_level_labels, dim=1, keepdim=False)
            compression_lambda = entropy_map_to_lambda(compression_level_labels, min_val=min(args.lmbda), max_val=max(args.lmbda))


            start = time.time()
            out_enc = model.compress(imgs, imgs_indice, compression_level_labels)

            out_enc_list.append(out_enc)
            enc_time += time.time() - start
            start = time.time()
            out_dec = model.decompress(out_enc["strings"], out_enc["shape"], torch.tensor(out_enc["level"]).to(device))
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
            if 'FLIC1024' in args.experiment:
                bpp = sum(len(s) for s in out_enc["z_strings"]) * 8.0 / num_pixels
            else:
                bpp = sum(len(s[0]) for s in out_enc["strings"]) * 8.0 / num_pixels
            logger_val.info(
                f"WSI[{wsi_num} | "
                f"Batch[{count}] | "
                f"Bpp loss: {bpp:.4f} | "
                f"PSNR: {p:.4f} | "
                f"MS-SSIM: {m:.4f} | "
                f"Encoding Latency: {enc_time:.4f} | "
                f"Decoding latency: {dec_time:.4f}"
            )
            
        save_all_batches(os.path.join(byte_file_dir, rf'{slide_name}_{args.compression_loss_cal_type}.bin'), out_enc_list)
        print(rf'{slide_name} enc time: {enc_time} s dec: {dec_time} s')

        tb_logger.add_scalar('{}'.format(rf'[{mode}]: loss'), loss.avg, epoch + 1)
        tb_logger.add_scalar('{}'.format(rf'[{mode}]: bpp_loss'), bpp_loss.avg, epoch + 1)
        tb_logger.add_scalar('{}'.format(rf'[{mode}]: psnr'), psnr.avg, epoch + 1)
        tb_logger.add_scalar('{}'.format(rf'[{mode}]: ms-ssim'), ms_ssim.avg, epoch + 1)

        if out_criterion["mse_loss"] is not None:
            logger_val.info(
                f"compression_loss_cal_type: {args.compression_loss_cal_type:.4f}, 0max,1min,2variable"  # 新增的变量信息
                f"Test epoch {epoch}: Average losses: "
                f"WSI[{wsi_num} | "
                f"Loss: {loss.avg:.4f} | "
                f"MSE loss: {mse_loss.avg:.4f} | "
                f"Bpp loss: {bpp_loss.avg:.4f} | "
                f"Aux loss: {aux_loss.avg:.2f} | "
                f"PSNR: {psnr.avg:.6f} | "
                f"MS-SSIM: {ms_ssim.avg:.6f}"
            )
            tb_logger.add_scalar('{}'.format(rf'[{mode}]: mse_loss'), mse_loss.avg, epoch + 1)
        if out_criterion["ms_ssim_loss"] is not None:
            logger_val.info(
                f"compression_loss_cal_type: {args.compression_loss_cal_type:.4f}, 0max,1min,2variable"  # 新增的变量信息
                f"Test epoch {epoch}: Average losses: "
                f"WSI[{wsi_num} | "
                f"Loss: {loss.avg:.4f} | "
                f"MS-SSIM loss: {ms_ssim_loss.avg:.4f} | "
                f"Bpp loss: {bpp_loss.avg:.4f} | "
                f"Aux loss: {aux_loss.avg:.2f} | "
                f"PSNR: {psnr.avg:.6f} | "
                f"MS-SSIM: {ms_ssim.avg:.6f}"
            )
            tb_logger.add_scalar('{}'.format(rf'[{mode}]: ms_ssim_loss'), ms_ssim_loss.avg, epoch + 1)
        print(rf'epoch:{epoch}, loss.avg:{loss.avg}, bpp_loss.avg:{bpp_loss.avg}, aux_loss.avg:{aux_loss.avg}, mse_loss.avg:{mse_loss.avg}, psnr.avg:{psnr.avg}, ms_ssim.avg:{ms_ssim.avg}')
        return loss.avg

def eval_model(args, mode, model, logger, tb_logger, epoch, device, num_slide=0):
    print('Validation!')
    val_patch_save_dir = os.path.join(args.save_dir, mode, 'patches')
    val_patch_folder = glob(os.path.join(val_patch_save_dir, rf'*.h5'))
    val_loss = None
    num_batches = 0
    num_val_samples = 0

    for bag_candidate_idx in tqdm(range(len(val_patch_folder))):
        slide_name = val_patch_folder[bag_candidate_idx].split(os.sep)[-1].replace('.h5', '')
        bag_name = slide_name + '.h5'
        h5_file_path = os.path.join(val_patch_save_dir, args.cluster_feature + '_features', 'h5_files', bag_name)
        slide_file_path = os.path.join(args.source, mode, slide_name + '.svs')
        compression_file_path = os.path.join(val_patch_save_dir, 'entropy', rf'{slide_name}_final_total.h5')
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
        )

        loader_kwargs = {'num_workers': 0, 'pin_memory': True} if device.type == "cuda" else {}
        val_dataloader = DataLoader(dataset=dataset, batch_size=1, **loader_kwargs)
        num_batches += len(val_dataloader)
        num_val_samples += len(val_dataloader.dataset)


        for i in range(11):
            print(f"Evaluating with compression_loss_cal_type = {i}")
            args.compression_loss_cal_type = i
            if val_loss:
                val_loss += len(val_dataloader.dataset) * eval_one_epoch(mode, model, device, epoch, args, val_dataloader, logger, tb_logger,
                                           bag_candidate_idx)
            else:
                val_loss = eval_one_epoch(mode, model, device, epoch, args, val_dataloader, logger, tb_logger,
                                          bag_candidate_idx)
                val_loss *= len(val_dataloader.dataset)

    print('num_batches:', num_batches, 'num_train_samples:', num_val_samples)
    return val_loss / num_val_samples



    # 假设 val_patch_save_dir 为保存 patch 的目录
    val_patch_save_dir = os.path.join(args.save_dir, mode, 'patches')
    val_patch_folder = glob(os.path.join(val_patch_save_dir, '*.h5'))
    if num_slide == 0:
        num_slide = len(val_patch_folder)

    for bag_candidate_idx in tqdm(range(len(val_patch_folder)), desc="Evaluating Slides"):
        # if bag_candidate_idx < len(val_patch_folder) - num_slide:
        # # if bag_candidate_idx >= num_slide:
        #     continue
        slide_name = os.path.basename(val_patch_folder[bag_candidate_idx]).replace('.h5', '')
        bag_name = slide_name + '.h5'
        h5_file_path = os.path.join(val_patch_save_dir, args.cluster_feature + '_features', 'h5_files', bag_name)
        slide_file_path = os.path.join(args.source, mode, slide_name + '.svs')
        compression_file_path = os.path.join(val_patch_save_dir, 'entropy', f'{slide_name}_final_total.h5')
        print(f"Processing slide: {slide_name}")
        # 打开 whole-slide 图像（假设使用 openslide）
        import openslide
        wsi = openslide.open_slide(slide_file_path)

        dataset = Whole_Slide_Image_Compression_WithoutFeature_Dataset(
            file_path=h5_file_path,
            wsi=wsi,
            compression_file_path=compression_file_path,
            num_block=args.compression_block_num_patch,
            normalization=args.normalization,
            randstainna=args.randstainna,
            is_train=False,
            img_size=256,
        )
        loader_kwargs = {'num_workers': 0, 'pin_memory': False}
        val_dataloader = DataLoader(dataset=dataset, batch_size=1, **loader_kwargs)
        # 分别调用 JPEG 和 JPEG2000 评估函数
        # eval_jpeg(mode, args, val_dataloader, logger, bag_candidate_idx)
        eval_jpeg2000(mode, args, val_dataloader, logger, bag_candidate_idx)