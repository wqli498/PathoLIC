import math

import torch
from tqdm import tqdm
from compressai.losses import RateDistortionLoss
import os
from typing import Tuple, Union
from pytorch_msssim import ms_ssim
import numpy as np
from torchvision.transforms import ToPILImage
import PIL.Image as Image
import openslide
from glob import glob
from tqdm import tqdm
from clam_dataset_modules.dataset_h5 import Whole_Slide_Image_Compression_WithoutFeature_Dataset
from torch.utils.data import DataLoader
import shutil
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler, Subset
from torchvision import transforms


def flexible_collate_fn(batch):
    # 检查 batch 中的第一个元素类型
    first_elem = batch[0]

    # 如果 batch 的元素是 Tensor 并且形状一致，使用 torch.stack
    if isinstance(first_elem, torch.Tensor):
        try:
            return torch.stack(batch)
        except RuntimeError:
            pass  # 如果长度不一致则继续处理

    # 如果 batch 的元素是 list 或其他类型 (长度可能不一致)
    if isinstance(first_elem, list):
        # 如果是 list，则直接返回 batch
        return batch

    # 如果 batch 中的元素是其他嵌套结构 (如 dict)
    if isinstance(first_elem, dict):
        # 递归合并字典中的每个键的值
        collated = {}
        for key in first_elem:
            collated[key] = flexible_collate_fn([d[key] for d in batch])
        return collated

    # 默认情况下返回 batch，适用于长度不一致的情况
    return batch


def save_checkpoint(state, is_best, filename="checkpoint.pth.tar"):
    torch.save(state, filename)
    if is_best:
        best_filename = filename.replace(filename.split('/')[-1], "checkpoint_best_loss.pth.tar")
        shutil.copyfile(filename, best_filename)




def entropy_map_to_lambda(x, min_x=0, max_x=24, min_val=0.0025, max_val=0.05, gamma=1):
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
      gamma: 非线性调节参数，建议初始设为 1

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


def min_max_normalize(batch):
    # batch的形状: [B, C, H, W]
    batch_min = batch.view(batch.size(0), -1).min(dim=1).values  # 每个图像的最小值
    batch_max = batch.view(batch.size(0), -1).max(dim=1).values  # 每个图像的最大值

    # 扩展维度以便广播
    batch_min = batch_min.view(-1, 1, 1, 1)
    batch_max = batch_max.view(-1, 1, 1, 1)

    # Min-Max归一化
    batch_normalized = (batch - batch_min) / (batch_max - batch_min + 1e-7)  # 避免除以0
    return batch_normalized, batch_min, batch_max


# 定义一个函数进行逆变换
def min_max_denormalize(batch_normalized, batch_min, batch_max):
    # 逆变换
    batch_original = batch_normalized * (batch_max - batch_min) + batch_min
    return batch_original

def train_one_epoch(args, mode, model, net_opt, aux_opt, lr_scheduler, logger, tb_logger, epoch, device, best_loss=1e10, training_itr = 0):
    if epoch < 3:
        args.lambda_brightness = 1
    else:
        args.lambda_brightness = 0.1
    train_patch_save_dir = os.path.join(args.save_dir, mode, 'patches')
    train_patch_folder = glob(os.path.join(train_patch_save_dir, rf'*.h5'))

    num_batches = 0
    num_train_samples = 0
 
    for bag_candidate_idx in tqdm(range(len(train_patch_folder))):
        slide_name = train_patch_folder[bag_candidate_idx].split(os.sep)[-1].replace('.h5', '')
        bag_name = slide_name + '.h5'
        h5_file_path = train_patch_folder[bag_candidate_idx].replace(bag_name, rf'/{args.cluster_feature}_features/h5_files/{bag_name}')
        slide_file_path = os.path.join(args.source, mode, slide_name + '.svs')
        compression_file_path = train_patch_folder[bag_candidate_idx].replace(bag_name, rf'/entropy/{slide_name}_final_total.h5')

        print(slide_name)
        wsi = openslide.open_slide(slide_file_path)

        dataset = Whole_Slide_Image_Compression_WithoutFeature_Dataset(
            file_path=h5_file_path,
            wsi=wsi,
            compression_file_path=compression_file_path,
            num_block=args.compression_block_num_patch,
            normalization=args.normalization,
            randstainna=args.randstainna,
            img_size=256 if ('TCMGPT' in args.experiment) else 224,
        )

        # 每一轮采样固定数量的样本
        num_samples = args.compression_batch_size * 20
        if torch.cuda.device_count() > 1:

            sampler = torch.utils.data.distributed.DistributedSampler(dataset)
            train_dataloader = DataLoader(dataset=dataset, batch_size=args.compression_batch_size, sampler=sampler)
        else:
            loader_kwargs = {'num_workers': 0, 'pin_memory': True} if device.type == "cuda" else {}
            train_dataloader = DataLoader(dataset, batch_size=args.compression_batch_size, shuffle=True)

        current_step = 0
        num_batches = num_batches + len(train_dataloader)
        compression_level_labels = None
        for count, data in enumerate(tqdm(train_dataloader)):
            num_train_samples = num_train_samples + len(data['img'])
            net_opt.zero_grad()
            aux_opt.zero_grad()

            imgs = data['img']
            imgs = imgs.to(device, non_blocking=True).contiguous()

            imgs_indice = data['block_internal_label']
            imgs_indice = imgs_indice.to(device, non_blocking=True)

            # # higher level means higher entropy
            def biased_lambda_sampling(batch_size, block_num_patch, bias_power=2):
                compression_level_labels = torch.rand(batch_size, block_num_patch) ** bias_power
                return compression_level_labels

            compression_level_labels = biased_lambda_sampling(len(imgs), args.compression_block_num_patch).to(
                device).contiguous() * 24
            compression_level_labels = torch.mean(compression_level_labels, dim=1, keepdim=False)

            compression_lambda = entropy_map_to_lambda(compression_level_labels, min_val=min(args.lmbda), max_val=max(args.lmbda))

            Criterion = RateDistortionLoss(lmbda=compression_lambda, beta=args.beta,
                                           n_block=int(math.sqrt(args.compression_block_num_patch)), args=args)

            outputs = model(imgs, imgs_indice, compression_level_labels)
            criterion = Criterion(outputs, imgs, None)


            criterion["loss"].backward()
            net_opt.step()
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                aux_loss = model.module.aux_loss()  # 通过 model.module 访问原始模型
            else:
                aux_loss = model.aux_loss()  # 直接访问原始模型的方法

            aux_opt.step()
            current_step = current_step + 1
            training_itr = training_itr + 1
            if training_itr % args.num_batch_adjust_lr_schedule == 0:
                lr_scheduler.step()
            current_lr1 = net_opt.param_groups[0]['lr']
            current_lr2 = aux_opt.param_groups[0]['lr']
            if criterion["loss"].item() < best_loss:
                save_checkpoint(
                    {
                    "epoch": epoch + 1,
                    "training_itr": training_itr,
                    "state_dict": model.module.state_dict()if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model.state_dict(),
                    "comression_loss": None,
                    "optimizer": net_opt.state_dict(),
                    "aux_optimizer": aux_opt.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                    },
                    False,
                    os.path.join(args.save_dir, 'experiments', args.experiment, 'checkpoints',
                             "checkpoint_best_loss.pth.tar"),
                )
                best_loss = criterion["loss"].item()
            if training_itr % 100 == 1:
                tb_logger.add_scalar('{}'.format('[train]: loss'), criterion["loss"].item(), training_itr)
                tb_logger.add_scalar('{}'.format('[train]: bpp_loss'), criterion["bpp_loss"].mean().item(),
                                     training_itr)
                if criterion["mse_loss"] is not None:
                    tb_logger.add_scalar('{}'.format('[train]: mse_loss'), criterion["mse_loss"].mean().item(),
                                         training_itr)
                if criterion["ms_ssim_loss"] is not None:
                    tb_logger.add_scalar('{}'.format('[train]: ms_ssim_loss'), criterion["ms_ssim_loss"].item(),
                                         training_itr)
                if criterion["feature_loss"] is not None:
                    tb_logger.add_scalar('{}'.format('[train]: feature_loss'), criterion["feature_loss"].mean().item(),
                                         training_itr)

            if count % 100 == 0:
                if not criterion["ms_ssim_loss"]:
                    logger.info(
                        f"Train epoch {epoch}: ["
                        f"WSI[{bag_candidate_idx} | "
                        f"{count * len(data):5d}/{len(train_dataloader)}"
                        f" ({100. * count / len(train_dataloader):.0f}%)] "
                        f'Loss: {criterion["loss"].item():.4f} | '
                        f'MSE loss: {criterion["mse_loss"].mean().item():.4f} | '
                        f'Bpp loss: {criterion["bpp_loss"].mean().item():.2f} | '
                        f"Aux loss: {aux_loss.item():.2f} | "
                        f'Feature loss: {criterion["feature_loss"].mean().item() if criterion["feature_loss"] is not None else 0.0:.4f} | '
                    )
                else:
                    logger.info(
                        f"Train epoch {epoch}: ["
                        f"WSI[{bag_candidate_idx} | "
                        f"{count * len(data):5d}/{len(train_dataloader)}"
                        f" ({100. * count / len(train_dataloader):.0f}%)] "
                        f'Loss: {criterion["loss"].item():.4f} | '
                        f'MS-SSIM loss: {criterion["ms_ssim_loss"].item():.4f} | '
                        f'Bpp loss: {criterion["bpp_loss"].mean().item():.2f} | '
                        f"Aux loss: {aux_loss.item():.2f} | "
                        f'Feature loss: {criterion["feature_loss"].mean().item() if criterion["feature_loss"] is not None else 0.0:.4f} | '
                    )
            print(rf'training_itr:{training_itr}, epoch:{epoch}, WSI[{bag_candidate_idx}, batch:{count}, loss:{criterion["loss"].item():.4f}, MSE compression_loss: {criterion["mse_loss"].mean().item():.4f}, Bpp comression_loss: {criterion["bpp_loss"].mean().item():.2f}, aux_loss:{aux_loss}, feature_loss: {criterion["feature_loss"].mean().item() if criterion["feature_loss"] is not None else 0.0:.4f}, Current net_opt lr: {current_lr1}, Current aux_opt lr: {current_lr2}')
        if (len(train_patch_folder) > 100 and bag_candidate_idx % 100 == 0) or len(train_patch_folder) <= 100:
            save_checkpoint(
            {
                "epoch": epoch + 1,
                "training_itr": training_itr,
                "state_dict": model.module.state_dict()if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model.state_dict(),
                "comression_loss": None,
                "optimizer": net_opt.state_dict(),
                "aux_optimizer": aux_opt.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
            },
            False,
            os.path.join(args.save_dir, 'experiments', args.experiment, 'checkpoints',
                         rf"checkpoint_%03d-{bag_candidate_idx}.pth.tar" % (epoch + 1)),
        )
    print('num_batches:', num_batches, 'num_train_samples:', num_train_samples)
    return model, net_opt, aux_opt, lr_scheduler, tb_logger, best_loss, training_itr