from __future__ import print_function

import argparse
import os
import torch
import pandas as pd
from create_patches_fp import seg_and_patch
from patch_labeling import feature_extraction_by_pretrained_model
from tensorboardX import SummaryWriter
import logging
from tqdm import tqdm
import openslide
import h5py
from glob import glob
from torch.utils.data import DataLoader
from wsi_core.WholeSlideImage import WholeSlideImage

from newvariabletcm import GPT_TCMDarker

from compressai.losses import RateDistortionLoss
import torch.optim as optim
import shutil
from logger import setup_logger
import json
from compression_model_test import test_model
import random
from compression_model_training import train_one_epoch
import time
from datetime import datetime
from decompression_and_extract_features import extract_compressed_features
from compression_model_validation import eval_model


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
                    choices=['hist', 'UNI', 'CONCH', 'ProvGigapath', 'Virchow', 'Virchow2', 'Quilt1m_clip', 'TITAN'],
                    help='type of feature to cluster')

parser.add_argument('--test_save_num', type=int, default=-1)
parser.add_argument('--num_pca_components', type=int, default=0)
parser.add_argument('--num_clusters', type=int, default=8)
parser.add_argument('--patch_keep_ratio', type=float, default=0.1)
parser.add_argument('--adjust_clusters', type=bool, default=False)
parser.add_argument("--feature_extraction_batch_size", type=int, default=8, help="Batch size (default: %(default)s)")

parser.add_argument('--compression_save', default=True, help='Save model to disk')
# parser.add_argument("--max_lambda", default=1e-2, type=float, help="max bit-rate distortion parameter", )
# parser.add_argument("--min_lambda", default=1e-5, type=float, help="min bit-rate distortion parameter", )
parser.add_argument("--lambda", dest="lmbda", nargs='+', help="Bit-rate distortion parameter (default: %(default)s)", )
parser.add_argument("--beta", type=float, default=1,
                    help="Bit-rate distortion parameter, feature cosine similarity parameter", )
# parser.add_argument("-lr", "--learning-rate", default=1e-4, type=float, help="Learning rate (default: %(default)s)", )
parser.add_argument("--learning_rate", default=1e-4, type=float, help="Learning rate (default: %(default)s)", )
parser.add_argument("--learning_rate_scale", default=0.1, type=float, help="Learning rate (default: %(default)s)", )
parser.add_argument("--aux_learning_rate", default=1e-4, type=float,
                    help="Auxiliary comression_loss learning rate (default: %(default)s)", )
parser.add_argument("--metrics", type=str, default="mse", help="Optimized for (default: %(default)s)", )
parser.add_argument("--compression_batch_size", type=int, default=128, help="Batch size (default: %(default)s)")
parser.add_argument("--seed", type=float, default=42, help="Set random seed for reproducibility")
parser.add_argument("--clip_max_norm", default=1.0, type=float,
                    help="gradient clipping max norm (default: %(default)s", )
parser.add_argument("-c", "--compression_model_checkpoint", default=None, type=str,
                    help="pretrained compression model path")
parser.add_argument("-e", "--compression_epochs", default=1000, type=int,
                    help="Number of epochs (default: %(default)s)", )
parser.add_argument("--experiment", default='SwinT', type=str, help="experiment name", )
parser.add_argument("--compression_loss_cal_type", default=2, type=int, help="compression loss calculation type", )
parser.add_argument("--compression_block_num_patch", type=int, default=256, help="Block size (default: %(default)s)")
parser.add_argument("--only_test_compression", type=bool, default=False, help="Only test checkpoint")
parser.add_argument("--batch_lr_schedule", default=False, action='store_true',
# parser.add_argument("--batch_lr_schedule", default=True,
                    help="Lr schedule learning based on batch (default: %(default)s)")
parser.add_argument("--num_batch_adjust_lr_schedule", type=int, default=15000,
                    help="Number of batch adjustment learning schedule based on batch (default: %(default)s)")
parser.add_argument("--extract_compressed_feature", type=bool, default=False,
                    help="Extract features of compression images")
parser.add_argument("--time_str_continue", type=str, default=None, help="Extract features of compression images")
parser.add_argument("--test_all", type=bool, default=True, help="False means only test one wsi")
parser.add_argument("--normalization", type=bool, default=False, help="reinhard normalization")
parser.add_argument("--hed_loss", type=bool, default=False, help="add hed loss")
parser.add_argument("--brightness_loss", type=bool, default=False, help="add hed loss")
parser.add_argument("--lambda_brightness", default=0.05, type=float, help="brightness weight", )
parser.add_argument("--randstainna", type=bool, default=False, help="add stain normalization")
parser.add_argument("--eight", type=int, default=0, help="8 gpu choice")
parser.add_argument("--attention_type", type=str, default='patch_attention', help="chief or titan")
parser.add_argument("--titan_folder", type=str,
                    default=None,
                    help="folder for TITAN pretrained assets used in compressed feature extraction")
parser.add_argument("--conch_bin_path", type=str,
                    default=None,
                    help="path to CONCH v1.5 pytorch_model.bin used in compressed feature extraction")


def save_patch_img(args):
    patch_image_save_dir = os.path.join(args.save_dir, 'patches', 'images')
    os.makedirs(patch_image_save_dir, exist_ok=True)
    patch_folder = glob(os.path.join(args.save_dir, 'patches', '*.h5'))
    for bag_candidate_idx in tqdm(range(len(patch_folder))):
        patch_file_path = patch_folder[bag_candidate_idx]
        if args.test_save_num != -1:
            if bag_candidate_idx > args.test_save_num:
                continue
        slide_name = patch_file_path.split(os.sep)[-1].replace('.h5', '')
        if bag_candidate_idx < 12:
            continue
        print(slide_name)
        bag_name = slide_name + '.h5'
        slide_file_path = os.path.join(args.source, slide_name + '.svs')
        print('\nprogress: {}/{}, save each patch'.format(bag_candidate_idx, len(patch_folder)))
        print(slide_name)
        os.makedirs(os.path.join(patch_image_save_dir, slide_name), exist_ok=True)
        wsi = WholeSlideImage(slide_file_path).wsi
        with h5py.File(patch_file_path, "r") as f:
            dset = f['coords']
            patch_level = f['coords'].attrs['patch_level']
            patch_size = f['coords'].attrs['patch_size']
            length = len(dset)
            if os.path.isfile(os.path.join(patch_image_save_dir, rf'{slide_name}_{length - 1}.png')):
                continue
            for idx in tqdm(range(length)):
                coord = f['coords'][idx]
                img = wsi.read_region(coord, patch_level, (patch_size, patch_size)).convert('RGB')
                img.save(os.path.join(patch_image_save_dir, slide_name, rf'{coord[0]}_{coord[1]}.png'))
                img.save(os.path.join(patch_image_save_dir, rf'{slide_name}_{idx}.png'))
        print('\nprogressed: {}/{}, each patch is saved'.format(bag_candidate_idx, len(patch_folder)))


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


    if args.save_patch_img:
        save_patch_img(args)

    cls_params = {'visualization': True}
    if 'BACH' not in args.source and 'Inhouse' not in args.source:
        feature_extraction_by_pretrained_model(args.source, args.save_dir, patch_save_dir, args.cluster_feature,
                                                   args.patch_size,
                                                   args.feature_extraction_batch_size, args)

    args.source = original_source
    args.save_dir = original_save_dir


def configure_optimizers(net, args):
    """Separate parameters for the main optimizer and the auxiliary optimizer.
    Return two optimizers"""

    parameters = {
        n
        for n, p in net.named_parameters()
        if not n.endswith(".quantiles") and p.requires_grad
    }
    aux_parameters = {
        n
        for n, p in net.named_parameters()
        if n.endswith(".quantiles") and p.requires_grad
    }

    # Make sure we don't have an intersection of parameters
    params_dict = dict(net.named_parameters())
    inter_params = parameters & aux_parameters
    union_params = parameters | aux_parameters

    assert len(inter_params) == 0
    # assert len(union_params) - len(params_dict.keys()) == 0

    optimizer = optim.Adam(
        (params_dict[n] for n in sorted(parameters)),
        lr=args.learning_rate,
    )
    aux_optimizer = optim.Adam(
        (params_dict[n] for n in sorted(aux_parameters)),
        lr=args.aux_learning_rate,
    )
    return optimizer, aux_optimizer


def save_checkpoint(state, is_best, filename="checkpoint.pth.tar"):
    torch.save(state, filename)
    if is_best:
        best_filename = filename.replace(filename.split('/')[-1], "checkpoint_best_loss.pth.tar")
        shutil.copyfile(filename, best_filename)


class Config(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__

    @classmethod
    def load(cls, file):
        with open(file, 'r') as f:
            config = json.loads(f.read())
            return Config(config)


def model_config(N=192):
    config = Config({
        "N": N,
    })
    return config

def load_pretrained_partial(model, checkpoint_path):
    """ 只加载旧模型中匹配的参数，跳过新模块 """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    pretrained_dict = checkpoint['state_dict']
    model_dict = model.state_dict()

    # ✅ 只加载匹配的部分
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and v.shape == model_dict[k].shape}

    # 🔥 更新模型参数
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)

    print(f"✅ 成功部分加载 {len(pretrained_dict)} 个参数，跳过新模块")




def initialize_new_layers(module):
    """ 初始化新模块的权重 """
    for m in module.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)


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

    args.lmbda = [float(lmbda) for lmbda in args.lmbda]

    args.learning_rate = 4e-5
    args.lambda_brightness = 0.25
    args.compression_epochs = 500


    if args.compression_model_checkpoint != None and 'pretrained' not in args.compression_model_checkpoint:
        args.time_str_continue = args.compression_model_checkpoint.split(os.sep)[-3].split("_")[-1]
    if args.time_str_continue is None:
        args.time_str_continue = datetime.now().strftime("%Y%m%d%H%M%S")
    current_time_str = '_' + args.time_str_continue
    args.experiment = args.experiment + str(args.compression_loss_cal_type) + current_time_str
    print(args)
    if args.seed is not None:
        seed = args.seed
        torch.manual_seed(seed)
        random.seed(seed)


    data_prepocessing(args, 'train')
    data_prepocessing(args, 'val')
    data_prepocessing(args, 'test')
    print('data preprocessing done')

    loader_kwargs = {'num_workers': 0, 'pin_memory': True} if device.type == "cuda" else {}

    compression_model = GPT_TCMDarker()

    if torch.cuda.device_count() > 1:  
        print(f"Using {torch.cuda.device_count()} GPUs")
        compression_model = compression_model.to(device)
        compression_model = torch.nn.parallel.DistributedDataParallel(
            compression_model, device_ids=[local_rank]
        )
    else:
        print("Using single GPU or CPU")
        compression_model = compression_model.to(device)

    os.makedirs(os.path.join(args.save_dir, 'experiments', args.experiment), exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, 'experiments', args.experiment, 'checkpoints'), exist_ok=True)
    setup_logger('train', os.path.join(args.save_dir, 'experiments', args.experiment), 'train_' + args.experiment,
                 level=logging.INFO,
                 screen=True, tofile=True)
    setup_logger('val', os.path.join(args.save_dir, 'experiments', args.experiment), 'val_' + args.experiment,
                 level=logging.INFO,
                 screen=True, tofile=True)
    setup_logger('test', os.path.join(args.save_dir, 'experiments', args.experiment), 'test_' + args.experiment,
                 level=logging.INFO,
                 screen=True, tofile=True)
    logger_train = logging.getLogger('train')
    logger_val = logging.getLogger('val')
    logger_test = logging.getLogger('test')

    os.makedirs(os.path.join(args.save_dir, 'tb_logger', args.experiment), exist_ok=True)
    tb_logger = SummaryWriter(log_dir=args.save_dir + '/tb_logger/' + args.experiment)

    optimizers = configure_optimizers(compression_model, args)
    net_opt, aux_opt = optimizers
    current_lr1 = net_opt.param_groups[0]['lr']
    current_lr2 = aux_opt.param_groups[0]['lr']
    print(f"Current net_opt learning rate: {current_lr1}, Current aux_opt learning rate: {current_lr2}")
    if args.batch_lr_schedule:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(net_opt, step_size=args.num_batch_adjust_lr_schedule, gamma=args.learning_rate_scale)
    else:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(net_opt, step_size=1, gamma=args.learning_rate_scale)
    best_loss = 1e10
    current_step = 0
    training_itr = 0
    if args.compression_model_checkpoint != None:
        checkpoint = torch.load(args.compression_model_checkpoint, map_location="cuda:0")
        if isinstance(checkpoint, torch.nn.parallel.DistributedDataParallel):
            compression_model.module.load_state_dict(checkpoint["state_dict"])
        else:
            compression_model.load_state_dict(checkpoint["state_dict"])

        net_opt.load_state_dict(checkpoint['optimizer'])
        aux_opt.load_state_dict(checkpoint['aux_optimizer'])
        for param_group in net_opt.param_groups:
            param_group['lr'] = args.learning_rate

        if args.batch_lr_schedule:
            lr_scheduler = torch.optim.lr_scheduler.StepLR(net_opt, step_size=args.num_batch_adjust_lr_schedule, gamma=args.learning_rate_scale)
        else:
            lr_scheduler = torch.optim.lr_scheduler.StepLR(net_opt, step_size=1, gamma=args.learning_rate_scale)

        start_epoch = checkpoint['epoch']
        current_step = 0
        training_itr = checkpoint['training_itr'] if (
                    'training_itr' in checkpoint and checkpoint['training_itr'] is not None) else 0
        checkpoint = None
        if isinstance(checkpoint, torch.nn.parallel.DistributedDataParallel):
            compression_model.module.update(force=True)
        else:
            compression_model.update(force=True)

        current_lr1 = net_opt.param_groups[0]['lr']
        current_lr2 = aux_opt.param_groups[0]['lr']
        print(f"Current net_opt learning rate: {current_lr1}, Current aux_opt learning rate: {current_lr2}")

    else:
        start_epoch = 0
        best_loss = 1e10
        current_step = 0
        training_itr = 0

    checkpoint = None

    if args.only_test_compression is False:
        logger_train.info(args)
        logger_train.info(compression_model)
        logger_train.info(net_opt)
        logger_train.info(aux_opt)

        for epoch in range(start_epoch, args.compression_epochs):
            is_best = False
            compression_model, net_opt, aux_opt, lr_scheduler, tb_logger, best_loss,training_itr = train_one_epoch(args, 'train',
                                                                                           compression_model, net_opt,
                                                                                           aux_opt, lr_scheduler,
                                                                                           logger_train, tb_logger,
                                                                                           epoch, device, best_loss, training_itr)

            if isinstance(compression_model, torch.nn.parallel.DistributedDataParallel):
                aux_loss = compression_model.module.update(force=True)  # 通过 model.module 访问原始模型
            else:
                aux_loss = compression_model.update(force=True)  # 直接访问原始模型的方法

            save_checkpoint(
                {
                    "epoch": epoch + 1,
                    "state_dict": compression_model.module.state_dict()if isinstance(compression_model, torch.nn.parallel.DistributedDataParallel) else compression_model.state_dict(),
                    "comression_loss": 1e10,
                    "optimizer": net_opt.state_dict(),
                    "aux_optimizer": aux_opt.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                },
                is_best,
                os.path.join(args.save_dir, 'experiments', args.experiment, 'checkpoints',
                             "checkpoint_%03d.pth.tar" % (epoch + 1)),
            )


    if args.extract_compressed_feature:
        logger_val.info(args)
        logger_val.info(compression_model)
        logger_val.info(net_opt)
        logger_val.info(aux_opt)

        args.compression_loss_cal_type = -1
        test_model(args, 'val', compression_model, logger_val, tb_logger, start_epoch, device,
                    test_type=args.compression_loss_cal_type, attention_type=args.attention_type)
        test_model(args, 'test', compression_model, logger_val, tb_logger,start_epoch, device,
                        test_type=args.compression_loss_cal_type, attention_type=args.attention_type)
        test_model(args, 'train', compression_model, logger_val, tb_logger, start_epoch, device,
                        test_type=args.compression_loss_cal_type, attention_type=args.attention_type)

        extract_compressed_features(args, compression_model, current_time_str)
    else:
        val_loss = eval_model(args, 'val', compression_model, logger_val, tb_logger, start_epoch, device, num_slide=1)

