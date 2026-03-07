import numpy as np
from tqdm import tqdm
import os
import torch
from glob import glob
import h5py
from PIL import Image
import time
from wsi_core.wsi_utils import StitchCoords
from clam_utils.file_utils import save_hdf5
from clam_models import get_encoder
import openslide
from clam_dataset_modules.dataset_h5 import Dataset_All_Bags, Whole_Slide_Bag_FP
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from wsi_core.wsi_utils import save_hdf5
from cal_entropy import compute_all_entropies
from scipy.ndimage import convolve
import re


device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def stitching(file_path, wsi_object, downscale=64):
    start = time.time()
    heatmap = StitchCoords(file_path, wsi_object, downscale=downscale, bg_color=(0, 0, 0), alpha=-1, draw_grid=False)
    total_time = time.time() - start

    return heatmap, total_time


def fix_bn(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.eval()


def compute_w_loader(output_path, loader, model, verbose=0, pretrained_model='ProvGigapath'):
    """
        args:
            output_path: directory to save computed features (.h5 file)
            model: pytorch model
            verbose: level of feedback
	"""
    if verbose > 0:
        print(f'processing a total of {len(loader)} batches'.format(len(loader)))

    mode = 'w'
    if pretrained_model == 'ProvGigapath' or pretrained_model == 'TITAN':
        for count, data in enumerate(tqdm(loader)):
            with torch.inference_mode(mode=True):
                model.apply(fix_bn)
                batch = data['img']

                coords = data['coord'].numpy().astype(np.int32)
                batch = batch.to(device, non_blocking=True)

                features = model(batch)
                # whole_features = model.forward_features(batch)
                # features = whole_features[:, 0]
                features = features.cpu().numpy().astype(np.float32)
                # whole_features = whole_features.cpu().numpy().astype(np.float32)

                asset_dict = {'features': features, 'coords': coords}
                # asset_dict = {'whole_features': whole_features, 'coords': coords}

                save_hdf5(output_path, asset_dict, attr_dict=None, mode=mode)
                mode = 'a'
    elif pretrained_model == 'Quilt1m_clip':
        for count, data in enumerate(tqdm(loader)):
            with torch.inference_mode(mode=True):
                model.apply(fix_bn)
                batch = data['img']

                coords = data['coord'].numpy().astype(np.int32)
                batch = batch.to(device, non_blocking=True)
                # print(batch.shape)
                whole_features = model.encode_image(batch)
                # print(whole_features.shape)
                whole_features = whole_features.cpu().numpy().astype(np.float32)
                asset_dict = {'whole_features': whole_features, 'coords': coords}

                save_hdf5(output_path, asset_dict, attr_dict=None, mode=mode)
                mode = 'a'
    return output_path


def feature_extraction_by_pretrained_model(source, save_dir, patch_save_dir, pretrained_model, patch_size, batch_size, args=None):
    if pretrained_model in [None, "None"]:
        print('No pretrained model specified, skipping feature extraction')
        return
    
    print(rf'try to extract {pretrained_model}_features')
    slide_dir = source
    patch_folder = glob(os.path.join(patch_save_dir, rf'*.h5'))
    total = len(patch_folder)
    feature_dir = os.path.join(patch_save_dir, rf'{pretrained_model}_features')
    os.makedirs(feature_dir, exist_ok=True)
    os.makedirs(os.path.join(feature_dir, 'pt_files'), exist_ok=True)
    os.makedirs(os.path.join(feature_dir, 'h5_files'), exist_ok=True)
    dest_files = os.listdir(os.path.join(feature_dir, 'pt_files'))
    if pretrained_model == 'ProvGigapath' or pretrained_model == 'TITAN':
        model, _, img_transforms = get_encoder(pretrained_model, target_img_size=patch_size)
    elif pretrained_model == 'Quilt1m_clip':
        model, _, img_transforms = get_encoder(pretrained_model, target_img_size=patch_size)
    else:
        model, img_transforms = get_encoder(pretrained_model, target_img_size=patch_size)
    _ = model.eval()
    if torch.cuda.device_count() > 1:  # Multi-GPU setup
        import torch.distributed as dist

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")

        # Set the local CUDA device for distributed execution.
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    if torch.cuda.device_count() > 1:  # Multi-GPU setup
        print(f"Using {torch.cuda.device_count()} GPUs")

        model = model.to(device)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank]
        )
    else:
        print("Using single GPU or CPU")
        model = model.to(device)

    loader_kwargs = {'num_workers': 0, 'pin_memory': True} if device.type == "cuda" else {}
    for bag_candidate_idx in tqdm(range(total)):
        slide_name = patch_folder[bag_candidate_idx].split(os.sep)[-1].replace('.h5', '')
        if os.path.isfile(
                os.path.join(patch_save_dir, rf'{pretrained_model}_features', rf'pt_files', rf'{slide_name}.pt')):
            print(
                rf'{bag_candidate_idx}/{len(patch_folder)}, {pretrained_model}_features already exist in destination location, skipped')
            continue
        bag_name = slide_name + '.h5'
        h5_file_path = os.path.join(patch_save_dir, bag_name)
        print(slide_dir)
        slide_file_path = os.path.join(slide_dir, slide_name + '.svs')
        print(rf'\n feature extraction progress: {bag_candidate_idx}/{total} by model:{pretrained_model}')
        print(slide_name)
        if slide_name + '.pt' in dest_files:
            print('skipped {}'.format(slide_name))
            continue
        output_path = os.path.join(feature_dir, 'h5_files', bag_name)
        time_start = time.time()
        wsi = openslide.open_slide(slide_file_path)
        dataset = Whole_Slide_Bag_FP(
            file_path=h5_file_path,
            wsi=wsi,
            img_transforms=img_transforms
        )

        if torch.cuda.device_count() > 1:
            sampler = torch.utils.data.distributed.DistributedSampler(dataset)
            loader = DataLoader(dataset=dataset, batch_size=batch_size, sampler=sampler)
        else:
            loader_kwargs = {'num_workers': 0, 'pin_memory': True} if device.type == "cuda" else {}
            loader = DataLoader(dataset=dataset, batch_size=batch_size, **loader_kwargs)
        # loader = DataLoader(dataset=dataset, batch_size=batch_size, **loader_kwargs)
        output_file_path = compute_w_loader(output_path, loader=loader, model=model, verbose=1, pretrained_model=pretrained_model)

        time_elapsed = time.time() - time_start
        print(rf'\ncomputing features for {output_file_path} took {time_elapsed} s')

        with h5py.File(output_file_path, "r") as file:
            features = file['features'][:]
            print('features size: ', features.shape)
            print('coordinates size: ', file['coords'].shape)

        features = torch.from_numpy(features)
        bag_base, _ = os.path.splitext(bag_name)
        torch.save(features, os.path.join(feature_dir, 'pt_files', bag_base + '.pt'))


