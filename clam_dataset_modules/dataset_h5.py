import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from PIL import Image
import h5py
import os
from glob import glob
import cv2
from torchvision.transforms.functional import to_pil_image
from randstainna import RandStainNA
from compressai.datasets import ImageFolder
from pathlib import Path
import re




def reinhard_normalization(img, ref_mean=np.array([128, 128, 128]), ref_std=np.array([20, 20, 20])):
    # Convert the image from RGB to LAB color space
    img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)

    # Compute the mean and standard deviation of the LAB image
    mean, std = cv2.meanStdDev(img_lab)
    mean = mean.flatten()  # Flatten to shape (3,)
    std = std.flatten()  # Flatten to shape (3,)

    # Normalize and re-scale using the reference mean and standard deviation
    normalized = (img_lab - mean) / std * ref_std + ref_mean

    # Clip values to the valid range and convert back to RGB
    normalized = np.clip(normalized, 0, 255).astype('uint8')
    return cv2.cvtColor(normalized, cv2.COLOR_LAB2RGB)


def reinhard_reverse(normalized_img, original_mean, original_std, ref_mean=np.array([128, 128, 128]),
                     ref_std=np.array([20, 20, 20])):
    # Convert the normalized image from RGB to LAB color space
    img_lab = cv2.cvtColor(normalized_img, cv2.COLOR_RGB2LAB)

    # Ensure the shapes of the mean and std are compatible for broadcasting
    ref_mean = np.array(ref_mean).flatten()  # Flatten to shape (3,)
    ref_std = np.array(ref_std).flatten()  # Flatten to shape (3,)
    original_mean = np.array(original_mean).flatten()  # Flatten to shape (3,)
    original_std = np.array(original_std).flatten()  # Flatten to shape (3,)

    # Reverse the normalization process
    reversed_img = (img_lab - ref_mean) / ref_std * original_std + original_mean

    # Clip values to the valid range and convert back to RGB
    reversed_img = np.clip(reversed_img, 0, 255).astype('uint8')
    return cv2.cvtColor(reversed_img, cv2.COLOR_LAB2RGB)

import cv2
import numpy as np

def calculate_lab_mean_std(img):
    """
    Calculate the mean and standard deviation of an image in the LAB color space.

    Parameters:
        img (numpy.ndarray): Input RGB image as a NumPy array.

    Returns:
        tuple: Two NumPy arrays, mean and std, each of shape (3,), for the LAB channels.
    """
    # Convert the image from RGB to LAB color space
    img_lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)

    # Compute the mean and standard deviation
    mean, std = cv2.meanStdDev(img_lab)
    return mean.flatten(), std.flatten()



class Whole_Slide_Bag(Dataset):
    def __init__(self,
        file_path,
        img_transforms=None):
        """
        Args:
            file_path (string): Path to the .h5 file containing patched data.
            roi_transforms (callable, optional): Optional transform to be applied on a sample
        """
        self.roi_transforms = img_transforms
        self.file_path = file_path

        with h5py.File(self.file_path, "r") as f:
            dset = f['imgs']
            self.length = len(dset)

        self.summary()

    def __len__(self):
        return self.length

    def summary(self):
        with h5py.File(self.file_path, "r") as hdf5_file:
            dset = hdf5_file['imgs']
            for name, value in dset.attrs.items():
                print(name, value)

        print('transformations:', self.roi_transforms)

    def __getitem__(self, idx):
        with h5py.File(self.file_path,'r') as hdf5_file:
            img = hdf5_file['imgs'][idx]
            coord = hdf5_file['coords'][idx]

        img = Image.fromarray(img)
        img = self.roi_transforms(img)
        return {'img': img, 'coord': coord}


class Whole_Slide_Bag_FP(Dataset):
    def __init__(self,
        file_path,
        wsi,
        img_transforms=None):
        """
        Args:
            file_path (string): Path to the .h5 file containing patched data.
            img_transforms (callable, optional): Optional transform to be applied on a sample
        """
        self.wsi = wsi
        self.roi_transforms = img_transforms

        self.file_path = file_path

        with h5py.File(self.file_path, "r") as f:
            dset = f['coords']
            self.patch_level = f['coords'].attrs['patch_level']
            self.patch_size = f['coords'].attrs['patch_size']
            self.length = len(dset)

        self.summary()

    def __len__(self):
        return self.length

    def summary(self):
        hdf5_file = h5py.File(self.file_path, "r")
        dset = hdf5_file['coords']
        for name, value in dset.attrs.items():
            print(name, value)

        print('\nfeature extraction settings')
        print('transformations: ', self.roi_transforms)

    def __getitem__(self, idx):
        with h5py.File(self.file_path,'r') as hdf5_file:
            coord = hdf5_file['coords'][idx]
        img = self.wsi.read_region(coord, self.patch_level, (self.patch_size, self.patch_size)).convert('RGB')
        if self.patch_size == 512:
            img = img.resize((256, 256), Image.LANCZOS)
        if self.roi_transforms is not None:
            img = self.roi_transforms(img)
        # return img
        return {'img': img, 'coord': coord}


class Dataset_All_Bags(Dataset):

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return self.df['slide_id'][idx]


class CompressedImageDataset(Dataset):
    def __init__(self, image_dir, file_path, img_transforms=None):
        self.image_dir = image_dir
        self.image_folder = glob(os.path.join(image_dir, '*_rec.png'))
        self.file_path = file_path
        self.length = len(self.image_folder)

    def __getitem__(self, index):
        img = Image.open(self.image_folder[index]).convert('RGB')
        img = transforms.ToTensor()(img)
        with h5py.File(self.file_path,'r') as hdf5_file:
            coord = hdf5_file['coords'][index]
        return img, coord

    def __len__(self):
        return len(self.image_folder)



def relabel_coord_in_new_block(coords, scaled_h, scaled_w, old_patch_size, new_patch_size, dset_patch_attention=None):
    if dset_patch_attention is not None:
        if len(dset_patch_attention) != len(coords):
            raise ValueError("patch_attention must have the same length as coords")

    entropy_image = np.zeros((scaled_h, scaled_w), dtype=int)
    valid_coords = []

    for idx, coord in enumerate(coords):
        scale_coord = (coord[0] // old_patch_size, coord[1] // old_patch_size)
        if 0 <= scale_coord[0] < scaled_h and 0 <= scale_coord[1] < scaled_w:
            entropy_image[scale_coord[0], scale_coord[1]] = 1
            valid_coords.append((scale_coord, coord, idx))

    arr, point_map, block_internal_order_label = process_array(entropy_image, new_patch_size // old_patch_size)

    mismatch_mask = (entropy_image == 1) & (arr == -1)
    if np.any(mismatch_mask):
        mismatch_count = np.sum(mismatch_mask)
        raise ValueError(f"{mismatch_count} coordinates were marked in entropy_image but not assigned to any block")

    coord_map = {block_id: [] for block_id in point_map.keys()}
    index_map = {block_id: [] for block_id in point_map.keys()}
    attention_map = {block_id: [] for block_id in point_map.keys()}

    for scale_coord, orig_coord, orig_idx in valid_coords:
        block_id = arr[scale_coord[0], scale_coord[1]]
        if block_id == -1:
            continue
        if block_id not in coord_map:
            coord_map[block_id] = []
            index_map[block_id] = []
            attention_map[block_id] = []
        coord_map[block_id].append(orig_coord)
        index_map[block_id].append(orig_idx)
        if dset_patch_attention is not None:
            attention_map[block_id].append(dset_patch_attention[orig_idx])

    new_label = arr[arr > -1].flatten()

    return new_label, point_map, block_internal_order_label, coord_map, index_map, attention_map


def relabel_coord_in_new_block_with_feature(coords, scaled_h, scaled_w, old_patch_size, new_patch_size, dset_patch_attention, input_feature):
    if dset_patch_attention is not None:
        if len(dset_patch_attention) != len(coords):
            raise ValueError("patch_attention must have the same length as coords")

    if input_feature is not None and len(input_feature) != len(coords):
        raise ValueError("input_feature must have the same length as coords")

    entropy_image = np.zeros((scaled_h, scaled_w), dtype=int)
    valid_coords = []

    for idx, coord in enumerate(coords):
        scale_coord = (coord[0] // old_patch_size, coord[1] // old_patch_size)
        if 0 <= scale_coord[0] < scaled_h and 0 <= scale_coord[1] < scaled_w:
            entropy_image[scale_coord[0], scale_coord[1]] = 1
            valid_coords.append((scale_coord, coord, idx))

    arr, point_map, block_internal_order_label = process_array(entropy_image, new_patch_size // old_patch_size)

    mismatch_mask = (entropy_image == 1) & (arr == -1)
    if np.any(mismatch_mask):
        mismatch_count = np.sum(mismatch_mask)
        raise ValueError(f"{mismatch_count} coordinates were marked in entropy_image but not assigned to any block")

    coord_map = {block_id: [] for block_id in point_map.keys()}
    index_map = {block_id: [] for block_id in point_map.keys()}
    if dset_patch_attention is not None:
        attention_map = {block_id: [] for block_id in point_map.keys()}
    else:
        attention_map = None

    if input_feature is not None:
        feature_map = {block_id: [] for block_id in point_map.keys()}
    else:
        feature_map = None

    for scale_coord, orig_coord, orig_idx in valid_coords:
        block_id = arr[scale_coord[0], scale_coord[1]]
        if block_id == -1:
            continue
        if block_id not in coord_map:
            coord_map[block_id] = []
            index_map[block_id] = []
            if dset_patch_attention is not None:
                attention_map[block_id] = []
            if input_feature is not None:
                feature_map[block_id] = []
        coord_map[block_id].append(orig_coord)
        index_map[block_id].append(orig_idx)
        if dset_patch_attention is not None:
            attention_map[block_id].append(dset_patch_attention[orig_idx])
        if input_feature is not None:
            feature_map[block_id].append(input_feature[orig_idx])

    if input_feature is not None:
        for block_id in feature_map:
            feature_map[block_id] = np.array(feature_map[block_id])

    new_label = arr[arr > -1].flatten()

    return new_label, point_map, block_internal_order_label, coord_map, index_map, attention_map, feature_map


def process_array(arr, block_size):
    h, w = arr.shape
    p = block_size
    block_id = 0
    point_map = {}
    point_map_index = {}
    for i in range(0, h, p):
        for j in range(0, w, p):
            block = arr[i:i + p, j:j + p]

            if np.any(block == 1):
                points_in_block = []

                for x in range(block.shape[0]):
                    for y in range(block.shape[1]):
                        if block[x, y] == 1:
                            arr[i + x, j + y] = block_id
                            points_in_block.append((i + x, j + y))
                        else:
                            arr[i + x, j + y] = -1

                point_map[block_id] = block
                point_map_index[block_id] = np.argwhere(block.flatten() > -1)
                block_id += 1
            else:
                arr[i:i + p, j:j + p] = -1

    return arr, point_map, point_map_index


def fill_image_blocks(image_blocks, indices, patch_size):
    assert len(image_blocks) == len(indices), "Image blocks and indices must have the same length."

    result = [None] * 16

    for block, idx in zip(image_blocks, indices):
        result[idx] = block

    for i in range(16):
        if result[i] is None:
            result[i] = Image.new('RGB', (patch_size, patch_size), (255, 255, 255))

    return result


def fill_and_merge_image_blocks(image_block_list, indices, white_img_tensor, patch_size, block_size):
    grid_size = block_size // patch_size
    result = white_img_tensor   # 3, block_size, block_size
    if grid_size == 1:
        return image_block_list[0]
    for block, idx in zip(image_block_list, indices):
        col = idx[0] // grid_size
        row = idx[0] % grid_size

        start_row = row * len(block[0])
        start_col = col * len(block[0])

        result[:, start_row:start_row + len(block[0]), start_col:start_col + len(block[0])] = block

    return result


def fill_and_rearrange_feature_blocks(feature_list, indices, tmp_value, patch_size, block_size):
    num_length_patch_per_image = int(math.sqrt(len(feature_list[0])))  # 14*14, 1536 --> 14
    grid_size = block_size // patch_size

    result = np.ones((grid_size * num_length_patch_per_image, grid_size * num_length_patch_per_image, feature_list[0].shape[-1])) * tmp_value  # 4*14, 4*14, 1536
    if grid_size == 1:
        return feature_list[0].reshape(num_length_patch_per_image,num_length_patch_per_image,-1)
    for block, idx in zip(feature_list, indices):
        col = idx[0] // grid_size
        row = idx[0] % grid_size

        start_row = row * num_length_patch_per_image
        start_col = col * num_length_patch_per_image

        result[start_row:start_row + num_length_patch_per_image, start_col:start_col + num_length_patch_per_image] = block.reshape(num_length_patch_per_image,num_length_patch_per_image,-1)

    return result



def pick_titan_attention_key(h5f):
    cand = [k for k in h5f.keys()
            if ("titan" in k.lower()) and ("attention" in k.lower())]

    if not cand:
        return None

    if "titan_patch_attention" in cand:
        return "titan_patch_attention"

    pat = re.compile(r"L(\d+)_H(\d+)(?:.*?(1b|0b))?", re.IGNORECASE)
    scored = []
    for k in cand:
        m = pat.search(k)
        if m:
            L = int(m.group(1))
            H = int(m.group(2))
            b = m.group(3)
            bscore = 1 if (b is not None and b.lower() == "1b") else 0
            scored.append(((L, H, bscore), k))
        else:
            scored.append(((-1, -1, -1), k))

    scored.sort()
    return scored[-1][1]


class Whole_Slide_Image_Compression_WithoutFeature_Dataset(Dataset):
    def __init__(
            self,
            file_path, wsi, compression_file_path,
            num_block=None, img_transforms=None, normalization=False,
            randstainna=False, is_train=True, img_size=224,
            attention_h5_key="patch_attention",
    ):
        self.attention_h5_key = attention_h5_key
        p = Path(file_path)
        patch_file_path = str(p.parents[2] / p.name)

        self.file_path = patch_file_path
        self.wsi = wsi
        self.compression_file_path = compression_file_path
        self.normalization = normalization
        transform_result = randstainna and is_train
        if img_transforms:
            self.roi_transforms = img_transforms
        else:
            transform_list = [
                transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
                RandStainNA(
                    yaml_file="./CRC_LAB_randomTrue_n0.yaml",
                    std_hyper=-0.3,
                    probability=1.0,
                    distribution="normal",
                    is_train=is_train,
                ) if transform_result else None,
                transforms.ToTensor(),
            ]

            transform_list = [t for t in transform_list if t is not None]

            self.roi_transforms = transforms.Compose(transform_list)

            transform_list2 = [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                RandStainNA(
                    yaml_file="./CRC_LAB_randomTrue_n0.yaml",
                    std_hyper=-0.3,
                    probability=1.0,
                    distribution="normal",
                    is_train=is_train,
                ) if transform_result else None,
                transforms.ToTensor(),
            ]

            transform_list2 = [t for t in transform_list2 if t is not None]

            self.roi_transforms_without_center_crop = transforms.Compose(transform_list2)


        patch_file_path = self.file_path.replace('/ProvGigapath_features/h5_files', '')
        print(patch_file_path)
        with h5py.File(patch_file_path, 'r') as f:
            dset = f['coords']

            key = self.attention_h5_key

            if key in (None, "auto_titan"):
                key = pick_titan_attention_key(f)

            if key is not None and key in f:
                attn = f[key][:]
                used_key = key
            else:
                attn = f["patch_attention"][:] if ("patch_attention" in f) else None
                used_key = "patch_attention" if attn is not None else None

            print(f"[ATTN] used_key = {used_key}")

            if attn is not None:
                attn = np.asarray(attn, dtype=np.float32)
                if len(attn) != len(dset):
                    raise ValueError(f"Attention length {len(attn)} != coords length {len(dset)} (key={used_key})")

                titan_temp = 4
                print('!!!titan_temp ', titan_temp)
                if used_key is not None and "titan" in used_key and titan_temp != 1.0:
                    # Apply temperature scaling before min-max normalization.
                    eps = 1e-10
                    attn = np.power(attn + eps, 1.0 / titan_temp)
                min_val = float(np.min(attn))
                max_val = float(np.max(attn))
                denom = max_val - min_val
                normalized_attention = (attn - min_val) / denom if denom > 1e-12 else np.zeros_like(attn)
            else:
                normalized_attention = None

            if len(f['coords'].attrs) == 0:
                print('manual patch level and patch size')
                self.patch_level = 0
                self.patch_size = max(dset[:][1] - dset[:][0])
                assert self.patch_size == 256 or self.patch_size == 512, "Variable 'self.patch_size' must be 256 or 512"
            else:
                print('extract existed patch level and patch size')
                self.patch_level = f['coords'].attrs['patch_level']
                self.patch_size = f['coords'].attrs['patch_size']
            self.length = len(dset)
            if num_block:
                self.block_size = self.patch_size * int(math.sqrt(num_block))
            else:
                self.block_size = self.patch_size
            print('block size', self.block_size)
            image_shape = self.wsi.level_dimensions[0]
            padding_h = image_shape[0] + (self.block_size - image_shape[0] % self.block_size)
            padding_w = image_shape[1] + (self.block_size - image_shape[1] % self.block_size)
            scaled_h = padding_h // self.patch_size
            scaled_w = padding_w // self.patch_size
            self.new_bag_label, self.new_bag, self.new_bag_internal_label, self.coord_map, self.coord_index_map, self.attention_map = relabel_coord_in_new_block(dset, scaled_h, scaled_w, self.patch_size, self.block_size, normalized_attention)


            self.length = len(self.new_bag)

        self.summary()
        print('dataloader length:', self.length)

    def __len__(self):
        return self.length

    def summary(self):
        hdf5_file = h5py.File(self.file_path.replace('/ProvGigapath_features/h5_files', ''), "r")
        dset = hdf5_file['coords']
        for name, value in dset.attrs.items():
            print(name, value)

        print('\nfeature extraction settings')
        print('transformations: ', self.roi_transforms)

    def get_coord_tensor(self, idx, grid_size):
        total_patches = grid_size * grid_size
        coords = self.coord_map[idx]
        valid_indices = self.new_bag_internal_label[idx]

        coord_grid = torch.full((grid_size, grid_size, 2), -1, dtype=torch.int)

        for j, patch_id in enumerate(valid_indices):
            patch_id = int(patch_id)
            row = patch_id % grid_size
            col = patch_id // grid_size
            coord = coords[j]
            coord_tensor = torch.tensor(coord, dtype=torch.int)
            coord_grid[row, col] = coord_tensor

        return coord_grid

    def get_coord_index_tensor(self, idx, grid_size):
        coord_index_tensor = torch.full((grid_size, grid_size), -1, dtype=torch.int)
        valid_indices = self.new_bag_internal_label[idx]
        index_list = self.coord_index_map[idx]

        for j, patch_id in enumerate(valid_indices):
            patch_id = int(patch_id)
            row = patch_id % grid_size
            col = patch_id // grid_size
            coord_index_tensor[row, col] = index_list[j]

        return coord_index_tensor

    def get_attention_tensor(self, idx, grid_size):
        attention_tensor = torch.full((grid_size, grid_size), -1, dtype=torch.float32)
        valid_indices = self.new_bag_internal_label[idx]
        attention_list = self.attention_map[idx]
        for j, patch_id in enumerate(valid_indices):
            patch_id = int(patch_id)
            row = patch_id % grid_size
            col = patch_id // grid_size
            attention_tensor[row, col] = float(attention_list[j])

        return attention_tensor

    def get_new_img_tensor(self, idx, grid_size):
        blank_patch = self.roi_transforms(Image.new('RGB', (self.patch_size, self.patch_size), (255, 255, 255)))

        valid_indices = self.new_bag_internal_label[idx]
        coords = self.coord_map[idx]
        index_coord_map = {int(i): coords[j] for j, i in enumerate(valid_indices)}

        image_cols = []
        for col in range(grid_size):
            col_imgs = []
            for row in range(grid_size):
                patch_idx = row + col * grid_size
                if patch_idx in index_coord_map:
                    coord = index_coord_map[patch_idx]
                    img_original = self.wsi.read_region(coord, self.patch_level,
                                                        (self.patch_size, self.patch_size)).convert('RGB')
                    img = self.roi_transforms(img_original)
                else:
                    img = blank_patch
                col_imgs.append(img)
            col_cat = torch.cat(col_imgs, dim=1)
            image_cols.append(col_cat)

        new_image_tensor = torch.cat(image_cols, dim=2)
        return new_image_tensor

    def __getitem__(self, idx):
        new_coord = np.zeros((2,))
        internal_index = self.new_bag_internal_label[idx][0]
        grid_size = self.block_size // self.patch_size
        row = internal_index // grid_size
        col = internal_index % grid_size
        new_coord[0] = self.coord_map[idx][0][0] - self.patch_size * row
        new_coord[1] = self.coord_map[idx][0][1] - self.patch_size * col
        new_coord = new_coord.astype(int)


        new_image_tensor = self.get_new_img_tensor(idx, grid_size)

        img_mean, img_std = calculate_lab_mean_std(np.array(to_pil_image(new_image_tensor)))


        block_index = torch.from_numpy(self.new_bag[idx]).permute(1, 0)
        coord_list = self.coord_map[idx]
        coord_tensor = self.get_coord_tensor(idx, grid_size)
        coord_index_list = self.coord_index_map[idx]
        coord_index_tensor = self.get_coord_index_tensor(idx, grid_size)
        attention_value_list = self.attention_map[idx]
        attention_tensor = self.get_attention_tensor(idx, grid_size)
        return {'img': new_image_tensor, 'coord': new_coord, 'block_internal_label': block_index, 'mean': img_mean, 'std': img_std, 'coord_list': coord_tensor, 'coord_index_list': coord_index_tensor, 'attention_value_list': attention_tensor}


