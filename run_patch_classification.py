#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import argparse
import datetime
import numpy as np
from collections import Counter

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, accuracy_score
from tqdm import tqdm
from PIL import Image, ImageFile, PngImagePlugin

# Allow large PNG chunks
ImageFile.LOAD_TRUNCATED_IMAGES = True
PngImagePlugin.MAX_TEXT_CHUNK = 10 * 1024 * 1024

# --------------------------------
# Dataset
# --------------------------------
class PNGListDataset(Dataset):
    def __init__(self, paths, transform=None, task="bach"):
        self.transform = transform
        self.task = task.lower()
        self.samples = []  # list of (path, label)
        for p in paths:
            fname = os.path.basename(p)
            try:
                raw = int(fname.rsplit('_', 1)[-1].replace('.png', ''))
            except:
                continue
            if self.task == 'inhouse':
                # only keep raw 1 or 2, map to 0/1
                if raw not in (1, 2):
                    continue
                lbl = raw - 1
            else:
                # only keep raw 0-3
                if raw < 0 or raw > 3:
                    continue
                lbl = raw
            self.samples.append((p, lbl))
        if not self.samples:
            raise RuntimeError(f"No valid samples for task={self.task}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label

# ---------------------------
# Transforms
# ---------------------------
def get_transforms(train=True):
    norm = transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
    if train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            norm
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.ToTensor(),
            norm
        ])

# ---------------------------
# Model & Loss
# ---------------------------
def build_model_and_criterion(args, labels):
    num_classes = 4 if args.task == 'bach' else 2
    os.makedirs(args.pretrained_dir, exist_ok=True)
    # backbone
    if args.model == 'resnet18':
        model = models.resnet18(pretrained=False)
        wfile = os.path.join(args.pretrained_dir, 'resnet18-5c106cde.pth')
    elif args.model == 'resnet50':
        model = models.resnet50(pretrained=False)
        wfile = os.path.join(args.pretrained_dir, 'resnet50-19c8e357.pth')
    else:
        model = models.densenet121(pretrained=False)
        wfile = os.path.join(args.pretrained_dir, 'densenet121-a639ec97.pth')

    state = torch.load(wfile, map_location=lambda storage, loc: storage)
    if args.model == 'densenet121':
        for k in list(state.keys()):
            if k.startswith('classifier'):
                del state[k]
        model.load_state_dict(state, strict=False)
        in_f = model.classifier.in_features
        model.classifier = nn.Linear(in_f, num_classes)
    else:
        model.load_state_dict(state)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
    model = model.to(args.device)

    # criterion
    if args.use_class_weight:
        cnt = Counter(labels)
        total = sum(cnt.values())
        weights = torch.tensor([total / (cnt[i] * num_classes) for i in range(num_classes)],
                               device=args.device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()
    return model, criterion

# ---------------------------
# Epoch runner (without compression)
# ---------------------------
def run_epoch(model, loader, criterion, optimizer, device, train):
    y_true, y_pred, y_score = [], [], []
    losses = []
    model.train() if train else model.eval()
    pbar = tqdm(loader, desc=('Train' if train else 'Eval'), leave=False)
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.set_grad_enabled(train):
            out = model(imgs)
            loss = criterion(out, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        probs = torch.softmax(out, dim=1).detach().cpu().numpy()
        preds = np.argmax(probs, axis=1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.tolist())
        y_score.append(probs)
        losses.append(loss.item())
        pbar.set_postfix(loss=f"{np.mean(losses):.4f}", acc=f"{accuracy_score(y_true, y_pred):.4f}")
    pbar.close()
    y_score = np.vstack(y_score)
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    try:
        if y_score.shape[1] == 2:
            auc = roc_auc_score(y_true, y_score[:, 1])
        else:
            auc = roc_auc_score(y_true, y_score, multi_class='ovr', average='macro')
    except Exception:
        auc = float('nan')
    return np.mean(losses), acc, bacc, auc

# ---------------------------
# Main
# ---------------------------
def main():
    print("[Main] Starting run_patch_classification...")
    args = parse_args()
    import re
    if args.comp_dir:
        args.no_autosuffix = True

        # 兼容旧命令：如果 sample_dir 写成了 *_2/*_3/*_4，就自动剥掉
        m = re.search(r'_(2|3|4)$', args.sample_dir)
        if m:
            cand = re.sub(r'_(2|3|4)$', '', args.sample_dir)
            if os.path.isdir(cand):
                args.sample_dir = cand
    # ---------------------------
    # Resolve dataset directory by (variant_tag, mode)
    # Naming convention:
    #   - Origin (mode=1):   <sample_dir>
    #   - Compressed modes:  <sample_dir>_<variant_tag>_<mode>   (if variant_tag given)
    #                        <sample_dir>_<mode>                (if variant_tag empty, backward compatible)
    # ---------------------------
    if not args.no_autosuffix:
        if args.mode == 1:
            if args.variant_tag:
                raise ValueError(
                    "mode=1 表示 Origin->Origin，请不要加 --variant_tag。\n"
                    "压缩 setting 请用 mode=2/3/4，并配合 --variant_tag (如 MODEL/JPEG95/JP2L98)."
                )
            # keep args.sample_dir unchanged
        else:
            if args.variant_tag:
                args.sample_dir = args.sample_dir + f"_{args.variant_tag}_{args.mode}"
            else:
                # backward compatible: old style <sample_dir>_2/_3/_4
                args.sample_dir = args.sample_dir + f"_{args.mode}"

    timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    args.save_dir = os.path.join(args.save_dir, f"{args.task}_{args.model}_{timestamp}_mode{args.mode}")
    os.makedirs(args.save_dir, exist_ok=True)

    print(args)

    def collect_pngs(root):
        return {sp: sorted(glob.glob(os.path.join(root, sp, '*.png')))
                for sp in ['train', 'val', 'test']}

    orig_root = args.sample_dir
    comp_root = args.comp_dir.strip() if args.comp_dir else ""

    if args.mode != 1 and not comp_root:
        raise ValueError("mode=2/3/4 需要 --comp_dir 指向压缩后的 *_4 根目录（包含 train/val/test）")

    # 选择每个 split 用哪个根目录
    if args.mode == 1:  # OO
        split_root = {'train': orig_root, 'val': orig_root, 'test': orig_root}
    elif args.mode == 2:  # OC
        split_root = {'train': orig_root, 'val': comp_root, 'test': comp_root}
    elif args.mode == 3:  # CO
        split_root = {'train': comp_root, 'val': orig_root, 'test': orig_root}
    elif args.mode == 4:  # CC
        split_root = {'train': comp_root, 'val': comp_root, 'test': comp_root}
    else:
        raise ValueError("mode must be 1..4")

    print(f"[Data] split_root = {split_root}")

    paths = {sp: sorted(glob.glob(os.path.join(split_root[sp], sp, '*.png')))
             for sp in ['train', 'val', 'test']}

    for sp in ['train', 'val', 'test']:
        print(f"[Data] {sp}: {len(paths[sp])} files, example={paths[sp][:2]}")

    # build datasets & print filtered counts
    ds = {s: PNGListDataset(paths[s], transform=get_transforms(s == 'train'), task=args.task)
          for s in ['train', 'val', 'test']}
    for split, dataset in ds.items():
        cnt = Counter(lbl for _, lbl in dataset.samples)
        print(f"{split} filtered 分布: {dict(cnt)}")

    # DataLoaders
    if args.use_sampler:
        wts = [1.0 / Counter(lbl for _, lbl in ds['train'].samples)[lbl] for _, lbl in ds['train'].samples]
        loader_train = DataLoader(ds['train'], batch_size=args.batch_size,
                                  sampler=WeightedRandomSampler(wts, len(wts), True),
                                  num_workers=args.num_workers, pin_memory=True)
    else:
        loader_train = DataLoader(ds['train'], batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True)
    loader_val = DataLoader(ds['val'], batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    loader_test = DataLoader(ds['test'], batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    train_labels = [lbl for _, lbl in ds['train'].samples]
    model, criterion = build_model_and_criterion(args, train_labels)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)

    print("[Train] Starting training loop... Mode is retained but has no effect on compression.")
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs} | Mode {args.mode}")
        tl, ta, tb, tu = run_epoch(model, loader_train, criterion,
                                   optimizer, args.device, True)
        vl, va, vb, vu = run_epoch(model, loader_val, criterion,
                                   optimizer, args.device, False)
        print(f"Train Loss={tl:.4f}, Acc={ta:.4f}, BACC={tb:.4f}, AUC={tu:.4f}")
        print(f"Val   Loss={vl:.4f}, Acc={va:.4f}, BACC={vb:.4f}, AUC={vu:.4f}")
        ckpt = os.path.join(args.save_dir, f"mode{args.mode}_epoch{epoch}.pth")
        torch.save(model.state_dict(), ckpt)
        if va > best_val_acc:
            best_val_acc = va
            torch.save(model.state_dict(), os.path.join(args.save_dir, f"mode{args.mode}_best.pth"))
        scheduler.step()

    print("[Train] Training complete. Starting test...")
    model.load_state_dict(torch.load(os.path.join(args.save_dir, f"mode{args.mode}_best.pth")))
    tl, ta, tb, tu = run_epoch(model, loader_test, criterion,
                               optimizer, args.device, False)
    print(f"\nTest  Loss={tl:.4f}, Acc={ta:.4f}, BACC={tb:.4f}, AUC={tu:.4f}")

# ---------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=['bach', 'inhouse'], required=True)
    p.add_argument('--model', choices=['resnet18', 'resnet50', 'densenet121'], required=True)
    p.add_argument('--sample_dir', required=True,
                   help="目录应包含 train/val/test 子目录，各自放 PNG 文件")
    p.add_argument('--pretrained_dir', required=True)
    p.add_argument('--save_dir', required=True)
    p.add_argument('--mode', type=int, choices=[1, 2, 3, 4], default=1,
                   help="保留参数，但不影响流程，可用于记录或实验区分")
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--lr_step_size', type=int, default=20)
    p.add_argument('--lr_gamma', type=float, default=0.1)
    p.add_argument('--use_class_weight', action='store_true')
    p.add_argument('--use_sampler', action='store_true')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--variant_tag', type=str, default='',
                   help='目录标签：例如 MODEL / JPEG95 / JP2L98；会拼成 sample_dir_{variant_tag}_{mode}')
    p.add_argument('--no_autosuffix', action='store_true',
                   help='若指定，则完全不改 sample_dir（mode 只用于记录/保存目录名）')
    p.add_argument('--comp_dir', type=str, default='',
                   help='全压缩数据根目录（包含 train/val/test），用于 mode=2/3/4 混用 split；例如 sample_dir_4 或 sample_dir_JPEG_4')

    return p.parse_args()

if __name__ == '__main__':
    main()
