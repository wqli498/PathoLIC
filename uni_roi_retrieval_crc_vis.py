#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UNI ROI retrieval on extracted CRC folders (ImageFolder layout) + visualization.

- keys/database: NCT-CRC-HE-100K (train_root)
- queries: CRC-VAL-HE-7K (test_root)

Robust to nested folder like:
  test_root/CRC-VAL-HE-7K/ADI/...
It will auto step into the nested folder if detected.

Protocol (UNI-style):
  1) Extract embeddings for all train(keys) and test(queries)
  2) Compute centroid from train embeddings
  3) Center: x <- x - centroid
  4) L2 normalize
  5) L2 distance retrieval (faiss preferred), evaluate Acc@K and MVAcc@5
  6) Visualization: save grids "Query + TopK" with labels, distance, match mark.

Run:
  export UNI_CKPT_PATH=/path/to/uni.bin
  python uni_roi_retrieval_crc_vis.py --train_root ... --test_root ... --out_dir ... --vis
"""

import os
import csv
import json
import time
import argparse
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, List

import numpy as np

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import timm

from PIL import Image, ImageDraw, ImageFont, ImageOps


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def looks_like_imagefolder_root(root: Path) -> bool:
    """Heuristic: >=2 subdirs, and each subdir has at least 1 image somewhere."""
    if not root.exists() or not root.is_dir():
        return False
    subdirs = [p for p in root.iterdir() if p.is_dir()]
    if len(subdirs) < 2:
        return False

    def has_img(d: Path) -> bool:
        for fp in d.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in IMG_EXTS:
                return True
        return False

    good = sum(has_img(d) for d in subdirs)
    return good >= 2


def resolve_root_auto_nested(root: Path) -> Path:
    """
    Auto fix nested structure:
      root/<basename(root)>/<class folders>/...
    If root itself doesn't look like ImageFolder but root/basename does, use that.
    Also handle case where root has exactly one subdir that looks like ImageFolder root.
    """
    root = Path(root)
    if looks_like_imagefolder_root(root):
        return root

    # pattern: root / basename(root)
    candidate = root / root.name
    if candidate.exists() and looks_like_imagefolder_root(candidate):
        print(f"[{_now()}] [auto_root] Detected nested folder, use: {candidate}")
        return candidate

    # pattern: only one subdir under root
    subs = [p for p in root.iterdir() if p.is_dir()] if root.exists() else []
    if len(subs) == 1 and looks_like_imagefolder_root(subs[0]):
        print(f"[{_now()}] [auto_root] Detected single inner folder, use: {subs[0]}")
        return subs[0]

    # fail
    raise RuntimeError(
        f"[root] Cannot find ImageFolder root under: {root}\n"
        f"Expected structure: root/CLASSNAME/*.tif (multiple class folders).\n"
        f"Your example correct root would be like: .../NCT-CRC-HE-100K (contains ADI/, BACK/, ...)"
    )


def load_checkpoint_strict(model: torch.nn.Module, ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint format not supported (expect a state_dict dict).")

    # try strict load first
    try:
        model.load_state_dict(ckpt, strict=True)
        return
    except RuntimeError:
        pass

    # strip possible 'module.' prefix
    new_sd = {}
    for k, v in ckpt.items():
        if k.startswith("module."):
            new_sd[k[len("module."):]] = v
        else:
            new_sd[k] = v
    model.load_state_dict(new_sd, strict=True)


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats_list = []
    labels_list = []

    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if use_amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                f = model(imgs)
        else:
            f = model(imgs)

        if isinstance(f, (tuple, list)):
            f = f[0]
        f = f.float()

        feats_list.append(f.detach().cpu())
        labels_list.append(y.detach().cpu())

    feats = torch.cat(feats_list, dim=0).numpy().astype(np.float32)
    labels = torch.cat(labels_list, dim=0).numpy().astype(np.int64)
    return feats, labels


def l2norm_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    denom = np.maximum(denom, eps)
    return x / denom


def majority_vote(labels: np.ndarray) -> int:
    vals, cnts = np.unique(labels, return_counts=True)
    m = cnts.max()
    winners = vals[cnts == m]
    return int(winners.min())  # tie-break


def compute_metrics(nn_idx: np.ndarray, key_labels: np.ndarray, query_labels: np.ndarray) -> Dict[str, float]:
    retrieved = key_labels[nn_idx]  # (M, K)

    out = {}
    for k in (1, 3, 5):
        hit = (retrieved[:, :k] == query_labels[:, None]).any(axis=1)
        out[f"Acc@{k}"] = float(hit.mean())

    top5 = retrieved[:, :5]
    mv_pred = np.array([majority_vote(top5[i]) for i in range(top5.shape[0])], dtype=np.int64)
    out["MVAcc@5"] = float((mv_pred == query_labels).mean())
    return out


def faiss_search(keys: np.ndarray, queries: np.ndarray, topk: int = 5, use_gpu: bool = False):
    """
    Returns:
      dist: (M, topk) float32  (faiss IndexFlatL2 gives squared L2)
      idx:  (M, topk) int64
    """
    import faiss  # noqa
    D = keys.shape[1]
    index = faiss.IndexFlatL2(D)

    if use_gpu:
        # may fail if faiss-gpu not installed
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)

    index.add(keys.astype(np.float32))
    dist, idx = index.search(queries.astype(np.float32), topk)
    return dist.astype(np.float32), idx.astype(np.int64), "faiss_gpu" if use_gpu else "faiss_cpu"


def torch_chunked_search(keys: np.ndarray, queries: np.ndarray, topk: int = 5, chunk_q: int = 256):
    """
    Returns true L2 distances (not squared).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k_t = torch.from_numpy(keys).to(device=device, dtype=torch.float32)     # (N, D)
    q_t = torch.from_numpy(queries).to(device=device, dtype=torch.float32)  # (M, D)

    d_all, i_all = [], []
    for s in range(0, q_t.shape[0], chunk_q):
        q = q_t[s:s+chunk_q]
        dist = torch.cdist(q, k_t, p=2)  # (B, N) true L2
        d, idx = torch.topk(dist, k=topk, largest=False, dim=1)
        d_all.append(d.detach().cpu().numpy())
        i_all.append(idx.detach().cpu().numpy().astype(np.int64))

    dist = np.concatenate(d_all, axis=0).astype(np.float32)
    idx = np.concatenate(i_all, axis=0).astype(np.int64)
    return dist, idx, "torch_chunked"


def try_load_font(size: int = 16) -> ImageFont.ImageFont:
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def open_image_safe(path: str) -> Image.Image:
    img = Image.open(path)
    # ensure RGB for drawing/concat
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def make_tile(img_path: str, tile_size: int) -> Image.Image:
    img = open_image_safe(img_path)
    # center crop + resize to square tile_size
    img = ImageOps.fit(img, (tile_size, tile_size), method=Image.BICUBIC, centering=(0.5, 0.5))
    return img


def draw_border(im: Image.Image, color: str, width: int = 6) -> Image.Image:
    draw = ImageDraw.Draw(im)
    w, h = im.size
    for t in range(width):
        draw.rectangle([t, t, w-1-t, h-1-t], outline=color)
    return im


def annotate(im: Image.Image, text: str, font: ImageFont.ImageFont) -> Image.Image:
    """
    Draw a translucent label bar on top-left with text.
    """
    draw = ImageDraw.Draw(im)
    pad = 6
    # rough text box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    box = (0, 0, tw + 2*pad, th + 2*pad)
    # translucent background (simulate by pasting)
    overlay = Image.new("RGBA", (box[2], box[3]), (0, 0, 0, 140))
    im_rgba = im.convert("RGBA")
    im_rgba.paste(overlay, (0, 0), overlay)
    draw = ImageDraw.Draw(im_rgba)
    draw.text((pad, pad), text, fill=(255, 255, 255, 255), font=font)
    return im_rgba.convert("RGB")


def save_vis_grids(
    out_vis: Path,
    query_paths: np.ndarray,
    key_paths: np.ndarray,
    query_labels: np.ndarray,
    key_labels: np.ndarray,
    nn_idx: np.ndarray,
    nn_dist: np.ndarray,
    class_names: List[str],
    n: int = 50,
    mode: str = "random",   # random | first
    seed: int = 0,
    tile_size: int = 224,
    formats: List[str] = ["png"],
    faiss_squared_l2: bool = True,
):
    """
    Create grids: [Query] + [TopK neighbors]
    Annotate label + distance + match.
    """
    ensure_dir(out_vis)
    font = try_load_font(size=max(14, tile_size // 14))

    M, K = nn_idx.shape
    n = min(n, M)
    if mode == "first":
        chosen = np.arange(n)
    else:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(M, size=n, replace=False)

    saved = []

    for j, qi in enumerate(chosen):
        q_path = str(query_paths[qi])
        q_lab = int(query_labels[qi])
        q_name = class_names[q_lab] if (0 <= q_lab < len(class_names)) else str(q_lab)

        # query tile
        q_tile = make_tile(q_path, tile_size)
        q_tile = draw_border(q_tile, color="#4ea1ff", width=max(4, tile_size // 56))
        q_tile = annotate(q_tile, f"QUERY | {q_name}", font)

        tiles = [q_tile]

        for r in range(K):
            ki = int(nn_idx[qi, r])
            k_path = str(key_paths[ki])
            k_lab = int(key_labels[ki])
            k_name = class_names[k_lab] if (0 <= k_lab < len(class_names)) else str(k_lab)

            d = float(nn_dist[qi, r])
            # faiss IndexFlatL2 returns squared L2
            d_show = math.sqrt(d) if faiss_squared_l2 else d

            match = (k_lab == q_lab)
            mark = "✅" if match else "❌"
            tile = make_tile(k_path, tile_size)
            tile = draw_border(tile, color="#34c759" if match else "#ff3b30", width=max(4, tile_size // 56))
            tile = annotate(tile, f"Top{r+1} {mark} | {k_name} | d={d_show:.3f}", font)
            tiles.append(tile)

        # concat horizontally
        W = tile_size * (K + 1)
        H = tile_size
        canvas = Image.new("RGB", (W, H), (20, 20, 20))
        x = 0
        for t in tiles:
            canvas.paste(t, (x, 0))
            x += tile_size

        # save
        base = f"q{qi:05d}_{q_name}"
        for fmt in formats:
            fmt = fmt.lower()
            out_fp = out_vis / f"{base}.{fmt}"
            if fmt in ("jpg", "jpeg"):
                canvas.save(out_fp, quality=95)
            else:
                canvas.save(out_fp)
            saved.append(out_fp.name)

        if (j + 1) % 20 == 0:
            print(f"[{_now()}] [vis] saved {j+1}/{n}")

    # simple html index
    html = ["<html><body style='background:#111;color:#eee;font-family:Arial'>",
            f"<h2>UNI ROI Retrieval Visualization (n={n}, topK={K})</h2>",
            "<p>Each row: Query + TopK neighbors (green=match, red=mismatch).</p>"]
    for name in saved:
        if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            html.append(f"<div style='margin:12px 0'><img src='{name}' style='max-width:100%;height:auto;'/></div>")
    html.append("</body></html>")
    (out_vis / "index.html").write_text("\n".join(html), encoding="utf-8")


def build_label_mapping(train_classes: List[str], test_classes: List[str]) -> Optional[np.ndarray]:
    """
    Map test label ids to train label ids by class name (if same set).
    Return array map_test_to_train of shape (len(test_classes),).
    """
    if set(train_classes) != set(test_classes):
        return None
    train_map = {c: i for i, c in enumerate(train_classes)}
    return np.array([train_map[c] for c in test_classes], dtype=np.int64)


def save_neighbors_csv(
    out_csv: Path,
    query_paths: np.ndarray,
    key_paths: np.ndarray,
    query_labels: np.ndarray,
    key_labels: np.ndarray,
    nn_idx: np.ndarray,
    nn_dist: np.ndarray,
    class_names: List[str],
    faiss_squared_l2: bool = True,
):
    """
    Write CSV rows: query, q_label, rank, neighbor_path, neighbor_label, dist
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    M, K = nn_idx.shape
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_path", "query_label_id", "query_label_name",
                    "rank", "neighbor_path", "neighbor_label_id", "neighbor_label_name",
                    "dist_l2"])
        for i in range(M):
            q_path = str(query_paths[i])
            q_lab = int(query_labels[i])
            q_name = class_names[q_lab] if (0 <= q_lab < len(class_names)) else str(q_lab)
            for r in range(K):
                ki = int(nn_idx[i, r])
                k_path = str(key_paths[ki])
                k_lab = int(key_labels[ki])
                k_name = class_names[k_lab] if (0 <= k_lab < len(class_names)) else str(k_lab)
                d = float(nn_dist[i, r])
                d_show = math.sqrt(d) if faiss_squared_l2 else d
                w.writerow([q_path, q_lab, q_name, r+1, k_path, k_lab, k_name, f"{d_show:.6f}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_root", type=str, required=True, help="Folder with class subfolders (keys)")
    ap.add_argument("--test_root", type=str, required=True, help="Folder with class subfolders (queries)")
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--ckpt", type=str, default=os.getenv("UNI_CKPT_PATH", ""), help="UNI checkpoint path")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--no_amp", action="store_true")

    ap.add_argument("--cache", action="store_true", default=True)
    ap.add_argument("--no_cache", dest="cache", action="store_false")

    ap.add_argument("--faiss_gpu", action="store_true", help="Use faiss GPU (if available)")

    # visualization
    ap.add_argument("--vis", action="store_true", help="Enable visualization grids")
    ap.add_argument("--vis_n", type=int, default=60, help="How many queries to visualize")
    ap.add_argument("--vis_mode", type=str, default="random", choices=["random", "first"])
    ap.add_argument("--vis_seed", type=int, default=0)
    ap.add_argument("--tile_size", type=int, default=224)
    ap.add_argument("--vis_formats", type=str, default="png", help="Comma-separated, e.g. png or png,pdf")

    args = ap.parse_args()

    if not args.ckpt:
        raise ValueError("Checkpoint path empty. Set --ckpt or export UNI_CKPT_PATH=/path/to/uni.bin")

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    # auto resolve nested roots
    train_root = resolve_root_auto_nested(Path(args.train_root))
    test_root = resolve_root_auto_nested(Path(args.test_root))

    # transforms for embedding
    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = datasets.ImageFolder(str(train_root), transform=tfm)
    test_ds  = datasets.ImageFolder(str(test_root), transform=tfm)

    print(f"[{_now()}] Train root: {train_root}")
    print(f"[{_now()}] Test  root: {test_root}")
    print(f"[{_now()}] Train: {len(train_ds)} samples, classes={len(train_ds.classes)}")
    print(f"[{_now()}] Test : {len(test_ds)} samples, classes={len(test_ds.classes)}")
    print(f"[{_now()}] Train classes: {train_ds.classes}")
    print(f"[{_now()}] Test  classes: {test_ds.classes}")

    # map test labels to train label space by class name (robust!)
    map_test_to_train = build_label_mapping(train_ds.classes, test_ds.classes)
    if map_test_to_train is None:
        print(f"[{_now()}] [WARN] train/test class name set differs; metrics will use raw label ids (may be meaningless).")
        class_names_for_eval = train_ds.classes  # best effort
    else:
        class_names_for_eval = train_ds.classes
        print(f"[{_now()}] [info] Using class-name mapping for evaluation (test label ids -> train label ids).")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=(args.num_workers > 0)
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=(args.num_workers > 0)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{_now()}] Device: {device}")

    # UNI model
    model = timm.create_model(
        "vit_large_patch16_224",
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True
    )
    print(f"[{_now()}] Loading UNI ckpt: {args.ckpt}")
    load_checkpoint_strict(model, Path(args.ckpt))
    model.to(device)

    # cache
    cache_train = out_dir / f"keys_train_img{args.img_size}.npz"
    cache_test  = out_dir / f"queries_test_img{args.img_size}.npz"

    if args.cache and cache_train.exists() and cache_test.exists():
        print(f"[{_now()}] Loading cached embeddings ...")
        A = np.load(cache_train)
        B = np.load(cache_test)
        keys = A["feats"].astype(np.float32)
        key_labels = A["labels"].astype(np.int64)
        queries = B["feats"].astype(np.float32)
        query_labels = B["labels"].astype(np.int64)
    else:
        use_amp = (not args.no_amp)
        print(f"[{_now()}] Extract train embeddings (keys) ...")
        keys, key_labels = extract_embeddings(model, train_loader, device, use_amp=use_amp)
        print(f"[{_now()}] Extract test embeddings (queries) ...")
        queries, query_labels = extract_embeddings(model, test_loader, device, use_amp=use_amp)

        if args.cache:
            np.savez_compressed(cache_train, feats=keys, labels=key_labels)
            np.savez_compressed(cache_test, feats=queries, labels=query_labels)
            print(f"[{_now()}] Saved caches to {out_dir}")

    # remap query labels if possible
    if map_test_to_train is not None:
        query_labels = map_test_to_train[query_labels]

    # UNI-style centering + L2 norm
    centroid = keys.mean(axis=0, keepdims=True).astype(np.float32)
    keys_n = l2norm_np(keys - centroid)
    queries_n = l2norm_np(queries - centroid)

    # retrieval
    topk = int(args.topk)
    if topk < 5:
        raise ValueError("--topk must be >= 5 to compute MVAcc@5 (set topk=5 or more).")

    print(f"[{_now()}] Retrieval topK={topk} (prefer faiss) ...")
    faiss_squared_l2 = False
    try:
        dist, idx, backend = faiss_search(keys_n, queries_n, topk=topk, use_gpu=args.faiss_gpu)
        faiss_squared_l2 = True   # IndexFlatL2 gives squared L2
    except Exception as e:
        print(f"[{_now()}] [WARN] Faiss not available/failed ({type(e).__name__}: {e}). "
              f"Fallback to torch chunked search.")
        dist, idx, backend = torch_chunked_search(keys_n, queries_n, topk=topk, chunk_q=256)

    # metrics
    metrics = compute_metrics(idx, key_labels, query_labels)
    report = {
        "backend": backend,
        "train_root": str(train_root),
        "test_root": str(test_root),
        "ckpt": str(args.ckpt),
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_train": int(len(key_labels)),
        "num_test": int(len(query_labels)),
        "num_classes": int(len(train_ds.classes)),
        "topk": topk,
        **metrics
    }

    print(f"[{_now()}] ===== Results =====")
    print(f"  Acc@1   = {report['Acc@1']:.4f}")
    print(f"  Acc@3   = {report['Acc@3']:.4f}")
    print(f"  Acc@5   = {report['Acc@5']:.4f}")
    print(f"  MVAcc@5 = {report['MVAcc@5']:.4f}")

    out_json = out_dir / "uni_roi_retrieval_metrics.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"[{_now()}] Saved metrics: {out_json}")

    # save neighbors csv
    key_paths = np.array([p for (p, _) in train_ds.samples], dtype=object)
    query_paths = np.array([p for (p, _) in test_ds.samples], dtype=object)
    out_csv = out_dir / f"neighbors_top{topk}.csv"
    save_neighbors_csv(
        out_csv,
        query_paths=query_paths,
        key_paths=key_paths,
        query_labels=query_labels,
        key_labels=key_labels,
        nn_idx=idx,
        nn_dist=dist,
        class_names=class_names_for_eval,
        faiss_squared_l2=faiss_squared_l2,
    )
    print(f"[{_now()}] Saved neighbors: {out_csv}")

    # visualization
    if args.vis:
        vis_dir = out_dir / "vis"
        formats = [s.strip().lower() for s in args.vis_formats.split(",") if s.strip()]
        print(f"[{_now()}] [vis] Saving grids to {vis_dir} (n={args.vis_n}, mode={args.vis_mode}) ...")
        save_vis_grids(
            out_vis=vis_dir,
            query_paths=query_paths,
            key_paths=key_paths,
            query_labels=query_labels,
            key_labels=key_labels,
            nn_idx=idx[:, :topk],
            nn_dist=dist[:, :topk],
            class_names=class_names_for_eval,
            n=args.vis_n,
            mode=args.vis_mode,
            seed=args.vis_seed,
            tile_size=args.tile_size,
            formats=formats,
            faiss_squared_l2=faiss_squared_l2,
        )
        print(f"[{_now()}] [vis] Done. Open: {vis_dir/'index.html'}")


if __name__ == "__main__":
    import math
    main()



# python uni_roi_retrieval_crc_vis.py \
#   --train_root "/public_bme2/bme-dgshen/WeiqiLi/_crc_extract/NCT-CRC-HE-100K" \
#   --test_root  "/public_bme2/bme-dgshen/WeiqiLi/_crc_extract/CRC-VAL-HE-7K" \
#   --out_dir "/public_bme2/bme-dgshen/WeiqiLi/_uni_retrieval_out" \
#   --batch_size 256 --num_workers 8 --topk 5 \
#   --vis --vis_n 60 --vis_mode random --vis_seed 0 --tile_size 224 --vis_formats png
