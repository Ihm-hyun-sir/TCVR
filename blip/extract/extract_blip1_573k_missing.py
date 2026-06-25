"""
Extract BLIP1-Large (8, 256) features for missing videos in total_annotations_train_573k.json.
Handles both single-clip video files and multi-clip [[path, start, end], ...] format.

Output:
  single-clip: /var/tmp/blip1/{parent_dir}/{stem}.npy
  multi-clip:  /var/tmp/blip1/multi/{md5}.npy

Usage:
  conda activate covr
  python extract_blip1_573k_missing.py --gpu 0
  python extract_blip1_573k_missing.py --gpu 0 --worker-id 0 --num-workers 4
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
sys.path.insert(1, '/home/sir2000/FDCA/FDCA_BLIP')

from utils import blip1_load_path, blip1_save_path, load_frames_for_src, frames_from_video

ANN_JSON   = '/home/sir2000/Datasets/dataset_construction/total_annotations_train_573k.json'
BLIP1_DIR  = Path('/var/tmp/blip1')
NUM_FRAMES = 8
IMG_SIZE   = 384
VIDEO_EXTS = {'.mp4', '.webm', '.avi', '.mkv', '.mov'}


def make_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
    ])


def save_path_for(src: str) -> Path:
    if src.startswith('['):
        h = hashlib.md5(src.strip().encode()).hexdigest()
        return BLIP1_DIR / 'multi' / f'{h}.npy'
    p = Path(src)
    return BLIP1_DIR / p.parent.name / f'{p.stem}.npy'


def load_frames(src: str, n: int, tf) -> list:
    """Load n frames from a src string (single or multi-clip)."""
    if src.startswith('['):
        return load_frames_for_src(src, n, tf)
    p = Path(src)
    if p.suffix.lower() in VIDEO_EXTS:
        return frames_from_video(str(p), None, None, n, tf)
    # frame directory
    jpgs = sorted(p.glob('*.jpg'))
    if not jpgs:
        return []
    idxs = np.linspace(0, len(jpgs) - 1, n, dtype=int)
    return [tf(Image.open(jpgs[i]).convert('RGB')) for i in idxs]


def collect_missing():
    with open(ANN_JSON) as f:
        data = json.load(f)

    srcs = set()
    for item in data:
        for k in ['src_a', 'src_b']:
            v = item.get(k, '')
            if v:
                srcs.add(v)

    missing = [s for s in srcs if blip1_load_path(s) is None]
    print(f"Total unique videos: {len(srcs):,}")
    print(f"Missing (to extract): {len(missing):,}")
    return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu',         type=int, default=0)
    parser.add_argument('--batch-size',  type=int, default=16)
    parser.add_argument('--worker-id',   type=int, default=0)
    parser.add_argument('--num-workers', type=int, default=1)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda:0')
    tf = make_transform()

    todo = collect_missing()

    if args.num_workers > 1:
        todo = todo[args.worker_id::args.num_workers]
        print(f"Worker {args.worker_id}/{args.num_workers}: {len(todo):,} items")

    # Load BLIP1-Large
    from blip_model.blip_embs import blip_embs
    model = blip_embs(
        pretrained='https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_large_retrieval_coco.pth',
        med_config='/home/sir2000/FDCA/FDCA_BLIP/configs/med_config.json',
        vit='large', image_size=IMG_SIZE, vit_grad_ckpt=True, vit_ckpt_layer=12,
        queue_size=57600, negative_all_rank=True,
    ).float().to(device).eval()
    print("BLIP1-Large loaded.")

    # Create output dirs
    (BLIP1_DIR / 'multi').mkdir(parents=True, exist_ok=True)

    failed = 0
    with torch.no_grad():
        for i in tqdm(range(0, len(todo), args.batch_size), desc='Extracting'):
            batch_srcs = todo[i:i + args.batch_size]
            batch_frames, valid_srcs = [], []

            for src in batch_srcs:
                sp = save_path_for(src)
                if sp.exists():
                    continue
                frames = load_frames(src, NUM_FRAMES, tf)
                if len(frames) != NUM_FRAMES:
                    failed += 1
                    continue
                batch_frames.append(torch.stack(frames))
                valid_srcs.append(src)

            if not valid_srcs:
                continue

            frames_t = torch.stack(batch_frames).to(device)  # (B, 8, C, H, W)
            B, nf, C, H, W = frames_t.shape
            embs  = model.visual_encoder(frames_t.view(B * nf, C, H, W))
            feats = F.normalize(model.vision_proj(embs[:, 0, :]), dim=-1)
            feats = feats.view(B, nf, 256).cpu().numpy()  # (B, 8, 256)

            for src, feat in zip(valid_srcs, feats):
                sp = save_path_for(src)
                sp.parent.mkdir(parents=True, exist_ok=True)
                np.save(sp, feat)

    print(f"Done. Failed: {failed:,}")


if __name__ == '__main__':
    main()
