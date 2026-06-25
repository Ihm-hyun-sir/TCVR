"""
Re-extract BLIP1-Large (8, 256) RAW (un-normalized) features for FineCVR + SSv2
srcs in clean_train_videodisjoint_462k.txt.

Mirrors the normalized feature location: /home/sir/Dataset/blip1/<...>.npy
                                     ->  /home/sir/Dataset/blip1_raw/<...>.npy
Only difference vs normalized extraction: NO F.normalize on vision_proj output.

Usage:
  python extract_blip1_raw.py --gpu 1
  python extract_blip1_raw.py --gpu 1 --worker-id 0 --num-workers 3   # shard
"""
import argparse, os, sys, re
from pathlib import Path
import numpy as np
import torch
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, '/home/sir/common')
import idea_utils as u
from idea_utils import blip1_load_path, frames_from_video, load_blip_model, load_frames_for_src, pth_to_id

# train(462k 비디오-disjoint) + val + test 전부
FILES = [
    "/home/sir/Dataset/clean_train_videodisjoint_462k.txt",
    "/home/sir/MyIdea_blip/annotations/val.txt",
    "/home/sir/MyIdea_blip/annotations/test.txt",
]
# 출력은 단일 루트: 입력 frame 구조 그대로 blip1_raw/{source-type}/{stem}.npy
RAW_ROOT = "/home/sir/Dataset/blip1_raw"
NUM_FRAMES = 8
IMG_SIZE   = 384
VIDEO_EXTS = {'.mp4', '.webm', '.avi', '.mkv', '.mov'}


def remap(p: str) -> str:
    return p.replace("/home/sir2000/Datasets/", "/home/sir/Dataset/")


def make_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
    ])


def raw_path_for(src: str):
    """raw 저장 경로 = 단일 루트 blip1_raw/...
       FineCVR  : .../FineCVR/frames/{type}/{stem}          → blip1_raw/{type}/{stem}.npy
       SSv2     : .../20bn.../videos/{stem}.webm            → blip1_raw/ssv2_all/{stem}.npy
       clip-list: [[path,s,e],...] (event_order)            → blip1_raw/multi/{md5(원본src)}.npy"""
    if src.startswith('['):
        return Path(RAW_ROOT) / "multi" / f"{pth_to_id(src)}.npy"
    p = Path(src)
    stem = p.stem
    if "FineCVR/frames/" in src:
        return Path(RAW_ROOT) / p.parent.name / f"{stem}.npy"      # an_frames/ag_frames/...
    if src.endswith(".webm") or "20bn-something-something" in src:
        return Path(RAW_ROOT) / "ssv2_all" / f"{stem}.npy"
    return None


def load_frames(src: str, n: int, tf):
    """remap된 source에서 n 프레임 로드 (clip-list / video / frame-dir)."""
    if src.startswith('['):
        return load_frames_for_src(remap(src), n, tf)   # 구성영상 일부 결손이면 빈/부족 → 스킵됨
    p = Path(remap(src))
    if p.suffix.lower() in VIDEO_EXTS:
        return frames_from_video(str(p), None, None, n, tf)
    if p.is_dir():
        jpgs = sorted(p.glob('*.jpg'))
        if not jpgs:
            return []
        idxs = np.linspace(0, len(jpgs) - 1, n, dtype=int)
        return [tf(Image.open(jpgs[i]).convert('RGB')) for i in idxs]
    return []


def collect_srcs():
    """train+val+test 전부에서 raw_path_for가 처리 가능한 src(FineCVR/SSv2/clip-list) 수집."""
    srcs = set()
    for F in FILES:
        with open(F) as f:
            next(f)
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) < 6:
                    continue
                for s in (p[3], p[4]):
                    if raw_path_for(s) is not None:
                        srcs.add(s)
    return sorted(srcs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--worker-id', type=int, default=0)
    ap.add_argument('--num-workers', type=int, default=1)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda:0')
    tf = make_transform()

    srcs = collect_srcs()
    print(f"FineCVR+SSv2 unique srcs: {len(srcs):,}", flush=True)
    if args.num_workers > 1:
        srcs = srcs[args.worker_id::args.num_workers]
        print(f"Worker {args.worker_id}/{args.num_workers}: {len(srcs):,} items", flush=True)

    # 이미 추출된 것 제외
    todo = []
    for s in srcs:
        rp = raw_path_for(s)
        if rp is None:
            continue
        if not rp.exists():
            todo.append((s, rp))
    print(f"To extract (raw missing): {len(todo):,}", flush=True)

    model = load_blip_model(device)
    print("BLIP1-Large loaded.", flush=True)

    failed = 0
    with torch.no_grad():
        for i in tqdm(range(0, len(todo), args.batch_size), desc='raw'):
            chunk = todo[i:i + args.batch_size]
            batch_frames, batch_rp = [], []
            for src, rp in chunk:
                frames = load_frames(src, NUM_FRAMES, tf)
                if len(frames) != NUM_FRAMES:
                    failed += 1
                    continue
                batch_frames.append(torch.stack(frames))
                batch_rp.append(rp)
            if not batch_frames:
                continue
            ft = torch.stack(batch_frames).to(device)        # (B,8,C,H,W)
            B, nf, C, H, W = ft.shape
            embs  = model.visual_encoder(ft.view(B * nf, C, H, W))
            feats = model.vision_proj(embs[:, 0, :])          # ★ NO F.normalize (raw)
            feats = feats.view(B, nf, -1).cpu().numpy()
            for rp, feat in zip(batch_rp, feats):
                rp.parent.mkdir(parents=True, exist_ok=True)
                np.save(rp, feat)

    print(f"Done. Failed: {failed:,}", flush=True)


if __name__ == '__main__':
    main()
