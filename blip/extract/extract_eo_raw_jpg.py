"""event_order raw(비정규화) BLIP feature를 미리 전송된 프레임 jpg에서 추출.
입력 : /home/sir/Dataset/TCVR_frames/event_order/{md5}/{0..7}.jpg  (8장 완성된 dir만)
출력 : /home/sir/Dataset/blip1_raw/multi/{md5}.npy
영상 디코드 대신 jpg라 빠름. 전송 중에도 '8장 완성 + 미추출' dir만 처리 → 재실행으로 나머지 픽업.
OMP_NUM_THREADS=1 로 실행할 것.

Usage:
  OMP_NUM_THREADS=1 python extract_eo_raw_jpg.py --gpu 2 --worker-id 0 --num-workers 2
"""
import argparse, os, sys
from pathlib import Path
import numpy as np
import torch
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from tqdm import tqdm
from PIL import Image

sys.path.insert(0, '/home/sir/common')
from idea_utils import load_blip_model

SRC  = "/home/sir/Dataset/TCVR_frames/event_order"
OUT  = "/home/sir/Dataset/blip1_raw/event_order"
NUM_FRAMES = 8
IMG_SIZE = 384


def make_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
    ])


def complete(d):
    return all(os.path.exists(os.path.join(d, f"{i}.jpg")) for i in range(NUM_FRAMES))


def collect_todo():
    os.makedirs(OUT, exist_ok=True)
    todo = []
    for h in sorted(os.listdir(SRC)):
        d = os.path.join(SRC, h)
        if not os.path.isdir(d):
            continue
        outp = os.path.join(OUT, f"{h}.npy")
        if os.path.exists(outp):
            continue
        if complete(d):
            todo.append((d, outp))
    return todo


def load_frames(d, tf):
    return [tf(Image.open(os.path.join(d, f"{i}.jpg")).convert('RGB')) for i in range(NUM_FRAMES)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--worker-id', type=int, default=0)
    ap.add_argument('--num-workers', type=int, default=1)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda:0')
    tf = make_transform()

    todo = collect_todo()
    print(f"event_order 완성+미추출 dir: {len(todo):,}", flush=True)
    if args.num_workers > 1:
        todo = todo[args.worker_id::args.num_workers]
        print(f"Worker {args.worker_id}/{args.num_workers}: {len(todo):,}", flush=True)

    model = load_blip_model(device)
    print("BLIP1-Large loaded.", flush=True)

    failed = 0
    with torch.no_grad():
        for i in tqdm(range(0, len(todo), args.batch_size), desc='eo-jpg'):
            chunk = todo[i:i + args.batch_size]
            bf, bo = [], []
            for d, outp in chunk:
                try:
                    fr = load_frames(d, tf)
                except Exception:
                    failed += 1; continue
                bf.append(torch.stack(fr)); bo.append(outp)
            if not bf:
                continue
            ft = torch.stack(bf).to(device)
            B, nf, C, H, W = ft.shape
            embs = model.visual_encoder(ft.view(B * nf, C, H, W))
            feats = model.vision_proj(embs[:, 0, :]).view(B, nf, -1).cpu().numpy()  # raw, no normalize
            for outp, feat in zip(bo, feats):
                np.save(outp, feat)
    print(f"Done. Failed: {failed:,}", flush=True)


if __name__ == '__main__':
    main()
