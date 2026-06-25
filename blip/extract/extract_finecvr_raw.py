"""
FineCVR 자체 학습(annotations/train.txt + test.txt, 1M쌍)에 필요한 raw(비정규화) BLIP feature 중
아직 안 뽑힌 stem만 추출. 입력=FineCVR/frames/{type}/{stem}/*.jpg, 출력=blip1_raw/{type}/{stem}.npy.
OMP_NUM_THREADS=1 로 BLAS 스레드 폭증 방지하고 실행할 것.

Usage:
  OMP_NUM_THREADS=1 python extract_finecvr_raw.py --gpu 0 --worker-id 0 --num-workers 4 --batch-size 16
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

FR   = "/home/sir/Dataset/FineCVR/frames"
RAW  = "/home/sir/Dataset/blip1_raw"
ANN  = ["/home/sir/Dataset/annotations/train.txt", "/home/sir/Dataset/annotations/test.txt"]
TYPES = ["ag_frames", "an_frames", "hvu_frames", "msrvtt_frames"]
NUM_FRAMES = 8
IMG_SIZE = 384


def make_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                             (0.26862954, 0.26130258, 0.27577711)),
    ])


def build_index():
    stem2type = {}
    for t in TYPES:
        d = os.path.join(FR, t)
        if os.path.isdir(d):
            for s in os.listdir(d):
                stem2type.setdefault(s, t)
    return stem2type


def collect_todo(stem2type):
    stems = set()
    for f in ANN:
        for ln in open(f):
            p = ln.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            stems.add(p[1]); stems.add(p[2])
    todo = []
    for s in sorted(stems):
        t = stem2type.get(s)
        if t is None:
            continue                        # frame 소스 없음
        out = Path(RAW) / t / f"{s}.npy"
        if not out.exists():
            todo.append((os.path.join(FR, t, s), out))
    return todo


def load_frames(framedir, n, tf):
    jpgs = sorted(Path(framedir).glob('*.jpg'))
    if not jpgs:
        return []
    idxs = np.linspace(0, len(jpgs) - 1, n, dtype=int)
    return [tf(Image.open(jpgs[i]).convert('RGB')) for i in idxs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--worker-id', type=int, default=0)
    ap.add_argument('--num-workers', type=int, default=1)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = torch.device('cuda:0')
    tf = make_transform()

    todo = collect_todo(build_index())
    print(f"FineCVR raw missing total: {len(todo):,}", flush=True)
    if args.num_workers > 1:
        todo = todo[args.worker_id::args.num_workers]
        print(f"Worker {args.worker_id}/{args.num_workers}: {len(todo):,}", flush=True)

    model = load_blip_model(device)
    print("BLIP1-Large loaded.", flush=True)

    failed = 0
    with torch.no_grad():
        for i in tqdm(range(0, len(todo), args.batch_size), desc='fcvr-raw'):
            chunk = todo[i:i + args.batch_size]
            bf, brp = [], []
            for fd, out in chunk:
                fr = load_frames(fd, NUM_FRAMES, tf)
                if len(fr) != NUM_FRAMES:
                    failed += 1
                    continue
                bf.append(torch.stack(fr)); brp.append(out)
            if not bf:
                continue
            ft = torch.stack(bf).to(device)
            B, nf, C, H, W = ft.shape
            embs = model.visual_encoder(ft.view(B * nf, C, H, W))
            feats = model.vision_proj(embs[:, 0, :]).view(B, nf, -1).cpu().numpy()  # raw, no normalize
            for out, feat in zip(brp, feats):
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out, feat)
    print(f"Done. Failed: {failed:,}", flush=True)


if __name__ == '__main__':
    main()
