"""FDCA Combiner를 우리 코드/데이터로 FineCVR 학습 → 논문 수치 재현 검증.
clip/utils/validate 의존 없이 Combiner + blip_embs(텍스트)만 사용. blip1(8,256) flat dir.
실행: CUDA_VISIBLE_DEVICES=N python train_blip_fdca_finecvr.py --gpu 0 --epochs 5 --batch-size 1024
"""
import sys, os, json, argparse, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, '/home/sir/FDCA/FDCA_BLIP')
from combiner import Combiner
from blip_model.blip_embs import blip_embs

BLIP_CKPT = "/home/sir/.cache/torch/hub/checkpoints/model_large_retrieval_coco.pth"
MED = "/home/sir/FDCA/FDCA_BLIP/configs/med_config.json"
BLIP1 = "/home/sir/Dataset/blip1/BLIP_Large_8_256"
ANN = "/home/sir/Dataset/annotations"

def remove_neg(cap):
    for x in ("instead of", "not", "rather than"): cap = cap.replace(x, "")
    return cap
def load_feat(name):
    p = os.path.join(BLIP1, f"{name}.npy")
    return torch.from_numpy(np.load(p).astype(np.float32)) if os.path.exists(p) else None  # (8,256)

class FineCVR(Dataset):
    def __init__(self, split):  # 'train' or 'val'(test)
        fn = "train_remaped.txt" if split == 'train' else "test_remaped.txt"
        import pandas as pd, csv
        df = pd.read_table(os.path.join(ANN, fn), names=['idx','ref','target','cap','source','cid'], header=None, quoting=csv.QUOTE_NONE)
        self.id2name = json.load(open(os.path.join(ANN, f"id2vdoname_{'train' if split=='train' else 'test'}.json")))
        self.rows = []
        ex = lambda n: os.path.exists(os.path.join(BLIP1, f"{n}.npy"))
        for _, r in df.iterrows():
            rn, tn = self.id2name.get(str(r['ref'])), self.id2name.get(str(r['target']))
            if rn and tn and ex(rn) and ex(tn):
                self.rows.append((rn, tn, str(r['cap'])))
        print(f"FineCVR {split}: {len(self.rows)}/{len(df)}", flush=True)
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        rn, tn, cap = self.rows[i]
        return load_feat(rn), load_feat(tn), cap, tn, rn
def collate(b):
    rf, tf, cap, tn, rn = zip(*b)
    return torch.stack(rf), torch.stack(tf), list(cap), list(tn), list(rn)

@torch.no_grad()
def evaluate(combiner, ds, dl, dev):
    combiner.eval()
    # gallery = 모든 val 영상 (ref + target), FDCA index_features와 동일 범위
    names, seen = [], set()
    for rn, tn, _ in ds.rows:
        for x in (rn, tn):
            if x not in seen: seen.add(x); names.append(x)
    n2i = {n: i for i, n in enumerate(names)}
    G = torch.stack([load_feat(n).mean(0) for n in names]).to(dev)  # time_process=mean
    G = F.normalize(G, dim=-1)
    Q, gt, rfi = [], [], []
    for rf, tf, cap, tn, rn in dl:
        rf = rf.to(dev)
        q = combiner.combine_features((rf, rf), (list(cap), [remove_neg(c) for c in cap]))[0]
        Q.append(F.normalize(q.float(), dim=-1).cpu()); gt += [n2i[t] for t in tn]; rfi += [n2i[r] for r in rn]
    sim = (torch.cat(Q).to(dev) @ G.T).cpu().numpy(); gt = np.array(gt); rfi = np.array(rfi)
    sim[np.arange(len(sim)), rfi] = -1e9          # reference masking (FDCA와 동일)
    ranks = (np.argsort(-sim, 1) == gt[:, None]).argmax(1) + 1
    combiner.train()
    return {f"R@{k}": 100*(ranks <= k).mean() for k in (1,5,10,50)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=1024); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save", default="/home/sir/MyIdea_blip/outputs/fdca_finecvr")
    a = ap.parse_args(); dev = torch.device(f"cuda:{a.gpu}")
    os.makedirs(a.save, exist_ok=True)
    print("Loading blip_embs...", flush=True)
    blip = blip_embs(pretrained=BLIP_CKPT, image_size=384, vit="large", vit_grad_ckpt=True,
                     vit_ckpt_layer=12, queue_size=57600, negative_all_rank=True, med_config=MED).to(dev).eval()
    for p in blip.parameters(): p.requires_grad_(False)
    fd = blip.text_proj.out_features
    combiner = Combiner(fd, 640*4, 640*8, clip_model=blip).to(dev)
    print(f"feature_dim={fd} | combiner params {sum(p.numel() for p in combiner.parameters() if p.requires_grad):,}", flush=True)
    tr = FineCVR('train'); va = FineCVR('val')
    tdl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=8, collate_fn=collate, drop_last=True, pin_memory=True)
    vdl = DataLoader(va, batch_size=256, shuffle=False, num_workers=8, collate_fn=collate)
    opt = torch.optim.Adam([p for p in combiner.parameters() if p.requires_grad], lr=a.lr)
    scaler = torch.cuda.amp.GradScaler()
    ce = nn.CrossEntropyLoss()
    from tqdm import tqdm
    best = 0; bad = 0
    for ep in range(a.epochs):
        combiner.train(); tot = n = 0
        for rf, tf, cap, tn, rn in tqdm(tdl, desc=f"Ep{ep+1}", ncols=100):
            rf = rf.to(dev, non_blocking=True); tf = tf.to(dev, non_blocking=True)
            B = rf.size(0); gt = torch.arange(B, device=dev)
            with torch.cuda.amp.autocast():
                logits, tok, logits2, rem, rem2, trip = combiner((rf, rf), (list(cap), [remove_neg(c) for c in cap]), (tf, tf))
                loss = ce(logits, gt) + ce(tok, gt) + ce(logits2, gt) + rem + rem2 + trip
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item(); n += 1
        m = evaluate(combiner, va, vdl, dev)
        print(f"Ep{ep+1} loss {tot/max(n,1):.4f} | R@1 {m['R@1']:.2f} R@5 {m['R@5']:.2f} R@10 {m['R@10']:.2f} R@50 {m['R@50']:.2f}", flush=True)
        torch.save(combiner.state_dict(), f"{a.save}/latest.pt")
        if m['R@1'] > best: best = m['R@1']; bad = 0; torch.save(combiner.state_dict(), f"{a.save}/best.pt"); print(f"  ★ best R@1 {best:.2f}", flush=True)
        else:
            bad += 1
            if bad >= a.patience: print(f"early stop ep{ep+1}", flush=True); break
    print(f"Done. best R@1 {best:.2f}", flush=True)
if __name__ == "__main__": main()
