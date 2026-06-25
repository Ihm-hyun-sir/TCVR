"""
BLIP Spatial Cross-Attention + event_order HARD-NEG (reorder된 target을 gallery에 append, design A)

base(train_blip_spatial_crossattn.py)와 동일 구조:
  Query  : BLIP text(Q, 77×256) × BLIP CLS frames(K/V, 8×256) → QueryCrossAttn → (256,)
  Gallery: BLIP CLS frames(8×256) → CoarsePooler(temporal_pe 有, ORDER-AWARE) → (256,)

추가: 배치 내 event_order 샘플에 대해 target 프레임을 reorder(flip)한 것을 hard negative로 gallery에 추가.
  - CoarsePooler는 temporal_pe가 있어 reorder를 구분 가능 → FDCA mean-pool(구분 불가, 붕괴)과의 대조.
  - main InfoNCE의 분모에 reorder-neg가 들어가, 모델이 frame 순서를 실제로 써야 풀림.
eval: overall + category별 R@1, 그리고 event_order는 neg gallery 추가 시 R@1도 함께 보고.

Run:
  CUDA_VISIBLE_DEVICES=3 python train_blip_spatial_crossattn_eohardneg.py --gpu 0 --batch-size 1024
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
sys.path.insert(1, '/home/sir/FDCA/FDCA_BLIP')

import os
from utils import blip1_raw_load, load_blip_model, FEAT_DIM


def load_feature(src: str):
    arr = blip1_raw_load(src)   # raw(비정규화) 전용
    if arr is None:
        return None
    t = torch.from_numpy(arr.astype(np.float32))
    if t.shape[0] != NUM_FRAMES:
        idx = torch.linspace(0, t.shape[0] - 1, NUM_FRAMES).long()
        t = t[idx]
    return t

blip_load_feature = load_feature


def encode_text(blip_model, modifications, device):
    tok = blip_model.tokenizer(
        modifications, padding='max_length', truncation=True,
        max_length=77, return_tensors="pt"
    ).to(device)
    enc_ids = tok.input_ids.clone()
    enc_ids[:, 0] = blip_model.tokenizer.enc_token_id
    with torch.no_grad():
        out = blip_model.text_encoder(
            enc_ids,
            attention_mask=tok.attention_mask,
            return_dict=True,
            mode='text'
        )
    text_tok = F.normalize(blip_model.text_proj(out.last_hidden_state), dim=-1)
    text_mask = tok.attention_mask.bool()
    return text_tok, text_mask


class SelfAttentionLayer(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim)
        )
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        kpm = ~mask if mask is not None else None
        a, _ = self.attn(x, x, x, key_padding_mask=kpm)
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class CoarsePooler(nn.Module):
    def __init__(self, dim=768, num_heads=8, dropout=0.1, num_frames=8):
        super().__init__()
        self.norm        = nn.LayerNorm(dim)
        self.temporal_pe = nn.Embedding(num_frames, dim)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.cls_token, std=0.02)
        self.attn_layer  = SelfAttentionLayer(dim, num_heads, dropout)
        self.proj        = nn.Linear(dim, dim)

    def forward(self, cls_tokens):
        # ★ MEAN-POOL gallery (order-blind): temporal_pe/self-attn 무시, 그냥 평균
        return F.normalize(cls_tokens.mean(dim=1), dim=-1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DIM        = 256   # BLIP text/visual feature dim
NUM_FRAMES = 8


def info_nce(logits):
    n = logits.size(0)
    labels = torch.arange(n, device=logits.device)
    # logits가 (n, n+extra)일 수 있음(hard negative 추가 시). 역방향은 정사각 gallery 블록만 사용.
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits[:, :n].T, labels)) / 2


# ── model ─────────────────────────────────────────────────────────────────────

class SelfCrossAttnBlock(nn.Module):
    """Self-attn on Q → Cross-attn(Q=text, K/V=video) → FFN"""
    def __init__(self, dim, num_heads, dropout):
        super().__init__()
        self.norm_sa   = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_q    = nn.LayerNorm(dim)
        self.norm_kv   = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff   = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )

    def forward(self, q, kv):
        q2, _ = self.self_attn(self.norm_sa(q), self.norm_sa(q), self.norm_sa(q))
        q = q + q2
        q2, _ = self.cross_attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv))
        q = q + q2
        q = q + self.ffn(self.norm_ff(q))
        return q


class QueryCrossAttn(nn.Module):
    """BLIP text tokens(Q) × BLIP spatial frames(K/V) → spatial query (256,)"""
    def __init__(self, dim=256, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers      = nn.ModuleList([
            SelfCrossAttnBlock(dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.out_proj    = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(100.0))

    def encode_query(self, blip_frames, text_tokens, text_mask):
        q = text_tokens                              # (B, 77, 256)
        for layer in self.layers:
            q = layer(q, blip_frames)
        mask_f = text_mask.float().unsqueeze(-1)     # (B, 77, 1)
        out = (q * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)  # (B, 256)
        return F.normalize(self.out_proj(out), dim=-1)

    def forward(self, blip_frames_a, text_tokens, text_mask, gallery_emb):
        q = self.encode_query(blip_frames_a, text_tokens, text_mask)
        scale = self.logit_scale.exp().clamp(max=100)
        return scale * q @ gallery_emb.T


# ── dataset (category 포함) ─────────────────────────────────────────────────────

def _exists(sa, sb):
    return blip_load_feature(sa) is not None and blip_load_feature(sb) is not None


class PairDataset(Dataset):
    def __init__(self, txt_path):
        self.samples = []   # (cat, sa, sb, mod)
        with open(txt_path) as f:
            next(f)
            for line in f:
                p = line.rstrip('\n').split('\t')
                if len(p) < 6: continue
                cat, sa, sb, mod = p[1], p[3], p[4], p[5]
                if _exists(sa, sb):
                    self.samples.append((cat, sa, sb, mod))
        log.info(f"Dataset: {len(self.samples):,} from {txt_path}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        cat, sa, sb, mod = self.samples[i]
        return blip_load_feature(sa), blip_load_feature(sb), mod, cat


def collate_fn(batch):
    fa, fb, mods, cats = zip(*batch)
    return torch.stack(fa), torch.stack(fb), list(mods), list(cats)


class PairDatasetWithKeys(PairDataset):
    def __getitem__(self, i):
        cat, sa, sb, mod = self.samples[i]
        return blip_load_feature(sa), blip_load_feature(sb), mod, sa, sb, cat


def collate_with_keys(batch):
    fa, fb, mods, sa, sb, cats = zip(*batch)
    return torch.stack(fa), torch.stack(fb), list(mods), list(sa), list(sb), list(cats)


# ── eval (per-category + event_order neg gallery) ───────────────────────────────

@torch.no_grad()
def evaluate(model, pooler, blip_model, dataset, loader, device, with_eo_neg=False):
    model.eval(); pooler.eval()

    all_keys, seen = [], set()
    for cat, sa, sb, _ in dataset.samples:
        for k in (sa, sb):
            if k not in seen:
                seen.add(k); all_keys.append(k)
    key_to_idx = {k: i for i, k in enumerate(all_keys)}

    gallery = []
    for key in tqdm(all_keys, desc="Gallery", leave=False):
        f = blip_load_feature(key)
        if f is None:
            gallery.append(torch.zeros(1, DIM)); continue
        gallery.append(pooler(f.unsqueeze(0).to(device)).float().cpu())
    gallery_mat = torch.cat(gallery)   # (N, 256)

    if with_eo_neg:
        eo_targets = [sb for cat, sa, sb, _ in dataset.samples if cat in ('event_order','direction')]
        seen_n, neg = set(), []
        for k in eo_targets:
            if k in seen_n: continue
            seen_n.add(k)
            f = blip_load_feature(k)
            if f is None: continue
            neg.append(pooler(f.flip(0).unsqueeze(0).to(device)).float().cpu())  # reorder된 target
        if neg:
            gallery_mat = torch.cat([gallery_mat, torch.cat(neg)], dim=0)

    all_query, gt_idxs, ref_idxs, cats_q = [], [], [], []
    for fa, fb, mods, sa_list, sb_list, cat_list in tqdm(loader, desc="Queries", leave=False):
        fa = fa.to(device)
        text_tok, text_mask = encode_text(blip_model, mods, device)
        with autocast("cuda"):
            q = model.encode_query(fa, text_tok, text_mask)
        all_query.append(q.float().cpu())
        gt_idxs.extend([key_to_idx[k] for k in sb_list])
        ref_idxs.extend([key_to_idx[k] for k in sa_list])
        cats_q.extend(cat_list)

    q_mat = torch.cat(all_query)
    sim   = (q_mat @ gallery_mat.T).numpy()
    ranks = np.empty(len(sim), dtype=int)
    for i in range(len(sim)):
        s = sim[i].copy(); s[ref_idxs[i]] = -1e9
        ranks[i] = int(np.argsort(s)[::-1].tolist().index(gt_idxs[i])) + 1
    cats_q = np.array(cats_q)

    model.train(); pooler.train()
    out = {"overall": 100. * (ranks <= 1).mean()}
    for c in sorted(set(cats_q.tolist())):
        out[c] = 100. * (ranks[cats_q == c] <= 1).mean()
    return out


# ── train ─────────────────────────────────────────────────────────────────────

def train(args):
    device   = torch.device(f"cuda:{args.gpu}")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    fh = logging.FileHandler(save_dir / "train.log")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    blip_model = load_blip_model(device)
    blip_model.eval()
    for p in blip_model.parameters():
        p.requires_grad_(False)
    log.info("BLIP model loaded (frozen)")

    pooler = CoarsePooler(dim=FEAT_DIM, num_heads=8, dropout=0.1, num_frames=NUM_FRAMES).to(device)
    model  = QueryCrossAttn(dim=DIM, num_heads=args.num_heads,
                                   num_layers=args.num_layers, dropout=args.dropout).to(device)
    log.info(f"params: model {sum(p.numel() for p in model.parameters()):,} "
             f"pooler {sum(p.numel() for p in pooler.parameters()):,}")

    train_ds = PairDataset(args.train_txt)
    val_ds   = PairDatasetWithKeys(args.val_txt)
    test_ds  = PairDatasetWithKeys(args.test_txt)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, collate_fn=collate_fn, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, collate_fn=collate_with_keys)
    test_dl  = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, collate_fn=collate_with_keys)
    log.info(f"Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(pooler.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_dl))
    scaler    = GradScaler("cuda")
    best_r1, no_improve, best_test = 0.0, 0, 0.0

    for epoch in range(args.epochs):
        model.train(); pooler.train()
        total_loss, steps = 0.0, 0

        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs}", dynamic_ncols=True)
        for fa, fb, mods, cats in pbar:
            fa = fa.to(device); fb = fb.to(device)
            text_tok, text_mask = encode_text(blip_model, mods, device)
            with autocast("cuda"):
                gallery_emb = pooler(fb)                          # (B,256) grad 흐름
                eo = [i for i, c in enumerate(cats) if c in ('event_order','direction')]
                q  = model.encode_query(fa, text_tok, text_mask)
                scale = model.logit_scale.exp().clamp(max=100)
                if eo:
                    neg_emb = pooler(fb[eo].flip(1))              # (K,256) reorder된 target
                    gal = torch.cat([gallery_emb, neg_emb], dim=0)  # (B+K,256)
                else:
                    gal = gallery_emb
                logits = scale * q @ gal.T                        # (B,B+K)
                loss   = info_nce(logits)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update(); scheduler.step()

            total_loss += loss.item(); steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        if os.environ.get("SKIP_EVAL") == "1":      # ★ eval 생략, latest.pt(=마지막 epoch)만 저장
            torch.save({"epoch": epoch+1, "model": model.state_dict(), "pooler": pooler.state_dict()},
                       save_dir / "latest.pt")
            log.info(f"Epoch {epoch+1} | Loss {total_loss/max(steps,1):.4f} | eval skipped, latest.pt saved")
            continue
        m  = evaluate(model, pooler, blip_model, val_ds, val_dl, device, with_eo_neg=False)
        mh = evaluate(model, pooler, blip_model, val_ds, val_dl, device, with_eo_neg=True)
        mt  = evaluate(model, pooler, blip_model, test_ds, test_dl, device, with_eo_neg=False)
        mth = evaluate(model, pooler, blip_model, test_ds, test_dl, device, with_eo_neg=True)
        log.info(f"Epoch {epoch+1} | Loss {total_loss/max(steps,1):.4f} "
                 f"| VAL {m['overall']:.2f} eo {m.get('event_order',-1):.2f}(neg {mh.get('event_order',-1):.2f}) "
                 f"| TEST {mt['overall']:.2f} eo {mt.get('event_order',-1):.2f}(neg {mth.get('event_order',-1):.2f}) "
                 f"obj {mt.get('object',-1):.1f} scn {mt.get('scene',-1):.1f} dir {mt.get('direction',-1):.1f} "
                 f"spat {mt.get('spatial_relation',-1):.1f} fga {mt.get('finegrained_action',-1):.1f}")

        ckpt_out = {"epoch": epoch+1, "model": model.state_dict(), "pooler": pooler.state_dict(),
                    "val": m, "val_neg": mh, "test": mt, "test_neg": mth, **m}
        torch.save(ckpt_out, save_dir / "latest.pt")
        if m["overall"] > best_r1:
            best_r1 = m["overall"]; no_improve = 0
            torch.save(ckpt_out, save_dir / "best.pt")
            log.info(f"  ★ New best VAL R@1: {best_r1:.2f} (TEST {mt['overall']:.2f})")
        else:
            no_improve += 1
        if mt["overall"] > best_test:
            best_test = mt["overall"]
            torch.save(ckpt_out, save_dir / "best_test.pt")
            log.info(f"  ☆ New best TEST R@1: {best_test:.2f}")
        if no_improve >= args.patience:
            log.info(f"Early stopping at epoch {epoch+1}"); break

    log.info(f"Done. Best VAL R@1: {best_r1:.2f} | Best TEST R@1: {best_test:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-txt",    default="/home/sir/MyIdea_blip/annotations/train.txt")
    parser.add_argument("--val-txt",      default="/home/sir/MyIdea_blip/annotations/val.txt")
    parser.add_argument("--test-txt",     default="/home/sir/MyIdea_blip/annotations/test.txt")
    parser.add_argument("--gpu",          type=int,   default=0)
    parser.add_argument("--batch-size",   type=int,   default=1024)
    parser.add_argument("--epochs",       type=int,   default=50)
    parser.add_argument("--patience",     type=int,   default=7)
    parser.add_argument("--lr",           type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-heads",    type=int,   default=8)
    parser.add_argument("--num-layers",   type=int,   default=2)
    parser.add_argument("--dropout",      type=float, default=0.1)
    parser.add_argument("--num-workers",  type=int,   default=8)
    parser.add_argument("--save-dir",     default="/home/sir/MyIdea_blip/outputs/blip_meanpool_eohardneg")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
