"""
BLIP Spatial Cross-Attention (text→Q) — FineCVR dataset version

Query:   BLIP text tokens (77, 256)  ← Q
         BLIP CLS tokens  (8, 256)   ← K/V
         → 2× SelfCrossAttnBlock(256) → masked mean pool → (256,)

Gallery: BLIP CLS tokens (8, 256) → CoarsePooler → normalize → (256,)

Run:
  CUDA_VISIBLE_DEVICES=1 python train_blip_spatial_crossattn_finecvr.py --gpu 0 --batch-size 1024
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

import os
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
sys.path.insert(1, '/home/sir/LanguageBind')

LB768 = '/home/sir/Dataset/LanguageBind_image_768'   # per-frame (8,768) = CLS @ image_projᵀ (pretrained)
FEAT_DIM = 768


def feature_exists(src: str):
    return os.path.exists(os.path.join(LB768, f'{src}.npy'))


def load_feature(src: str):
    p = os.path.join(LB768, f'{src}.npy')
    if not os.path.exists(p):
        return None
    t = torch.from_numpy(np.load(p).astype(np.float32))   # (8,768)
    if t.shape[0] != NUM_FRAMES:
        idx = torch.linspace(0, t.shape[0] - 1, NUM_FRAMES).long()
        t = t[idx]
    return t        # ★ no-norm 전용 (native CLIP norm~22 유지 → temporal_pe와 균형)

blip_load_feature = load_feature


def load_lb_text(device):
    """LanguageBind text encoder (frozen, live). -> dict(tk, txt, proj)"""
    from languagebind import LanguageBind
    from languagebind.video.tokenization_video import LanguageBindVideoTokenizer
    CACHE = '/home/sir/LanguageBind/cache_dir'
    m = LanguageBind(clip_type={'image': 'LanguageBind_Image'}, cache_dir=CACHE).to(device).eval()
    tk = LanguageBindVideoTokenizer.from_pretrained('LanguageBind/LanguageBind_Video_FT', cache_dir=CACHE)
    for p in m.parameters():
        p.requires_grad_(False)
    return {'tk': tk, 'txt': m.modality_encoder['language'], 'proj': m.modality_proj['language']}


def encode_text(lb, modifications, device):
    enc = lb['tk'](modifications, padding='max_length', truncation=True,
                   max_length=77, return_tensors="pt").to(device)
    with torch.no_grad():
        out = lb['txt'](input_ids=enc.input_ids, attention_mask=enc.attention_mask)
        text_tok = F.normalize(lb['proj'](out.last_hidden_state.float()), dim=-1)   # (B,77,768) per-token
    return text_tok, enc.attention_mask.bool()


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
    # ★ seqTransf gallery (CLIP4Clip): temporal_pe + N층 TransformerEncoder(norm_first) + residual + mean-pool
    def __init__(self, dim=256, num_heads=8, dropout=0.1, num_frames=8, num_layers=4):
        super().__init__()
        self.temporal_pe = nn.Embedding(num_frames, dim)
        layer = nn.TransformerEncoderLayer(dim, num_heads, dim*4, dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.norm = nn.LayerNorm(dim)

    def encode_seq(self, cls_tokens):                          # (B,T,D) → contextualized (B,T,D), mean 전
        B, T, _ = cls_tokens.shape
        x = cls_tokens + self.temporal_pe(torch.arange(T, device=cls_tokens.device)).unsqueeze(0)
        return self.norm(self.transformer(x) + cls_tokens)     # residual (CLIP4Clip)

    def forward(self, cls_tokens):                             # gallery: contextualize + mean-pool
        return F.normalize(self.encode_seq(cls_tokens).mean(dim=1), dim=-1)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

DIM        = 768
NUM_FRAMES = 8


def info_nce(logits):
    labels = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


class SelfCrossAttnBlock(nn.Module):
    def __init__(self, dim, num_heads, dropout):
        super().__init__()
        self.norm_sa    = nn.LayerNorm(dim)
        self.self_attn  = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_q     = nn.LayerNorm(dim)
        self.norm_kv    = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff    = nn.LayerNorm(dim)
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
    def __init__(self, dim=256, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers      = nn.ModuleList([
            SelfCrossAttnBlock(dim, num_heads, dropout) for _ in range(num_layers)
        ])
        self.out_proj    = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(100.0))

    def encode_query(self, blip_frames, text_tokens, text_mask):
        q = text_tokens
        for layer in self.layers:
            q = layer(q, blip_frames)
        mask_f = text_mask.float().unsqueeze(-1)
        out = (q * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)
        return F.normalize(self.out_proj(out), dim=-1)

    def forward(self, blip_frames_a, text_tokens, text_mask, gallery_emb):
        q = self.encode_query(blip_frames_a, text_tokens, text_mask)
        scale = self.logit_scale.exp().clamp(max=100)
        return scale * q @ gallery_emb.T


# ── Dataset (FineCVR format) ───────────────────────────────────────────────────
# Format: idx\tsrc_a\tsrc_b\tmodification\tsource\tcategory_id  (no header)

class PairDataset(Dataset):
    def __init__(self, txt_path):
        self.samples = []
        total, missing = 0, 0
        with open(txt_path) as f:
            for line in f:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 4:
                    continue
                total += 1
                sa, sb, mod = parts[1], parts[2], parts[3]
                if not feature_exists(sa) or not feature_exists(sb):
                    missing += 1
                    continue
                self.samples.append((sa, sb, mod))
        log.info(f"Dataset: {len(self.samples):,} / {total:,} (missing={missing:,}) from {txt_path}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        sa, sb, mod = self.samples[i]
        return blip_load_feature(sa), blip_load_feature(sb), mod


def collate_fn(batch):
    fa, fb, mods = zip(*batch)
    return torch.stack(fa), torch.stack(fb), list(mods)


class PairDatasetWithKeys(PairDataset):
    def __getitem__(self, i):
        sa, sb, mod = self.samples[i]
        return blip_load_feature(sa), blip_load_feature(sb), mod, sa, sb


def collate_with_keys(batch):
    fa, fb, mods, sa, sb = zip(*batch)
    return torch.stack(fa), torch.stack(fb), list(mods), list(sa), list(sb)


# ── Eval ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, pooler, lb, dataset, loader, device):
    model.eval(); pooler.eval()

    all_keys, seen = [], set()
    for sa, sb, _ in dataset.samples:
        for k in [sa, sb]:
            if k not in seen:
                seen.add(k); all_keys.append(k)
    key_to_idx = {k: i for i, k in enumerate(all_keys)}

    gallery = []
    for key in tqdm(all_keys, desc="Gallery", leave=False):
        f = blip_load_feature(key)
        if f is None:
            gallery.append(torch.zeros(1, DIM)); continue
        g = pooler(f.unsqueeze(0).to(device))
        gallery.append(g.float().cpu())
    gallery_mat = torch.cat(gallery)

    all_query, gt_idxs, ref_idxs = [], [], []
    for fa, fb, mods, sa_list, sb_list in tqdm(loader, desc="Queries", leave=False):
        fa = fa.to(device)
        text_tok, text_mask = encode_text(lb, mods, device)
        with autocast("cuda"):
            q = model.encode_query(pooler.encode_seq(fa), text_tok, text_mask)   # ★ 대칭: query ref도 seqTransf 통과
        all_query.append(q.float().cpu())
        gt_idxs.extend([key_to_idx[k] for k in sb_list])
        ref_idxs.extend([key_to_idx[k] for k in sa_list])

    q_mat = torch.cat(all_query)
    sim   = (q_mat @ gallery_mat.T).numpy()
    ranks = []
    for i in range(len(sim)):
        s = sim[i].copy(); s[ref_idxs[i]] = -1e9
        ranks.append(int(np.argsort(s)[::-1].tolist().index(gt_idxs[i])) + 1)

    def r_at_k(k): return 100. * sum(r <= k for r in ranks) / len(ranks)
    model.train()
    return {"R@1": r_at_k(1), "R@5": r_at_k(5), "R@10": r_at_k(10), "R@50": r_at_k(50)}


# ── Train ──────────────────────────────────────────────────────────────────────

def train(args):
    device   = torch.device(f"cuda:{args.gpu}")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    fh = logging.FileHandler(save_dir / "train.log")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    lb = load_lb_text(device)
    log.info("LanguageBind text encoder loaded (frozen)")

    pooler = CoarsePooler(dim=FEAT_DIM, num_heads=8, dropout=0.1,
                          num_frames=NUM_FRAMES).to(device)
    log.info("CoarsePooler initialized from scratch")

    model = QueryCrossAttn(
        dim=DIM, num_heads=args.num_heads,
        num_layers=args.num_layers, dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"QueryCrossAttn params: {n_params:,}")

    train_ds = PairDataset(args.train_txt)
    val_ds   = PairDatasetWithKeys(args.val_txt)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, collate_fn=collate_fn, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, collate_fn=collate_with_keys)
    log.info(f"Train: {len(train_ds):,} | Val: {len(val_ds):,}")

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(pooler.parameters()),
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_dl))
    scaler    = GradScaler("cuda")
    best_r1, no_improve = 0.0, 0

    for epoch in range(args.epochs):
        model.train(); pooler.train()
        total_loss, steps = 0.0, 0

        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs}", dynamic_ncols=True)
        for fa, fb, mods in pbar:
            fa = fa.to(device)
            text_tok, text_mask = encode_text(lb, mods, device)
            with autocast("cuda"):
                gallery_emb = pooler(fb.to(device))           # target: seqTransf + mean
                logits = model(pooler.encode_seq(fa), text_tok, text_mask, gallery_emb)   # ★ 대칭: query ref도 동일 seqTransf 통과
                loss   = info_nce(logits)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update(); scheduler.step()

            total_loss += loss.item(); steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        metrics = evaluate(model, pooler, lb, val_ds, val_dl, device)
        log.info(f"Epoch {epoch+1} | Loss {total_loss/max(steps,1):.4f} "
                 f"| R@1 {metrics['R@1']:.2f} | R@5 {metrics['R@5']:.2f} "
                 f"| R@10 {metrics['R@10']:.2f} | R@50 {metrics['R@50']:.2f}")

        ckpt_out = {"epoch": epoch+1, "model": model.state_dict(), "pooler": pooler.state_dict(), **metrics}
        torch.save(ckpt_out, save_dir / "latest.pt")
        if metrics["R@1"] > best_r1:
            best_r1 = metrics["R@1"]; no_improve = 0
            torch.save(ckpt_out, save_dir / "best.pt")
            log.info(f"  ★ New best R@1: {best_r1:.2f}")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                log.info(f"Early stopping at epoch {epoch+1}"); break

    log.info(f"Done. Best R@1: {best_r1:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-txt",    default="/home/sir/Dataset/annotations/train.txt")
    parser.add_argument("--val-txt",      default="/home/sir/Dataset/annotations/test.txt")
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
    parser.add_argument("--save-dir",     default="/home/sir/MyIdea_blip/outputs/blip_spatial_crossattn_finecvr")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
