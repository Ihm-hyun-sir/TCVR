"""
BLIP1(CLS) + CLIP4Clip seqTransf temporal baseline  (TCVR + event_order hardneg)

"temporal layer를 제대로 얹으면 되지 않나?"에 대한 강한 baseline.
- temporal aggregator = CLIP4Clip seqTransf (temporal_PE + N층 TransformerEncoder + residual + mean-pool), ref/target 공유
- query 합성 = blip_spatial과 동일한 text(Q)×frames(K/V) cross-attn (controlled: aggregator만 교체)
- event_order neg = flip(target 프레임), gallery append (design A). val 선택 / test 보고 / per-category.

Run:
  CUDA_VISIBLE_DEVICES=N python train_blip_seq_tcvr.py --gpu 0 --batch-size 1024 --seq-layers 4
"""
import argparse, json, logging, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
sys.path.insert(1, '/home/sir/FDCA/FDCA_BLIP')
from utils import blip1_raw_load, load_blip_model, FEAT_DIM

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
DIM, NUM_FRAMES = 256, 8


def load_feature(src):
    arr = blip1_raw_load(src)   # raw(비정규화) 전용
    if arr is None: return None
    t = torch.from_numpy(arr.astype(np.float32))
    if t.shape[0] != NUM_FRAMES:
        idx = torch.linspace(0, t.shape[0]-1, NUM_FRAMES).long(); t = t[idx]
    return t
blip_load_feature = load_feature

def encode_text(blip_model, mods, device):
    tok = blip_model.tokenizer(mods, padding='max_length', truncation=True, max_length=77, return_tensors="pt").to(device)
    ids = tok.input_ids.clone(); ids[:, 0] = blip_model.tokenizer.enc_token_id
    with torch.no_grad():
        out = blip_model.text_encoder(ids, attention_mask=tok.attention_mask, return_dict=True, mode='text')
    return F.normalize(blip_model.text_proj(out.last_hidden_state), dim=-1), tok.attention_mask.bool()


# ── CLIP4Clip seqTransf: temporal aggregator ──────────────────────────────────
class SeqTransf(nn.Module):
    def __init__(self, dim=DIM, num_layers=4, num_heads=8, dropout=0.1, num_frames=NUM_FRAMES):
        super().__init__()
        self.temporal_pe = nn.Embedding(num_frames, dim)
        layer = nn.TransformerEncoderLayer(dim, num_heads, dim*4, dropout, activation='gelu', batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)
        self.norm = nn.LayerNorm(dim)
    def encode_seq(self, frames):                      # (B,T,dim) → contextualized (B,T,dim)
        B, T, _ = frames.shape
        x = frames + self.temporal_pe(torch.arange(T, device=frames.device)).unsqueeze(0)
        x = self.transformer(x)
        return self.norm(x + frames)                   # residual (CLIP4Clip)
    def pool(self, frames):                            # → video embedding (B,dim)
        return F.normalize(self.encode_seq(frames).mean(dim=1), dim=-1)


# ── query combiner (blip_spatial과 동일) ──────────────────────────────────────
class SelfCrossAttnBlock(nn.Module):
    def __init__(self, dim, num_heads, dropout):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim); self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(dim); self.norm_kv = nn.LayerNorm(dim); self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim); self.ffn = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*4, dim), nn.Dropout(dropout))
    def forward(self, q, kv, kv_mask=None):
        q2,_ = self.self_attn(self.norm_sa(q), self.norm_sa(q), self.norm_sa(q)); q = q+q2
        q2,_ = self.cross_attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv),
                               key_padding_mask=kv_mask); q = q+q2   # kv_mask: True=ignore(pad)
        return q + self.ffn(self.norm_ff(q))

class QueryCombiner(nn.Module):
    """★ video-as-query: seqTransf된 frames(Q,8) × edit-text(K/V) → frame평균 → (D,)
       seqTransf(순서)는 호출부에서 ref/target 공유 seqtr로 '먼저' 적용됨 (원본과 동일 순서)."""
    def __init__(self, dim=DIM, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([SelfCrossAttnBlock(dim, num_heads, dropout) for _ in range(num_layers)])
        self.out_proj = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(100.0))
    def encode_query(self, blip_frames, text_tokens, text_mask):
        # blip_frames = 이미 seqTransf된 ref frames (B,8,D) — 순서 정보 baked in
        q = blip_frames                              # ★ (seqTransf'd) frames as Query
        kvm = ~text_mask.bool()                      # (B, 77) True=pad → ignore
        for l in self.layers: q = l(q, text_tokens, kvm)   # frames attend edit-text
        out = q.mean(1)                              # frame 평균 (순서는 seqtr가 이미 반영)
        return F.normalize(self.out_proj(out), dim=-1)

def info_nce(logits):
    n = logits.size(0); lb = torch.arange(n, device=logits.device)
    return (F.cross_entropy(logits, lb) + F.cross_entropy(logits[:, :n].T, lb)) / 2


# ── dataset (category 포함) ──
NEG = "/home/sir/MyIdea_blip/annotations"
class DS(Dataset):
    def __init__(self, txt):
        self.samples = []
        with open(txt) as f:
            next(f)
            for line in f:
                p = line.rstrip('\n').split('\t')
                if len(p) < 6: continue
                cat, sa, sb, mod = p[1], p[3], p[4], p[5]
                if blip_load_feature(sa) is not None and blip_load_feature(sb) is not None:
                    self.samples.append((cat, sa, sb, mod))
        log.info(f"Dataset: {len(self.samples):,} from {txt}")
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        cat, sa, sb, mod = self.samples[i]
        return blip_load_feature(sa), blip_load_feature(sb), mod, cat, sa, sb
def coll(b):
    fa, fb, mod, cat, sa, sb = zip(*b)
    return torch.stack(fa), torch.stack(fb), list(mod), list(cat), list(sa), list(sb)


@torch.no_grad()
def evaluate(seqtr, model, blip, ds, dl, dev, with_eo_neg=False):
    seqtr.eval(); model.eval()
    keys, seen = [], set()
    for cat, sa, sb, _ in ds.samples:
        for k in (sa, sb):
            if k not in seen: seen.add(k); keys.append(k)
    k2i = {k: i for i, k in enumerate(keys)}
    G = []
    for k in tqdm(keys, desc="Gal", leave=False):
        f = blip_load_feature(k)
        G.append(seqtr.pool(f.unsqueeze(0).to(dev)).float().cpu() if f is not None else torch.zeros(1, DIM))
    G = torch.cat(G)
    if with_eo_neg:
        sset, negs = set(), []
        for cat, sa, sb, _ in ds.samples:
            if cat in ('event_order','direction') and sb not in sset:
                sset.add(sb); f = blip_load_feature(sb)
                if f is None: continue
                negs.append(seqtr.pool(f.flip(0).unsqueeze(0).to(dev)).float().cpu())
        if negs: G = torch.cat([G, torch.cat(negs)], 0)
    Q, gt, rf, cats = [], [], [], []
    for fa, fb, mod, cat, sa, sb in tqdm(dl, desc="Q", leave=False):
        cf = seqtr.encode_seq(fa.to(dev)); tt, tm = encode_text(blip, list(mod), dev)
        with autocast("cuda"): q = model.encode_query(cf, tt, tm)   # ★ seqTransf'd frames as Query
        Q.append(q.float().cpu()); gt += [k2i[k] for k in sb]; rf += [k2i[k] for k in sa]; cats += list(cat)
    sim = (torch.cat(Q) @ G.T).numpy(); gt = np.array(gt); rf = np.array(rf); cats = np.array(cats)
    sim[np.arange(len(sim)), rf] = -1e9; r = (np.argsort(-sim, 1) == gt[:, None]).argmax(1) + 1
    seqtr.train(); model.train()
    out = {"overall": 100*(r <= 1).mean()}
    for c in sorted(set(cats.tolist())): out[c] = 100*(r[cats == c] <= 1).mean()
    return out


def train(a):
    dev = torch.device(f"cuda:{a.gpu}"); save = Path(a.save_dir); save.mkdir(parents=True, exist_ok=True)
    (save/"config.json").write_text(json.dumps(vars(a), indent=2))
    logging.getLogger().addHandler(logging.FileHandler(save/"train.log"))
    blip = load_blip_model(dev); blip.eval()
    for p in blip.parameters(): p.requires_grad_(False)
    seqtr = SeqTransf(dim=FEAT_DIM, num_layers=a.seq_layers, num_frames=NUM_FRAMES).to(dev)
    model = QueryCombiner(dim=DIM, num_heads=a.num_heads, num_layers=a.num_layers, dropout=a.dropout).to(dev)
    log.info(f"seqTransf({a.seq_layers}층) params {sum(p.numel() for p in seqtr.parameters()):,} | combiner {sum(p.numel() for p in model.parameters()):,}")
    tr = DS(a.train_txt); va = DS(a.val_txt); te = DS(a.test_txt)
    tdl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers, collate_fn=coll, drop_last=True)
    vdl = DataLoader(va, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, collate_fn=coll)
    teld = DataLoader(te, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, collate_fn=coll)
    opt = torch.optim.AdamW(list(seqtr.parameters())+list(model.parameters()), lr=a.lr, weight_decay=a.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs*len(tdl)); scaler = GradScaler("cuda")
    best, bad, best_test = 0.0, 0, 0.0
    for ep in range(a.epochs):
        seqtr.train(); model.train(); tot = n = 0
        for fa, fb, mod, cat, sa, sb in tqdm(tdl, desc=f"Ep{ep+1}", dynamic_ncols=True):
            fa = fa.to(dev); fb = fb.to(dev); tt, tm = encode_text(blip, mod, dev)
            eo = [i for i, c in enumerate(cat) if c in ('event_order','direction')]
            with autocast("cuda"):
                gal = seqtr.pool(fb)
                if eo: gal = torch.cat([gal, seqtr.pool(fb[eo].flip(1))], 0)
                q = model.encode_query(seqtr.encode_seq(fa), tt, tm)   # ★ seqTransf 먼저(공유) → frames=Q
                logits = model.logit_scale.exp().clamp(max=100) * q @ gal.T
                loss = info_nce(logits)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item(); n += 1
        mv = evaluate(seqtr, model, blip, va, vdl, dev, False); mvh = evaluate(seqtr, model, blip, va, vdl, dev, True)
        mt = evaluate(seqtr, model, blip, te, teld, dev, False); mth = evaluate(seqtr, model, blip, te, teld, dev, True)
        log.info(f"Ep{ep+1} loss {tot/max(n,1):.4f} | VAL {mv['overall']:.2f} eo {mv.get('event_order',-1):.2f}(neg {mvh.get('event_order',-1):.2f}) | TEST {mt['overall']:.2f} eo {mt.get('event_order',-1):.2f}(neg {mth.get('event_order',-1):.2f}) obj {mt.get('object',-1):.1f} scn {mt.get('scene',-1):.1f} dir {mt.get('direction',-1):.1f} spat {mt.get('spatial_relation',-1):.1f}")
        ck = {"epoch": ep+1, "seqtr": seqtr.state_dict(), "model": model.state_dict(), "val": mv, "test": mt, "test_neg": mth}
        torch.save(ck, save/"latest.pt")
        if mv["overall"] > best:
            best = mv["overall"]; bad = 0; torch.save(ck, save/"best.pt")
            log.info(f"  ★ val-best {best:.2f} → TEST {mt['overall']:.2f} (eo {mt.get('event_order',-1):.2f}->neg {mth.get('event_order',-1):.2f})")
        else:
            bad += 1
        if mt["overall"] > best_test:
            best_test = mt["overall"]; torch.save(ck, save/"best_test.pt")
            log.info(f"  ☆ test-best {best_test:.2f}")
            if bad >= a.patience: log.info(f"early stop ep{ep+1}"); break
    log.info(f"Done. val-best {best:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-txt", default=f"{NEG}/train.txt"); ap.add_argument("--val-txt", default=f"{NEG}/val.txt"); ap.add_argument("--test-txt", default=f"{NEG}/test.txt")
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seq-layers", type=int, default=4); ap.add_argument("--num-heads", type=int, default=8); ap.add_argument("--num-layers", type=int, default=2); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--save-dir", default="/home/sir/MyIdea_blip/outputs/blip_seqtransf")
    a = ap.parse_args(); train(a)
if __name__ == "__main__": main()
