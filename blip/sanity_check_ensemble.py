"""
Sanity check: ensemble 코드에서 BLIP-only / LB-only / ensemble 각각 계산해서
개별 eval 결과와 일치하는지 확인.
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
sys.path.insert(1, '/home/sir2000/FDCA/FDCA_BLIP')
sys.path.insert(0, '/home/sir2000/MyIdea_tmp')

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast
from tqdm import tqdm

from utils import load_blip_model, FEAT_DIM, CoarseCombiner, CoarsePooler
from train_blip_cls_crossattn import encode_text, load_feature as blip_load_feature
from train_delta_tok_no_residual import (
    TextQueryCrossAttn, load_lb_weights, load_cls, load_global, load_txt, project_vis
)

BLIP_CKPT = "/home/sir2000/MyIdea_blip/outputs/blip_cls_crossattn_v1/best.pt"
LB_CKPT   = "/home/sir2000/MyIdea_tmp/outputs/delta_tok_no_residual/best.pt"
TEST_TXT  = "/home/sir2000/MyIdea/annotations/test.txt"
GPU = 0; BATCH = 128; NUM_FRAMES = 8

device = torch.device(f"cuda:{GPU}")

blip_model = load_blip_model(device)
blip_combiner = CoarseCombiner(dim=FEAT_DIM, num_heads=8, num_layers=1, dropout=0.1, num_frames=NUM_FRAMES).to(device)
blip_pooler   = CoarsePooler(dim=FEAT_DIM, num_heads=8, dropout=0.1, num_frames=NUM_FRAMES).to(device)
ckpt = torch.load(BLIP_CKPT, map_location='cpu', weights_only=False)
blip_combiner.load_state_dict(ckpt['combiner'])
blip_pooler.load_state_dict(ckpt['pooler'])
blip_combiner.eval(); blip_pooler.eval()

load_lb_weights(device)
lb_model = TextQueryCrossAttn(dim=768, num_heads=8, num_layers=2, dropout=0.1).to(device)
lb_ckpt  = torch.load(LB_CKPT, map_location='cpu', weights_only=False)
lb_model.load_state_dict(lb_ckpt['combiner'])
lb_model.eval()

samples = []
with open(TEST_TXT) as f:
    next(f)
    for line in f:
        p = line.rstrip('\n').split('\t')
        if len(p) < 6: continue
        cat, sa, sb, mod = p[1], p[3], p[4], p[5]
        ba = blip_load_feature(sa); bb = blip_load_feature(sb)
        la = load_cls(sa); ga = load_global(sa)
        lb = load_cls(sb); gb = load_global(sb)
        tt = load_txt(mod)
        if any(x is None for x in [ba, bb, la, ga, lb, gb, tt]):
            continue
        samples.append({'cat': cat, 'sa': sa, 'sb': sb, 'mod': mod})

print(f"Samples: {len(samples):,}")

all_keys, seen = [], set()
for s in samples:
    for k in [s['sa'], s['sb']]:
        if k not in seen:
            seen.add(k); all_keys.append(k)
key_to_idx = {k: i for i, k in enumerate(all_keys)}

# gallery
blip_glist, lb_glist = [], []
for key in tqdm(all_keys, desc="Gallery"):
    feat = blip_load_feature(key)
    with torch.no_grad(), autocast("cuda"):
        emb = blip_pooler(feat.unsqueeze(0).to(device))
    blip_glist.append(emb.float().cpu())
    g = load_global(key)
    lb_glist.append(F.normalize(g.unsqueeze(0), dim=-1))

blip_gmat = torch.cat(blip_glist)           # (N, 256) — already L2-normed by pooler
lb_gmat   = torch.cat(lb_glist)             # (N, 768) — L2-normed
ens_gmat  = F.normalize(torch.cat([blip_gmat, lb_gmat], dim=-1), dim=-1)

# queries
blip_qlist, lb_qlist = [], []
gt_idxs, ref_idxs = [], []

for i in tqdm(range(0, len(samples), BATCH), desc="Queries"):
    batch_s = samples[i:i+BATCH]
    feats_a = torch.stack([blip_load_feature(s['sa']) for s in batch_s]).to(device)
    mods    = [s['mod'] for s in batch_s]
    with torch.no_grad(), autocast("cuda"):
        text_tok, text_mask = encode_text(blip_model, mods, device)
        blip_q = blip_combiner(feats_a, text_tok, text_mask)

    cls_a  = torch.stack([load_cls(s['sa']) for s in batch_s]).to(device, dtype=torch.float16)
    glob_a = torch.stack([load_global(s['sa']) for s in batch_s]).to(device)
    tt     = torch.stack([load_txt(s['mod']) for s in batch_s]).to(device)
    mask   = tt.norm(dim=-1) >= 0.1
    with torch.no_grad(), autocast("cuda"):
        lb_q = lb_model.encode_query(glob_a, project_vis(cls_a).float(), tt, mask)

    blip_qlist.append(blip_q.float().cpu())
    lb_qlist.append(lb_q.float().cpu())
    gt_idxs.extend([key_to_idx[s['sb']] for s in batch_s])
    ref_idxs.extend([key_to_idx[s['sa']] for s in batch_s])

blip_qmat = torch.cat(blip_qlist)   # (Q, 256) L2-normed
lb_qmat   = torch.cat(lb_qlist)     # (Q, 768) L2-normed
ens_qmat  = F.normalize(torch.cat([blip_qmat, lb_qmat], dim=-1), dim=-1)

def compute_ranks(q_mat, g_mat):
    sims = (q_mat @ g_mat.T).numpy()
    ranks = []
    for i in range(len(sims)):
        s = sims[i].copy(); s[ref_idxs[i]] = -1e9
        ranks.append(int(np.argsort(s)[::-1].tolist().index(gt_idxs[i])) + 1)
    return np.array(ranks)

def r_at_k(r, k): return 100.0 * (r <= k).mean()

print("\n=== Sanity check ===")
for name, qm, gm in [
    ("BLIP-only",  blip_qmat, blip_gmat),
    ("LB-only",    lb_qmat,   lb_gmat),
    ("Ensemble",   ens_qmat,  ens_gmat),
]:
    ranks = compute_ranks(qm, gm)
    print(f"{name:<12}  R@1={r_at_k(ranks,1):.2f}  R@5={r_at_k(ranks,5):.2f}  R@10={r_at_k(ranks,10):.2f}  R@50={r_at_k(ranks,50):.2f}")
