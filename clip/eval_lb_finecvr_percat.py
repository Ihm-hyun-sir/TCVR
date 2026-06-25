"""LB(CLIP image8/768) FineCVR mean vs seq — category(col6)별 R@1/R@10.
category: 0=scene 1=object 2=attribute 3=action_add 4=action_change.
실행: /home/sir/.conda/envs/LB/bin/python eval_lb_finecvr_percat.py
"""
import sys, importlib, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/sir/MyIdea_LB')
from torch.utils.data import DataLoader
from torch.amp import autocast
from tqdm import tqdm

TEST = "/home/sir/Dataset/annotations/test.txt"
CATNAME = {"0.0": "scene", "1.0": "object", "2.0": "attribute",
           "3.0": "action_add", "4.0": "action_change"}
dev = torch.device("cuda:0")

VARIANTS = [
    ("mean", "train_clip_mean_finecvr", "/home/sir/MyIdea_LB/outputs/lb_meanpool_finecvr_25ep/best.pt"),
    ("seq",  "train_clip_seq_finecvr", "/home/sir/MyIdea_LB/outputs/lb_seqtransf_finecvr_25ep/best.pt"),
]


def read_rows():
    rows = []
    for ln in open(TEST):
        p = ln.rstrip("\n").split("\t")
        if len(p) < 6:
            continue
        rows.append((p[1], p[2], p[3], p[5]))   # sa, sb, mod, cat
    return rows


@torch.no_grad()
def run(tag, modname, ckpt):
    M = importlib.import_module(modname)
    lb = M.load_lb_text(dev)
    pooler = M.CoarsePooler(dim=M.FEAT_DIM, num_heads=8, dropout=0.1, num_frames=M.NUM_FRAMES).to(dev).eval()
    model = M.QueryCrossAttn(dim=M.DIM, num_heads=8, num_layers=2, dropout=0.1).to(dev).eval()
    sd = torch.load(ckpt, map_location=dev)
    model.load_state_dict(sd["model"]); pooler.load_state_dict(sd["pooler"])
    is_seq = hasattr(pooler, "encode_seq")

    rows = [(sa, sb, mod, cat) for sa, sb, mod, cat in read_rows()
            if M.feature_exists(sa) and M.feature_exists(sb)]
    # gallery
    keys, seen = [], set()
    for sa, sb, _, _ in rows:
        for k in (sa, sb):
            if k not in seen: seen.add(k); keys.append(k)
    k2i = {k: i for i, k in enumerate(keys)}
    gallery = []
    for k in tqdm(keys, desc=f"{tag}-gal", leave=False):
        f = M.blip_load_feature(k)
        gallery.append(pooler(f.unsqueeze(0).to(dev)).float().cpu())
    G = torch.cat(gallery)
    # queries
    ranks, cats = [], []
    B = 256
    for i in tqdm(range(0, len(rows), B), desc=f"{tag}-q", leave=False):
        chunk = rows[i:i+B]
        fa = torch.stack([M.blip_load_feature(r[0]) for r in chunk]).to(dev)
        tt, tm = M.encode_text(lb, [r[2] for r in chunk], dev)
        qin = pooler.encode_seq(fa) if is_seq else fa
        with autocast("cuda"):
            q = model.encode_query(qin, tt, tm).float().cpu()
        sim = (q @ G.T).numpy()
        for j, r in enumerate(chunk):
            s = sim[j].copy(); s[k2i[r[0]]] = -1e9
            ranks.append(int(np.argsort(s)[::-1].tolist().index(k2i[r[1]])) + 1)
            cats.append(r[3])
    ranks = np.array(ranks); cats = np.array(cats)
    def r_at(m, k): return 100. * (ranks[m] <= k).mean() if m.any() else -1
    out = {}
    allm = np.ones(len(ranks), bool)
    out["ALL"] = (r_at(allm, 1), r_at(allm, 10), int(allm.sum()))
    for c in ["0.0", "1.0", "2.0", "3.0", "4.0"]:
        m = cats == c
        out[CATNAME[c]] = (r_at(m, 1), r_at(m, 10), int(m.sum()))
    return out


results = {}
for tag, mod, ckpt in VARIANTS:
    print(f"\n>>> {tag} 평가 중...", flush=True)
    results[tag] = run(tag, mod, ckpt)

cats = ["ALL", "scene", "object", "attribute", "action_add", "action_change"]
print(f"\n{'category':16s} {'N':>6} | {'mean R@1':>9} {'seq R@1':>9} | {'mean R@10':>10} {'seq R@10':>9}")
for c in cats:
    m1, m10, n = results["mean"][c]
    s1, s10, _ = results["seq"][c]
    print(f"{c:16s} {n:6d} | {m1:9.2f} {s1:9.2f} | {m10:10.2f} {s10:9.2f}")
