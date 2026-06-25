"""TCVR BLIP raw: mean / seq / z-sum(mean,seq) per-category R@k, HARD-NEG, val-best→test. blip env."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/sir/MyIdea_blip')
import train_blip_mean_tcvr as MB
import train_blip_seq_tcvr as MS
dev = torch.device("cuda:0")
blip = MB.load_blip_model(dev); blip.eval()
b_pool = MB.CoarsePooler(dim=MB.FEAT_DIM, num_heads=8, dropout=0.1, num_frames=MB.NUM_FRAMES).to(dev).eval()
b_model = MB.QueryCrossAttn(dim=MB.DIM, num_heads=8, num_layers=2, dropout=0.1).to(dev).eval()
ck = torch.load("/home/sir/MyIdea_blip/outputs/blip_meanpool_tcvr_raw/best.pt", map_location=dev)
b_model.load_state_dict(ck["model"]); b_pool.load_state_dict(ck["pooler"])
s_seq = MS.SeqTransf(dim=MS.FEAT_DIM, num_layers=4, num_frames=MS.NUM_FRAMES).to(dev).eval()
s_model = MS.QueryCombiner(dim=MS.DIM, num_heads=8, num_layers=2, dropout=0.1).to(dev).eval()
sck = torch.load("/home/sir/MyIdea_blip/outputs/blip_seqtransf_tcvr_raw/best.pt", map_location=dev)
s_seq.load_state_dict(sck["seqtr"]); s_model.load_state_dict(sck["model"])

def bf(s): return MB.blip_load_feature(s)
rows = []
with open("/home/sir/MyIdea_blip/annotations_neg/test.txt") as f:
    next(f)
    for line in f:
        p = line.rstrip('\n').split('\t')
        if len(p) < 6: continue
        cat, sa, sb, mod = p[1], p[3], p[4], p[5]
        if bf(sa) is None or bf(sb) is None: continue
        rows.append((cat, sa, sb, mod))
print(f"aligned rows: {len(rows)}", flush=True)
keys, seen = [], set()
for c, sa, sb, m in rows:
    for k in (sa, sb):
        if k not in seen: seen.add(k); keys.append(k)
k2i = {k: i for i, k in enumerate(keys)}
gt = np.array([k2i[sb] for _,_,sb,_ in rows]); rf = np.array([k2i[sa] for _,sa,_,_ in rows])
cats = np.array([c for c,_,_,_ in rows])
FLIPCATS = {'event_order', 'direction'}
eo_sb, _s = [], set()
for c, sa, sb, m in rows:
    if c in FLIPCATS and sb not in _s: _s.add(sb); eo_sb.append(sb)
print(f"flip-neg: {len(eo_sb)}", flush=True)

@torch.no_grad()
def get_sim(name):
    B = 256; Q = []
    pool = (lambda x: b_pool(x)) if name == "mean" else (lambda x: s_seq.pool(x))
    G = [pool(bf(k).unsqueeze(0).to(dev)).float().cpu() for k in keys]
    G += [pool(bf(k).flip(0).unsqueeze(0).to(dev)).float().cpu() for k in eo_sb]   # hard-neg
    G = torch.cat(G)
    for i in range(0, len(rows), B):
        ch = rows[i:i+B]; fa = torch.stack([bf(s) for _,s,_,_ in ch]).to(dev)
        if name == "mean":
            tt, tm = MB.encode_text(blip, [m for _,_,_,m in ch], dev)
            q = F.normalize(b_model.encode_query(fa, tt, tm).float(), dim=-1)
        else:
            tt, tm = MS.encode_text(blip, [m for _,_,_,m in ch], dev)
            q = s_model.encode_query(s_seq.encode_seq(fa), tt, tm).float()
        Q.append(q.cpu())
    return (torch.cat(Q) @ G.T).numpy()   # raw sim (unmasked)

sim_m = get_sim("mean")
sim_s = get_sim("seq")
def z(s): return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-8)
sim_z = z(sim_m) + z(sim_s)

def report(name, sim):
    s = sim.copy(); s[np.arange(len(s)), rf] = -1e9
    r = (np.argsort(-s, 1) == gt[:, None]).argmax(1) + 1
    def rk(m, k): return 100.0*(r[m] <= k).mean() if m.sum() else -1
    print(f"\n=== {name} (HARD-NEG) ===")
    print(f"  {'cat':18s} {'n':>5} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'R@50':>7}")
    allm = np.ones(len(r), bool)
    print(f"  {'ALL':18s} {allm.sum():>5} {rk(allm,1):7.2f} {rk(allm,5):7.2f} {rk(allm,10):7.2f} {rk(allm,50):7.2f}")
    for c in sorted(set(cats.tolist())):
        m = cats == c
        print(f"  {c:18s} {m.sum():>5} {rk(m,1):7.2f} {rk(m,5):7.2f} {rk(m,10):7.2f} {rk(m,50):7.2f}")

report("mean", sim_m); report("seq", sim_s); report("Z-SUM (mean+seq)", sim_z)
