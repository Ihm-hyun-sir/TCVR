"""TCVR 4종(BLIP/image8 × meanpool/seqtransf) 카테고리별 R@1/10/50/100. blip env."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/sir/MyIdea_blip'); sys.path.insert(0, '/home/sir/MyIdea_LB')
import train_blip_mean_tcvr as MB   # BLIP mean
import train_blip_seq_tcvr as MS                     # BLIP seq
import train_clip_mean_tcvr as LM                 # image8 mean
import train_clip_seq_tcvr as LS                # image8 seq
dev = torch.device("cuda:0")
LBROOT = "/home/sir/Dataset/LanguageBind_image8/B_8_1024"
PROJ   = "/home/sir/Dataset/LanguageBind_image8/modality_proj_image_W.npy"

blip = MB.load_blip_model(dev); blip.eval()
# BLIP mean
b_pool = MB.CoarsePooler(dim=MB.FEAT_DIM, num_heads=8, dropout=0.1, num_frames=MB.NUM_FRAMES).to(dev).eval()
b_model = MB.QueryCrossAttn(dim=MB.DIM, num_heads=8, num_layers=2, dropout=0.1).to(dev).eval()
ck = torch.load("/home/sir/MyIdea_blip/outputs/blip_meanpool_462disjoint/best.pt", map_location=dev)
b_model.load_state_dict(ck["model"]); b_pool.load_state_dict(ck["pooler"])
# BLIP seq
s_seq = MS.SeqTransf(dim=MS.FEAT_DIM, num_layers=4, num_frames=MS.NUM_FRAMES).to(dev).eval()
s_model = MS.QueryCombiner(dim=MS.DIM, num_heads=8, num_layers=2, dropout=0.1).to(dev).eval()
sck = torch.load("/home/sir/MyIdea_blip/outputs/blip_seqtransf_462disjoint/best.pt", map_location=dev)
s_seq.load_state_dict(sck["seqtr"]); s_model.load_state_dict(sck["model"])
# image8 mean
lm_vp = LM.VidProj(PROJ, trainable=False).to(dev).eval()
lm_pool = LM.CoarsePooler().to(dev).eval(); lm_model = LM.Combiner().to(dev).eval()
lck = torch.load("/home/sir/MyIdea_LB/outputs/lb_image8_meanpool_462vd/best.pt", map_location=dev)
lm_vp.load_state_dict(lck["vid_proj"]); lm_model.load_state_dict(lck["model"]); lm_pool.load_state_dict(lck["pooler"])
# image8 seq
ls_vp = LS.VidProj(PROJ).to(dev).eval()
ls_seq = LS.SeqTransf(dim=LS.DIM, num_layers=4, num_frames=LS.NUM_FRAMES).to(dev).eval()
ls_model = LS.QueryCombiner(dim=LS.DIM, num_heads=8, num_layers=2, dropout=0.1).to(dev).eval()
lsck = torch.load("/home/sir/MyIdea_LB/outputs/lb_image8_seqtransf_462vd/best.pt", map_location=dev)
ls_vp.load_state_dict(lsck["vp"]); ls_seq.load_state_dict(lsck["seqtr"]); ls_model.load_state_dict(lsck["model"])

def bf(s): return MB.blip_load_feature(s)
def lf(s): return LS.bload(LBROOT, s)
rows = []
with open("/home/sir/MyIdea_blip/annotations_neg/test.txt") as f:
    next(f)
    for line in f:
        p = line.rstrip('\n').split('\t')
        if len(p) < 6: continue
        cat, sa, sb, mod = p[1], p[3], p[4], p[5]
        if bf(sa) is None or bf(sb) is None or lf(sa) is None or lf(sb) is None or LS.tload(mod) is None: continue
        rows.append((cat, sa, sb, mod))
print(f"aligned rows: {len(rows)}", flush=True)
keys, seen = [], set()
for c, sa, sb, m in rows:
    for k in (sa, sb):
        if k not in seen: seen.add(k); keys.append(k)
k2i = {k: i for i, k in enumerate(keys)}
gt = np.array([k2i[sb] for _, _, sb, _ in rows]); rf = np.array([k2i[sa] for _, sa, _, _ in rows])
cats = np.array([c for c, _, _, _ in rows])

# event_order flip-neg: unique target sb의 flip(프레임 역순) 임베딩을 갤러리에 append
FLIPCATS = {'event_order', 'direction'}   # flip-neg 추가할 카테고리
eo_sb, _seen = [], set()
for c, sa, sb, m in rows:
    if c in FLIPCATS and sb not in _seen: _seen.add(sb); eo_sb.append(sb)
print(f"flip-neg ({sorted(FLIPCATS)}): {len(eo_sb)}", flush=True)

@torch.no_grad()
def gallery_blip(pool_fn):
    G = [pool_fn(bf(k).unsqueeze(0).to(dev)).float().cpu() for k in keys]
    G += [pool_fn(bf(k).flip(0).unsqueeze(0).to(dev)).float().cpu() for k in eo_sb]   # flip-neg
    return torch.cat(G)
@torch.no_grad()
def gallery_img8(pool_fn):
    G = [pool_fn(lf(k).unsqueeze(0).to(dev)).float().cpu() for k in keys]
    G += [pool_fn(lf(k).flip(0).unsqueeze(0).to(dev)).float().cpu() for k in eo_sb]   # flip-neg
    return torch.cat(G)

# ── 각 모델의 RAW sim 행렬(Nq×Ng) 계산 (rf-mask는 앙상블 후에) ──
@torch.no_grad()
def sim_of(name):
    B = 256; Q = []
    if name == "blip_mean":
        G = gallery_blip(lambda x: b_pool(x))
        for i in range(0, len(rows), B):
            ch = rows[i:i+B]; fa = torch.stack([bf(s) for _,s,_,_ in ch]).to(dev)
            tt, tm = MB.encode_text(blip, [m for _,_,_,m in ch], dev)
            Q.append(F.normalize(b_model.encode_query(fa, tt, tm).float(), dim=-1).cpu())
    elif name == "blip_seq":
        G = gallery_blip(lambda x: s_seq.pool(x))
        for i in range(0, len(rows), B):
            ch = rows[i:i+B]; fa = torch.stack([bf(s) for _,s,_,_ in ch]).to(dev)
            tt, tm = MS.encode_text(blip, [m for _,_,_,m in ch], dev)
            Q.append(s_model.encode_query(s_seq.encode_seq(fa), tt, tm).float().cpu())
    elif name == "img8_mean":
        G = gallery_img8(lambda x: F.normalize(lm_vp(x).mean(1), dim=-1))
        for i in range(0, len(rows), B):
            ch = rows[i:i+B]; fa = torch.stack([lf(s) for _,s,_,_ in ch]).to(dev)
            tt = torch.stack([LM.tload(m) for _,_,_,m in ch]).to(dev); tmk = (tt.abs().sum(-1) > 0)
            Q.append(lm_model.encode_query(lm_vp(fa), tt, tmk).float().cpu())
    else:  # img8_seq
        G = gallery_img8(lambda x: ls_seq.pool(ls_vp(x)))
        for i in range(0, len(rows), B):
            ch = rows[i:i+B]; fa = torch.stack([lf(s) for _,s,_,_ in ch]).to(dev)
            tt = torch.stack([LS.tload(m) for _,_,_,m in ch]).to(dev); tmk = (tt.abs().sum(-1) > 0)
            Q.append(ls_model.encode_query(ls_seq.encode_seq(ls_vp(fa)), tt, tmk).float().cpu())
    return (torch.cat(Q) @ G.T).numpy().astype(np.float32)   # Nq×Ng RAW

import os
CACHE="/home/sir/MyIdea_blip/outputs/ensemble_462_sims.npz"
if os.path.exists(CACHE):
    print("loading cached sims...", flush=True)
    z=np.load(CACHE); SIM={k:z[k] for k in ["blip_mean","blip_seq","img8_mean","img8_seq"]}
    gt=z["gt"]; rf=z["rf"]; cats=z["cats"]
else:
    print("computing 4 sim matrices...", flush=True)
    SIM = {nm: sim_of(nm) for nm in ["blip_mean","blip_seq","img8_mean","img8_seq"]}
    np.savez(CACHE, gt=gt, rf=rf, cats=cats, **SIM)
for nm,s in SIM.items(): print(f"  {nm}: {s.shape}", flush=True)

def zrow(s):
    m = s.mean(1, keepdims=True); sd = s.std(1, keepdims=True) + 1e-8
    return (s - m) / sd

allm = np.ones(len(rows), bool); CATS = sorted(set(cats.tolist()))
def report(name, sim):
    sim = sim.copy(); sim[np.arange(len(sim)), rf] = -1e9
    r = (np.argsort(-sim, 1) == gt[:, None]).argmax(1) + 1
    def rk(mask, k): return 100.0*(r[mask] <= k).mean() if mask.sum() else -1
    print(f"\n=== {name} ===", flush=True)
    print(f"  {'cat':18s} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'R@50':>7} {'R@100':>7}", flush=True)
    print(f"  {'ALL':18s} {rk(allm,1):7.2f} {rk(allm,5):7.2f} {rk(allm,10):7.2f} {rk(allm,50):7.2f} {rk(allm,100):7.2f}", flush=True)
    for c in CATS:
        m = cats == c
        print(f"  {c:18s} {rk(m,1):7.2f} {rk(m,5):7.2f} {rk(m,10):7.2f} {rk(m,50):7.2f} {rk(m,100):7.2f}", flush=True)
    return rk(allm,1)

# singles
for nm in ["blip_mean","blip_seq","img8_mean","img8_seq"]:
    report(f"SINGLE {nm}", SIM[nm])

# z-sum ensembles by type
PAIRS = [
    ("BLIP-BLIP  (mean+seq)",        "blip_mean","blip_seq"),
    ("CLIP-CLIP  (mean+seq)",        "img8_mean","img8_seq"),
    ("BLIP-CLIP  blip_mean+img8_seq","blip_mean","img8_seq"),  # content+temporal headline
    ("BLIP-CLIP  blip_seq +img8_seq","blip_seq", "img8_seq"),
    ("BLIP-CLIP  blip_mean+img8_mean","blip_mean","img8_mean"),
    ("BLIP-CLIP  blip_seq +img8_mean","blip_seq", "img8_mean"),
]
for label,a,b in PAIRS:
    report(f"ZSUM {label}", zrow(SIM[a]) + zrow(SIM[b]))

# 4-way all
report("ZSUM ALL-4", zrow(SIM["blip_mean"])+zrow(SIM["blip_seq"])+zrow(SIM["img8_mean"])+zrow(SIM["img8_seq"]))
print("\nDONE", flush=True)
