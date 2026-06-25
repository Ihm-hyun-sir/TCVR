"""TCVR image8(CLIP ViT-L/14) mean vs seq — R@1/5/10/50 (overall + 7-cat), hard-neg(eo/dir flip).
실행: CUDA_VISIBLE_DEVICES=2 /home/sir/.conda/envs/LB/bin/python eval_lb_tcvr_image8_rk.py
"""
import sys, importlib, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/sir/MyIdea_LB')
from torch.utils.data import DataLoader
from torch.amp import autocast
dev = torch.device('cuda:0')
BROOT = "/home/sir/Dataset/LanguageBind_image8/B_8_1024"
PROJ  = "/home/sir/Dataset/LanguageBind_image8/modality_proj_image_W.npy"
CATS  = ['object','scene','attribute','finegrained_action','spatial_relation','direction','event_order']
MEAN_CK = "/home/sir/MyIdea_LB/outputs/lb_image8_meanpool_462vd/best.pt"
SEQ_CK  = "/home/sir/MyIdea_LB/outputs/lb_image8_seqtransf_462vd/best.pt"


@torch.no_grad()
def evaluate_rk(M, vp, seqtr, model, ds, dl, is_seq):
    def gal_emb(f):
        v = vp(f.unsqueeze(0).to(dev))
        if is_seq: return seqtr.pool(v).float().cpu()
        return F.normalize(v.mean(1), dim=-1).float().cpu()
    keys, seen = [], set()
    for cat, sa, sb, mod, neg in ds.samples:
        for k in (sa, sb):
            if k not in seen: seen.add(k); keys.append(k)
    k2i = {k: i for i, k in enumerate(keys)}
    gal = [gal_emb(M.bload(ds.broot, k)) for k in keys]
    G = torch.cat(gal)
    # hard-neg (eo/dir flip) gallery append
    sset = set()
    for cat, sa, sb, mod, neg in ds.samples:
        if cat in ('event_order', 'direction') and neg and neg not in sset:
            sset.add(neg)
            f = M.loadneg(ds.broot, neg)
            if f is None: continue
            if M.FLIP_NEG: f = f.flip(0)
            gal.append(gal_emb(f))
    G = torch.cat(gal)
    Q, gt, rf, cats = [], [], [], []
    for fa, fb, tt, cat, sa, sb, nf in dl:
        tt = tt.to(dev); tm = (tt.abs().sum(-1) > 0)
        with autocast("cuda", dtype=torch.bfloat16):
            qin = seqtr.encode_seq(vp(fa.to(dev))) if is_seq else vp(fa.to(dev))
            q = model.encode_query(qin, tt, tm)
        Q.append(q.float().cpu()); gt += [k2i[k] for k in sb]; rf += [k2i[k] for k in sa]; cats += list(cat)
    sim = (torch.cat(Q) @ G.T).numpy(); gt = np.array(gt); rf = np.array(rf); cats = np.array(cats)
    sim[np.arange(len(sim)), rf] = -1e9
    r = (np.argsort(-sim, 1) == gt[:, None]).argmax(1) + 1
    def rk(m, k): return 100. * (r[m] <= k).mean() if m.any() else -1
    res = {}
    allm = np.ones(len(r), bool)
    res['ALL'] = [rk(allm, k) for k in (1, 5, 10, 50)] + [int(allm.sum())]
    for c in CATS:
        m = cats == c
        res[c] = [rk(m, k) for k in (1, 5, 10, 50)] + [int(m.sum())]
    return res


@torch.no_grad()
def run_mean():
    M = importlib.import_module('train_clip_mean_tcvr'); M.FLIP_NEG = True
    vp = M.VidProj(PROJ).to(dev).eval(); model = M.Combiner().to(dev).eval(); pooler = M.CoarsePooler().to(dev).eval()
    sd = torch.load(MEAN_CK, map_location=dev, weights_only=False)
    vp.load_state_dict(sd['vid_proj']); model.load_state_dict(sd['model']); pooler.load_state_dict(sd['pooler'])
    te = M.DS(BROOT, 'test'); dl = DataLoader(te, batch_size=512, shuffle=False, num_workers=8, collate_fn=M.coll)
    return evaluate_rk(M, vp, None, model, te, dl, is_seq=False)


@torch.no_grad()
def run_seq():
    M = importlib.import_module('train_clip_seq_tcvr'); M.FLIP_NEG = True
    vp = M.VidProj(PROJ).to(dev).eval()
    seqtr = M.SeqTransf(dim=M.DIM, num_layers=4, num_frames=M.NUM_FRAMES).to(dev).eval()
    model = M.QueryCombiner().to(dev).eval()
    sd = torch.load(SEQ_CK, map_location=dev, weights_only=False)
    vp.load_state_dict(sd['vp']); seqtr.load_state_dict(sd['seqtr']); model.load_state_dict(sd['model'])
    te = M.DS(BROOT, 'test'); dl = DataLoader(te, batch_size=512, shuffle=False, num_workers=8, collate_fn=M.coll)
    return evaluate_rk(M, vp, seqtr, model, te, dl, is_seq=True)


print(">>> mean", flush=True); mean = run_mean()
print(">>> seq", flush=True); seq = run_seq()

rows = ['ALL'] + CATS
print(f"\n{'category':20s} {'N':>6} | {'mR@1':>6} {'sR@1':>6} | {'mR@5':>6} {'sR@5':>6} | {'mR@10':>6} {'sR@10':>6} | {'mR@50':>6} {'sR@50':>6}")
for c in rows:
    m = mean[c]; s = seq[c]; n = m[4]
    print(f"{c:20s} {n:6d} | {m[0]:6.2f} {s[0]:6.2f} | {m[1]:6.2f} {s[1]:6.2f} | {m[2]:6.2f} {s[2]:6.2f} | {m[3]:6.2f} {s[3]:6.2f}")
