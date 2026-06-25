"""blip seqTransf event_order neg 검증 (image8과 동일 절차, 대조용).
  (1) flip 작동  (2) neg가 다른 distractor인가  (3) query가 target 선호하나
가설: blip은 g_t·g_n≈0.998 (neg≈target) → win-rate ~50% (구분 못함) → 붕괴가 진짜.
"""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/home/sir/MyIdea_blip')
import train_blip_seq_tcvr as MS
from utils import load_blip_model, FEAT_DIM
dev = torch.device("cuda:0")

blip = load_blip_model(dev); blip.eval()
for p in blip.parameters(): p.requires_grad_(False)
seqtr = MS.SeqTransf(dim=FEAT_DIM, num_layers=4, num_frames=MS.NUM_FRAMES).to(dev).eval()
model = MS.QueryCombiner(dim=MS.DIM, num_heads=8, num_layers=2, dropout=0.1).to(dev).eval()
ck = torch.load("/home/sir/MyIdea_blip/outputs/blip_seqtransf/best.pt", map_location=dev)
seqtr.load_state_dict(ck["seqtr"]); model.load_state_dict(ck["model"])

rows = []
with open("/home/sir/MyIdea_blip/annotations_neg/test.txt") as f:
    next(f)
    for line in f:
        p = line.rstrip('\n').split('\t')
        if len(p) < 6 or p[1] != 'event_order': continue
        rows.append((p[3], p[4], p[5]))

flip_sanity, gtn, qgt, qgn, win = [], [], [], [], []
n = 0
with torch.no_grad():
    for ref, tgt, mod in rows:
        Bref, Btgt = MS.blip_load_feature(ref), MS.blip_load_feature(tgt)
        if Bref is None or Btgt is None: continue
        n += 1
        Btn = F.normalize(Btgt, dim=-1)
        flip_sanity.append((Btn[0] @ Btn[-1]).item())
        g_t = seqtr.pool(Btgt.unsqueeze(0).to(dev))
        g_n = seqtr.pool(Btgt.flip(0).unsqueeze(0).to(dev))
        tt, tm = MS.encode_text(blip, [mod], dev)
        q = model.encode_query(seqtr.encode_seq(Bref.unsqueeze(0).to(dev)), tt, tm)
        gtn.append((g_t @ g_n.T).item())
        sgt, sgn = (q @ g_t.T).item(), (q @ g_n.T).item()
        qgt.append(sgt); qgn.append(sgn); win.append(sgt > sgn)
print(f"event_order 샘플: {n}")
print(f"(1) flip sanity cos(frame0,frame7)   = {np.mean(flip_sanity):.4f}")
print(f"(2) cos(g_t, g_n) target vs flip-neg  = {np.mean(gtn):.4f}  (image8: 0.883)")
print(f"(3) cos(q,g_t)={np.mean(qgt):.4f} cos(q,g_n)={np.mean(qgn):.4f} margin={np.mean(qgt)-np.mean(qgn):+.4f}")
print(f"    query가 target 선호 비율(win)     = {100*np.mean(win):.1f}%  (image8: 88.3%)")
