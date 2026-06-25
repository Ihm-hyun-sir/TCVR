"""FDCA-TCVR: RAW vs +flip-neg({event_order,direction}) per-category R@1/5/10/50/100."""
import sys; sys.path.insert(0,'/home/sir/MyIdea_blip')
import train_blip_fdca_tcvr as M
import torch, numpy as np, torch.nn.functional as F
from torch.utils.data import DataLoader
dev=torch.device('cuda:0')
FLIPCATS={'event_order','direction'}
blip=M.blip_embs(pretrained=M.BLIP_CKPT,image_size=384,vit="large",vit_grad_ckpt=True,vit_ckpt_layer=12,queue_size=57600,negative_all_rank=True,med_config=M.MED).to(dev).eval()
for p in blip.parameters(): p.requires_grad_(False)
comb=M.Combiner(256,640*4,640*8,clip_model=blip).to(dev)
comb.load_state_dict(torch.load("/home/sir/MyIdea_blip/outputs/fdca_tcvr_462disjoint/best.pt",map_location=dev)); comb.eval()
te=M.TCVR('test'); dl=DataLoader(te,batch_size=256,shuffle=False,num_workers=8,collate_fn=M.collate)

@torch.no_grad()
def run(flip):
    keys,seen=[],set()
    for _,ra,tb,_ in te.rows:
        for k in (ra,tb):
            if k not in seen: seen.add(k); keys.append(k)
    k2i={k:i for i,k in enumerate(keys)}
    G=F.normalize(torch.stack([M.lf(k).mean(0) for k in keys]).to(dev),dim=-1)
    if flip:
        nk=[tb for cat,ra,tb,_ in te.rows if cat in FLIPCATS]
        if nk:
            Gn=F.normalize(torch.stack([M.lf(k).flip(0).mean(0) for k in nk]).to(dev),dim=-1)
            G=torch.cat([G,Gn],0)
    Q,gt,cats=[],[],[]
    for rf,tf,cap,cat,tn in dl:
        rf=rf.to(dev)
        q=comb.combine_features((rf,rf),(list(cap),[M.remove_neg(c) for c in cap]))[0]
        Q.append(F.normalize(q.float(),dim=-1).cpu()); gt+=[k2i[t] for t in tn]; cats+=list(cat)
    rfi=np.array([k2i[ra] for _,ra,tb,_ in te.rows])
    sim=(torch.cat(Q).to(dev)@G.T).cpu().numpy(); gt=np.array(gt); cats=np.array(cats)
    sim[np.arange(len(sim)),rfi]=-1e9
    r=(np.argsort(-sim,1)==gt[:,None]).argmax(1)+1
    def rk(m,k): return 100.0*(r[m]<=k).mean() if m.sum() else -1
    print(f"\n=== FDCA-TCVR {'+flip-neg('+','.join(sorted(FLIPCATS))+')' if flip else 'RAW'} ===")
    print(f"  {'cat':18s} {'n':>5} {'R@1':>7}{'R@5':>7}{'R@10':>7}{'R@50':>7}{'R@100':>7}")
    allm=np.ones(len(r),bool)
    print(f"  {'ALL':18s} {allm.sum():>5} {rk(allm,1):7.2f}{rk(allm,5):7.2f}{rk(allm,10):7.2f}{rk(allm,50):7.2f}{rk(allm,100):7.2f}")
    for c in sorted(set(cats.tolist())):
        m=cats==c
        print(f"  {c:18s} {m.sum():>5} {rk(m,1):7.2f}{rk(m,5):7.2f}{rk(m,10):7.2f}{rk(m,50):7.2f}{rk(m,100):7.2f}")

run(False); run(True)
