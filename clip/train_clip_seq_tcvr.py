"""LanguageBind video8 + CLIP4Clip seqTransf temporal aggregator (TCVR + event_order hardneg).
- frame: LanguageBind_{mod}/B_8_1024 → frozen LB modality_proj (1024→768) → seqTransf
- aggregator = seqTransf (temporal_pe + N층 TransformerEncoder + residual + mean-pool), ref/target 공유
- query = text(Q) × seqTransf-contextualized ref frames(K/V) cross-attn (blip seqTransf와 동일 구조, 인코더만 LB)
- event_order neg = 사전추출 reorder-target(video8) / image8이면 flip. val 선택 / test 보고 / per-category.
실행: CUDA_VISIBLE_DEVICES=N python train_clip_seq_tcvr.py --mod video8 --gpu 0 --batch-size 1024 --seq-layers 4
"""
import sys, os, hashlib, argparse, json, logging
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"); log=logging.getLogger()

VIDDIM, DIM, NUM_FRAMES = 1024, 768, 8
FLIP_NEG = True   # image8 eo+dir flip hard-neg (video8이면 False로)
TXTDIR="/home/sir/Dataset/LanguageBind_text"
NEG="/home/sir/MyIdea_blip/annotations_neg"
def stem(s): s=s.strip(); return hashlib.md5(s.encode()).hexdigest()[:16] if s.startswith('[') else Path(s).stem
def tkey(t): return hashlib.md5(t.strip().encode()).hexdigest()[:16]
def bpath(broot,s): return os.path.join(broot, f"{stem(s)}.npy")
def bload(broot,s):
    p=bpath(broot,s); return torch.from_numpy(np.load(p).astype(np.float32)) if os.path.exists(p) else None
REVDIR="/home/sir/Dataset/LanguageBind_video8_revdir"
def loadneg(broot,neg):
    if isinstance(neg,str) and neg.startswith(REVDIR): return torch.from_numpy(np.load(neg).astype(np.float32))
    return bload(broot,neg)
def tpath(t): return os.path.join(TXTDIR, f"{tkey(t)}.npy")
def tload(t):
    p=tpath(t); return torch.from_numpy(np.load(p).astype(np.float32)) if os.path.exists(p) else None

class VidProj(nn.Module):   # LB native modality_proj 그대로, FROZEN
    def __init__(s,wpath,din=VIDDIM,dim=DIM):
        super().__init__()
        W=np.load(wpath).astype(np.float32)
        s.proj=nn.Linear(din,dim,bias=False); s.proj.weight.data=torch.from_numpy(W); s.proj.weight.requires_grad_(False)
    def forward(s,x): return s.proj(x)

class SeqTransf(nn.Module):   # CLIP4Clip seqTransf
    def __init__(s, dim=DIM, num_layers=4, num_heads=8, dropout=0.1, num_frames=NUM_FRAMES):
        super().__init__()
        s.temporal_pe = nn.Embedding(num_frames, dim)
        layer = nn.TransformerEncoderLayer(dim, num_heads, dim*4, dropout, activation='gelu', batch_first=True, norm_first=True)
        s.transformer = nn.TransformerEncoder(layer, num_layers); s.norm = nn.LayerNorm(dim)
    def encode_seq(s, frames):     # (B,T,dim) → contextualized
        B,T,_ = frames.shape
        x = frames + s.temporal_pe(torch.arange(T, device=frames.device)).unsqueeze(0)
        x = s.transformer(x); return s.norm(x + frames)
    def pool(s, frames): return F.normalize(s.encode_seq(frames).mean(dim=1), dim=-1)

class SelfCrossAttnBlock(nn.Module):
    def __init__(s, dim, num_heads, dropout):
        super().__init__()
        s.norm_sa=nn.LayerNorm(dim); s.self_attn=nn.MultiheadAttention(dim,num_heads,dropout=dropout,batch_first=True)
        s.norm_q=nn.LayerNorm(dim); s.norm_kv=nn.LayerNorm(dim); s.cross_attn=nn.MultiheadAttention(dim,num_heads,dropout=dropout,batch_first=True)
        s.norm_ff=nn.LayerNorm(dim); s.ffn=nn.Sequential(nn.Linear(dim,dim*4),nn.GELU(),nn.Dropout(dropout),nn.Linear(dim*4,dim),nn.Dropout(dropout))
    def forward(s, q, kv):
        q2,_=s.self_attn(s.norm_sa(q),s.norm_sa(q),s.norm_sa(q)); q=q+q2
        q2,_=s.cross_attn(s.norm_q(q),s.norm_kv(kv),s.norm_kv(kv)); q=q+q2
        return q+s.ffn(s.norm_ff(q))

class QueryCombiner(nn.Module):
    def __init__(s, dim=DIM, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        s.layers=nn.ModuleList([SelfCrossAttnBlock(dim,num_heads,dropout) for _ in range(num_layers)])
        s.out_proj=nn.Linear(dim,dim); s.logit_scale=nn.Parameter(torch.ones([])*np.log(100.0))
    def encode_query(s, ref_frames, tt, tm):
        q=tt
        for l in s.layers: q=l(q, ref_frames)
        m=tm.float().unsqueeze(-1)
        return F.normalize(s.out_proj((q*m).sum(1)/m.sum(1).clamp(min=1)), dim=-1)

def info_nce(lg):
    n=lg.size(0); lb=torch.arange(n,device=lg.device); return (F.cross_entropy(lg,lb)+F.cross_entropy(lg[:,:n].T,lb))/2

class DS(Dataset):
    def __init__(s, broot, split, path=None):
        s.broot=broot; s.samples=[]
        with open(path or f"{NEG}/{split}.txt") as f:
            next(f)
            for line in f:
                p=line.rstrip('\n').split('\t')
                if len(p)<6: continue
                cat,sa,sb,mod=p[1],p[3],p[4],p[5]
                if not (os.path.exists(bpath(broot,sa)) and os.path.exists(bpath(broot,sb)) and os.path.exists(tpath(mod))): continue
                neg=None
                if cat in ('event_order','direction'):
                    if FLIP_NEG: neg=sb
                    elif cat=='direction':
                        rp=os.path.join(REVDIR,f"{stem(sb)}.npy")
                        if os.path.exists(rp): neg=rp
                    elif len(p)>=7 and p[6].strip() and os.path.exists(bpath(broot,p[6])): neg=p[6]
                s.samples.append((cat,sa,sb,mod,neg))
        nn_=sum(1 for x in s.samples if x[4]); log.info(f"{split}: {len(s.samples):,} (event_order neg 보유 {nn_:,})")
    def __len__(s): return len(s.samples)
    def __getitem__(s, i):
        cat,sa,sb,mod,neg=s.samples[i]
        fa,fb,tt=bload(s.broot,sa),bload(s.broot,sb),tload(mod)
        nf=(fb.flip(0) if FLIP_NEG else loadneg(s.broot,neg)) if neg else None
        return fa,fb,tt,cat,sa,sb,nf
def coll(b):
    fa,fb,tt,cat,sa,sb,nf=zip(*b)
    return torch.stack(fa),torch.stack(fb),torch.stack(tt),list(cat),list(sa),list(sb),list(nf)

@torch.no_grad()
def evaluate(vp, seqtr, model, ds, dl, dev, with_eo_neg=False):
    vp.eval(); seqtr.eval(); model.eval()
    keys, seen = [], set()
    for cat,sa,sb,mod,neg in ds.samples:
        for k in (sa,sb):
            if k not in seen: seen.add(k); keys.append(k)
    k2i={k:i for i,k in enumerate(keys)}; G=[]
    for k in tqdm(keys, desc="Gal", leave=False):
        f=bload(ds.broot,k)
        with autocast("cuda",dtype=torch.bfloat16): g=seqtr.pool(vp(f.unsqueeze(0).to(dev)))
        G.append(g.float().cpu())
    G=torch.cat(G)
    if with_eo_neg:
        sset, negs = set(), []
        for cat,sa,sb,mod,neg in ds.samples:
            if cat in ('event_order','direction') and neg and neg not in sset:
                sset.add(neg); f=loadneg(ds.broot,neg)
                if f is None: continue
                if FLIP_NEG: f=f.flip(0)
                with autocast("cuda",dtype=torch.bfloat16): g=seqtr.pool(vp(f.unsqueeze(0).to(dev)))
                negs.append(g.float().cpu())
        if negs: G=torch.cat([G,torch.cat(negs)],0)
    Q,gt,rf,cats=[],[],[],[]
    for fa,fb,tt,cat,sa,sb,nf in tqdm(dl, desc="Q", leave=False):
        tt=tt.to(dev); tm=(tt.abs().sum(-1)>0)
        with autocast("cuda",dtype=torch.bfloat16): q=model.encode_query(seqtr.encode_seq(vp(fa.to(dev))), tt, tm)
        Q.append(q.float().cpu()); gt+=[k2i[k] for k in sb]; rf+=[k2i[k] for k in sa]; cats+=list(cat)
    sim=(torch.cat(Q)@G.T).numpy(); gt=np.array(gt); rf=np.array(rf); cats=np.array(cats)
    sim[np.arange(len(sim)),rf]=-1e9; r=(np.argsort(-sim,1)==gt[:,None]).argmax(1)+1
    vp.train(); seqtr.train(); model.train()
    out={"overall":100*(r<=1).mean()}
    for c in sorted(set(cats.tolist())): out[c]=100*(r[cats==c]<=1).mean()
    return out

def train(a):
    dev=torch.device(f"cuda:{a.gpu}")
    broot=f"/home/sir/Dataset/LanguageBind_{a.mod}/B_8_1024"
    global FLIP_NEG; FLIP_NEG = a.mod.startswith('image')
    _mt='video' if a.mod.startswith('video') else 'image'
    proj_path=f"/home/sir/Dataset/LanguageBind_{a.mod}/modality_proj_{_mt}_W.npy"
    save=Path(a.save_dir or f"/home/sir/MyIdea_LB/outputs/lb_{a.mod}_seqtransf"); save.mkdir(parents=True,exist_ok=True)
    (save/"config.json").write_text(json.dumps(vars(a), indent=2))
    logging.getLogger().addHandler(logging.FileHandler(save/"train.log"))
    log.info(f"=== LB {a.mod} + seqTransf({a.seq_layers}층) | broot={broot} | proj={proj_path} (FROZEN) | FLIP_NEG={FLIP_NEG} ===")
    vp=VidProj(proj_path).to(dev)
    seqtr=SeqTransf(dim=DIM, num_layers=a.seq_layers, num_frames=NUM_FRAMES).to(dev)
    model=QueryCombiner(dim=DIM, num_heads=a.num_heads, num_layers=a.num_layers, dropout=a.dropout).to(dev)
    log.info(f"seqTransf params {sum(p.numel() for p in seqtr.parameters()):,} | combiner {sum(p.numel() for p in model.parameters()):,}")
    tr=DS(broot,"train",a.train_txt); va=DS(broot,"val"); te=DS(broot,"test")
    tdl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=a.num_workers,collate_fn=coll,drop_last=True)
    vdl=DataLoader(va,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,collate_fn=coll)
    teld=DataLoader(te,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,collate_fn=coll)
    opt=torch.optim.AdamW(list(seqtr.parameters())+list(model.parameters()), lr=a.lr, weight_decay=a.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs*len(tdl)); scaler=GradScaler("cuda")
    best, bad, best_test = 0.0, 0, 0.0
    for ep in range(a.epochs):
        vp.train(); seqtr.train(); model.train(); tot=n=0
        for fa,fb,tt,cat,sa,sb,nf in tqdm(tdl, desc=f"Ep{ep+1}", dynamic_ncols=True):
            fa=fa.to(dev); fb=fb.to(dev); tt=tt.to(dev); tm=(tt.abs().sum(-1)>0)
            negidx=[i for i,x in enumerate(nf) if x is not None]
            with autocast("cuda",dtype=torch.bfloat16):
                gal=seqtr.pool(vp(fb))
                if negidx:
                    negf=torch.stack([nf[i] for i in negidx]).to(dev)
                    gal=torch.cat([gal, seqtr.pool(vp(negf))], 0)
                q=model.encode_query(seqtr.encode_seq(vp(fa)), tt, tm)
                logits=model.logit_scale.exp().clamp(max=100)*q@gal.T
                loss=info_nce(logits)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot+=loss.item(); n+=1
        if os.environ.get("SKIP_EVAL")=="1":      # ★ eval 생략, latest.pt만 저장
            torch.save({"epoch":ep+1,"vp":vp.state_dict(),"seqtr":seqtr.state_dict(),"model":model.state_dict()}, save/"latest.pt")
            log.info(f"Ep{ep+1} loss {tot/max(n,1):.4f} | eval skipped, latest.pt saved"); continue
        mv=evaluate(vp,seqtr,model,va,vdl,dev,False); mvh=evaluate(vp,seqtr,model,va,vdl,dev,True)
        mt=evaluate(vp,seqtr,model,te,teld,dev,False); mth=evaluate(vp,seqtr,model,te,teld,dev,True)
        log.info(f"Ep{ep+1} loss {tot/max(n,1):.4f} | VAL {mv['overall']:.2f} eo {mv.get('event_order',-1):.2f}(neg {mvh.get('event_order',-1):.2f}) | TEST {mt['overall']:.2f} eo {mt.get('event_order',-1):.2f}(neg {mth.get('event_order',-1):.2f}) obj {mt.get('object',-1):.1f} scn {mt.get('scene',-1):.1f} spat {mt.get('spatial_relation',-1):.1f}")
        ck={"epoch":ep+1,"vp":vp.state_dict(),"seqtr":seqtr.state_dict(),"model":model.state_dict(),"val":mv,"test":mt,"test_neg":mth}
        torch.save(ck, save/"latest.pt")
        if mv["overall"]>best:
            best=mv["overall"]; bad=0; torch.save(ck, save/"best.pt")
            log.info(f"  ★ val-best {best:.2f} → TEST {mt['overall']:.2f} (eo {mt.get('event_order',-1):.2f}->neg {mth.get('event_order',-1):.2f})")
        else:
            bad+=1
        if mt["overall"]>best_test:
            best_test=mt["overall"]; torch.save(ck, save/"best_test.pt")
            log.info(f"  ☆ test-best {best_test:.2f}")
        if bad>=a.patience: log.info(f"early stop ep{ep+1}"); break
    log.info(f"Done. val-best {best:.2f} | test-best {best_test:.2f}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mod", default="video8")
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--seq-layers", type=int, default=4); ap.add_argument("--num-heads", type=int, default=8); ap.add_argument("--num-layers", type=int, default=2); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--num-workers", type=int, default=8); ap.add_argument("--save-dir", default=None)
    ap.add_argument("--train-txt", default=None)
    a=ap.parse_args(); train(a)
if __name__=="__main__": main()
