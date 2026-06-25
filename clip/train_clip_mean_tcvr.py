"""LanguageBind video8 (temporal) TCVR combiner + event_order HARD-NEG (사전추출 reorder-target).
- frame: LanguageBind_video8/B_8_1024 (8,1024), text: LanguageBind_text (77,768)
- event_order neg = annotations_neg의 negative 컬럼(=reorder된 clips) → 사전추출 temporal 임베딩 bload(neg)
  (static과 달리 video 인코더는 reorder하면 feature가 실제로 달라짐 → neg가 진짜 distractor)
- val 선택 / test 보고, per-category.
실행: CUDA_VISIBLE_DEVICES=0 python train_clip_video8_hardneg.py --mod video8 --gpu 0 --batch-size 512
"""
import sys, os, hashlib, argparse, logging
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

class VidProj(nn.Module):   # frozen: LB native modality_proj 그대로 / trainable: fresh LN+Linear
    def __init__(s,wpath,din=VIDDIM,dim=DIM,trainable=False):
        super().__init__()
        s.tr=trainable
        if trainable:
            s.norm=nn.LayerNorm(din); s.proj=nn.Linear(din,dim)   # fresh 학습형
        else:
            W=np.load(wpath).astype(np.float32)  # (768,1024)
            s.proj=nn.Linear(din,dim,bias=False); s.proj.weight.data=torch.from_numpy(W); s.proj.weight.requires_grad_(False)
    def forward(s,x): return s.proj(s.norm(x)) if s.tr else s.proj(x)
class SelfAttn(nn.Module):
    def __init__(s,dim,nh=8,dr=0.1):
        super().__init__(); s.attn=nn.MultiheadAttention(dim,nh,dropout=dr,batch_first=True)
        s.n1=nn.LayerNorm(dim); s.n2=nn.LayerNorm(dim); s.ff=nn.Sequential(nn.Linear(dim,dim*4),nn.GELU(),nn.Dropout(dr),nn.Linear(dim*4,dim)); s.dr=nn.Dropout(dr)
    def forward(s,x): a,_=s.attn(x,x,x); x=s.n1(x+s.dr(a)); return s.n2(x+s.dr(s.ff(x)))
class CoarsePooler(nn.Module):
    def __init__(s,dim=DIM,nh=8,dr=0.1,nf=NUM_FRAMES):
        super().__init__(); s.norm=nn.LayerNorm(dim); s.pe=nn.Embedding(nf,dim)
        s.cls=nn.Parameter(torch.zeros(1,1,dim)); nn.init.normal_(s.cls,std=0.02); s.attn=SelfAttn(dim,nh,dr); s.proj=nn.Linear(dim,dim)
    def forward(s,fr):
        B,T,_=fr.shape; v=s.norm(fr)+s.pe(torch.arange(T,device=fr.device)).unsqueeze(0)
        x=torch.cat([s.cls.expand(B,-1,-1),v],1); x=s.attn(x); return F.normalize(s.proj(x[:,0]),dim=-1)
class Block(nn.Module):
    def __init__(s,dim,nh,dr):
        super().__init__(); s.ns=nn.LayerNorm(dim); s.sa=nn.MultiheadAttention(dim,nh,dropout=dr,batch_first=True)
        s.nq=nn.LayerNorm(dim); s.nk=nn.LayerNorm(dim); s.ca=nn.MultiheadAttention(dim,nh,dropout=dr,batch_first=True)
        s.nf=nn.LayerNorm(dim); s.ff=nn.Sequential(nn.Linear(dim,dim*4),nn.GELU(),nn.Dropout(dr),nn.Linear(dim*4,dim),nn.Dropout(dr))
    def forward(s,q,kv):
        q2,_=s.sa(s.ns(q),s.ns(q),s.ns(q)); q=q+q2; q2,_=s.ca(s.nq(q),s.nk(kv),s.nk(kv)); q=q+q2; return q+s.ff(s.nf(q))
class Combiner(nn.Module):
    def __init__(s,dim=DIM,nh=8,nl=2,dr=0.1):
        super().__init__(); s.layers=nn.ModuleList([Block(dim,nh,dr) for _ in range(nl)]); s.out=nn.Linear(dim,dim)
        s.logit_scale=nn.Parameter(torch.ones([])*np.log(100.0))
    def encode_query(s,fr,tt,tm):
        q=tt
        for l in s.layers: q=l(q,fr)
        m=tm.float().unsqueeze(-1); out=(q*m).sum(1)/m.sum(1).clamp(min=1); return F.normalize(s.out(out),dim=-1)
def info_nce(lg): n=lg.size(0); lb=torch.arange(n,device=lg.device); return (F.cross_entropy(lg,lb)+F.cross_entropy(lg[:,:n].T,lb))/2

class DS(Dataset):
    def __init__(s,broot,split,path=None):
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
                    if FLIP_NEG: neg=sb   # image: CLS 토큰 순서 뒤집기 = reorder neg
                    elif cat=='direction':
                        rp=os.path.join(REVDIR,f"{stem(sb)}.npy")
                        if os.path.exists(rp): neg=rp
                    elif len(p)>=7 and p[6].strip() and os.path.exists(bpath(broot,p[6])): neg=p[6]
                s.samples.append((cat,sa,sb,mod,neg))
        nn_=sum(1 for x in s.samples if x[4]); log.info(f"{split}: {len(s.samples):,} (event_order neg 보유 {nn_:,})")
    def __len__(s): return len(s.samples)
    def __getitem__(s,i):
        cat,sa,sb,mod,neg=s.samples[i]
        fa,fb,tt=bload(s.broot,sa),bload(s.broot,sb),tload(mod)
        nf=(fb.flip(0) if FLIP_NEG else loadneg(s.broot,neg)) if neg else None
        return fa,fb,tt,cat,sa,sb,nf
def coll(b):
    fa,fb,tt,cat,sa,sb,nf=zip(*b)
    return torch.stack(fa),torch.stack(fb),torch.stack(tt),list(cat),list(sa),list(sb),list(nf)

@torch.no_grad()
def evaluate(vp,model,pooler,ds,dl,dev,with_eo_neg=False):
    vp.eval();model.eval();pooler.eval()
    keys,seen=[],set()
    for cat,sa,sb,mod,neg in ds.samples:
        for k in (sa,sb):
            if k not in seen: seen.add(k); keys.append(k)
    k2i={k:i for i,k in enumerate(keys)}; gal=[]
    for k in keys:
        f=bload(ds.broot,k)
        with autocast("cuda",dtype=torch.bfloat16): g=F.normalize(vp(f.unsqueeze(0).to(dev)).mean(1),dim=-1)
        gal.append(g.float().cpu())
    G=torch.cat(gal)
    if with_eo_neg:
        sset=set(); negs=[]
        for cat,sa,sb,mod,neg in ds.samples:
            if cat in ('event_order','direction') and neg and neg not in sset:
                sset.add(neg); f=loadneg(ds.broot,neg)
                if f is None: continue
                if FLIP_NEG: f=f.flip(0)   # image: target frames 역순 = reorder
                with autocast("cuda",dtype=torch.bfloat16): g=F.normalize(vp(f.unsqueeze(0).to(dev)).mean(1),dim=-1)
                negs.append(g.float().cpu())
        if negs: G=torch.cat([G,torch.cat(negs)],0)
    Q,gt,rf,cats=[],[],[],[]
    for fa,fb,tt,cat,sa,sb,nf in dl:
        tt=tt.to(dev); tm=(tt.abs().sum(-1)>0)
        with autocast("cuda",dtype=torch.bfloat16): q=model.encode_query(vp(fa.to(dev)),tt,tm)
        Q.append(q.float().cpu()); gt+=[k2i[k] for k in sb]; rf+=[k2i[k] for k in sa]; cats+=list(cat)
    sim=(torch.cat(Q)@G.T).numpy(); gt=np.array(gt); rf=np.array(rf); cats=np.array(cats)
    sim[np.arange(len(sim)),rf]=-1e9; r=(np.argsort(-sim,1)==gt[:,None]).argmax(1)+1
    vp.train();model.train();pooler.train()
    out={"overall":100*(r<=1).mean()}
    for c in sorted(set(cats.tolist())): out[c]=100*(r[cats==c]<=1).mean()
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mod",default="video8",choices=["video8","image8"])
    ap.add_argument("--gpu",type=int,default=0); ap.add_argument("--batch-size",type=int,default=512)
    ap.add_argument("--epochs",type=int,default=50); ap.add_argument("--patience",type=int,default=7)
    ap.add_argument("--lr",type=float,default=1e-4); ap.add_argument("--weight-decay",type=float,default=1e-2)
    ap.add_argument("--num-workers",type=int,default=8)
    ap.add_argument("--save-dir",default=None)
    ap.add_argument("--trainable-proj",action="store_true")   # proj를 LB frozen 대신 fresh 학습형으로
    ap.add_argument("--train-txt",default=None)
    a=ap.parse_args()
    broot=f"/home/sir/Dataset/LanguageBind_{a.mod}/B_8_1024"
    global FLIP_NEG; FLIP_NEG = a.mod.startswith('image')   # image는 flip-derive neg
    _mt='video' if a.mod.startswith('video') else 'image'
    proj_path=f"/home/sir/Dataset/LanguageBind_{a.mod}/modality_proj_{_mt}_W.npy"
    _sfx="_trainproj" if a.trainable_proj else ""
    save=Path(a.save_dir or f"/home/sir/MyIdea_LB/outputs/lb_{a.mod}_meanpool{_sfx}"); save.mkdir(parents=True,exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(save/"train.log"))
    dev=torch.device(f"cuda:{a.gpu}")
    log.info(f"=== LB {a.mod} + event_order hardneg | broot={broot} | proj={proj_path} (FROZEN) ===")
    vp=VidProj(proj_path,trainable=a.trainable_proj).to(dev); model=Combiner().to(dev); pooler=CoarsePooler().to(dev)
    log.info(f"params: {sum(p.numel() for p in list(vp.parameters())+list(model.parameters())+list(pooler.parameters())):,}")
    tr=DS(broot,"train",a.train_txt); va=DS(broot,"val"); te=DS(broot,"test")
    tdl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=a.num_workers,collate_fn=coll,drop_last=True)
    vdl=DataLoader(va,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,collate_fn=coll)
    teld=DataLoader(te,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,collate_fn=coll)
    params=[p for p in list(vp.parameters())+list(model.parameters())+list(pooler.parameters()) if p.requires_grad]  # vp frozen 제외
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=a.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs*len(tdl)); scaler=GradScaler("cuda")
    best=0.0; bad=0; best_test=0.0
    for ep in range(a.epochs):
        vp.train();model.train();pooler.train(); tot=0;n=0
        for fa,fb,tt,cat,sa,sb,nf in tqdm(tdl,desc=f"Ep{ep+1}",dynamic_ncols=True):
            fa=fa.to(dev);fb=fb.to(dev);tt=tt.to(dev);tm=(tt.abs().sum(-1)>0)
            negidx=[i for i,x in enumerate(nf) if x is not None]
            with autocast("cuda",dtype=torch.bfloat16):
                gal=F.normalize(vp(fb).mean(1),dim=-1)         # ★ mean-pool gallery (global)
                if negidx:
                    negf=torch.stack([nf[i] for i in negidx]).to(dev)   # (K,8,1024) 사전추출 reorder-target
                    gal=torch.cat([gal,F.normalize(vp(negf).mean(1),dim=-1)],0)  # neg mean-pool
                q=model.encode_query(vp(fa),tt,tm)
                logits=model.logit_scale.exp().clamp(max=100)*q@gal.T   # (B,B+K)
                loss=info_nce(logits)
            opt.zero_grad();scaler.scale(loss).backward();scaler.step(opt);scaler.update();sch.step(); tot+=loss.item();n+=1
        if os.environ.get("SKIP_EVAL")=="1":      # ★ eval 생략, latest.pt만 저장
            torch.save({"epoch":ep+1,"vid_proj":vp.state_dict(),"model":model.state_dict(),"pooler":pooler.state_dict()}, save/"latest.pt")
            log.info(f"Ep{ep+1} loss {tot/max(n,1):.4f} | eval skipped, latest.pt saved"); continue
        mv=evaluate(vp,model,pooler,va,vdl,dev,False); mvh=evaluate(vp,model,pooler,va,vdl,dev,True)
        mt=evaluate(vp,model,pooler,te,teld,dev,False); mth=evaluate(vp,model,pooler,te,teld,dev,True)
        log.info(f"Ep{ep+1} loss {tot/max(n,1):.4f} | VAL {mv['overall']:.2f} eo {mv.get('event_order',-1):.2f}(neg {mvh.get('event_order',-1):.2f}) | TEST {mt['overall']:.2f} eo {mt.get('event_order',-1):.2f}(neg {mth.get('event_order',-1):.2f}) obj {mt.get('object',-1):.1f} scn {mt.get('scene',-1):.1f} dir {mt.get('direction',-1):.1f} spat {mt.get('spatial_relation',-1):.1f}")
        ck={"epoch":ep+1,"vid_proj":vp.state_dict(),"model":model.state_dict(),"pooler":pooler.state_dict(),"val":mv,"test":mt,"test_neg":mth}
        torch.save(ck,save/"latest.pt")
        if mv["overall"]>best:
            best=mv["overall"];bad=0;torch.save(ck,save/"best.pt")
            log.info(f"  ★ val-best {best:.2f} → TEST {mt['overall']:.2f} (eo {mt.get('event_order',-1):.2f}->neg {mth.get('event_order',-1):.2f})")
        else:
            bad+=1
        if mt["overall"]>best_test:
            best_test=mt["overall"];torch.save(ck,save/"best_test.pt")
            log.info(f"  ☆ test-best {best_test:.2f}")
        if bad>=a.patience: log.info(f"early stop ep{ep+1}");break
    log.info(f"Done. val-best {best:.2f} | test-best {best_test:.2f}")
if __name__=="__main__": main()
