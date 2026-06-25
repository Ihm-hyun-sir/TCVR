"""FDCA Combiner를 우리 TCVR + hard negative(A: gallery append)로 학습.
feature: 우리 blip1 (8,256). hardneg(event_order) = target blip1 프레임 reverse (FDCA mean이라 neg≈target → static 붕괴 검증).
실행: CUDA_VISIBLE_DEVICES=0 python train_blip_fdca_tcvr.py --gpu 0 --epochs 50 --patience 7 --batch-size 1024
"""
import sys, os, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, '/home/sir/FDCA/FDCA_BLIP'); sys.path.insert(0, '/home/sir/MyIdea_blip')
from combiner import Combiner
from blip_model.blip_embs import blip_embs
from utils import blip1_load, blip1_load_path
BLIP_CKPT="/home/sir/.cache/torch/hub/checkpoints/model_large_retrieval_coco.pth"
MED="/home/sir/FDCA/FDCA_BLIP/configs/med_config.json"
TXT="/home/sir/MyIdea_blip/annotations"
def remove_neg(c):
    for x in ("instead of","not","rather than"): c=c.replace(x,"")
    return c
def lf(src):
    a=blip1_load(src); return torch.from_numpy(np.asarray(a,dtype=np.float32)) if a is not None else None  # (8,256)
def ex(src): return blip1_load_path(src) is not None  # 싼 존재확인 (load 안 함)

class TCVR(Dataset):
    def __init__(s, split, path=None):
        s.rows=[]
        with open(path or f"{TXT}/{split}.txt") as f:
            next(f)
            for line in f:
                p=line.rstrip('\n').split('\t')
                if len(p)<6: continue
                if ex(p[3]) and ex(p[4]):
                    s.rows.append((p[1],p[3],p[4],p[5]))  # cat, ref, target, mod
        print(f"TCVR {split}: {len(s.rows)}", flush=True)
    def __len__(s): return len(s.rows)
    def __getitem__(s,i):
        cat,ra,tb,mod=s.rows[i]
        return lf(ra), lf(tb), mod, cat, tb
def collate(b):
    rf,tf,cap,cat,tn=zip(*b); return torch.stack(rf),torch.stack(tf),list(cap),list(cat),list(tn)

@torch.no_grad()
def evaluate(combiner, ds, dl, dev, with_hardneg=False):
    combiner.eval()
    keys,seen=[],set()
    for _,ra,tb,_ in ds.rows:
        for k in (ra,tb):
            if k not in seen: seen.add(k); keys.append(k)
    k2i={k:i for i,k in enumerate(keys)}
    G=F.normalize(torch.stack([lf(k).mean(0) for k in keys]).to(dev),dim=-1)
    if with_hardneg:
        negkeys=[tb for cat,ra,tb,_ in ds.rows if cat in ('event_order','direction')]
        if negkeys:
            Gneg=F.normalize(torch.stack([lf(k).flip(0).mean(0) for k in negkeys]).to(dev),dim=-1)
            G=torch.cat([G,Gneg],0)
    Q,gt,cats=[],[],[]
    for rf,tf,cap,cat,tn in dl:
        rf=rf.to(dev)
        q=combiner.combine_features((rf,rf),(list(cap),[remove_neg(c) for c in cap]))[0]
        Q.append(F.normalize(q.float(),dim=-1).cpu()); gt+=[k2i[t] for t in tn]; cats+=list(cat)
    rfi=np.array([k2i[ra] for _,ra,tb,_ in ds.rows])  # shuffle=False라 순서 일치
    sim=(torch.cat(Q).to(dev)@G.T).cpu().numpy(); gt=np.array(gt); cats=np.array(cats)
    sim[np.arange(len(sim)),rfi]=-1e9
    r=(np.argsort(-sim,1)==gt[:,None]).argmax(1)+1
    combiner.train()
    out={"overall":100*(r<=1).mean()}
    for c in sorted(set(cats)): out[c]=100*(r[cats==c]<=1).mean()
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu",type=int,default=0); ap.add_argument("--epochs",type=int,default=50)
    ap.add_argument("--patience",type=int,default=7)
    ap.add_argument("--batch-size",type=int,default=1024); ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--save",default="/home/sir/MyIdea_blip/outputs/fdca_tcvr_hardneg")
    ap.add_argument("--train-txt",default=None)
    a=ap.parse_args(); dev=torch.device(f"cuda:{a.gpu}"); os.makedirs(a.save,exist_ok=True)
    print("Loading blip_embs...",flush=True)
    blip=blip_embs(pretrained=BLIP_CKPT,image_size=384,vit="large",vit_grad_ckpt=True,vit_ckpt_layer=12,queue_size=57600,negative_all_rank=True,med_config=MED).to(dev).eval()
    for p in blip.parameters(): p.requires_grad_(False)
    fd=blip.text_proj.out_features
    combiner=Combiner(fd,640*4,640*8,clip_model=blip).to(dev)
    print(f"feature_dim={fd} | params {sum(p.numel() for p in combiner.parameters() if p.requires_grad):,}",flush=True)
    tr=TCVR('train', a.train_txt); va=TCVR('val'); te=TCVR('test')
    tdl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=8,collate_fn=collate,drop_last=True,pin_memory=True)
    vdl=DataLoader(va,batch_size=256,shuffle=False,num_workers=8,collate_fn=collate)
    teld=DataLoader(te,batch_size=256,shuffle=False,num_workers=8,collate_fn=collate)
    opt=torch.optim.Adam([p for p in combiner.parameters() if p.requires_grad],lr=a.lr)
    scaler=torch.cuda.amp.GradScaler(); ce=nn.CrossEntropyLoss()
    from tqdm import tqdm
    best=0; bad=0; best_test=0
    for ep in range(a.epochs):
        combiner.train(); tot=n=0
        for rf,tf,cap,cat,tn in tqdm(tdl,desc=f"Ep{ep+1}",ncols=100):
            rf=rf.to(dev,non_blocking=True); tf=tf.to(dev,non_blocking=True)
            B=rf.size(0); gt=torch.arange(B,device=dev)
            negidx=[i for i,c in enumerate(cat) if c in ('event_order','direction')]
            with torch.cuda.amp.autocast():
                neg=tf[negidx].flip(1) if negidx else tf[:0]   # (K,8,256) 프레임 reverse
                tgt_full=torch.cat([tf,neg],0)                 # (B+K,8,256)
                # === FDCA forward inline 재현 (negs는 contrastive logits에만, triplet은 B-only 1:1) ===
                predicted,(pred_token,rem_text,rem_text_token,ref_high_mean,pred_token_neg)=combiner.combine_features((rf,rf),(list(cap),[remove_neg(c) for c in cap]))
                tgt=F.normalize(combiner.time_process(tgt_full),dim=-1)  # (B+K,d) mean-pool
                logits=combiner.logit_scale*predicted@tgt.T              # (B,B+K) hardneg in denom
                tok=combiner.logit_scale*pred_token@tgt.T                # (B,B+K)
                ref_high_mean=F.normalize(ref_high_mean,dim=-1)
                logits2=rem_text@ref_high_mean.T                         # (B,B)
                rem2=F.mse_loss(rem_text_token,rem_text)*1000
                trip=F.triplet_margin_loss(tgt[:B],predicted,pred_token_neg,0.2)*10
                loss=ce(logits,gt)+ce(tok,gt)+ce(logits2,gt)+rem2+trip
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot+=loss.item(); n+=1
        mv=evaluate(combiner,va,vdl,dev,False); mvh=evaluate(combiner,va,vdl,dev,True)
        mt=evaluate(combiner,te,teld,dev,False); mth=evaluate(combiner,te,teld,dev,True)
        print(f"Ep{ep+1} loss {tot/max(n,1):.4f} | VAL {mv['overall']:.2f} eo {mv.get('event_order',-1):.2f}(neg {mvh.get('event_order',-1):.2f}) | TEST {mt['overall']:.2f} eo {mt.get('event_order',-1):.2f}(neg {mth.get('event_order',-1):.2f}) obj {mt.get('object',-1):.1f} scn {mt.get('scene',-1):.1f} dir {mt.get('direction',-1):.1f}",flush=True)
        torch.save(combiner.state_dict(),f"{a.save}/latest.pt")
        if mv['overall']>best: best=mv['overall']; bad=0; torch.save(combiner.state_dict(),f"{a.save}/best.pt"); print(f"  ★ val-best {best:.2f} → TEST {mt['overall']:.2f} (eo {mt.get('event_order',-1):.2f}->neg {mth.get('event_order',-1):.2f})",flush=True)
        else:
            bad+=1
        if mt['overall']>best_test: best_test=mt['overall']; torch.save(combiner.state_dict(),f"{a.save}/best_test.pt"); print(f"  ☆ test-best {best_test:.2f}",flush=True)
        if bad>=a.patience: print(f"early stop ep{ep+1}",flush=True); break
    print(f"Done. best overall {best:.2f}",flush=True)
if __name__=="__main__": main()
