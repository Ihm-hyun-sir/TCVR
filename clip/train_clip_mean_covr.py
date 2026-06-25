"""LB image mean-pool, WebVid-CoVR. 구조=기존 TCVR LB mean-pool 그대로(VidProj frozen + Combiner, gallery=mean-pool).
text는 live(LanguageBind 텍스트 인코더). feature=WebVid_lb_image_8f(8,1024). hard-neg 없음. eval=test_clean R@{1,5,10,50}.
실행: CUDA_VISIBLE_DEVICES=N python train_clip_mean_covr.py --gpu 0
"""
import os, sys, argparse, logging
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
sys.path.insert(0,'/home/sir/MyIdea_LB'); sys.path.insert(1,'/home/sir/LanguageBind')
import types as _t; _st=_t.ModuleType('pytorch_transformers'); _st.BertModel=_st.BertConfig=_st.BertTokenizer=object; sys.modules['pytorch_transformers']=_st
import train_clip_mean_tcvr as LM     # VidProj, Combiner, info_nce
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"); log=logging.getLogger()
FEAT="/home/sir/Dataset/WebVid_lb_image_8f"; CSV="/home/sir/Dataset/webvid-covr"
PROJP="/home/sir/Dataset/LanguageBind_image8/modality_proj_image_W.npy"; CACHE="/home/sir/LanguageBind/cache_dir"
def vid(p): return str(p).split('/')[-1]
def bload(v):
    p=f"{FEAT}/{v}.npy"
    return torch.from_numpy(np.load(p).astype(np.float32)) if os.path.exists(p) else None   # (8,1024)

class LBText(nn.Module):     # live LB 텍스트 인코더 → last_hidden_state(77,768) + mask
    def __init__(s, lb, tk):
        super().__init__(); s.m=lb.modality_encoder['language']; s.tk=tk; s.pad=tk.pad_token_id
    def __call__(s, edits, dev):
        ids=s.tk(edits,padding='max_length',truncation=True,max_length=77,return_tensors='pt').input_ids.to(dev)
        out=s.m(input_ids=ids, attention_mask=(ids!=s.pad).long())
        return out.last_hidden_state.float(), (ids!=s.pad)

class DS(Dataset):
    def __init__(s, csv):
        import pandas as pd
        df=pd.read_csv(csv); s.rows=[]
        for r in df.itertuples():
            a,b,e=vid(r.pth1),vid(r.pth2),str(r.edit)
            if os.path.exists(f"{FEAT}/{a}.npy") and os.path.exists(f"{FEAT}/{b}.npy"):
                s.rows.append((a,b,e))
        log.info(f"{os.path.basename(csv)}: {len(s.rows):,}/{len(df):,}")
    def __len__(s): return len(s.rows)
    def __getitem__(s,i):
        a,b,e=s.rows[i]; return bload(a),bload(b),e,a,b
def coll(b):
    fa,fb,e,a,bb=zip(*b); return torch.stack(fa),torch.stack(fb),list(e),list(a),list(bb)

@torch.no_grad()
def evaluate(vp, model, txt, ds, dl, dev):
    vp.eval(); model.eval()
    keys,seen=[],set()
    for a,b,e in ds.rows:
        if b not in seen: seen.add(b); keys.append(b)
    k2i={k:i for i,k in enumerate(keys)}; G=[]
    for i in range(0,len(keys),256):
        fb=torch.stack([bload(k) for k in keys[i:i+256]]).to(dev)
        with autocast("cuda",dtype=torch.bfloat16): G.append(F.normalize(vp(fb).mean(1),dim=-1).float().cpu())
    G=torch.cat(G); Q,gt=[],[]
    for fa,fb,e,a,b in dl:
        fa=fa.to(dev); tt,tm=txt(list(e),dev)
        with autocast("cuda",dtype=torch.bfloat16): q=model.encode_query(vp(fa),tt,tm)
        Q.append(q.float().cpu()); gt+=[k2i[x] for x in b]
    sim=(torch.cat(Q)@G.T).numpy(); gt=np.array(gt)
    r=(np.argsort(-sim,1)==gt[:,None]).argmax(1)+1
    vp.train(); model.train()
    return {f"R@{k}":100*(r<=k).mean() for k in (1,5,10,50)}

def train(a):
    dev=torch.device(f"cuda:{a.gpu}"); save=os.path.abspath(a.save_dir); os.makedirs(save,exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(os.path.join(save,"train.log")))
    log.info(f"=== LB image mean-pool CoVR | feat={FEAT} (live text) ===")
    from languagebind import LanguageBind
    from languagebind.video.tokenization_video import LanguageBindVideoTokenizer
    lb=LanguageBind(clip_type={'image':'LanguageBind_Image'},cache_dir=CACHE).to(dev).eval()
    for p in lb.parameters(): p.requires_grad_(False)
    tk=LanguageBindVideoTokenizer.from_pretrained('LanguageBind/LanguageBind_Video_FT',cache_dir=CACHE)
    txt=LBText(lb,tk).to(dev)
    vp=LM.VidProj(PROJP,trainable=False).to(dev); model=LM.Combiner().to(dev)
    log.info(f"params combiner {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    tr=DS(f"{CSV}/webvid2m-covr_train.csv"); te=DS(f"{CSV}/webvid8m-covr_test_clean.csv")
    tdl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=a.num_workers,collate_fn=coll,drop_last=True)
    teld=DataLoader(te,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,collate_fn=coll)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,weight_decay=a.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs*len(tdl)); scaler=GradScaler("cuda")
    best=0.0
    for ep in range(a.epochs):
        vp.train(); model.train(); tot=n=0
        for fa,fb,e,a_,b_ in tqdm(tdl,desc=f"Ep{ep+1}",dynamic_ncols=True):
            fa=fa.to(dev); fb=fb.to(dev); tt,tm=txt(list(e),dev)
            with autocast("cuda",dtype=torch.bfloat16):
                gal=F.normalize(vp(fb).mean(1),dim=-1); q=model.encode_query(vp(fa),tt,tm)
                loss=LM.info_nce(model.logit_scale.exp().clamp(max=100)*q@gal.T)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot+=loss.item(); n+=1
        m=evaluate(vp,model,txt,te,teld,dev)
        log.info(f"Ep{ep+1} loss {tot/max(n,1):.4f} | TEST R@1 {m['R@1']:.2f} R@5 {m['R@5']:.2f} R@10 {m['R@10']:.2f} R@50 {m['R@50']:.2f}")
        ck={"epoch":ep+1,"model":model.state_dict(),"test":m}; torch.save(ck,os.path.join(save,"latest.pt"))
        if m["R@1"]>best: best=m["R@1"]; torch.save(ck,os.path.join(save,"best.pt")); log.info(f"  ★ best R@1 {best:.2f}")
    log.info(f"Done. best R@1 {best:.2f}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu",type=int,default=0); ap.add_argument("--batch-size",type=int,default=512)
    ap.add_argument("--epochs",type=int,default=20); ap.add_argument("--lr",type=float,default=1e-4)
    ap.add_argument("--weight-decay",type=float,default=1e-2); ap.add_argument("--num-workers",type=int,default=8)
    ap.add_argument("--save-dir",default="/home/sir/MyIdea_LB/outputs/lb_meanpool_covr")
    train(ap.parse_args())
if __name__=="__main__": main()
