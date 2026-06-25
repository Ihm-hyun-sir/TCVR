"""FDCA(CLIP) combiner를 LanguageBind 인코더로 TCVR 학습 (live text, raw total_x).
feature: image8 B_8_1024(8,1024)→768 proj.  text: LB text encoder(live) — total_x=raw last_hidden_state(공식 projected는 LB에선 학습 깨짐).
loss는 BLIP train_blip_fdca_tcvr와 동일(rem2 포함). gallery=mean. val+test 매 epoch, val-best/test-best 저장.
"""
import os, sys, argparse, hashlib, logging
from types import SimpleNamespace
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, '/home/sir/FDCA'); sys.path.insert(1, '/home/sir/LanguageBind')
import types as _types
_stub=_types.ModuleType('pytorch_transformers'); _stub.BertModel=_stub.BertConfig=_stub.BertTokenizer=object
sys.modules['pytorch_transformers']=_stub
from combiner import Combiner
log=logging.getLogger("fdca"); logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

I8  ='/home/sir/Dataset/LanguageBind_image8/B_8_1024'
PROJ=np.load('/home/sir/Dataset/LanguageBind_image8/modality_proj_image_W.npy').astype(np.float32)  # (768,1024)
NEG ='/home/sir/MyIdea_blip/annotations_neg'; CACHE='/home/sir/LanguageBind/cache_dir'
def stem(s): s=s.strip(); return hashlib.md5(s.encode()).hexdigest()[:16] if s.startswith('[') else Path(s).stem
def has(s): return os.path.exists(os.path.join(I8,f"{stem(s)}.npy"))
def load_feat(s): return torch.from_numpy(np.load(os.path.join(I8,f"{stem(s)}.npy")).astype(np.float32)@PROJ.T)  # (8,768)
def remove_neg(c):
    for x in ("instead of","not","rather than"): c=c.replace(x,"")
    return c

class LBClipWrap(nn.Module):   # live: encode_text가 모델 돌려 raw total_x 반환 (FDCA 관례)
    def __init__(self, lb, tokenizer):
        super().__init__()
        self.text_model=lb.modality_encoder['language']; self.text_proj=lb.modality_proj['language']
        self.tokenizer=tokenizer; self.end_id=tokenizer.eos_token_id; self.pad_id=tokenizer.pad_token_id
        self.visual=SimpleNamespace(output_dim=768); self.dtype=torch.float32
    def encode_text(self, text_ids):
        out=self.text_model(input_ids=text_ids, attention_mask=(text_ids!=self.pad_id).long())
        total_x=out.last_hidden_state.float()                        # (B,77,768) RAW
        eos=(text_ids==self.end_id).float().argmax(-1)
        pooled=self.text_proj(total_x[torch.arange(total_x.size(0)), eos])
        return pooled, total_x
    def tokenize(self, caps, device):
        return self.tokenizer(caps, padding='max_length', truncation=True, max_length=77, return_tensors='pt').input_ids.to(device)

class TCVR(Dataset):
    def __init__(self, split, path=None):
        self.rows=[]
        with open(path or f"{NEG}/{split}.txt") as f:
            next(f)
            for line in f:
                p=line.rstrip('\n').split('\t')
                if len(p)<6: continue
                cat,sa,sb,mod=p[1],p[3],p[4],p[5]
                if has(sa) and has(sb): self.rows.append((sa,sb,mod,cat))
        log.info(f"TCVR {split}: {len(self.rows):,}")
    def __len__(s): return len(s.rows)
    def __getitem__(s,i):
        rn,tn,cap,cat=s.rows[i]
        return load_feat(rn),load_feat(tn),cap,tn,rn
def collate(b):
    rf,tf,cap,tn,rn=zip(*b)
    return torch.stack(rf),torch.stack(tf),list(cap),list(tn),list(rn)

@torch.no_grad()
def evaluate(combiner, wrap, ds, dl, dev):
    combiner.eval(); names,seen=[],set()
    for rn,tn,_,_ in ds.rows:
        for x in (rn,tn):
            if x not in seen: seen.add(x); names.append(x)
    n2i={n:i for i,n in enumerate(names)}
    G=F.normalize(torch.stack([load_feat(n).mean(0) for n in names]).to(dev),dim=-1)
    Q,gt,rfi=[],[],[]
    for rf,tf,cap,tn,rn in dl:
        rf=rf.to(dev); ids=wrap.tokenize(list(cap),dev); ids_wo=wrap.tokenize([remove_neg(c) for c in cap],dev)
        q=combiner.combine_features((rf,rf),(ids,ids_wo))[0]
        Q.append(F.normalize(q.float(),dim=-1).cpu()); gt+=[n2i[t] for t in tn]; rfi+=[n2i[r] for r in rn]
    sim=(torch.cat(Q).to(dev)@G.T).cpu().numpy(); gt=np.array(gt); rfi=np.array(rfi)
    sim[np.arange(len(sim)),rfi]=-1e9
    ranks=(np.argsort(-sim,1)==gt[:,None]).argmax(1)+1; cats=np.array([r[3] for r in ds.rows])
    combiner.train()
    def rk(m,k): return 100*(ranks[m]<=k).mean() if m.sum() else -1
    allm=np.ones(len(ranks),bool)
    out={"overall":rk(allm,1),"R@5":rk(allm,5),"R@10":rk(allm,10),"R@50":rk(allm,50),"R@100":rk(allm,100)}
    for c in sorted(set(cats.tolist())): out[c]=rk(cats==c,1)
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu",type=int,default=0); ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--patience",type=int,default=7); ap.add_argument("--batch-size",type=int,default=1024)
    ap.add_argument("--lr",type=float,default=1e-4); ap.add_argument("--save-dir",default="/home/sir/MyIdea_LB/outputs/lb_fdca_tcvr_462vd")
    ap.add_argument("--train-txt",default=None)
    a=ap.parse_args(); dev=torch.device(f"cuda:{a.gpu}"); save=Path(a.save_dir); save.mkdir(parents=True,exist_ok=True)
    logging.getLogger().addHandler(logging.FileHandler(save/"train.log"))
    log.info(f"=== LB-FDCA TCVR (live raw text) | image8 768 | train={a.train_txt} ===")
    from languagebind import LanguageBind
    from languagebind.video.tokenization_video import LanguageBindVideoTokenizer
    lb=LanguageBind(clip_type={'image':'LanguageBind_Image'},cache_dir=CACHE).to(dev).eval()
    tk=LanguageBindVideoTokenizer.from_pretrained('LanguageBind/LanguageBind_Video_FT',cache_dir=CACHE)
    for p in lb.parameters(): p.requires_grad_(False)
    wrap=LBClipWrap(lb,tk).to(dev)
    combiner=Combiner(768,768*4,768*8,clip_model=wrap).to(dev)
    log.info(f"Combiner params {sum(p.numel() for p in combiner.parameters() if p.requires_grad):,}")
    tr=TCVR('train',a.train_txt); va=TCVR('val'); te=TCVR('test')
    tdl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=8,collate_fn=collate,drop_last=True)
    vdl=DataLoader(va,batch_size=a.batch_size,shuffle=False,num_workers=8,collate_fn=collate)
    teld=DataLoader(te,batch_size=a.batch_size,shuffle=False,num_workers=8,collate_fn=collate)
    opt=torch.optim.Adam([p for p in combiner.parameters() if p.requires_grad],lr=a.lr)
    ce=nn.CrossEntropyLoss(); scaler=torch.cuda.amp.GradScaler()
    from tqdm import tqdm; best=0.0; bad=0; best_test=0.0
    for ep in range(a.epochs):
        combiner.train(); tot=n=0
        for rf,tf,cap,tn,rn in tqdm(tdl,desc=f"Ep{ep+1}",ncols=90):
            rf=rf.to(dev); tf=tf.to(dev); B=rf.size(0); gt=torch.arange(B,device=dev)
            ids=wrap.tokenize(list(cap),dev); ids_wo=wrap.tokenize([remove_neg(c) for c in cap],dev)
            with torch.cuda.amp.autocast():
                predicted,(pred_token,rem_text,rem_text_token,ref_high_mean,pred_token_neg)=combiner.combine_features((rf,rf),(ids,ids_wo))
                tgt=F.normalize(combiner.time_process(tf),dim=-1)
                logits=combiner.logit_scale*predicted@tgt.T; tok=combiner.logit_scale*pred_token@tgt.T
                ref_high_mean=F.normalize(ref_high_mean,dim=-1); logits2=rem_text@ref_high_mean.T
                rem2=F.mse_loss(rem_text_token,rem_text)*1000
                trip=F.triplet_margin_loss(tgt[:B],predicted,pred_token_neg,0.2)*10
                loss=ce(logits,gt)+ce(tok,gt)+ce(logits2,gt)+rem2+trip
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot+=loss.item(); n+=1
        mv=evaluate(combiner,wrap,va,vdl,dev); mt=evaluate(combiner,wrap,te,teld,dev)
        log.info(f"Ep{ep+1} loss {tot/max(n,1):.4f} | VAL {mv['overall']:.2f} | TEST {mt['overall']:.2f} eo {mt.get('event_order',-1):.2f} dir {mt.get('direction',-1):.2f} obj {mt.get('object',-1):.1f} scn {mt.get('scene',-1):.1f}")
        ck={"epoch":ep+1,"combiner":combiner.state_dict(),"val":mv,"test":mt}; torch.save(ck,save/"latest.pt")
        if mv["overall"]>best:
            best=mv["overall"];bad=0;torch.save(ck,save/"best.pt"); log.info(f"  ★ val-best {best:.2f} → TEST {mt['overall']:.2f}")
        else:
            bad+=1
            if bad>=a.patience: break
        if mt["overall"]>best_test: best_test=mt["overall"];torch.save(ck,save/"best_test.pt"); log.info(f"  ☆ test-best {best_test:.2f}")
    log.info(f"Done. val-best {best:.2f} | test-best {best_test:.2f}")
if __name__=="__main__": main()
