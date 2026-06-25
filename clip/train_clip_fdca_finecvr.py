"""FDCA(CLIP) combiner를 LanguageBind(ViT-L/14) 인코더로 FineCVR 학습.
video: LB image (8,768) projected (비정규화)  /  text: LB text encoder (live, clip_model 래핑).
clip_feature_dim=768. FDCA /home/sir/FDCA/combiner.py(CLIP 버전) 사용.
"""
import os, sys, json, csv, argparse, time
from types import SimpleNamespace
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, '/home/sir/FDCA')
sys.path.insert(1, '/home/sir/LanguageBind')
# combiner.py가 pytorch_transformers(Bert)를 import만 하고 안 쓰므로 stub으로 우회
import types as _types
_stub = _types.ModuleType('pytorch_transformers')
_stub.BertModel = _stub.BertConfig = _stub.BertTokenizer = object
sys.modules['pytorch_transformers'] = _stub
from combiner import Combiner

LB768 = '/home/sir/Dataset/LanguageBind_image_768'
ANN = '/home/sir/Dataset/annotations'
CACHE = '/home/sir/LanguageBind/cache_dir'

def remove_neg(c):
    for x in ("instead of","not","rather than"): c = c.replace(x,"")
    return c
def load_feat(name):
    p = os.path.join(LB768, f"{name}.npy")
    return torch.from_numpy(np.load(p).astype(np.float32)) if os.path.exists(p) else None  # (8,768) 비정규화

# ---- LanguageBind를 FDCA clip_model 인터페이스로 래핑 ----
class LBClipWrap(nn.Module):
    def __init__(self, lb, tokenizer):
        super().__init__()
        self.text_model = lb.modality_encoder['language']
        self.text_proj  = lb.modality_proj['language']
        self.tokenizer  = tokenizer
        self.end_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id
        self.visual = SimpleNamespace(output_dim=768)
        self.dtype = torch.float32
    def encode_text(self, text_ids):
        attn = (text_ids != self.pad_id).long()
        out = self.text_model(input_ids=text_ids, attention_mask=attn)
        total_x = out.last_hidden_state.float()                       # (B,77,768) per-token
        eos = (text_ids == self.end_id).float().argmax(-1)
        pooled = self.text_proj(total_x[torch.arange(total_x.size(0)), eos])   # (B,768)
        return pooled, total_x
    def tokenize(self, caps, device):
        enc = self.tokenizer(caps, padding='max_length', truncation=True, max_length=77, return_tensors='pt')
        return enc.input_ids.to(device)

class FineCVR(Dataset):
    def __init__(self, split):
        fn = "train_remaped.txt" if split=='train' else "test_remaped.txt"
        import pandas as pd
        df = pd.read_table(os.path.join(ANN, fn), names=['idx','ref','target','cap','source','cid'], header=None, quoting=csv.QUOTE_NONE)
        self.id2name = json.load(open(os.path.join(ANN, f"id2vdoname_{'train' if split=='train' else 'test'}.json")))
        ex = lambda n: os.path.exists(os.path.join(LB768, f"{n}.npy"))
        self.rows = []
        for _, r in df.iterrows():
            rn, tn = self.id2name.get(str(r['ref'])), self.id2name.get(str(r['target']))
            if rn and tn and ex(rn) and ex(tn): self.rows.append((rn, tn, str(r['cap'])))
        print(f"FineCVR {split}: {len(self.rows)}/{len(df)}", flush=True)
    def __len__(s): return len(s.rows)
    def __getitem__(s, i):
        rn, tn, cap = s.rows[i]
        return load_feat(rn), load_feat(tn), cap, tn, rn
def collate(b):
    rf, tf, cap, tn, rn = zip(*b)
    return torch.stack(rf), torch.stack(tf), list(cap), list(tn), list(rn)

@torch.no_grad()
def evaluate(combiner, wrap, ds, dl, dev):
    combiner.eval()
    names, seen = [], set()
    for rn, tn, _ in ds.rows:
        for x in (rn, tn):
            if x not in seen: seen.add(x); names.append(x)
    n2i = {n:i for i,n in enumerate(names)}
    G = F.normalize(torch.stack([load_feat(n).mean(0) for n in names]).to(dev), dim=-1)  # mean-pool target
    Q, gt, rfi, cats, cids = [], [], [], [], []
    for rf, tf, cap, tn, rn in dl:
        rf = rf.to(dev)
        ids = wrap.tokenize(list(cap), dev); ids_wo = wrap.tokenize([remove_neg(c) for c in cap], dev)
        q = combiner.combine_features((rf, rf), (ids, ids_wo))[0]
        Q.append(F.normalize(q.float(), dim=-1).cpu()); gt += [n2i[t] for t in tn]; rfi += [n2i[r] for r in rn]
    sim = (torch.cat(Q).to(dev) @ G.T).cpu().numpy(); gt = np.array(gt); rfi = np.array(rfi)
    sim[np.arange(len(sim)), rfi] = -1e9
    ranks = (np.argsort(-sim,1) == gt[:,None]).argmax(1) + 1
    combiner.train()
    return {f"R@{k}": 100*(ranks<=k).mean() for k in (1,5,10,50)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=999); ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--save", default="/home/sir/MyIdea_LB/outputs/lb_fdca_finecvr")
    ap.add_argument("--train-txt", default=None)  # FineCVR uses *_remaped via split
    a = ap.parse_args(); dev = torch.device(f"cuda:{a.gpu}"); os.makedirs(a.save, exist_ok=True)
    from languagebind import LanguageBind
    from languagebind.video.tokenization_video import LanguageBindVideoTokenizer
    lb = LanguageBind(clip_type={'image':'LanguageBind_Image'}, cache_dir=CACHE).to(dev).eval()
    tk = LanguageBindVideoTokenizer.from_pretrained('LanguageBind/LanguageBind_Video_FT', cache_dir=CACHE)
    for p in lb.parameters(): p.requires_grad_(False)
    wrap = LBClipWrap(lb, tk).to(dev)
    print(f"LBClipWrap end_id={wrap.end_id} pad_id={wrap.pad_id} out_dim=768", flush=True)
    combiner = Combiner(768, 768*4, 768*8, clip_model=wrap).to(dev)
    print(f"Combiner params {sum(p.numel() for p in combiner.parameters() if p.requires_grad):,}", flush=True)
    tr = FineCVR('train'); va = FineCVR('val')
    tdl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=8, collate_fn=collate, drop_last=True)
    vdl = DataLoader(va, batch_size=a.batch_size, shuffle=False, num_workers=8, collate_fn=collate)
    opt = torch.optim.Adam([p for p in combiner.parameters() if p.requires_grad], lr=a.lr)
    ce = nn.CrossEntropyLoss(); scaler = torch.cuda.amp.GradScaler()
    from tqdm import tqdm; best=0; bad=0
    for ep in range(a.epochs):
        combiner.train(); tot=n=0
        for rf, tf, cap, tn, rn in tqdm(tdl, desc=f"Ep{ep+1}", ncols=90):
            rf = rf.to(dev); tf = tf.to(dev); B = rf.size(0)
            ids = wrap.tokenize(list(cap), dev); ids_wo = wrap.tokenize([remove_neg(c) for c in cap], dev)
            with torch.cuda.amp.autocast():
                logits, token_logits, logits2, trip = combiner((rf, rf), (ids, ids_wo), (tf, tf))
                gt = torch.arange(B, device=dev)
                loss = ce(logits, gt) + ce(token_logits, gt) + ce(logits2, gt) + trip
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item(); n += 1
        m = evaluate(combiner, wrap, va, vdl, dev)
        print(f"Ep{ep+1} loss {tot/max(n,1):.4f} | R@1 {m['R@1']:.2f} R@5 {m['R@5']:.2f} R@10 {m['R@10']:.2f} R@50 {m['R@50']:.2f}", flush=True)
        torch.save(combiner.state_dict(), f"{a.save}/latest.pt")
        if m['R@1'] > best: best=m['R@1']; bad=0; torch.save(combiner.state_dict(), f"{a.save}/best.pt"); print(f"  ★ best R@1 {best:.2f}", flush=True)
        else:
            bad += 1
            if bad >= a.patience: break
    print(f"Done. best R@1 {best:.2f}", flush=True)
if __name__=="__main__": main()
