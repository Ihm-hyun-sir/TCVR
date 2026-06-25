"""lb_fdca(CLIP image8 + FDCA combiner) hard-neg per-cat R@1/10/50/100. gallery=mean(order-blind) + flip-neg(eo/dir)."""
import sys, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/home/sir/MyIdea_LB')
import train_clip_fdca_tcvr as M    # LBClipWrap, Combiner, load_feat, remove_neg, TCVR, I8, PROJ
dev=torch.device("cuda:0")
CKPT="/home/sir/MyIdea_LB/outputs/lb_fdca_tcvr_462vd/best.pt"
CATS=['object','scene','attribute','finegrained_action','spatial_relation','direction','event_order']
FLIP=('event_order','direction')

from languagebind import LanguageBind
from languagebind.video.tokenization_video import LanguageBindVideoTokenizer
lb=LanguageBind(clip_type={'image':'LanguageBind_Image'},cache_dir=M.CACHE).to(dev).eval()
tk=LanguageBindVideoTokenizer.from_pretrained('LanguageBind/LanguageBind_Video_FT',cache_dir=M.CACHE)
for p in lb.parameters(): p.requires_grad_(False)
wrap=M.LBClipWrap(lb,tk).to(dev)
combiner=M.Combiner(768,768*4,768*8,clip_model=wrap).to(dev)
combiner.load_state_dict(torch.load(CKPT,map_location=dev)["combiner"]); combiner.eval()
te=M.TCVR('test')
from torch.utils.data import DataLoader
dl=DataLoader(te,batch_size=512,shuffle=False,num_workers=8,collate_fn=M.collate)

@torch.no_grad()
def run():
    names,seen=[],set()
    for rn,tn,_,_ in te.rows:
        for x in (rn,tn):
            if x not in seen: seen.add(x); names.append(x)
    n2i={n:i for i,n in enumerate(names)}
    G=[M.load_feat(n).mean(0) for n in names]           # mean-pool gallery
    # flip-neg (eo/dir 타겟): mean이라 사실상 동점이지만 충실히 추가
    negn,_s=[],set()
    for cat,sa,sb,mod in [(r[3],r[0],r[1],r[2]) for r in te.rows]:
        if cat in FLIP and sb not in _s: _s.add(sb); negn.append(sb)
    G+=[M.load_feat(n).flip(0).mean(0) for n in negn]
    G=F.normalize(torch.stack(G).to(dev),dim=-1)
    Q,gt,rfi,cats=[],[],[],[]
    for rf,tf,cap,tn,rn in dl:
        rf=rf.to(dev); ids=wrap.tokenize(list(cap),dev); ids_wo=wrap.tokenize([M.remove_neg(c) for c in cap],dev)
        q=combiner.combine_features((rf,rf),(ids,ids_wo))[0]
        Q.append(F.normalize(q.float(),dim=-1).cpu()); gt+=[n2i[t] for t in tn]; rfi+=[n2i[r] for r in rn]
    sim=(torch.cat(Q).to(dev)@G.T).cpu().numpy(); gt=np.array(gt); rfi=np.array(rfi)
    sim[np.arange(len(sim)),rfi]=-1e9
    r=(np.argsort(-sim,1)==gt[:,None]).argmax(1)+1; cats=np.array([x[3] for x in te.rows])
    def rk(m,k): return 100*(r[m]<=k).mean() if m.sum() else -1
    allm=np.ones(len(r),bool)
    print(f"\n### lb_fdca (hard-neg)")
    print(f"  {'cat':16s} {'R@1':>6} {'R@10':>6} {'R@50':>6} {'R@100':>6}")
    print(f"  {'ALL':16s} {rk(allm,1):6.2f} {rk(allm,10):6.2f} {rk(allm,50):6.2f} {rk(allm,100):6.2f}")
    for c in CATS: m=cats==c; print(f"  {c:16s} {rk(m,1):6.2f} {rk(m,10):6.2f} {rk(m,50):6.2f} {rk(m,100):6.2f}")
run()
