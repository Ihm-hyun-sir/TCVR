"""573k event_order 미추출 멀티클립 blip1(8,256) 추출 (우리 서버).
저장키 = blip1_save_path(원본 src) = /home/sir/Dataset/blip1/multi/{md5(원본문자열)}.npy  (load_path와 일치)
프레임 로드는 sir2000->sir remap. 기존 blip1과 동일 연산(visual_encoder CLS -> vision_proj -> normalize).
실행(2-shard):
  CUDA_VISIBLE_DEVICES=2 python extract_blip1_eventorder.py --gpu 0 --shard 0 --nshard 2 --bs 16
  CUDA_VISIBLE_DEVICES=3 python extract_blip1_eventorder.py --gpu 0 --shard 1 --nshard 2 --bs 16
"""
import sys, os, json, argparse, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/sir/MyIdea_blip'); sys.path.insert(1,'/home/sir/FDCA/FDCA_BLIP')
import numpy as np, torch, torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from utils import blip1_load_path, blip1_save_path, load_frames_for_src
TXT="/home/sir/Dataset/total_annotations_train_573k.txt"
CKPT="/home/sir/.cache/torch/hub/checkpoints/model_large_retrieval_coco.pth"
MED="/home/sir/FDCA/FDCA_BLIP/configs/med_config.json"
RM=("/home/sir2000/Datasets/","/home/sir/Dataset/"); NF=8; IMG=384
tf=transforms.Compose([transforms.Resize((IMG,IMG),interpolation=InterpolationMode.BICUBIC),
    transforms.ToTensor(),transforms.Normalize((0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])
def remap(s): return s.replace(*RM)
def clips_exist(src):
    try: cl=json.loads(src.replace("'",'"'))
    except: return False
    return all(os.path.exists(remap(c[0] if isinstance(c,list) else c)) for c in cl if c)
def load(src):  # 원본 src -> remap해서 프레임. 저장은 원본키.
    fr=load_frames_for_src(remap(src),NF,tf)
    return torch.stack(fr) if len(fr)==NF else None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--gpu",type=int,default=0); ap.add_argument("--shard",type=int,default=0)
    ap.add_argument("--nshard",type=int,default=1); ap.add_argument("--bs",type=int,default=16)
    ap.add_argument("--workers",type=int,default=8)
    a=ap.parse_args(); dev=torch.device(f"cuda:{a.gpu}")
    (blip1_save_path("[\"x\"]").parent).mkdir(parents=True,exist_ok=True)  # multi/ 보장
    # 수집: event_order 멀티클립 미추출 & 추출가능
    seen=set(); todo=[]
    with open(TXT) as f:
        next(f)
        for line in f:
            p=line.rstrip('\n').split('\t')
            if len(p)<6 or p[1]!='event_order': continue
            for s in (p[3],p[4]):
                if not s.startswith('[') or s in seen: continue
                seen.add(s)
                if blip1_load_path(s) is not None: continue
                if not os.path.exists(blip1_save_path(s)) and clips_exist(s): todo.append(s)
    todo=sorted(todo)[a.shard::a.nshard]
    print(f"shard {a.shard}/{a.nshard} | todo={len(todo):,}",flush=True)
    from blip_model.blip_embs import blip_embs
    model=blip_embs(pretrained=CKPT,med_config=MED,vit='large',image_size=IMG,vit_grad_ckpt=True,
        vit_ckpt_layer=12,queue_size=57600,negative_all_rank=True).float().to(dev).eval()
    print("BLIP1-Large loaded.",flush=True)
    pool=ThreadPoolExecutor(max_workers=a.workers); t0=time.time(); ok=fail=0
    with torch.no_grad():
        for i in range(0,len(todo),a.bs):
            chunk=todo[i:i+a.bs]; loaded=list(pool.map(load,chunk))
            srcs=[s for s,t in zip(chunk,loaded) if t is not None]; ts=[t for t in loaded if t is not None]
            fail+=len(chunk)-len(srcs)
            if not srcs: continue
            x=torch.stack(ts).to(dev); B=len(srcs)
            embs=model.visual_encoder(x.view(B*NF,3,IMG,IMG))
            feats=F.normalize(model.vision_proj(embs[:,0,:]),dim=-1).view(B,NF,256).cpu().numpy()
            for s,fe in zip(srcs,feats):
                sp=blip1_save_path(s); sp.parent.mkdir(parents=True,exist_ok=True); np.save(sp,fe.astype(np.float32))
            ok+=B
            if (i//a.bs)%20==0:
                el=time.time()-t0; print(f"  {i+len(chunk):,}/{len(todo):,} ok={ok:,} fail={fail:,} {el:.0f}s ({ok/el if el else 0:.1f}/s)",flush=True)
    print(f"ALL DONE shard {a.shard} ok={ok:,} fail={fail:,} ({time.time()-t0:.0f}s)",flush=True)
if __name__=="__main__": main()
