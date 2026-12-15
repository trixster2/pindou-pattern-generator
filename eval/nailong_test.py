import os,sys,json,time
from collections import deque
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
import onnxruntime as ort
HERE=os.path.expanduser('~/workspace/beadformer-weights/arbitrary'); sys.path.insert(0,HERE)
import palette as pal, beadcore as bc
from model_v2 import BeadFormerV2
exec(open(os.path.expanduser('~/workspace/beadformer-weights/finetune_eval.py')).read().split('LAB=pal.LAB')[0].split('from model_v2 import BeadFormerV2')[1])
LAB=pal.LAB.astype(np.float64); RGB=lab_to_rgb(LAB); LABP=srgb_to_lab(RGB)
avail=pal.SETS['avail_291'].copy()
black_idx=int(np.argmin(LAB[:,0]))
def load(path):
    m=BeadFormerV2(LAB); ck=torch.load(path,map_location='cpu',weights_only=False)
    sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    miss,unexp=m.load_state_dict(sd,strict=False); assert not miss and not unexp
    m.eval(); return m
old=load(os.path.expanduser('~/workspace/beadformer-weights/beadformer_v3.pt'))
new=load(os.path.expanduser('~/workspace/beadformer-weights/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'))
gen=bc.LabelGenV2(LABP,avail,budget_colors=24)
av=torch.ones(1,291,dtype=torch.bool); mode=torch.zeros(1); budget=torch.tensor([24.0])
sess=ort.InferenceSession(os.path.expanduser('~/workspace/beadformer-weights/seg-models/isnet-general-use.onnx'),providers=['CPUExecutionProvider'])
iname=sess.get_inputs()[0].name
def seg_mask(im192):
    im=im192.resize((1024,1024),Image.LANCZOS)
    x=np.array(im).astype(np.float32)/255.0; x=(x-0.5)/1.0; x=x.transpose(2,0,1)[None]
    out=sess.run(None,{iname:x})[0]; p=out[0,0].astype(np.float64)
    p=(p-p.min())/(p.max()-p.min()+1e-8)
    m=np.array(Image.fromarray((p*255).astype(np.uint8)).resize((52,52),Image.BOX)).astype(np.float64)/255.0
    return m>0.5
def trad_fg(gt):
    # edge flood fill: background = border-connected cells close to border median color
    border=np.concatenate([gt[0],gt[-1],gt[:,0],gt[:,-1]])
    med=np.median(border,axis=0)
    dist=np.sqrt(((gt-med)**2).sum(-1))
    cand=dist<18
    bg=np.zeros((52,52),bool); dq=deque()
    for i in range(52):
        for j in (0,51):
            if cand[i,j] and not bg[i,j]: bg[i,j]=True; dq.append((i,j))
            if cand[j,i] and not bg[j,i]: bg[j,i]=True; dq.append((j,i))
    while dq:
        i,j=dq.popleft()
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
            ni,nj=i+di,j+dj
            if 0<=ni<52 and 0<=nj<52 and cand[ni,nj] and not bg[ni,nj]:
                bg[ni,nj]=True; dq.append((ni,nj))
    return ~bg
def dilate(fg):
    p=np.pad(fg,1); return p[1:-1,1:-1]|p[:-2,1:-1]|p[2:,1:-1]|p[1:-1,:-2]|p[1:-1,2:]|p[:-2,:-2]|p[:-2,2:]|p[2:,:-2]|p[2:,2:]
def clean(idx,fg):
    p=np.pad(fg,1); nb=p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    return idx,fg&(nb>0)
def center_crop(im):
    w,h=im.size; s=min(w,h); return im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
# prepare images
im1=center_crop(Image.open(os.path.expanduser('~/workspace/user/files/1000061770_0_fh1g.png')).convert('RGB'))
im2raw=Image.open(os.path.expanduser('~/workspace/user/files/1000061533_1_v7wy.jpg')).convert('RGB')
im2=center_crop(im2raw.crop((75,475,795,1125)))
images=[('nailong-taishan',im1),('nailong-double-crop',im2)]
rows=[]; panels=[]
with torch.no_grad():
    for name,im0 in images:
        im=im0.resize((192,192),Image.LANCZOS)
        x=torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
        cm=F.adaptive_avg_pool2d(x*255.0,(52,52))[0].permute(1,2,0).numpy(); gt=srgb_to_lab(cm)
        results={}
        # traditional: cell-mean lab as pred
        results['traditional']=(gt.copy(),trad_fg(gt))
        for mn,model in (('old',old),('new',new)):
            lab,fg_logit,_=model(x,av,(52,52),mode,budget)
            results[mn]=(lab[0].permute(1,2,0).numpy().astype(np.float64),fg_logit[0].numpy()>0)
        results['new+ISNet']=(results['new'][0],seg_mask(im))
        row={'image':name}
        row_panels=[(f'{name} orig',np.array(im0.resize((312,312),Image.LANCZOS)))]
        for mn,(pred,fg) in results.items():
            out=gen.run(pred,fg,image_id='x'); idx=out['idx']; ofg=out['fg']
            dE=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean()) if ofg.any() else 99
            # black border version
            border=dilate(ofg)&~ofg; idx2=idx.copy(); idx2[border]=black_idx; fg2=ofg|border
            idx2,fg2=clean(idx2,fg2)
            row[mn]={'dE':round(dE,3),'beads':int(ofg.sum()),'colors':int(out['record']['colors_used']),
                     'beads_blackborder':int(fg2.sum())}
            arr=bc.render(idx2,fg2,RGB); arr=np.where(fg2[...,None],arr,255).astype(np.uint8)
            row_panels.append((f'{mn}+black dE={dE:.2f} beads={int(ofg.sum())}->{int(fg2.sum())}',arr))
            print(name,mn,row[mn],flush=True)
        rows.append(row); panels.append(row_panels)
PW=340; cols=5
canvas=Image.new('RGB',(cols*PW,2*(PW+30)),(255,255,255)); dr=ImageDraw.Draw(canvas)
for i,row_panels in enumerate(panels):
    for j,(label,arr) in enumerate(row_panels):
        canvas.paste(Image.fromarray(arr.astype(np.uint8)).resize((PW,PW),Image.NEAREST if j>0 else Image.LANCZOS),(j*PW,i*(PW+30)+26))
        dr.text((j*PW+6,i*(PW+30)+6),label,fill=(0,0,0))
out=os.path.expanduser('~/workspace/beadformer-weights/nailong-test.png'); canvas.save(out)
print('saved',out,canvas.size)
json.dump(rows,open(os.path.expanduser('~/workspace/beadformer-weights/nailong-test.json'),'w'),indent=1,ensure_ascii=False)
