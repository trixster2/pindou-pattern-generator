import os,sys,json,statistics
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
HERE=os.path.expanduser('~/workspace/beadformer-weights/arbitrary'); sys.path.insert(0,HERE)
import palette as pal, beadcore as bc
from model_v2 import BeadFormerV2
exec(open(os.path.expanduser('~/workspace/beadformer-weights/finetune_eval.py')).read().split('LAB=pal.LAB')[0].split('from model_v2 import BeadFormerV2')[1])
LAB=pal.LAB.astype(np.float64); RGB=lab_to_rgb(LAB); LABP=srgb_to_lab(RGB)
avail=pal.SETS['avail_291'].copy()
torch.set_num_threads(4)
def load(path):
    m=BeadFormerV2(LAB); ck=torch.load(path,map_location='cpu',weights_only=False)
    sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    miss,unexp=m.load_state_dict(sd,strict=False); assert not miss and not unexp,(miss,unexp)
    m.eval(); return m
B=os.path.expanduser('~/workspace/beadformer-weights')
MODELS={'old192':(load(f'{B}/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'),192),
 '384':(load(f'{B}/v3-384-result/beadformer_v3_384_best.pt'),384),
 'face':(load(f'{B}/v3-face-result/best.pt'),384)}
av=torch.ones(1,291,dtype=torch.bool); mode=torch.zeros(1)
def isolated(fg):
    p=np.pad(fg,1); nb=p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    return int((fg&(nb==0)).sum())
def cc(im):
    w,h=im.size; s=min(w,h); return im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
def run_one(im0,grid=52,budget=48):
    im384=im0.resize((384,384),Image.LANCZOS)
    x384=torch.tensor(np.array(im384).transpose(2,0,1)[None].astype(np.float32))/255.0
    cm=F.adaptive_avg_pool2d(x384*255.0,(grid,grid))[0].permute(1,2,0).numpy(); gt=srgb_to_lab(cm)
    gen=bc.LabelGenV2(LABP,avail,budget_colors=budget); res={}
    with torch.no_grad():
        for name,(model,sz) in MODELS.items():
            im=im0.resize((sz,sz),Image.LANCZOS)
            x=torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
            lab,fg_logit,_=model(x,av,(grid,grid),mode,torch.tensor([float(budget)]))
            pred=lab[0].permute(1,2,0).numpy().astype(np.float64); fg=fg_logit[0].numpy()>0
            out=gen.run(pred,fg,image_id='x'); idx=out['idx']; ofg=out['fg']
            dE=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean()) if ofg.any() else 99
            dElab=float(bc.ciede2000(gt[fg],pred[fg]).mean()) if fg.any() else 99
            res[name]={'dE':round(dE,3),'dE_lab':round(dElab,3),'beads':int(ofg.sum()),
              'colors':int(out['record']['colors_used']),'isolated':isolated(ofg),
              'fg_frac':round(float(fg.mean()),3),'_idx':idx,'_fg':ofg}
    return res
IMG=f'{B}/real-eval-images'
items=[]
for i in range(8):
    items.append((f'portrait_{i:02d}',cc(Image.open(f'{IMG}/portrait_{i:02d}.jpg').convert('RGB'))))
U=os.path.expanduser('~/workspace/user/files')
items.append(('nailong-taishan',cc(Image.open(f'{U}/1000061770_0_fh1g.png').convert('RGB'))))
im2=Image.open(f'{U}/1000061533_1_v7wy.jpg').convert('RGB')
items.append(('nailong-double',cc(im2.crop((75,475,795,1125)))))
items.append(('nailong-face',cc(Image.open(f'{U}/1000061534_2_nb9j.png').convert('RGB'))))
rows=[]; renders={}
for name,im in items:
    r=run_one(im); row={'image':name}
    for n in MODELS:
        renders[(name,n)]=(r[n].pop('_idx'),r[n].pop('_fg')); row[n]=r[n]
    rows.append(row); print(name,{n:(row[n]['dE'],row[n]['beads']) for n in MODELS},flush=True)
def summ(rs):
    s={'n':len(rs)}
    for n in MODELS:
        s[n]={k:round(statistics.mean([r[n][k] for r in rs]),3) for k in ('dE','dE_lab','beads','colors','isolated')}
    return s
summary={'portrait8':summ(rows[:8]),'nailong3':summ(rows[8:]),'all11':summ(rows)}
print(json.dumps(summary,ensure_ascii=False))
json.dump({'method':'52grid budget48 mode0 old192 vs 384 vs face384, dE bead vs cell-mean CIEDE2000 over predicted fg',
 'summary':summary,'rows':rows},open(f'{B}/finetune-face-eval.json','w'),indent=1,ensure_ascii=False)
PW=320; canvas=Image.new('RGB',(4*PW,len(items)*(PW+28)),(255,255,255)); dr=ImageDraw.Draw(canvas)
for i,(name,im) in enumerate(items):
    y=i*(PW+28); canvas.paste(im.resize((PW,PW),Image.LANCZOS),(0,y+24)); dr.text((6,y+5),name,fill=(0,0,0))
    for j,n in enumerate(MODELS):
        idx,ofg=renders[(name,n)]; arr=bc.render(idx,ofg,RGB); arr=np.where(ofg[...,None],arr,240).astype(np.uint8)
        canvas.paste(Image.fromarray(arr).resize((PW,PW),Image.NEAREST),((j+1)*PW,y+24))
        dr.text(((j+1)*PW+6,y+5),f"{n} dE={rows[i][n]['dE']} beads={rows[i][n]['beads']} col={rows[i][n]['colors']}",fill=(0,0,0))
out=f'{B}/finetune-face-eval.png'; canvas.save(out); print('saved',out,canvas.size)
