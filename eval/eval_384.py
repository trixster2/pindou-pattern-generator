import os,sys,json,statistics,gc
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
MODELS={'old192':(load(os.path.expanduser('~/workspace/beadformer-weights/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt')),192),
        'new384':(load(os.path.expanduser('~/workspace/beadformer-weights/v3-384-result/beadformer_v3_384_best.pt')),384)}
av=torch.ones(1,291,dtype=torch.bool); mode=torch.zeros(1)
def isolated(fg):
    p=np.pad(fg,1); nb=p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    return int((fg&(nb==0)).sum())
def center_crop(im):
    w,h=im.size; s=min(w,h); return im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
def run_one(im0,grid,budget):
    # gt cell mean from 384 resize
    im384=im0.resize((384,384),Image.LANCZOS)
    x384=torch.tensor(np.array(im384).transpose(2,0,1)[None].astype(np.float32))/255.0
    cm=F.adaptive_avg_pool2d(x384*255.0,(grid,grid))[0].permute(1,2,0).numpy(); gt=srgb_to_lab(cm)
    gen=bc.LabelGenV2(LABP,avail,budget_colors=budget)
    res={}
    with torch.no_grad():
        for name,(model,sz) in MODELS.items():
            im=im0.resize((sz,sz),Image.LANCZOS)
            x=torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
            lab,fg_logit,_=model(x,av,(grid,grid),mode,torch.tensor([float(budget)]))
            pred=lab[0].permute(1,2,0).numpy().astype(np.float64); fg=fg_logit[0].numpy()>0
            out=gen.run(pred,fg,image_id='x'); idx=out['idx']; ofg=out['fg']
            dE=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean()) if ofg.any() else 99
            # lab dE over fg (model raw)
            dElab=float(bc.ciede2000(gt[fg],pred[fg]).mean()) if fg.any() else 99
            res[name]={'dE':round(dE,3),'dE_lab':round(dElab,3),'beads':int(ofg.sum()),
                       'colors':int(out['record']['colors_used']),'isolated':isolated(ofg),
                       'fg_frac':round(float(fg.mean()),3),'_idx':idx,'_fg':ofg}
    return res

# 1) real40
IMG=os.path.expanduser('~/workspace/beadformer-weights/real-eval-images')
manifest=json.load(open(os.path.join(IMG,'manifest.json')))
rows=[]; renders={}
for d in manifest:
    im=center_crop(Image.open(os.path.join(IMG,d['file'])).convert('RGB'))
    r=run_one(im,52,48)
    row={'file':d['file'],'category':d['category']}
    for n in MODELS:
        renders[(d['file'],n)]=(r[n].pop('_idx'),r[n].pop('_fg')); row[n]=r[n]
    rows.append(row); print(d['file'],d['category'],'old',row['old192']['dE'],row['old192']['beads'],'new',row['new384']['dE'],row['new384']['beads'],flush=True)
def summ(rows):
    s={'n':len(rows)}
    for n in MODELS:
        s[n]={k:[round(statistics.mean([r[n][k] for r in rows]),3),round(statistics.median([r[n][k] for r in rows]),3)] for k in ('dE','dE_lab','beads','colors','isolated')}
    s['wins_new']=sum(r['new384']['dE']<r['old192']['dE']-0.05 for r in rows)
    s['wins_old']=sum(r['old192']['dE']<r['new384']['dE']-0.05 for r in rows)
    s['tie']=len(rows)-s['wins_new']-s['wins_old']
    return s
summary={'all':summ(rows)}
for cat in sorted(set(r['category'] for r in rows)):
    summary[cat]=summ([r for r in rows if r['category']==cat])
print('REAL40',json.dumps(summary))

# 2) nailong
im1=center_crop(Image.open(os.path.expanduser('~/workspace/user/files/1000061770_0_fh1g.png')).convert('RGB'))
im2raw=Image.open(os.path.expanduser('~/workspace/user/files/1000061533_1_v7wy.jpg')).convert('RGB')
im2=center_crop(im2raw.crop((75,475,795,1125)))
im3=center_crop(Image.open(os.path.expanduser('~/workspace/user/files/1000061534_2_nb9j.png')).convert('RGB'))
nai=[]; nai_renders={}
for name,im in [('taishan',im1),('double',im2),('face',im3)]:
    r=run_one(im,52,48); row={'image':name}
    for n in MODELS:
        nai_renders[(name,n)]=(r[n].pop('_idx'),r[n].pop('_fg')); row[n]=r[n]
    nai.append(row); print('NAILONG',name,row,flush=True)

# 3) old-domain sentinel: S0 dataset val split unique images, 32 grid budget24
DS=os.path.expanduser('~/workspace/your_files/beadnet-v2/dataset')
seen={}; 
for line in open(os.path.join(DS,'samples.jsonl')):
    d=json.loads(line)
    if d['split']=='val' and d['source_id'] not in seen: seen[d['source_id']]=d
val=list(seen.values())
# stratify: all toonout val + twemoji to total 60
toon=[d for d in val if d['dataset']!='twemoji']; tw=[d for d in val if d['dataset']=='twemoji']
pick=(toon+tw)[:60]
print('sentinel pool',len(val),'toon',len(toon),'pick',len(pick))
srows=[]
for d in pick:
    im=Image.open(os.path.join(DS,d['image'])).convert('RGB')
    r=run_one(center_crop(im),32,24)
    row={'file':d['image'],'category':d['dataset']}
    for n in MODELS: r[n].pop('_idx'); r[n].pop('_fg'); row[n]=r[n]
    srows.append(row)
ssum={'all':summ(srows)}
for cat in sorted(set(r['category'] for r in srows)):
    ssum[cat]=summ([r for r in srows if r['category']==cat])
print('SENTINEL',json.dumps(ssum))

json.dump({'method':'52grid budget48 mode0, old192 vs new384, dE bead vs cell-mean CIEDE2000 over predicted fg; sentinel 32grid budget24 S0 val unique',
 'real40_summary':summary,'real40_rows':rows,'nailong':nai,'sentinel_summary':ssum,'sentinel_rows':srows},
 open(os.path.expanduser('~/workspace/beadformer-weights/finetune-384-eval.json'),'w'),indent=1,ensure_ascii=False)

# visual: nailong 3 + real picks (win/lose/median per cat subset) orig|old|new
rows_sorted=sorted(rows,key=lambda r:r['new384']['dE']-r['old192']['dE'])
picks=[('WIN',rows_sorted[0]),('WIN',rows_sorted[2]),('LOSE',rows_sorted[-1]),('LOSE',rows_sorted[-3]),
       ('MED',rows_sorted[len(rows_sorted)//2])]
PW=300; nrows=3+len(picks)
canvas=Image.new('RGB',(3*PW,nrows*(PW+28)),(255,255,255)); dr=ImageDraw.Draw(canvas)
def panel(i,label,im0,idxfg_old,idxfg_new,lo,ln):
    canvas.paste(im0.resize((PW,PW),Image.LANCZOS),(0,i*(PW+28)+24))
    dr.text((6,i*(PW+28)+5),label,fill=(0,0,0))
    for j,(idx,ofg) in enumerate([idxfg_old,idxfg_new]):
        arr=bc.render(idx,ofg,RGB); arr=np.where(ofg[...,None],arr,240).astype(np.uint8)
        canvas.paste(Image.fromarray(arr).resize((PW,PW),Image.NEAREST),((j+1)*PW,i*(PW+28)+24))
        dr.text(((j+1)*PW+6,i*(PW+28)+5),lo if j==0 else ln,fill=(0,0,0))
for i,(nm,im) in enumerate([('nailong-taishan',im1),('nailong-double',im2),('nailong-face',im3)]):
    r=nai[i]
    panel(i,nm,im,nai_renders[(nm.split('-')[1],'old192')],nai_renders[(nm.split('-')[1],'new384')],
          f"old192 dE={r['old192']['dE']} beads={r['old192']['beads']}",
          f"new384 dE={r['new384']['dE']} beads={r['new384']['beads']}")
for k,(tag,r) in enumerate(picks):
    im=center_crop(Image.open(os.path.join(IMG,r['file'])).convert('RGB'))
    panel(3+k,f"{tag} {r['file']} {r['category']}",im,renders[(r['file'],'old192')],renders[(r['file'],'new384')],
          f"old192 dE={r['old192']['dE']} beads={r['old192']['beads']}",
          f"new384 dE={r['new384']['dE']} beads={r['new384']['beads']}")
out=os.path.expanduser('~/workspace/beadformer-weights/finetune-384-eval.png'); canvas.save(out)
print('saved',out,canvas.size)
