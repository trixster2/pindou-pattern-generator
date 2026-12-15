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
IMG=os.path.expanduser('~/workspace/beadformer-weights/real-eval-images')
manifest=json.load(open(os.path.join(IMG,'manifest.json')))
def load(path):
    m=BeadFormerV2(LAB); ck=torch.load(path,map_location='cpu',weights_only=False)
    sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    miss,unexp=m.load_state_dict(sd,strict=False); assert not miss and not unexp,(miss,unexp)
    m.eval(); return m
models={'old':load(os.path.expanduser('~/workspace/beadformer-weights/beadformer_v3.pt')),
        'new':load(os.path.expanduser('~/workspace/beadformer-weights/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'))}
gen=bc.LabelGenV2(LABP,avail,budget_colors=24)
av=torch.ones(1,291,dtype=torch.bool); mode=torch.zeros(1); budget=torch.tensor([24.0])
def isolated(fg):
    p=np.pad(fg,1); nb=p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    return int((fg&(nb==0)).sum())
def center_crop(im):
    w,h=im.size; s=min(w,h); return im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
rows=[]; renders={}
with torch.no_grad():
    for d in manifest:
        im=center_crop(Image.open(os.path.join(IMG,d['file'])).convert('RGB')).resize((192,192),Image.LANCZOS)
        x=torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
        cm=F.adaptive_avg_pool2d(x*255.0,(52,52))[0].permute(1,2,0).numpy(); gt=srgb_to_lab(cm)
        row={'file':d['file'],'category':d['category'],'title':d['title'],'license':d['license']}
        for name,model in models.items():
            lab,fg_logit,_=model(x,av,(52,52),mode,budget)
            pred=lab[0].permute(1,2,0).numpy().astype(np.float64); fg=fg_logit[0].numpy()>0
            out=gen.run(pred,fg,image_id='x'); idx=out['idx']; ofg=out['fg']
            dE=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean()) if ofg.any() else 99
            # also full-frame dE treating empty as white, to penalize over/under mask
            full_idx=np.where(ofg,idx,0)
            row[name]={'dE':round(dE,3),'beads':int(ofg.sum()),'colors':int(out['record']['colors_used']),'isolated':isolated(ofg)}
            renders[(d['file'],name)]=(idx.copy(),ofg.copy())
        rows.append(row); print(d['file'],d['category'],'old',row['old']['dE'],row['old']['beads'],'new',row['new']['dE'],row['new']['beads'])
def agg(name,key,subset=None):
    vals=[r[name][key] for r in rows if subset is None or r['category']==subset]
    return [round(statistics.mean(vals),3),round(statistics.median(vals),3)]
cats=[None]+sorted(set(r['category'] for r in rows))
summary={}
for subset in cats:
    sub=[r for r in rows if subset is None or r['category']==subset]
    s={'n':len(sub)}
    for name in ('old','new'):
        s[name]={k:agg(name,k,subset) for k in ('dE','beads','isolated','colors')}
    s['dE_wins_new']=sum(r['new']['dE']<r['old']['dE']-0.05 for r in sub)
    s['dE_wins_old']=sum(r['old']['dE']<r['new']['dE']-0.05 for r in sub)
    s['dE_tie']=len(sub)-s['dE_wins_new']-s['dE_wins_old']
    summary[subset or 'all']=s
print(json.dumps(summary,indent=1))
json.dump({'method':'Openverse CC0/CC-BY/CC-BY-SA, center-crop square, 52x52 budget24 mode0(remove bg), model cond budget=24, LabelGenV2 budget24, dE bead vs cell-mean CIEDE2000 over predicted fg',
 'summary':summary,'rows':rows,'manifest':'real-eval-images/manifest.json'},
 open(os.path.expanduser('~/workspace/beadformer-weights/finetune-eval-real.json'),'w'),indent=1,ensure_ascii=False)
# representative: biggest win, biggest loss, median, plus one per category closest to category mean diff
rows_sorted=sorted(rows,key=lambda r:r['new']['dE']-r['old']['dE'])
picks=[('WIN',rows_sorted[0]),('WIN',rows_sorted[1]),('LOSE',rows_sorted[-1]),('LOSE',rows_sorted[-2])]
for cat in sorted(set(r['category'] for r in rows)):
    sub=[r for r in rows if r['category']==cat]
    med=statistics.median([r['new']['dE']-r['old']['dE'] for r in sub])
    picks.append((cat.upper(),min(sub,key=lambda r:abs((r['new']['dE']-r['old']['dE'])-med))))
# dedupe keep order, max 8
seen=set(); uniq=[]
for t,r in picks:
    if r['file'] in seen: continue
    seen.add(r['file']); uniq.append((t,r))
picks=uniq[:8]
PW=280; canvas=Image.new('RGB',(3*PW,len(picks)*(PW+30)),(255,255,255)); dr=ImageDraw.Draw(canvas)
for i,(tag,r) in enumerate(picks):
    im=center_crop(Image.open(os.path.join(IMG,r['file'])).convert('RGB')).resize((PW,PW),Image.LANCZOS)
    canvas.paste(im,(0,i*(PW+30)+26)); dr.text((6,i*(PW+30)+6),f"{tag} {r['file']} {r['category']}",fill=(0,0,0))
    for j,name in enumerate(('old','new')):
        idx,ofg=renders[(r['file'],name)]
        arr=bc.render(idx,ofg,RGB); arr=np.where(ofg[...,None],arr,240).astype(np.uint8)
        canvas.paste(Image.fromarray(arr).resize((PW,PW),Image.NEAREST),((j+1)*PW,i*(PW+30)+26))
        dr.text(((j+1)*PW+6,i*(PW+30)+6),f"{name} dE={r[name]['dE']} beads={r[name]['beads']} iso={r[name]['isolated']}",fill=(0,0,0))
out=os.path.expanduser('~/workspace/beadformer-weights/finetune-eval-real.png'); canvas.save(out); print('saved',out,canvas.size,'picks',[r['file'] for _,r in picks])
