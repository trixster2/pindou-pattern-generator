import os,sys,json,statistics,time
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
IMG=os.path.expanduser('~/workspace/beadformer-weights/real-eval-images')
manifest=json.load(open(os.path.join(IMG,'manifest.json')))
def load(path):
    m=BeadFormerV2(LAB); ck=torch.load(path,map_location='cpu',weights_only=False)
    sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    miss,unexp=m.load_state_dict(sd,strict=False); assert not miss and not unexp
    m.eval(); return m
model=load(os.path.expanduser('~/workspace/beadformer-weights/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'))
gen=bc.LabelGenV2(LABP,avail,budget_colors=24)
av=torch.ones(1,291,dtype=torch.bool); mode=torch.zeros(1); budget=torch.tensor([24.0])
sess=ort.InferenceSession(os.path.expanduser('~/workspace/beadformer-weights/seg-models/isnet-general-use.onnx'),providers=['CPUExecutionProvider'])
iname=sess.get_inputs()[0].name; print('seg input',sess.get_inputs()[0].shape)
def seg_mask(im192):
    im=im192.resize((1024,1024),Image.LANCZOS)
    x=np.array(im).astype(np.float32)/255.0
    x=(x-0.5)/1.0
    x=x.transpose(2,0,1)[None]
    t0=time.time(); out=sess.run(None,{iname:x})[0]; dt=time.time()-t0
    p=out[0,0].astype(np.float64)
    p=(p-p.min())/(p.max()-p.min()+1e-8)
    # downsample 1024->52 area-ish via PIL
    m=np.array(Image.fromarray((p*255).astype(np.uint8)).resize((52,52),Image.BOX)).astype(np.float64)/255.0
    return m>0.5, dt, p
def isolated(fg):
    p=np.pad(fg,1); nb=p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    return int((fg&(nb==0)).sum())
def center_crop(im):
    w,h=im.size; s=min(w,h); return im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
rows=[]; renders={}; seg_times=[]
with torch.no_grad():
    for d in manifest:
        im=center_crop(Image.open(os.path.join(IMG,d['file'])).convert('RGB')).resize((192,192),Image.LANCZOS)
        x=torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
        cm=F.adaptive_avg_pool2d(x*255.0,(52,52))[0].permute(1,2,0).numpy(); gt=srgb_to_lab(cm)
        lab,fg_logit,_=model(x,av,(52,52),mode,budget)
        pred=lab[0].permute(1,2,0).numpy().astype(np.float64); fg_model=fg_logit[0].numpy()>0
        fg_seg,dt,_=seg_mask(im); seg_times.append(dt)
        row={'file':d['file'],'category':d['category']}
        for name,fg in (('model',fg_model),('seg',fg_seg),('inter',fg_model&fg_seg),('union',fg_model|fg_seg)):
            if fg.sum()<10: fg=fg_model
            out=gen.run(pred,fg,image_id='x'); idx=out['idx']; ofg=out['fg']
            dE=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean()) if ofg.any() else 99
            row[name]={'dE':round(dE,3),'beads':int(ofg.sum()),'colors':int(out['record']['colors_used']),'isolated':isolated(ofg),'fg_raw':int(fg.sum())}
            renders[(d['file'],name)]=(idx.copy(),ofg.copy())
        inter=(fg_model&fg_seg).sum(); union=(fg_model|fg_seg).sum()
        row['iou_model_seg']=round(float(inter/union),3) if union else 0
        row['seg_time']=round(dt,2)
        rows.append(row); print(d['file'],d['category'],'model',row['model']['dE'],row['model']['beads'],'seg',row['seg']['dE'],row['seg']['beads'],'iou',row['iou_model_seg'],f"{dt:.1f}s",flush=True)
def agg(name,key,subset=None):
    vals=[r[name][key] for r in rows if subset is None or r['category']==subset]
    return [round(statistics.mean(vals),3),round(statistics.median(vals),3)]
summary={}
for subset in [None]+sorted(set(r['category'] for r in rows)):
    sub=[r for r in rows if subset is None or r['category']==subset]
    s={'n':len(sub),'iou_model_seg':round(statistics.mean([r['iou_model_seg'] for r in sub]),3)}
    for name in ('model','seg','inter','union'):
        s[name]={k:agg(name,k,subset) for k in ('dE','beads','isolated','colors')}
    summary[subset or 'all']=s
print(json.dumps(summary,indent=1)); print('seg time mean',statistics.mean(seg_times))
json.dump({'method':'ISNet-general-use (rembg) mask replace FG, new weights lab, 52x52 budget24','summary':summary,'rows':rows,'seg_time_mean':statistics.mean(seg_times)},
 open(os.path.expanduser('~/workspace/beadformer-weights/seg-eval.json'),'w'),indent=1,ensure_ascii=False)
# picks: biggest bead reduction, biggest increase, median iou, per category
rs=sorted(rows,key=lambda r:r['seg']['beads']-r['model']['beads'])
picks=[('SEG-CUTS',rs[0]),('SEG-CUTS',rs[1]),('SEG-ADDS',rs[-1]),('SEG-ADDS',rs[-2])]
for cat in sorted(set(r['category'] for r in rows)):
    sub=[r for r in rows if r['category']==cat]
    picks.append((cat.upper(),min(sub,key=lambda r:abs(r['iou_model_seg']-statistics.median([x['iou_model_seg'] for x in sub])))))
seen=set(); uniq=[]
for t,r in picks:
    if r['file'] in seen: continue
    seen.add(r['file']); uniq.append((t,r))
picks=uniq[:8]
PW=260; canvas=Image.new('RGB',(4*PW,len(picks)*(PW+30)),(255,255,255)); dr=ImageDraw.Draw(canvas)
for i,(tag,r) in enumerate(picks):
    im=center_crop(Image.open(os.path.join(IMG,r['file'])).convert('RGB')).resize((PW,PW),Image.LANCZOS)
    canvas.paste(im,(0,i*(PW+30)+26)); dr.text((6,i*(PW+30)+6),f"{tag} {r['file']} {r['category']} iou={r['iou_model_seg']}",fill=(0,0,0))
    for j,name in enumerate(('model','seg','inter')):
        idx,ofg=renders[(r['file'],name)]
        arr=bc.render(idx,ofg,RGB); arr=np.where(ofg[...,None],arr,240).astype(np.uint8)
        canvas.paste(Image.fromarray(arr).resize((PW,PW),Image.NEAREST),((j+1)*PW,i*(PW+30)+26))
        dr.text(((j+1)*PW+6,i*(PW+30)+6),f"{name} dE={r[name]['dE']} beads={r[name]['beads']}",fill=(0,0,0))
out=os.path.expanduser('~/workspace/beadformer-weights/seg-eval.png'); canvas.save(out); print('saved',out,canvas.size)
