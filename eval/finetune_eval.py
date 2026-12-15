import os,sys,time,json,statistics
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
HERE=os.path.expanduser('~/workspace/beadformer-weights/arbitrary'); sys.path.insert(0,HERE)
import palette as pal, beadcore as bc
from model_v2 import BeadFormerV2
def srgb_to_lab(rgb):
    c=np.asarray(rgb,dtype=np.float64)/255.0
    lin=np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
    M=np.array([[0.4124564,0.3575761,0.1804375],[0.2126729,0.7151522,0.0721750],[0.0193339,0.1191920,0.9503041]])
    xyz=lin@M.T/np.array([0.95047,1.0,1.08883])
    f=np.where(xyz>0.008856,np.cbrt(np.maximum(xyz,0)),7.787*xyz+16/116)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)
def lab_to_rgb(lab):
    L,a,b=lab[...,0],lab[...,1],lab[...,2]
    fy=(L+16)/116;fx=fy+a/500;fz=fy-b/200
    finv=lambda t:np.where(t**3>0.008856,t**3,(t-16/116)/7.787)
    xyz=np.stack([finv(fx)*0.95047,finv(fy),finv(fz)*1.08883],-1)
    M=np.array([[3.2404542,-1.5371385,-0.4985314],[-0.9692660,1.8760108,0.0415560],[0.0556434,-0.2040259,1.0572252]])
    lin=np.clip(xyz@M.T,0,1);c=np.where(lin<=0.0031308,lin*12.92,1.055*lin**(1/2.4)-0.055)
    return np.clip(c*255,0,255)
LAB=pal.LAB.astype(np.float64); RGB=lab_to_rgb(LAB); LABP=srgb_to_lab(RGB)
LAB=pal.LAB.astype(np.float64); RGB=lab_to_rgb(LAB); LABP=srgb_to_lab(RGB)
avail=pal.SETS['avail_291'].copy()
DS=os.path.expanduser('~/workspace/your_files/beadnet-v2/dataset')
# collect val sources: prefer sample grid closest to 52 for teacher mask
best={}
for line in open(os.path.join(DS,'samples.jsonl')):
    if '"split": "val"' not in line: continue
    d=json.loads(line)
    score=abs(d['grid_hw'][0]-52)
    if d['source_id'] not in best or score<best[d['source_id']][0]:
        best[d['source_id']]=(score,d)
toon=sorted([v[1] for v in best.values() if v[1]['dataset']=='toonout'],key=lambda d:d['source_id'])
twe=sorted([v[1] for v in best.values() if v[1]['dataset']=='twemoji'],key=lambda d:d['source_id'])
# evenly sample 38 twemoji
idx=np.linspace(0,len(twe)-1,38).astype(int)
sel=toon+[twe[i] for i in idx]
print('selected',len(sel),'toonout',len(toon),'twemoji',38)
def load(path):
    m=BeadFormerV2(LAB); ck=torch.load(path,map_location='cpu',weights_only=False)
    sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    miss,unexp=m.load_state_dict(sd,strict=False); assert not miss and not unexp,(miss,unexp)
    m.eval(); return m
models={'old':load(os.path.expanduser('~/workspace/beadformer-weights/beadformer_v3.pt')),
        'new':load(os.path.expanduser('~/workspace/beadformer-weights/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'))}
gen=bc.LabelGenV2(LABP,avail,budget_colors=24)
av=torch.ones(1,291,dtype=torch.bool); mode=torch.zeros(1); budget=torch.zeros(1)
def isolated(fg):
    p=np.pad(fg,1); nb=p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    return int((fg&(nb==0)).sum())
rows=[]; renders={}
with torch.no_grad():
    for d in sel:
        im=Image.open(os.path.join(DS,d['image'])).convert('RGB').resize((192,192),Image.LANCZOS)
        x=torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
        cm=F.adaptive_avg_pool2d(x*255.0,(52,52))[0].permute(1,2,0).numpy(); gt=srgb_to_lab(cm)
        # teacher mask from target_codes resized nearest to 52
        gh,gw=d['grid_hw']; tc=np.array(d['target_codes']).reshape(gh,gw)
        tmask=np.array(Image.fromarray(((tc>=0)*255).astype(np.uint8)).resize((52,52),Image.NEAREST))>0
        row={'source':d['source_id'],'dataset':d['dataset'],'teacher_grid':gh}
        for name,model in models.items():
            lab,fg_logit,_=model(x,av,(52,52),mode,budget)
            pred=lab[0].permute(1,2,0).numpy().astype(np.float64); fg=fg_logit[0].numpy()>0
            out=gen.run(pred,fg,image_id='x'); idx=out['idx']; ofg=out['fg']
            dE=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean()) if ofg.any() else 99
            inter=(ofg&tmask).sum(); union=(ofg|tmask).sum()
            row[name]={'dE':round(dE,3),'beads':int(ofg.sum()),'colors':int(out['record']['colors_used']),
                       'isolated':isolated(ofg),'fgIoU_teacher':round(float(inter/union),4) if union else 0}
            renders[(d['source_id'],name)]=(idx.copy(),ofg.copy())
        rows.append(row)
        print(d['source_id'],d['dataset'],'old dE',row['old']['dE'],'new dE',row['new']['dE'],'IoU',row['old']['fgIoU_teacher'],row['new']['fgIoU_teacher'])
def agg(name,key,subset=None):
    vals=[r[name][key] for r in rows if subset is None or r['dataset']==subset]
    return round(statistics.mean(vals),3),round(statistics.median(vals),3)
summary={}
for subset in [None,'toonout','twemoji']:
    s={}
    for name in ('old','new'):
        s[name]={k:agg(name,k,subset) for k in ('dE','fgIoU_teacher','beads','isolated','colors')}
    sub=[r for r in rows if subset is None or r['dataset']==subset]
    s['n']=len(sub)
    s['dE_wins_new']=sum(r['new']['dE']<r['old']['dE']-0.05 for r in sub)
    s['dE_wins_old']=sum(r['old']['dE']<r['new']['dE']-0.05 for r in sub)
    s['dE_tie']=len(sub)-s['dE_wins_new']-s['dE_wins_old']
    s['iou_wins_new']=sum(r['new']['fgIoU_teacher']>r['old']['fgIoU_teacher']+0.005 for r in sub)
    s['iou_wins_old']=sum(r['old']['fgIoU_teacher']>r['new']['fgIoU_teacher']+0.005 for r in sub)
    summary[subset or 'all']=s
print(json.dumps(summary,indent=1))
json.dump({'summary':summary,'rows':rows},open(os.path.expanduser('~/workspace/beadformer-weights/finetune-eval.json'),'w'),indent=1)
# representative: 3 biggest new wins, 3 biggest new losses (by dE)
rows_sorted=sorted(rows,key=lambda r:r['new']['dE']-r['old']['dE'])
picks=[('WIN',r) for r in rows_sorted[:3]]+[('LOSE',r) for r in rows_sorted[-3:]]
PW=300; canvas=Image.new('RGB',(3*PW,len(picks)*(PW+30)),(255,255,255)); dr=ImageDraw.Draw(canvas)
for i,(tag,r) in enumerate(picks):
    d=best[r['source']][1]
    im=Image.open(os.path.join(DS,d['image'])).convert('RGB').resize((PW,PW),Image.LANCZOS)
    canvas.paste(im,(0,i*(PW+30)+26)); dr.text((6,i*(PW+30)+6),f"{tag} {r['source']} {r['dataset']}",fill=(0,0,0))
    for j,name in enumerate(('old','new')):
        idx,ofg=renders[(r['source'],name)]
        arr=bc.render(idx,ofg,RGB); arr=np.where(ofg[...,None],arr,240).astype(np.uint8)
        canvas.paste(Image.fromarray(arr).resize((PW,PW),Image.NEAREST),((j+1)*PW,i*(PW+30)+26))
        dr.text(((j+1)*PW+6,i*(PW+30)+6),f"{name} dE={r[name]['dE']} beads={r[name]['beads']} IoU={r[name]['fgIoU_teacher']}",fill=(0,0,0))
out=os.path.expanduser('~/workspace/beadformer-weights/finetune-eval.png'); canvas.save(out); print('saved',out,canvas.size)
