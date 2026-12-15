import os,sys,time,json
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
HERE=os.path.expanduser('~/workspace/beadformer-weights/arbitrary'); sys.path.insert(0,HERE)
import palette as pal, beadcore as bc
from model_v2 import BeadFormerV2
exec(open(os.path.join(HERE,'test_arbitrary.py')).read().split('LAB =')[0].split('def srgb_to_lab')[1].join(['def srgb_to_lab',''])) if False else None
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
avail=pal.SETS['avail_291'].copy()
black_idx=int(np.argmin(LAB[:,0]))  # 最暗色 = H7 黑
print('black_idx',black_idx,'Lab',LAB[black_idx],'RGB',RGB[black_idx])
IMG=os.path.expanduser('~/workspace/your_files/beadnet-v2/dataset/images/toonout_0000.jpg')
im=Image.open(IMG).convert('RGB').resize((192,192),Image.LANCZOS)
x=torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
av=torch.ones(1,291,dtype=torch.bool); mode=torch.zeros(1); budget=torch.zeros(1)
def load(path):
    m=BeadFormerV2(LAB); ck=torch.load(path,map_location='cpu',weights_only=False)
    sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    print(path, type(ck), list(ck.keys())[:5] if isinstance(ck,dict) else '')
    miss,unexp=m.load_state_dict(sd,strict=False); print(' missing',miss,'unexpected',unexp)
    m.eval(); return m
old=load(os.path.expanduser('~/workspace/beadformer-weights/beadformer_v3.pt'))
new=load(os.path.expanduser('~/workspace/beadformer-weights/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'))
gen=bc.LabelGenV2(LABP,avail,budget_colors=24)
def dilate(fg):
    p=np.pad(fg,1); return p[1:-1,1:-1]|p[:-2,1:-1]|p[2:,1:-1]|p[1:-1,:-2]|p[1:-1,2:]|p[:-2,:-2]|p[:-2,2:]|p[2:,:-2]|p[2:,2:]
def clean_isolated(idx,fg):
    # 移除无4邻居的孤立格
    p=np.pad(fg,1); nb=p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    fg2=fg&(nb>0); return idx,fg2
rows=[]; panels=[]
with torch.no_grad():
    for name,model in [('old',old),('new',new)]:
        for g in (29,32,52,58):
            t0=time.time(); lab,fg_logit,_=model(x,av,(g,g),mode,budget); tm=time.time()-t0
            pred=lab[0].permute(1,2,0).numpy().astype(np.float64); fg=fg_logit[0].numpy()>0
            out=gen.run(pred,fg,image_id=f'{name}{g}'); rec=out['record']; idx=out['idx']; ofg=out['fg']
            cm=F.adaptive_avg_pool2d(x*255.0,(g,g))[0].permute(1,2,0).numpy(); gt=srgb_to_lab(cm)
            dE_lab=float(bc.ciede2000(pred[fg],gt[fg]).mean())
            dE_bead=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean())
            row=dict(model=name,grid=g,beads=int(rec['beads']),colors=int(rec['colors_used']),dE_lab=round(dE_lab,2),dE_bead=round(dE_bead,2),t=round(tm,2))
            rows.append(row); print(row)
            if name=='new':
                # 黑边框: fg膨胀1格, 新增格填黑, 清孤立
                border=dilate(ofg)&~ofg
                idx2=idx.copy(); idx2[border]=black_idx; fg2=ofg|border
                idx2,fg2=clean_isolated(idx2,fg2)
                removed=int((ofg|border).sum()-fg2.sum())
                for label,ii,ff in [(f'new {g} orig beads={int(ofg.sum())}',idx,ofg),
                                    (f'new {g} black-border beads={int(fg2.sum())} (+{int(fg2.sum()-ofg.sum())})',idx2,fg2)]:
                    r=bc.render(ii,ff,RGB); r=np.where(ff[...,None],r,240).astype(np.uint8)
                    panels.append((label,r))
                print(f' border grid={g} orig={int(ofg.sum())} border_added={int(border.sum())} cleaned={removed} final={int(fg2.sum())}')
PW=360; cols=2; rn=(len(panels)+1)//2
canvas=Image.new('RGB',(cols*PW,rn*(PW+28)),(255,255,255)); dr=ImageDraw.Draw(canvas)
for i,(label,arr) in enumerate(panels):
    tile=Image.fromarray(arr).resize((PW,PW),Image.NEAREST)
    cx,cy=(i%cols)*PW,(i//cols)*(PW+28); canvas.paste(tile,(cx,cy+24)); dr.text((cx+6,cy+6),label,fill=(0,0,0))
out=os.path.expanduser('~/workspace/beadformer-weights/v3-black-border.png'); canvas.save(out); print('saved',out,canvas.size)
json.dump(rows,open(os.path.expanduser('~/workspace/beadformer-weights/black-border-results.json'),'w'),indent=1)
