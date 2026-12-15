import os, sys, json, time
import numpy as np
from PIL import Image, ImageDraw
import torch, torch.nn.functional as F
BASE=os.path.expanduser('~/workspace/beadformer-weights')
sys.path.insert(0, os.path.join(BASE,'arbitrary'))
from model_v2 import BeadFormerV2
import palette as pal
torch.set_num_threads(4)
LAB=np.load(os.path.join(BASE,'arbitrary/assets/palette_lab.npy')).astype(np.float64)
m=BeadFormerV2(LAB)
ck=torch.load(os.path.join(BASE,'v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'),map_location='cpu',weights_only=False)
sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
print('load', m.load_state_dict(sd, strict=True)); m.eval()

def srgb_to_lab(rgb):
    c=rgb.astype(np.float64)/255.0
    lin=np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
    M=np.array([[0.4124564,0.3575761,0.1804375],[0.2126729,0.7151522,0.0721750],[0.0193339,0.1191920,0.9503041]])
    xyz=(lin@M.T)/np.array([0.95047,1.0,1.08883])
    f=np.where(xyz>0.008856,np.cbrt(np.maximum(xyz,1e-12)),7.787*xyz+16/116)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)
def lab_to_rgb(lab):
    fy=(lab[...,0]+16)/116; fx=fy+lab[...,1]/500; fz=fy-lab[...,2]/200
    def inv(f): return np.where(f**3>0.008856,f**3,(f-16/116)/7.787)
    xyz=np.stack([inv(fx)*0.95047,inv(fy),inv(fz)*1.08883],-1)
    Minv=np.linalg.inv(np.array([[0.4124564,0.3575761,0.1804375],[0.2126729,0.7151522,0.0721750],[0.0193339,0.1191920,0.9503041]]))
    lin=xyz@Minv.T
    c=np.where(lin<=0.0031308,12.92*lin,1.055*np.maximum(lin,0)**(1/2.4)-0.055)
    return np.clip(c*255,0,255)
# CIEDE2000 numpy
def de00(l1,l2):
    L1,a1,b1=l1[...,0],l1[...,1],l1[...,2]; L2,a2,b2=l2[...,0],l2[...,1],l2[...,2]
    C1=np.hypot(a1,b1); C2=np.hypot(a2,b2); Cb=(C1+C2)/2
    G=0.5*(1-np.sqrt(Cb**7/(Cb**7+25**7)))
    a1p=(1+G)*a1; a2p=(1+G)*a2
    C1p=np.hypot(a1p,b1); C2p=np.hypot(a2p,b2)
    h1=np.degrees(np.arctan2(b1,a1p))%360; h2=np.degrees(np.arctan2(b2,a2p))%360
    dL=L2-L1; dC=C2p-C1p
    dh=np.where(C1p*C2p==0,0,np.where(np.abs(h2-h1)<=180,h2-h1,np.where(h2-h1>180,h2-h1-360,h2-h1+360)))
    dH=2*np.sqrt(C1p*C2p)*np.sin(np.radians(dh)/2)
    Lb=(L1+L2)/2; Cbp=(C1p+C2p)/2
    hb=np.where(C1p*C2p==0,h1+h2,np.where(np.abs(h1-h2)<=180,(h1+h2)/2,np.where(h1+h2<360,(h1+h2+360)/2,(h1+h2-360)/2)))
    T=1-0.17*np.cos(np.radians(hb-30))+0.24*np.cos(np.radians(2*hb))+0.32*np.cos(np.radians(3*hb+6))-0.20*np.cos(np.radians(4*hb-63))
    dt=30*np.exp(-(((hb-275)/25)**2)); Rc=2*np.sqrt(Cbp**7/(Cbp**7+25**7))
    Sl=1+0.015*(Lb-50)**2/np.sqrt(20+(Lb-50)**2); Sc=1+0.045*Cbp; Sh=1+0.015*Cbp*T
    Rt=-np.sin(np.radians(2*dt))*Rc
    return np.sqrt((dL/Sl)**2+(dC/Sc)**2+(dH/Sh)**2+Rt*(dC/Sc)*(dH/Sh))

man=json.load(open(os.path.join(BASE,'real-data-v3/manifest.json')))
z=np.load(os.path.join(BASE,'real-data-v3/beadnet_real_v3.npz'))
split,mode,cat,fg512=z['split'],z['mode'],z['cat'],z['fg512']
CATS=['portrait','pet','food','landscape','street','anime_goods']
picks=[]
for c in range(6):
    ids=[i for i in range(len(man)) if split[i]==1 and cat[i]==c][:6]
    picks+=ids
print('picks',len(picks),picks)
imgs512=[np.array(Image.open(os.path.join(BASE,'real-data-v3/images512',man[i]['file'])).convert('RGB')) for i in picks]

results={}
sheet_rows=[]
for grid in [52,78]:
    # gt
    gts=[]; fgs=[]
    for k,i in enumerate(picks):
        cm=np.array(Image.fromarray(imgs512[k]).resize((grid,grid),Image.BOX)).astype(np.float64)
        gts.append(srgb_to_lab(cm))
        if mode[i]==1: fgs.append(np.ones((grid,grid),bool))
        else: fgs.append(np.array(Image.fromarray(fg512[i]*255).resize((grid,grid),Image.BOX))>127)
    for inp in [192,384,512]:
        des=[]; ious=[]; t0=time.time(); outs=[]
        for s in range(0,len(picks),4):
            batch=picks[s:s+4]
            xs=np.stack([np.array(Image.fromarray(imgs512[s+j]).resize((inp,inp),Image.LANCZOS)) for j in range(len(batch))])
            x=torch.tensor(xs.transpose(0,3,1,2).astype(np.float32)/255.0)
            av=torch.ones(len(batch),291,dtype=torch.bool)
            with torch.no_grad():
                lab,fg,_=m(x,av,grid,torch.tensor(mode[batch].astype(np.float32)),torch.zeros(len(batch)))
            lab=lab.permute(0,2,3,1).numpy(); fgp=fg.numpy()>0
            outs.append((lab,fgp))
            for j in range(len(batch)):
                d=de00(lab[j],gts[s+j]); mk=fgs[s+j]
                des.append(float(d[mk].mean()))
                inter=(fgp[j]&mk).sum(); union=(fgp[j]|mk).sum()
                ious.append(float(inter/max(union,1)))
        dt=(time.time()-t0)/len(picks)
        results[f'grid{grid}_in{inp}']=dict(dE=round(float(np.mean(des)),3),fgIoU=round(float(np.mean(ious)),3),sec_per_img_cpu=round(dt,2),
            per_cat_dE={CATS[c]:round(float(np.mean([des[k] for k,i in enumerate(picks) if cat[i]==c])),2) for c in range(6)})
        print(grid,inp,results[f'grid{grid}_in{inp}'],flush=True)
        if grid==78:
            sheet_rows.append((inp,np.concatenate([o[0] for o in outs]),np.concatenate([o[1] for o in outs])))
# visual sheet: first pick of portrait/pet/food/anime_goods, grid78, orig |192|384|512 bead nearest palette
rgb_pal=lab_to_rgb(srgb_to_lab(lab_to_rgb(LAB))).astype(np.uint8)
show=[0,6,12,30]
cell=234
sheet=Image.new('RGB',(cell*4,cell*len(show)),'white'); dr=ImageDraw.Draw(sheet)
for r,k in enumerate(show):
    sheet.paste(Image.fromarray(imgs512[k]).resize((cell,cell)),(0,r*cell))
    dr.text((4,r*cell+4),CATS[cat[picks[k]]],fill=(255,255,0))
    for c,(inp,labs,fgps) in enumerate(sheet_rows):
        lab=labs[k].reshape(-1,3)
        idx=((lab[:,None,:]-LAB[None])**2).sum(-1).argmin(1).reshape(78,78)
        bead=np.full((78,78,3),255,np.uint8); bead[fgps[k]]=rgb_pal[idx[fgps[k]]]
        sheet.paste(Image.fromarray(bead).resize((cell,cell),Image.NEAREST),((c+1)*cell,r*cell))
        dr.text(((c+1)*cell+4,r*cell+4),f'in{inp}',fill=(255,0,0))
out=os.path.expanduser('~/workspace/proactivity/384-zero-shot')
sheet.save(os.path.join(out,'zero-shot-384.png'))
json.dump(results,open(os.path.join(out,'results.json'),'w'),indent=1,ensure_ascii=False)
print(json.dumps(results,indent=1,ensure_ascii=False))
