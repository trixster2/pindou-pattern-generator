import os,sys,json,time
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort
OUT=os.path.expanduser('~/workspace/beadformer-weights/real-data-v3')
IMG=os.path.join(OUT,'images')
sys.path.insert(0,os.path.expanduser('~/workspace/beadformer-weights/arbitrary'))
import palette as pal
LABP=None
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
LABP=srgb_to_lab(lab_to_rgb(pal.LAB.astype(np.float64)))
CATS=['portrait','pet','food','landscape','street','anime_goods']
FULL={'landscape','street'}

def shard(sid,nshard):
    manifest=json.load(open(os.path.join(OUT,'manifest.json')))
    idxs=[i for i in range(len(manifest)) if i%nshard==sid]
    so=ort.SessionOptions(); so.intra_op_num_threads=1; so.inter_op_num_threads=1
    sess=ort.InferenceSession(os.path.expanduser('~/workspace/beadformer-weights/seg-models/isnet-general-use.onnx'),
        sess_options=so,providers=['CPUExecutionProvider'])
    iname=sess.get_inputs()[0].name
    os.makedirs(os.path.join(OUT,'shards'),exist_ok=True); os.makedirs(os.path.join(OUT,'images512'),exist_ok=True)
    res={}
    t0=time.time()
    for k,i in enumerate(idxs):
        r=manifest[i]
        im=Image.open(os.path.join(IMG,r['file'])).convert('RGB')
        w,h=im.size; s=min(w,h)
        crop=im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
        crop.resize((512,512),Image.LANCZOS).save(os.path.join(OUT,'images512',r['file']),quality=92)
        im=crop.resize((192,192),Image.LANCZOS)
        x=np.array(im)
        if r['category'] in FULL:
            res[i]=(x,np.zeros((192,192),np.uint8),np.zeros((512,512),np.uint8))
            continue
        big=im.resize((1024,1024),Image.LANCZOS)
        inp=(np.array(big).astype(np.float32)/255.0-0.5).transpose(2,0,1)[None]
        p=sess.run(None,{iname:inp})[0][0,0].astype(np.float64)
        p=(p-p.min())/(p.max()-p.min()+1e-8)
        m=np.array(Image.fromarray((p*255).astype(np.uint8)).resize((192,192),Image.BOX)).astype(np.float64)/255.0
        fg=(m>0.5).astype(np.uint8)
        m512=np.array(Image.fromarray((p*255).astype(np.uint8)).resize((512,512),Image.BOX)).astype(np.float64)/255.0
        res[i]=(x,fg,(m512>0.5).astype(np.uint8))
        if (k+1)%50==0: print(f'shard{sid} {k+1}/{len(idxs)} {time.time()-t0:.0f}s',flush=True)
    np.savez_compressed(os.path.join(OUT,'shards',f'shard{sid}.npz'),
        idx=np.array(sorted(res.keys())),
        x=np.stack([res[i][0] for i in sorted(res.keys())]),
        fg_seg=np.stack([res[i][1] for i in sorted(res.keys())]),fg512=np.stack([res[i][2] for i in sorted(res.keys())]))
    print(f'shard{sid} done {len(res)} {time.time()-t0:.0f}s',flush=True)

def assemble():
    manifest=json.load(open(os.path.join(OUT,'manifest.json')))
    N=len(manifest)
    x=np.zeros((N,192,192,3),np.uint8); fg_seg=np.zeros((N,192,192),np.uint8); fg512=np.zeros((N,512,512),np.uint8)
    for fn in sorted(os.listdir(os.path.join(OUT,'shards'))):
        z=np.load(os.path.join(OUT,'shards',fn))
        idx,xs,fgs,fg5=z['idx'],z['x'],z['fg_seg'],z['fg512']  # npz成员只取一次
        for j,i in enumerate(idx):
            x[i]=xs[j]; fg_seg[i]=fgs[j]; fg512[i]=fg5[j]
    fg=np.zeros_like(fg_seg); mode=np.zeros(N,np.int64); cat=np.zeros(N,np.int64)
    frac=fg_seg.reshape(N,-1).mean(1)
    for i,r in enumerate(manifest):
        cat[i]=CATS.index(r['category'])
        if r['category'] in FULL or frac[i]<0.03 or frac[i]>0.97:
            mode[i]=1; fg[i]=1
        else:
            mode[i]=0; fg[i]=fg_seg[i]
    lab=np.zeros((N,52,52,3),np.float32)  # 52格教师Lab（训练脚本由x实时算gt，此字段供核对）
    teacher52=np.zeros((N,52,52),np.int16); tfg52=np.zeros((N,52,52),np.uint8)
    for i in range(N):
        cm=np.array(Image.fromarray(x[i]).resize((52,52),Image.BOX)).astype(np.float64)
        lab[i]=srgb_to_lab(cm).astype(np.float32)
        gl=lab[i].reshape(-1,3).astype(np.float64)
        d=((gl[:,None,:]-LABP[None])**2).sum(-1)
        teacher52[i]=d.argmin(1).reshape(52,52)
        tfg52[i]=(np.array(Image.fromarray(fg[i]*255).resize((52,52),Image.BOX))>127)
        if (i+1)%500==0: print('labels',i+1,flush=True)
    rng=np.random.default_rng(42); split=np.zeros(N,np.int64)
    for c in range(len(CATS)):
        ids=np.where(cat==c)[0]; rng.shuffle(ids)
        split[ids[:max(1,int(len(ids)*0.1))]]=1
    dom=np.full(N,4,np.int64)
    path=os.path.join(OUT,'beadnet_real_v3.npz')
    np.savez_compressed(path,x=x,lab=lab,fg=fg,split=split,dom=dom,mode=mode,
        fg_seg=fg_seg,fg512=fg512,cat=cat,teacher52=teacher52,teacher_fg52=tfg52)
    stats={'n':int(N),'train':int((split==0).sum()),'val':int((split==1).sum()),
      'mode0_subject':int((mode==0).sum()),'mode1_full':int((mode==1).sum()),
      'by_cat':{CATS[c]:{'n':int((cat==c).sum()),'val':int(((cat==c)&(split==1)).sum()),
        'mode0':int(((cat==c)&(mode==0)).sum()),'seg_frac_mean':round(float(frac[cat==c].mean()),3)} for c in range(len(CATS))},
      'licenses':{},'sources':{}}
    for r in manifest:
        stats['licenses'][r['license']]=stats['licenses'].get(r['license'],0)+1
        stats['sources'][r['source']]=stats['sources'].get(r['source'],0)+1
    json.dump(stats,open(os.path.join(OUT,'stats.json'),'w'),indent=1,ensure_ascii=False)
    print(json.dumps(stats,indent=1,ensure_ascii=False)); print('saved',path,os.path.getsize(path)//1048576,'MB')
    # QC sheet: 4 per category
    picks=[]
    for c in range(len(CATS)):
        ids=np.where(cat==c)[0][:4]; picks+=list(ids)
    cell=192; sheet=Image.new('RGB',(cell*3,len(picks)*cell),'white'); dr=ImageDraw.Draw(sheet)
    rgb_pal=lab_to_rgb(LABP).astype(np.uint8)
    for row,i in enumerate(picks):
        sheet.paste(Image.fromarray(x[i]),(0,row*cell))
        ov=x[i].copy(); ov[fg[i]==0]=(ov[fg[i]==0]*0.25+np.array([255,0,0])*0.75).astype(np.uint8)
        sheet.paste(Image.fromarray(ov),(cell,row*cell))
        bead=np.full((52,52,3),255,np.uint8); bead[tfg52[i]>0]=rgb_pal[teacher52[i][tfg52[i]>0]]
        sheet.paste(Image.fromarray(bead).resize((cell,cell),Image.NEAREST),(cell*2,row*cell))
        dr.text((4,row*cell+4),f"{manifest[i]['category']} mode{mode[i]}",fill=(255,255,0))
    sheet.save(os.path.join(OUT,'qc-sheet.png'))
    print('qc saved',sheet.size)

if __name__=='__main__':
    if sys.argv[1]=='shard': shard(int(sys.argv[2]),int(sys.argv[3]))
    else: assemble()
