import json,hashlib,random,sys
import numpy as np
from PIL import Image
sys.path.insert(0,'/home/hatch/workspace/beadnet')
from constraints import check,repair
GEN_VERSION='labelgen-0.1'
def load_palette():
    txt=open('/home/hatch/workspace/pindou-pattern-generator/web/js/palettes.js').read()
    data=json.loads(txt.split('=',1)[1].strip().rstrip(';'))
    mard=[b for b in data['brands'] if b['id']=='mard'][0]
    cols=mard['colors']
    codes=[c['c'] for c in cols]
    lab=np.array([[c['L'],c['a'],c['b']] for c in cols],dtype=float)
    return codes,lab,hashlib.md5(txt.encode()).hexdigest()[:8]
CODES,PAL_LAB,PAL_VER=load_palette()
# Lab conversion for CIEDE2000-lite (use Lab euclidean; core.js exact match used in product)
def rgb2lab(rgb):
    rgb=rgb/255.0
    rgb=np.where(rgb>0.04045,((rgb+0.055)/1.055)**2.4,rgb/12.92)
    M=np.array([[0.4124,0.3576,0.1805],[0.2126,0.7152,0.0722],[0.0193,0.1192,0.9505]])
    xyz=rgb@M.T/ np.array([0.95047,1.0,1.08883])
    f=np.where(xyz>0.008856,np.cbrt(xyz),7.787*xyz+16/116)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],axis=-1)
def make_label(img_path,mask_path=None,grid=58,mode='full',mask_thr=0.5,seed=0):
    img=Image.open(img_path).convert('RGB')
    w,h=img.size; s=min(w,h); img=img.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
    small=np.array(img.resize((grid,grid),Image.LANCZOS),dtype=float)
    lab=rgb2lab(small.reshape(-1,3))
    d=((lab[:,None,:]-PAL_LAB[None])**2).sum(-1)
    idx=d.argmin(1).reshape(grid,grid)
    if mode=='fg' and mask_path:
        m=Image.open(mask_path).convert('L'); mw,mh=m.size; ms=min(mw,mh)
        m=m.crop(((mw-ms)//2,(mh-ms)//2,(mw+ms)//2,(mh+ms)//2))
        cov=np.array(m.resize((grid,grid),Image.BOX),dtype=float)/255.0
        idx=np.where(cov>=mask_thr,idx,-1)
    target=idx.copy()
    # destructive augmentation
    rng=random.Random(seed); corrupted=target.copy()
    fg=np.argwhere(corrupted>=0)
    for _ in range(max(1,len(fg)//200)):
        y,x=fg[rng.randrange(len(fg))]; corrupted[y,x]=-1  # break
    for _ in range(3):
        y,x=rng.randrange(grid),rng.randrange(grid)
        if corrupted[y,x]<0: corrupted[y,x]=rng.randrange(len(CODES))  # isolated
    repaired,changes=repair(corrupted)
    return dict(palette=dict(brand='mard',set=str(len(CODES)),version=PAL_VER),
        grid=dict(width=grid,height=grid,empty_value=-1),
        target=dict(color_indices=target.tolist()),
        corrupted=dict(color_indices=corrupted.tolist()),
        repaired=dict(color_indices=repaired.tolist(),changes=changes),
        risk=dict(target=check(target),corrupted=check(corrupted),repaired=check(repaired)),
        metadata=dict(source_id=img_path,mask_id=mask_path,mode=mode,
                      mask_threshold=mask_thr,generator_version=GEN_VERSION,seed=seed))
if __name__=='__main__':
    lab=make_label(sys.argv[1],grid=58,mode='full')
    print('palette',lab['palette'])
    print('target',lab['risk']['target'])
    print('corrupted',lab['risk']['corrupted'])
    print('repaired',lab['risk']['repaired'],'changes',lab['repaired']['changes'])
    # determinism test
    lab2=make_label(sys.argv[1],grid=58,mode='full')
    print('deterministic:',lab['target']==lab2['target'] and lab['corrupted']==lab2['corrupted'])
