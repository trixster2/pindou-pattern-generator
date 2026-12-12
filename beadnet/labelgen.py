import json,hashlib,random,subprocess,base64,sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from beadnet.constraints import check,repair,REPAIR_VERSION
GEN_VERSION='labelgen-0.3'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def core_quantize(img_rgba,grid,max_colors=None,cell=4):
    req=dict(rgba_b64=base64.b64encode(img_rgba.tobytes()).decode(),
             grid=grid,cell_size=cell,mode='mean',max_colors=max_colors)
    out=subprocess.run(['node',str(ROOT/'beadnet/core_adapter.js')],
        input=json.dumps(req),capture_output=True,text=True)
    if out.returncode: raise RuntimeError(out.stderr[:500])
    r=json.loads(out.stdout)
    return np.array(r['idx']).reshape(grid,grid),np.array(r['delta']).reshape(grid,grid),r['codes']
def inject_color_noise(grid,rng,n=20):
    g=grid.copy(); fg=np.argwhere(g>=0)
    if len(fg)==0: return g,dict(op='color_noise',failed=True)
    before=len(set(g[g>=0].tolist())); changed=0
    for _ in range(n):
        y,x=fg[rng.randrange(len(fg))]; new=rng.randrange(291)
        if new!=g[y,x]: g[y,x]=new; changed+=1
    assert changed>0
    return g,dict(op='color_noise',changed=changed,
                  colors_before=before,colors_after=len(set(g[g>=0].tolist())))
def inject_isolated(grid,rng):
    g=grid.copy(); H,W=g.shape
    if H<3 or W<3: return g,dict(op='inject_isolated',pos=None,failed=True,reason='grid_too_small')
    for _ in range(200):
        y,x=rng.randrange(1,H-1),rng.randrange(1,W-1)
        if g[y,x]<0 and (g[y-1:y+2,x-1:x+2]<0).all():
            g[y,x]=rng.randrange(291)
            assert check(g)['isolated']>check(grid)['isolated']
            return g,dict(op='inject_isolated',pos=[y,x])
    return g,dict(op='inject_isolated',pos=None,failed=True)
def break_bridge(grid,rng):
    g=grid.copy(); fg=g>=0
    from beadnet.constraints import articulation
    ys,xs=np.where(articulation(fg))
    if len(ys)==0: return g,dict(op='break_bridge',pos=None,failed=True)
    i=rng.randrange(len(ys)); y,x=int(ys[i]),int(xs[i]); g[y,x]=-1
    assert check(g)['components']>check(grid)['components']
    return g,dict(op='break_bridge',pos=[y,x])
def make_label(img_path,mask_path=None,grid=58,mode='full',mask_thr=0.5,seed=0,max_colors=12,split='train'):
    if mode=='fg' and not mask_path: raise ValueError('mode=fg requires mask_path')
    img=Image.open(img_path).convert('RGBA'); w,h=img.size; s=min(w,h)
    box=((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2)
    img=img.crop(box).resize((grid*4,grid*4),Image.LANCZOS)
    idx,delta,codes=core_quantize(img,grid,max_colors=max_colors)
    if mode=='fg':
        m=Image.open(mask_path).convert('L')
        if m.size!=(w,h): raise ValueError(f'mask size {m.size} != image {(w,h)}')
        cov=np.array(m.crop(box).resize((grid,grid),Image.BOX),float)/255.0
        idx=np.where(cov>=mask_thr,idx,-1)
    target=idx; rng=random.Random(seed); log=[]
    if mode=='fg':
        corrupted,entry=inject_isolated(target,rng); log.append(entry)
        corrupted,entry=break_bridge(corrupted,rng); log.append(entry)
    else:
        corrupted,entry=inject_color_noise(target,rng); log.append(entry)
    repaired,changes=repair(corrupted)
    pal=ROOT/'web/js/palettes.js'
    return dict(palette=dict(brand='mard',set='291',palette_sha256=sha(pal)),
        grid=dict(width=grid,height=grid,empty_value=-1),
        target=dict(color_indices=target.tolist(),delta=delta.tolist()),
        corrupted=dict(color_indices=corrupted.tolist()),
        repaired=dict(color_indices=repaired.tolist(),changes=changes),
        risk=dict(target=check(target,per_cell=True),corrupted=check(corrupted,per_cell=True),
                  repaired=check(repaired,per_cell=True)),
        metadata=dict(source_id=str(img_path),source_sha256=sha(img_path),
            mask_id=str(mask_path) if mask_path else None,
            mask_sha256=sha(mask_path) if mask_path else None,
            mode=mode,mask_threshold=mask_thr,crop_box=list(box),
            resize_method='LANCZOS',quantization_method='core.js quantize mean',
            color_metric='CIEDE2000',max_colors=max_colors,split=split,
            generator_version=GEN_VERSION,repair_version=REPAIR_VERSION,core_sha256=sha(ROOT/'web/js/core.js'),
            seed=seed,augmentation_log=log))
if __name__=='__main__':
    lab=make_label(sys.argv[1],grid=58,mode='full')
    for k in ('target','corrupted','repaired'):
        r=lab['risk'][k]; print(k,{x:r[x] for x in ('beads','colors','isolated','endpoint_count','components','risk_score')})
    print('aug',lab['metadata']['augmentation_log'])
    lab2=make_label(sys.argv[1],grid=58,mode='full')
    print('deterministic:',lab['target']['color_indices']==lab2['target']['color_indices']
          and lab['corrupted']==lab2['corrupted'])
