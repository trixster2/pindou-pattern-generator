import os,sys,json,gzip,time,statistics,shutil
import numpy as np
from PIL import Image
import onnx
from onnx import numpy_helper
import onnxruntime as ort
B=os.path.expanduser('~/workspace/beadformer-weights'); A=os.path.expanduser('~/workspace/ts-spaces/pin-dou-sheng-cheng-qi-jing-tai-ban/assets')
sys.path.insert(0,f'{B}/arbitrary');sys.path.insert(0,B)
import palette as pal, beadcore as bc
from fg_postprocess import fill_holes, choose_fg
exec(open(f'{B}/finetune_eval.py').read().split('LAB=pal.LAB')[0].split('from model_v2 import BeadFormerV2')[1])
LAB=pal.LAB.astype(np.float64);LABP=srgb_to_lab(lab_to_rgb(LAB));avail=pal.SETS['avail_291'].copy()
OUT=f'{B}/prune-quant';os.makedirs(OUT,exist_ok=True)
src=f'{A}/beadformer_v3.onnx'
# prune variants: zero smallest |w| globally among float initializers dim>=2 (excl pos/color emb by name heuristics)
for frac in ([] if os.path.exists(f'{OUT}/prune70.onnx') else [0.3,0.5,0.7]):
    m=onnx.load(src); cands=[]
    for init in m.graph.initializer:
        arr=numpy_helper.to_array(init)
        if arr.dtype==np.float32 and arr.ndim>=2 and arr.size>1000:
            cands.append((init,arr))
    allw=np.concatenate([np.abs(a).ravel() for _,a in cands]); thr=np.quantile(allw,frac)
    nz=tot=0
    for init,arr in cands:
        a=arr.copy(); a[np.abs(a)<=thr]=0; nz+=int((a==0).sum());tot+=a.size
        init.CopyFrom(numpy_helper.from_array(a,init.name))
    p=f'{OUT}/prune{int(frac*100)}.onnx';onnx.save(m,p);print(p,'sparsity',nz/tot,flush=True)
# int8 dynamic
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(src,f'{OUT}/int8dyn.onnx',weight_type=QuantType.QInt8) if not os.path.exists(f'{OUT}/int8dyn.onnx') else None
shutil.copy(src,f'{OUT}/fp32.onnx');shutil.copy(f'{A}/beadformer_v3_fp16.onnx',f'{OUT}/fp16.onnx')
variants=sys.argv[1:] or ['fp32']
def sess(p):
    so=ort.SessionOptions();so.intra_op_num_threads=4;so.enable_mem_pattern=False;so.enable_cpu_mem_arena=False
    return ort.InferenceSession(p,sess_options=so,providers=['CPUExecutionProvider'])
# images same 20
def cc(im):
    w,h=im.size;s=min(w,h);return im.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
items=[]
for i in range(8):items.append(cc(Image.open(f'{B}/real-eval-images/portrait_{i:02d}.jpg').convert('RGB')))
ff=sorted(os.listdir(f'{B}/face-data-v3/images512'))
for k in range(12):items.append(cc(Image.open(f'{B}/face-data-v3/images512/{ff[k*100]}').convert('RGB')))
GRID,BUDGET=52,48
# seg + landmarks
seg=sess(f'{B}/seg-models/isnet-general-use.onnx');iname=seg.get_inputs()[0].name
sys.path.insert(0,f'{B}/face-data-v3/.pylibs');import cv2
det=cv2.FaceDetectorYN_create(f'{B}/face-data-v3/face_detection_yunet_2023mar.onnx','',(512,512),0.6,0.3,5000)
def seg_mask(im):
    x=np.array(im.resize((1024,1024),Image.LANCZOS)).astype(np.float32)/255.;x=((x-.5)).transpose(2,0,1)[None]
    p=seg.run(None,{iname:x})[0][0,0].astype(np.float64);p=(p-p.min())/(p.max()-p.min()+1e-8)
    return np.array(Image.fromarray((p*255).astype(np.uint8)).resize((GRID,GRID),Image.BOX))/255.>.5
def landmarks(im0):
    im=np.array(im0.resize((512,512),Image.LANCZOS));_,dets=det.detect(cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    if dets is None or len(dets)==0:return None
    d=max(dets,key=lambda r:r[2]*r[3]);return (d[4:14].reshape(5,2)/512.).astype(np.float32)
def eye_mask(lm):
    m=np.zeros((GRID,GRID),bool)
    if lm is None:return m
    yy,xx=np.mgrid[0:GRID,0:GRID]
    for ex,ey in lm[:2]:m|=((xx+.5)/GRID-ex)**2/.06**2+((yy+.5)/GRID-ey)**2/.04**2<=1
    return m
prep=[]
cache=f'{OUT}/prep.npz'
if os.path.exists(cache):
    z=np.load(cache);prep=[(z['x'][i],z['gt'][i],z['fg'][i],z['em'][i]) for i in range(20)]
    items=[]
for im0 in items:
    x=np.array(im0.resize((384,384),Image.LANCZOS)).transpose(2,0,1)[None].astype(np.float32)/255.
    cm=np.array(im0.resize((GRID,GRID),Image.BOX)).astype(np.float64);gt=srgb_to_lab(cm)
    prep.append((x,gt,seg_mask(im0),eye_mask(landmarks(im0))))
if items: np.savez(cache,x=np.stack([q[0] for q in prep]),gt=np.stack([q[1] for q in prep]),fg=np.stack([q[2] for q in prep]),em=np.stack([q[3] for q in prep]))
gen=bc.LabelGenV2(LABP,avail,budget_colors=BUDGET)
res={}
for v in variants:
    p=f'{OUT}/{v}.onnx';s=sess(p)
    feed0={'image':prep[0][0],'avail':np.ones((1,291),bool),'cond':np.array([[0.,48.]],np.float32),'grid_map':np.ones((1,1,GRID,GRID),np.float32)}
    for _ in range(2):s.run(None,feed0)
    ts=[]
    for _ in range(10):
        t=time.perf_counter();s.run(None,feed0);ts.append(time.perf_counter()-t)
    rows=[]
    for x,gt,fg_seg,em in prep:
        lab,fg=s.run(None,{'image':x,'avail':np.ones((1,291),bool),'cond':np.array([[0.,48.]],np.float32),'grid_map':np.ones((1,1,GRID,GRID),np.float32)})
        pred=lab[0].transpose(1,2,0).astype(np.float64);chosen,_,_=choose_fg(fg[0]>0,fg_seg);fg_auto,_=fill_holes(chosen)
        out=gen.run(pred,fg_auto,image_id='x');idx,ofg=out['idx'],out['fg']
        dE=float(bc.ciede2000(gt[ofg],LABP[idx[ofg]]).mean());bl=LABP[idx]
        ed=float(bl[em,0].mean()-bl[em,0].min()) if em.any() else 0
        rows.append(dict(dE=dE,beads=int(ofg.sum()),eye_con=float(bl[em,0].std()/(gt[em,0].std()+1e-6)) if em.any() else None,eye_vis=bool(ed>=25 and bl[em,0].min()<=45) if em.any() else False))
    gz=len(gzip.compress(open(p,'rb').read(),6))
    res[v]=dict(size=os.path.getsize(p),gzip=gz,median_s=round(statistics.median(ts),3),dE=round(np.mean([r['dE'] for r in rows]),3),beads=round(np.mean([r['beads'] for r in rows])),eye_con=round(np.mean([r['eye_con'] for r in rows if r['eye_con']]),3),eye_vis=f"{sum(r['eye_vis'] for r in rows)}/20")
    print(v,res[v],flush=True);del s
old=json.load(open(f'{OUT}/results.json')) if os.path.exists(f'{OUT}/results.json') else {};old.update({k:{kk:(float(vv) if hasattr(vv,'item') else vv) for kk,vv in v.items()} for k,v in res.items()});json.dump(old,open(f'{OUT}/results.json','w'),indent=1)
print(json.dumps(res,indent=1))
