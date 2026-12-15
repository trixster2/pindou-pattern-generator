import os, sys, time, json
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort

ROOT=os.path.expanduser('~/workspace/your_files/dct-animegan-research')
W=os.path.join(ROOT,'weights')
imgs={
 'portrait': os.path.expanduser('~/workspace/beadformer-weights/real-eval-images/portrait_00.jpg'),
 'nailong': os.path.expanduser('~/workspace/user/files/1000061770_0_fh1g.png'),
}
info={}

# --- AnimeGANv3 ONNX inspect + run ---
def animegan(path, img512):
    s=ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    i=s.get_inputs()[0]; o=s.get_outputs()[0]
    x=(np.asarray(img512).astype(np.float32)/127.5-1.0)[None]
    t=time.time(); y=s.run(None,{i.name:x})[0]; dt=time.time()-t
    out=((y[0]+1)*127.5).clip(0,255).astype(np.uint8)
    return Image.fromarray(out), dt, (i.name,i.shape,i.type),(o.name,o.shape)

# --- V3 ONNX 52 grid + nearest MARD291 (Lab) ---
pal=np.load(os.path.expanduser('~/workspace/beadformer-weights/arbitrary/assets/palette_lab.npy'))  # (291,3) Lab?
print('palette',pal.shape,pal[:2])
def rgb2lab(rgb):
    rgb=rgb.astype(np.float64)/255.0
    rgb=np.where(rgb>0.04045,((rgb+0.055)/1.055)**2.4,rgb/12.92)
    xyz=rgb@np.array([[0.4124,0.3576,0.1805],[0.2126,0.7152,0.0722],[0.0193,0.1192,0.9505]]).T
    xyz/=np.array([0.95047,1.0,1.08883])
    f=np.where(xyz>0.008856,np.cbrt(xyz),7.787*xyz+16/116)
    return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)
def lab2rgb(lab):
    fy=(lab[...,0]+16)/116; fx=fy+lab[...,1]/500; fz=fy-lab[...,2]/200
    f=np.stack([fx,fy,fz],-1)
    xyz=np.where(f**3>0.008856,f**3,(f-16/116)/7.787)*np.array([0.95047,1.0,1.08883])
    rgb=xyz@np.linalg.inv(np.array([[0.4124,0.3576,0.1805],[0.2126,0.7152,0.0722],[0.0193,0.1192,0.9505]])).T
    rgb=np.where(rgb>0.0031308,1.055*np.clip(rgb,0,None)**(1/2.4)-0.055,12.92*rgb)
    return (rgb.clip(0,1)*255).astype(np.uint8)
pal_rgb=lab2rgb(pal.astype(np.float64))

def beadify52(img):
    """downscale to 52x52 cell-mean, nearest MARD291 in Lab, count colors"""
    small=np.asarray(img.resize((52,52),Image.BOX)).astype(np.float64)
    lab=rgb2lab(small).reshape(-1,3)
    d=((lab[:,None,:]-pal[None])**2).sum(-1)
    idx=d.argmin(1)
    grid=pal_rgb[idx].reshape(52,52,3)
    return Image.fromarray(grid).resize((416,416),Image.NEAREST), len(np.unique(idx))

def v3_bead(img):
    s=ort.InferenceSession(os.path.expanduser('~/workspace/beadformer-weights/onnx/beadformer_v3_arbitrary_new_dynamic.onnx'),providers=['CPUExecutionProvider'])
    names=[i.name for i in s.get_inputs()]; print('v3 inputs',[(i.name,i.shape) for i in s.get_inputs()])
    x=np.asarray(img.resize((192,192))).astype(np.float32).transpose(2,0,1)[None]/255.0
    feed={}
    for i in s.get_inputs():
        if 'image' in i.name: feed[i.name]=x
        elif 'avail' in i.name: feed[i.name]=np.ones((1,291),bool)
        elif 'cond' in i.name: feed[i.name]=np.array([[1,48]],np.float32)  # full-frame, budget48 (approx; check order in report)
        elif 'grid' in i.name: feed[i.name]=np.ones((1,1,52,52),np.float32)
    t=time.time(); outs=s.run(None,feed); dt=time.time()-t
    print('v3 outs',[o.shape for o in outs])
    lab=outs[0][0].transpose(1,2,0).reshape(-1,3).astype(np.float64)
    # lab scale: assume L 0..100 a,b ~ -128..127; if normalized, rescale
    if lab[:,0].max()<=1.5: lab=lab*np.array([100,255,255])-np.array([0,128,128])
    d=((lab[:,None,:]-pal[None])**2).sum(-1); idx=d.argmin(1)
    grid=pal_rgb[idx].reshape(52,52,3)
    return Image.fromarray(grid).resize((416,416),Image.NEAREST), len(np.unique(idx)), dt

# --- DCT-Net full pipeline (official source in /tmp/dctnet) ---
sys.path.insert(0,'/tmp/dctnet')
def dct_run(img_pil):
    import cv2
    from source.cartoonize import Cartoonizer
    if not hasattr(dct_run,'c'): dct_run.c=Cartoonizer(W)
    arr=np.asarray(img_pil)  # RGB
    t=time.time(); res=dct_run.c.cartoonize(arr); dt=time.time()-t
    return Image.fromarray(np.clip(res[:,:,::-1],0,255).astype(np.uint8)), dt  # official output is BGR

rows=[]
for name,path in imgs.items():
    img=Image.open(path).convert('RGB')
    # center square crop
    w,h=img.size; s=min(w,h); img=img.crop(((w-s)//2,(h-s)//2,(w+s)//2,(h+s)//2))
    img512=img.resize((512,512))
    hay,dt_h,ii,oo=animegan(os.path.join(W,'AnimeGANv3_Hayao_36.onnx'),img512)
    info['animegan_io']={'in':str(ii),'out':str(oo)}
    dct,dt_d=dct_run(img512)
    v3,nc_v3,dt_v=v3_bead(img)
    hay_b,nc_h=beadify52(hay); dct_b,nc_d=beadify52(dct)
    info[name]={'animegan_s':round(dt_h,2),'dct_s':round(dt_d,2),'v3_s':round(dt_v,2),
                'colors52':{'animegan':nc_h,'dct':nc_d,'v3':nc_v3}}
    print(name,info[name])
    hay.save(f'{ROOT}/{name}_animegan.png'); dct.save(f'{ROOT}/{name}_dct.png')
    cols=[('orig',img512),('AnimeGANv3 Hayao',hay),('DCT-Net anime',dct),
          ('AnimeGAN->52bead',hay_b),('DCT->52bead',dct_b),('V3 52bead',v3)]
    rows.append((name,cols))

# contact sheet
cw,ch=300,330
sheet=Image.new('RGB',(cw*6,ch*2),'white'); dr=ImageDraw.Draw(sheet)
for r,(name,cols) in enumerate(rows):
    for c,(label,im) in enumerate(cols):
        sheet.paste(im.resize((cw-8,cw-8)),(c*cw+4,r*ch+24))
        dr.text((c*cw+6,r*ch+6),f'{name} {label}',fill='black')
sheet.save(f'{ROOT}/compare.png')
print(json.dumps(info,ensure_ascii=False,indent=1))
json.dump(info,open(f'{ROOT}/results.json','w'),ensure_ascii=False,indent=1)
