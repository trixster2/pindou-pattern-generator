# -*- coding: utf-8 -*-
"""v3 任意尺寸实测：原版 vs 改版 29/32 一致性 + 各尺寸推理/选豆/渲染。"""
import os, sys, time, json, importlib.util
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser('~/workspace/beadformer-weights/repo/beadformer')
sys.path.insert(0, HERE)
import palette as pal
import beadcore as bc
from model_v2 import BeadFormerV2 as NewModel

spec = importlib.util.spec_from_file_location('model_orig', os.path.join(REPO, 'model_v2.py'))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
OrigModel = mod.BeadFormerV2

IMG = os.path.expanduser('~/workspace/your_files/beadnet-v2/dataset/images/toonout_0000.jpg')
CKPT = os.path.expanduser('~/workspace/beadformer-weights/beadformer_v3.pt')
BUDGET = 24

def srgb_to_lab(rgb):
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564,0.3575761,0.1804375],[0.2126729,0.7151522,0.0721750],[0.0193339,0.1191920,0.9503041]])
    xyz = lin @ M.T / np.array([0.95047,1.0,1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz,0)), 7.787*xyz + 16/116)
    return np.stack([116*f[...,1]-16, 500*(f[...,0]-f[...,1]), 200*(f[...,1]-f[...,2])], -1)

def lab_to_rgb(lab):
    L,a,b = lab[...,0], lab[...,1], lab[...,2]
    fy=(L+16)/116; fx=fy+a/500; fz=fy-b/200
    finv=lambda t: np.where(t**3>0.008856, t**3, (t-16/116)/7.787)
    xyz=np.stack([finv(fx)*0.95047, finv(fy), finv(fz)*1.08883],-1)
    M=np.array([[3.2404542,-1.5371385,-0.4985314],[-0.9692660,1.8760108,0.0415560],[0.0556434,-0.2040259,1.0572252]])
    lin=np.clip(xyz@M.T,0,1)
    c=np.where(lin<=0.0031308, lin*12.92, 1.055*lin**(1/2.4)-0.055)
    return np.clip(c*255,0,255)

LAB = pal.LAB.astype(np.float64)
RGB = lab_to_rgb(LAB)
LABP = srgb_to_lab(RGB)
avail = pal.SETS['avail_291'].copy()

im = Image.open(IMG).convert('RGB').resize((192,192), Image.LANCZOS)
x = torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32))/255.0
av = torch.ones(1,291,dtype=torch.bool)
mode = torch.zeros(1); budget = torch.zeros(1)

def load(cls):
    m = cls(LAB)
    ck = torch.load(CKPT, map_location='cpu')
    sd = ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    missing, unexpected = m.load_state_dict(sd, strict=False)
    m.eval()
    return m, missing, unexpected

orig, miss_o, unexp_o = load(OrigModel)
new, miss_n, unexp_n = load(NewModel)
print('load missing/unexpected orig', miss_o, unexp_o, 'new', miss_n, unexp_n)

results = {}
with torch.no_grad():
    for g in (29,32):
        lo,fo,go = orig(x,av,g,mode,budget)
        ln,fn,gn = new(x,av,g,mode,budget)
        d = max((lo-ln).abs().max().item(), (fo-fn).abs().max().item(), (go-gn).abs().max().item())
        print(f'consistency grid={g} max_abs_diff={d:.3e}')
        results[f'consistency_{g}'] = d

gen = bc.LabelGenV2(LABP, avail, budget_colors=BUDGET)
sizes = [(29,29),(32,32),(52,52),(58,58),(78,78),(104,104),(40,60)]
panels = []
rows = []
with torch.no_grad():
    # warmup
    new(x,av,32,mode,budget)
    for (h,w) in sizes:
        t0=time.time()
        lab, fg_logit, _ = new(x,av,(h,w),mode,budget)
        t_model=time.time()-t0
        pred_lab = lab[0].permute(1,2,0).numpy().astype(np.float64)
        fg = fg_logit[0].numpy() > 0
        t0=time.time()
        out = gen.run(pred_lab, fg, image_id=f'{h}x{w}')
        t_gen=time.time()-t0
        rec = out['record']
        # GT: 原图格均值 Lab（adaptive avg pool，与 train_v3 Data.batch 同口径）
        cm = F.adaptive_avg_pool2d(x*255.0,(h,w))[0].permute(1,2,0).numpy()
        gt_lab = srgb_to_lab(cm)
        m = fg
        dE_lab = float(bc.ciede2000(pred_lab[m], gt_lab[m]).mean()) if m.any() else float('nan')
        idx = out['idx']
        dE_bead_gt = float(bc.ciede2000(gt_lab[m], LABP[idx[m]]).mean()) if m.any() else float('nan')
        row = dict(grid=f'{h}x{w}', beads=rec['beads'], colors=rec['colors_used'],
                   dE_lab=round(dE_lab,2), dE_bead_vs_gt=round(dE_bead_gt,2),
                   dE_record_after=rec['dE_after'],
                   unsupported=rec['constraints_after']['unsupported'],
                   components=rec['constraints_after']['components'],
                   articulation=rec['constraints_after']['articulation'],
                   t_model_s=round(t_model,3), t_gen_s=round(t_gen,3))
        rows.append(row); print(row)
        render = bc.render(idx, out['fg'], RGB)
        # 背景填浅灰便于看主体
        render = np.where(out['fg'][...,None], render, 240).astype(np.uint8)
        panels.append((f"{h}x{w} dE={dE_bead_gt:.2f} beads={rec['beads']}", render))

# 渲染对比图：原图 + 各尺寸，每格放大到约 312px 宽
PW = 312
tiles = [('orig 192x192', np.array(im))]
tiles += panels
cols = 4
rows_n = (len(tiles)+cols-1)//cols
cell_h = PW + 28
canvas = Image.new('RGB',(cols*PW, rows_n*cell_h),(255,255,255))
dr = ImageDraw.Draw(canvas)
for i,(label,arr) in enumerate(tiles):
    th, tw = arr.shape[:2]
    scale = PW/tw
    nh = int(th*scale)
    tile = Image.fromarray(arr.astype(np.uint8)).resize((PW,nh), Image.NEAREST)
    cx, cy = (i%cols)*PW, (i//cols)*cell_h
    canvas.paste(tile,(cx,cy+24))
    dr.text((cx+6,cy+6),label,fill=(0,0,0))
out_png = os.path.expanduser('~/workspace/beadformer-weights/v3-arbitrary-size.png')
canvas.save(out_png)
print('saved', out_png, canvas.size)
json.dump(dict(image=IMG,budget=BUDGET,consistency={k:v for k,v in results.items()},rows=rows),
          open(os.path.join(HERE,'results.json'),'w'),ensure_ascii=False,indent=1)
