"""fixed2评估: 真人20, 原图|v3.3|v3.4|RL, 52格budget48+自动FG, 大字切图."""
import os, sys, json, statistics, time, importlib.util
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import onnxruntime as ort
B = os.path.expanduser('~/workspace/beadformer-weights')
sys.path.insert(0, f'{B}/arbitrary'); sys.path.insert(0, B)
sys.path.insert(0, os.path.expanduser('~/workspace/your_files/v3.4-face-q'))
import palette as pal, beadcore as bc
from fg_postprocess import fill_holes, choose_fg
exec(open(f'{B}/finetune_eval.py').read().split('LAB=pal.LAB')[0].split('from model_v2 import BeadFormerV2')[1])
LAB = pal.LAB.astype(np.float64); RGB = lab_to_rgb(LAB); LABP = srgb_to_lab(RGB)
avail = pal.SETS['avail_291'].copy(); torch.set_num_threads(4)
GRID, BUDGET = 52, 48

def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
old_mod = load_mod(f'{B}/arbitrary/model_v2.py', 'old_mv2')
new_mod = load_mod(os.path.expanduser('~/workspace/your_files/v3.4-face-q/model_v2.py'), 'new_mv2')

def load(mod, path):
    m = mod.BeadFormerV2(LAB); ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    miss, unexp = m.load_state_dict(sd, strict=False)
    print(path, 'missing', miss, 'unexp', unexp, flush=True)
    m.eval(); return m
MODELS = {'v33': load(old_mod, f'{B}/v3-face-result/best.pt'),
          'v34': load(new_mod, f'{B}/v3.4-fixed2-result/beadformer_v3_face_q_best.pt'),
          'rl': load(new_mod, f'{B}/v3.4-fixed2-result/beadformer_v3_rl_best.pt')}
av = torch.ones(1, 291, dtype=torch.bool); mode = torch.zeros(1)
gen = bc.LabelGenV2(LABP, avail, budget_colors=BUDGET)

sess = ort.InferenceSession(f'{B}/seg-models/isnet-general-use.onnx', providers=['CPUExecutionProvider'])
iname = sess.get_inputs()[0].name
def seg_mask(im_sq):
    im = im_sq.resize((1024, 1024), Image.LANCZOS)
    x = np.array(im).astype(np.float32) / 255.0
    x = ((x - 0.5) / 1.0).transpose(2, 0, 1)[None]
    p = sess.run(None, {iname: x})[0][0, 0].astype(np.float64)
    p = (p - p.min()) / (p.max() - p.min() + 1e-8)
    m = np.array(Image.fromarray((p * 255).astype(np.uint8)).resize((GRID, GRID), Image.BOX)).astype(np.float64) / 255.0
    return m > 0.5

sys.path.insert(0, f'{B}/face-data-v3/.pylibs')
import cv2
det = cv2.FaceDetectorYN_create(f'{B}/face-data-v3/face_detection_yunet_2023mar.onnx', '', (512, 512), 0.6, 0.3, 5000)
def landmarks(im0):
    im = np.array(im0.resize((512, 512), Image.LANCZOS))
    _, dets = det.detect(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    if dets is None or len(dets) == 0: return None
    d = max(dets, key=lambda r: r[2] * r[3])
    lm = d[4:14].reshape(5, 2) / 512.0
    return lm.astype(np.float32)

def eye_mask(lm):
    m = np.zeros((GRID, GRID), bool)
    if lm is None: return m
    yy, xx = np.mgrid[0:GRID, 0:GRID]
    for ex, ey in lm[:2]:
        m |= ((xx + .5) / GRID - ex) ** 2 / 0.06 ** 2 + ((yy + .5) / GRID - ey) ** 2 / 0.04 ** 2 <= 1
    return m

def cc(im):
    w, h = im.size; s = min(w, h); return im.crop(((w-s)//2, (h-s)//2, (w+s)//2, (h+s)//2))

IMG = f'{B}/real-eval-images'; items = []
for i in range(8):
    items.append((f'portrait_{i:02d}', cc(Image.open(f'{IMG}/portrait_{i:02d}.jpg').convert('RGB'))))
face_files = sorted(os.listdir(f'{B}/face-data-v3/images512'))
for k in range(12):
    f = face_files[k * 100]
    items.append((f'face{k:02d}', cc(Image.open(f'{B}/face-data-v3/images512/{f}').convert('RGB'))))

rows, renders = [], {}
for gi, (name, im0) in enumerate(items):
    t0 = time.time()
    x384 = torch.tensor(np.array(im0.resize((384,384), Image.LANCZOS)).transpose(2,0,1)[None].astype(np.float32)) / 255.0
    cm = F.adaptive_avg_pool2d(x384*255.0, (GRID, GRID))[0].permute(1,2,0).numpy(); gt = srgb_to_lab(cm)
    fg_seg = seg_mask(im0); lm = landmarks(im0); em = eye_mask(lm)
    kpts = torch.tensor(lm[None]) if lm is not None else torch.full((1,5,2), -1.0)
    row = {'image': name, 'lm': lm is not None}
    with torch.no_grad():
        for n, model in MODELS.items():
            if n == 'v33':
                lab, fg_logit, _ = model(x384, av, (GRID, GRID), mode, torch.tensor([float(BUDGET)]))
            else:
                lab, fg_logit, _ = model(x384, av, (GRID, GRID), mode, torch.tensor([float(BUDGET)]), kpts=kpts)
            pred = lab[0].permute(1,2,0).numpy().astype(np.float64); fg_model = fg_logit[0].numpy() > 0
            chosen, reason, stats = choose_fg(fg_model, fg_seg)
            fg_auto, n_filled = fill_holes(chosen)
            out = gen.run(pred, fg_auto, image_id='x'); idx, ofg = out['idx'], out['fg']
            dE = float(bc.ciede2000(gt[ofg], LABP[idx[ofg]]).mean())
            bead_lab = LABP[idx]
            eye_dE = float(np.sqrt(((bead_lab[em]-gt[em])**2).sum(1)).mean()) if em.any() else None
            eye_con = float(bead_lab[em,0].std()/(gt[em,0].std()+1e-6)) if em.any() else None
            # 眼珠可见启发: 眼区最暗格比眼区均值暗>=25且<=45
            eye_dark = float(bead_lab[em,0].mean()-bead_lab[em,0].min()) if em.any() else 0
            row[n] = {'dE': round(dE,3), 'beads': int(ofg.sum()), 'eye_dE': round(eye_dE,3) if eye_dE else None,
                      'eye_contrast': round(eye_con,3) if eye_con else None, 'eye_dark': round(eye_dark,1),
                      'eye_visible_heur': bool(eye_dark >= 25 and bead_lab[em,0].min() <= 45) if em.any() else False}
            renders[(name,n)] = (idx, ofg)
    rows.append(row)
    print(gi, name, 'lm', row['lm'], {n:(row[n]['dE'],row[n]['eye_contrast'],row[n]['eye_visible_heur']) for n in MODELS}, f"{time.time()-t0:.1f}s", flush=True)

summary = {}
for n in MODELS:
    summary[n] = {'dE': round(statistics.mean(r[n]['dE'] for r in rows),3),
                  'beads': round(statistics.mean(r[n]['beads'] for r in rows),1),
                  'eye_dE': round(statistics.mean(r[n]['eye_dE'] for r in rows if r[n]['eye_dE']),3),
                  'eye_contrast': round(statistics.mean(r[n]['eye_contrast'] for r in rows if r[n]['eye_contrast']),3),
                  'eye_visible_heur': sum(r[n]['eye_visible_heur'] for r in rows)}
print(json.dumps(summary, ensure_ascii=False))
json.dump({'method':'portrait20 52grid budget48 autoFG, eye heur dark>=25&minL<=45','summary':summary,'rows':rows},
          open(f'{B}/finetune-fixed2-eval.json','w'), indent=1, ensure_ascii=False)

FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
f_big = ImageFont.truetype(FONT, 34); f_lab = ImageFont.truetype(FONT, 30)
PW, HEAD = 360, 92; COLS = ['原图','v3.3','v3.4','RL']
per = 5
for ci in range(0, len(items), per):
    chunk = items[ci:ci+per]
    canvas = Image.new('RGB', (4*PW, len(chunk)*(PW+HEAD)), (255,255,255)); dr = ImageDraw.Draw(canvas)
    for i,(name,im) in enumerate(chunk):
        y = i*(PW+HEAD); row = rows[ci+i]
        dr.text((8,y+4), name, fill=(0,0,0), font=f_big); dr.text((8,y+46), COLS[0], fill=(80,80,80), font=f_lab)
        canvas.paste(im.resize((PW,PW), Image.LANCZOS), (0,y+HEAD))
        for j,n in enumerate(MODELS):
            idx, ofg = renders[(name,n)]
            arr = bc.render(idx, ofg, RGB); arr = np.where(ofg[...,None], arr, 240).astype(np.uint8)
            canvas.paste(Image.fromarray(arr).resize((PW,PW), Image.NEAREST), ((j+1)*PW,y+HEAD))
            dr.text(((j+1)*PW+8,y+4), COLS[j+1], fill=(0,0,0), font=f_big)
            dr.text(((j+1)*PW+8,y+46), f"dE{row[n]['dE']:.2f} 豆{row[n]['beads']} 眼比{row[n]['eye_contrast']}", fill=(180,0,0), font=f_lab)
    out = f'{B}/fixed2-eval-{ci//per+1:02d}.png'; canvas.save(out); print('saved',out,canvas.size)
print('DONE')
