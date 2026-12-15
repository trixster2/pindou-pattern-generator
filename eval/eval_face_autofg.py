"""face版+自动FG/填内孔多图对比: 真人20+奶龙3+真实40抽20, 52格budget48.
列: 原图 | 旧192+自动FG | 384+自动FG | face+自动FG
自动FG = choose_fg(模型FG, ISNet分割) + fill_holes (fg_postprocess.py)
另记录 face 原始FG 豆数对照去背景是否恢复. 大字标注, 每6行切一张图.
"""
import os, sys, json, statistics, time
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import onnxruntime as ort
B = os.path.expanduser('~/workspace/beadformer-weights')
sys.path.insert(0, f'{B}/arbitrary'); sys.path.insert(0, B)
import palette as pal, beadcore as bc
from model_v2 import BeadFormerV2
from fg_postprocess import fill_holes, choose_fg
exec(open(f'{B}/finetune_eval.py').read().split('LAB=pal.LAB')[0].split('from model_v2 import BeadFormerV2')[1])
LAB = pal.LAB.astype(np.float64); RGB = lab_to_rgb(LAB); LABP = srgb_to_lab(RGB)
avail = pal.SETS['avail_291'].copy()
torch.set_num_threads(4)
GRID, BUDGET = 52, 48

def load(path):
    m = BeadFormerV2(LAB); ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    miss, unexp = m.load_state_dict(sd, strict=False); assert not miss and not unexp, (miss, unexp)
    m.eval(); return m
MODELS = {'old192': (load(f'{B}/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt'), 192),
          '384': (load(f'{B}/v3-384-result/beadformer_v3_384_best.pt'), 384),
          'face': (load(f'{B}/v3-face-result/best.pt'), 384)}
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

def isolated(fg):
    p = np.pad(fg, 1); nb = p[:-2,1:-1].astype(int)+p[2:,1:-1]+p[1:-1,:-2]+p[1:-1,2:]
    return int((fg & (nb == 0)).sum())
def cc(im):
    w, h = im.size; s = min(w, h); return im.crop(((w-s)//2, (h-s)//2, (w+s)//2, (h+s)//2))

def run_one(im0):
    im384 = im0.resize((384, 384), Image.LANCZOS)
    x384 = torch.tensor(np.array(im384).transpose(2,0,1)[None].astype(np.float32)) / 255.0
    cm = F.adaptive_avg_pool2d(x384*255.0, (GRID, GRID))[0].permute(1,2,0).numpy(); gt = srgb_to_lab(cm)
    fg_seg = seg_mask(im0)
    res = {}
    with torch.no_grad():
        for name, (model, sz) in MODELS.items():
            im = im0.resize((sz, sz), Image.LANCZOS)
            x = torch.tensor(np.array(im).transpose(2,0,1)[None].astype(np.float32)) / 255.0
            lab, fg_logit, _ = model(x, av, (GRID, GRID), mode, torch.tensor([float(BUDGET)]))
            pred = lab[0].permute(1,2,0).numpy().astype(np.float64); fg_model = fg_logit[0].numpy() > 0
            chosen, reason, stats = choose_fg(fg_model, fg_seg)
            fg_auto, n_filled = fill_holes(chosen)
            out = gen.run(pred, fg_auto, image_id='x'); idx, ofg = out['idx'], out['fg']
            dE = float(bc.ciede2000(gt[ofg], LABP[idx[ofg]]).mean()) if ofg.any() else 99
            # 原始模型FG豆数(不选豆近似: 直接数fg, 与eval_face的ofg接近)
            res[name] = {'dE': round(dE,3), 'beads': int(ofg.sum()),
                         'colors': int(out['record']['colors_used']), 'isolated': isolated(ofg),
                         'choice': reason.split(':')[0], 'filled': n_filled,
                         'cov_model': stats['cov_model'], 'cov_seg': stats['cov_seg'],
                         'raw_fg_beads': int(fg_model.sum()),
                         '_idx': idx, '_fg': ofg}
    return res

# ---- 图集 ----
IMG = f'{B}/real-eval-images'; U = os.path.expanduser('~/workspace/user/files')
items = []  # (group, name, image)
for i in range(8):
    items.append(('portrait', f'portrait_{i:02d}', cc(Image.open(f'{IMG}/portrait_{i:02d}.jpg').convert('RGB'))))
face_files = sorted(os.listdir(f'{B}/face-data-v3/images512'))
for k in range(12):
    f = face_files[k * 100]
    items.append(('portrait', f'face{k:02d}', cc(Image.open(f'{B}/face-data-v3/images512/{f}').convert('RGB'))))
items.append(('nailong', 'nailong-taishan', cc(Image.open(f'{U}/1000061770_0_fh1g.png').convert('RGB'))))
im2 = Image.open(f'{U}/1000061533_1_v7wy.jpg').convert('RGB')
items.append(('nailong', 'nailong-double', cc(im2.crop((75,475,795,1125)))))
items.append(('nailong', 'nailong-face', cc(Image.open(f'{U}/1000061534_2_nb9j.png').convert('RGB'))))
for cat in ('food', 'landscape', 'pet', 'real_photo'):
    for i in range(5):
        items.append(('real', f'{cat}_{i:02d}', cc(Image.open(f'{IMG}/{cat}_{i:02d}.jpg').convert('RGB'))))
print('total', len(items), flush=True)

rows, renders = [], {}
for gi, (group, name, im) in enumerate(items):
    t0 = time.time(); r = run_one(im); row = {'group': group, 'image': name}
    for n in MODELS:
        renders[(name, n)] = (r[n].pop('_idx'), r[n].pop('_fg')); row[n] = r[n]
    rows.append(row)
    print(gi, name, {n: (row[n]['dE'], row[n]['beads'], row[n]['choice']) for n in MODELS},
          f"{time.time()-t0:.1f}s", flush=True)

def summ(rs):
    s = {'n': len(rs)}
    for n in MODELS:
        s[n] = {k: round(statistics.mean([r[n][k] for r in rs]), 3)
                for k in ('dE', 'beads', 'colors', 'isolated', 'filled', 'raw_fg_beads')}
        s[n]['seg_chosen'] = sum(r[n]['choice'] == 'seg' for r in rs)
    return s
summary = {g: summ([r for r in rows if r['group'] == g]) for g in ('portrait', 'nailong', 'real')}
summary['all'] = summ(rows)
print(json.dumps(summary, ensure_ascii=False))
json.dump({'method': '52grid budget48 mode0, autoFG=choose_fg(modelFG,ISNet)+fill_holes, '
                     'dE bead vs cell-mean CIEDE2000 over final fg (mask越紧dE越占便宜)',
           'summary': summary, 'rows': rows},
          open(f'{B}/finetune-face-autofg-eval.json', 'w'), indent=1, ensure_ascii=False)

# ---- 大字切图: 每6行一张 ----
FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'
f_big = ImageFont.truetype(FONT, 34); f_lab = ImageFont.truetype(FONT, 30)
PW, HEAD = 360, 92
COLS = ['原图', '旧192+自动FG', '384+自动FG', 'face+自动FG']
per = 6; outs = []
for ci in range(0, len(items), per):
    chunk = items[ci:ci+per]
    canvas = Image.new('RGB', (4*PW, len(chunk)*(PW+HEAD)), (255,255,255))
    dr = ImageDraw.Draw(canvas)
    for i, (group, name, im) in enumerate(chunk):
        y = i*(PW+HEAD); row = rows[ci+i]
        dr.text((8, y+4), name, fill=(0,0,0), font=f_big)
        dr.text((8, y+46), COLS[0], fill=(80,80,80), font=f_lab)
        canvas.paste(im.resize((PW,PW), Image.LANCZOS), (0, y+HEAD))
        for j, n in enumerate(MODELS):
            idx, ofg = renders[(name, n)]
            arr = bc.render(idx, ofg, RGB); arr = np.where(ofg[...,None], arr, 240).astype(np.uint8)
            canvas.paste(Image.fromarray(arr).resize((PW,PW), Image.NEAREST), ((j+1)*PW, y+HEAD))
            dr.text(((j+1)*PW+8, y+4), COLS[j+1], fill=(0,0,0), font=f_big)
            dr.text(((j+1)*PW+8, y+46),
                    f"dE{row[n]['dE']:.2f} 豆{row[n]['beads']} {row[n]['choice']}填{row[n]['filled']}",
                    fill=(180,0,0), font=f_lab)
    out = f'{B}/face-autofg-{ci//per+1:02d}.png'; canvas.save(out); outs.append(out)
    print('saved', out, canvas.size)
print('DONE', outs)
