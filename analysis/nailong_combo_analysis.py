#!/usr/bin/env python3
"""奶龙图: 一键模式 32传统+8抠底变体+AI权重 同口径复现与差异分析.
设置与用户截图一致: 52格, 去背景, 黑框, 限色24(默认). 传统走站点 pindou-core.js,
AI走站点 ONNX(fp32)+u2netp+bead-ai.js选豆. 输出大字图+JSON.
"""
import json, os, subprocess, sys, itertools, collections
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import onnxruntime as ort

HOME = os.path.expanduser('~')
SITE = f'{HOME}/workspace/ts-spaces/pin-dou-sha-gua-mo-shi'
IMG = f'{HOME}/workspace/user/files/1000059251_3_22v4.jpg'
OUT = f'{HOME}/workspace/beadformer-weights'
GRID, MAXC = 52, 13
FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'

im = Image.open(IMG).convert('RGB')
W, H = im.size
# contain 416x416 (cs=8)
cs, S = 8, GRID * 8
sc = min(S / W, S / H); dw, dh = round(W * sc), round(H * sc)
canvas = Image.new('RGBA', (S, S), (0, 0, 0, 0))
canvas.paste(im.resize((dw, dh), Image.LANCZOS), ((S - dw) // 2, (S - dh) // 2))
px = np.array(canvas)
# crop square for AI / ref
side = min(W, H); sq = im.crop(((W - side)//2, (H - side)//2, (W + side)//2, (H + side)//2))

# ---------- AI: ONNX lab + u2netp mask (复刻 bead-ai.js) ----------
# palette codes from bead-ai.js PAL via node later; avail = trad codes from palettes.js
node_pal = r"""
global.window = global;
require(process.argv[1] + '/assets/palettes.js');
const C = require(process.argv[1] + '/assets/pindou-core.js');
const mard = window.PINDOU_PALETTES.brands.find(b => b.id === 'mard');
const SPECIAL = {glow:1,pearl:1,glitter:1,transparent:1,metallic:1,noniron:1};
const full = C.preparePalette(mard.colors);
const trad = full.filter(p => !(p.x && SPECIAL[p.x]));
console.log(JSON.stringify({full: full.map(p=>[p.c,p.h,p.L,p.a,p.b]), tradCodes: trad.map(p=>p.c)}));
"""
pal = json.loads(subprocess.check_output(['node', '-e', node_pal, SITE], text=True))
full_pal = pal['full']; trad_codes = pal['tradCodes']
code_rgb = {c: tuple(int(h[i:i+2], 16) for i in (1, 3, 5)) for c, h, *_ in full_pal}
code_lab = {c: np.array([L, a, b]) for c, h, L, a, b in full_pal}

def run_onnx(path, feeds):
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    return sess, sess.run(None, feeds)

x384 = np.array(sq.resize((384, 384), Image.LANCZOS)).astype(np.float32) / 255.0
# avail bool over PAL_N of bead-ai (291?) - get codes order
node_codes = "require(process.argv[1]+'/assets/bead-ai.js');console.log(JSON.stringify(globalThis.BeadAI.codes))"
ai_codes = json.loads(subprocess.check_output(['node', '-e', node_codes, SITE], text=True))
avail = np.array([c in set(trad_codes) for c in ai_codes])
feeds = {'image': x384.transpose(2, 0, 1)[None], 'avail': avail[None],
         'cond': np.array([[0, MAXC]], np.float32), 'grid_map': np.ones((1, 1, GRID, GRID), np.float32)}
sess = ort.InferenceSession(f'{SITE}/assets/beadformer_v3.onnx', providers=['CPUExecutionProvider'])
print('onnx inputs', [(i.name, i.shape, i.type) for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
lab = sess.run(['lab'], feeds)[0][0]  # 3,52,52
# u2netp
spx = np.array(sq.resize((320, 320), Image.LANCZOS)).astype(np.float64)
pxmax = max(1, spx.max()); mean = np.array([.485, .456, .406]); std = np.array([.229, .224, .225])
seg_in = (((spx / pxmax) - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
ssess = ort.InferenceSession(f'{SITE}/assets/u2netp.onnx', providers=['CPUExecutionProvider'])
raw = ssess.run(None, {ssess.get_inputs()[0].name: seg_in})[0].reshape(320, 320).astype(np.float64)
prob = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
# segMaskFromProb area-average >0.5
mask = np.array(Image.fromarray((prob * 255).astype(np.uint8)).resize((GRID, GRID), Image.BOX), float) / 255 > 0.5
# tidy: remove isolated (iter) + fill holes cap15%
def tidy(m):
    m = m.copy()
    for _ in range(16):
        nb = np.zeros_like(m, int)
        nb[1:] += m[:-1]; nb[:-1] += m[1:]; nb[:, 1:] += m[:, :-1]; nb[:, :-1] += m[:, 1:]
        kill = m & (nb == 0)
        if not kill.any(): break
        m[kill] = False
    # outside flood
    from collections import deque
    out = np.zeros_like(m); dq = deque()
    for i in range(GRID):
        dq += [(0, i), (GRID-1, i), (i, 0), (i, GRID-1)]
    while dq:
        y, x = dq.popleft()
        if out[y, x] or m[y, x]: continue
        out[y, x] = True
        for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
            ny, nx = y+dy, x+dx
            if 0 <= ny < GRID and 0 <= nx < GRID: dq.append((ny, nx))
    seen = np.zeros_like(m); cap = 0.15 * GRID * GRID
    for sy in range(GRID):
        for sx in range(GRID):
            if m[sy, sx] or out[sy, sx] or seen[sy, sx]: continue
            comp = []; dq = deque([(sy, sx)]); seen[sy, sx] = True
            while dq:
                y, x = dq.popleft(); comp.append((y, x))
                for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < GRID and 0 <= nx < GRID and not m[ny, nx] and not out[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; dq.append((ny, nx))
            if len(comp) <= cap:
                for y, x in comp: m[y, x] = True
    return m
mask = tidy(mask)
np.save('/tmp/nailong_lab.npy', lab); np.save('/tmp/nailong_mask.npy', mask)
px.tofile('/tmp/nailong_px.bin')
# ref pixels: contain (trad) and crop (AI) at 416, white bg for crop
ref_crop = np.array(sq.resize((S, S), Image.LANCZOS).convert('RGBA'))
ref_crop.tofile('/tmp/nailong_refcrop.bin')
json.dump({'ai_codes': ai_codes, 'trad_codes': trad_codes}, open('/tmp/nailong_codes.json', 'w'))
print('lab', lab.shape, 'mask cells', int(mask.sum()), 'avail', int(avail.sum()), '/', len(ai_codes))
