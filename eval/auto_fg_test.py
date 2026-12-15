"""验证 fg_postprocess：用户5图四列对比 + 40张真实照片自动选择统计。

设置与用户昨晚一致：新权重 v3-arbitrary、52格、限色48、去背景+黑边。
四列：原图 / 模型FG / ISNet / 自动选择+填内孔（都带黑边）。
输出 auto-fg-test.png + auto-fg-test.json + auto-fg-real40.json。

用法: python3 auto_fg_test.py [--cache /tmp/auto_fg_cache.npz]
--cache 缓存模型FG/ISNet掩码与预测Lab，调阈值重跑时免重复推理；
不带则全部现算（ISNet CPU 约3秒/张，46张约2-3分钟）。
"""
import argparse, json, os, sys, time
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw
import onnxruntime as ort

BASE = os.path.expanduser('~/workspace/beadformer-weights')
sys.path.insert(0, os.path.join(BASE, 'arbitrary'))
sys.path.insert(0, BASE)
import palette as pal, beadcore as bc
from fg_postprocess import fill_holes, choose_fg, mask_stats

exec(open(os.path.join(BASE, 'finetune_eval.py')).read()
     .split('LAB=pal.LAB')[0].split('from model_v2 import BeadFormerV2')[1])
LAB = pal.LAB.astype(np.float64); RGB = lab_to_rgb(LAB); LABP = srgb_to_lab(RGB)
avail = pal.SETS['avail_291'].copy()
black_idx = int(np.argmin(LAB[:, 0]))
GRID, BUDGET = 52, 48

ap = argparse.ArgumentParser(); ap.add_argument('--cache', default=None)
args = ap.parse_args()
cache = {}
if args.cache and os.path.exists(args.cache):
    cache = {k: tuple(v) for k, v in np.load(args.cache, allow_pickle=True).items()}

# 本机无 torch，用已导出并验证过的 ONNX 版新权重（onnx/verify.json:
# 与 torch 版 maxdiff_lab=1.8e-4），等价于 v3-arbitrary-result 的 .pt。
model_sess = ort.InferenceSession(
    os.path.join(BASE, 'onnx/beadformer_v3_arbitrary_new_grid52.onnx'),
    providers=['CPUExecutionProvider'])
gen = bc.LabelGenV2(LABP, avail, budget_colors=BUDGET)

def cell_mean_rgb(im192):
    """192->52 格均值，等价 torch adaptive_avg_pool2d。"""
    a = np.array(im192).astype(np.float64)
    out = np.zeros((GRID, GRID, 3))
    for i in range(GRID):
        r0, r1 = int(i * 192 / GRID), int(np.ceil((i + 1) * 192 / GRID))
        for j in range(GRID):
            c0, c1 = int(j * 192 / GRID), int(np.ceil((j + 1) * 192 / GRID))
            out[i, j] = a[r0:r1, c0:c1].reshape(-1, 3).mean(0)
    return out
sess = ort.InferenceSession(os.path.join(BASE, 'seg-models/isnet-general-use.onnx'),
                            providers=['CPUExecutionProvider'])
iname = sess.get_inputs()[0].name

def seg_mask(im192):
    im = im192.resize((1024, 1024), Image.LANCZOS)
    x = np.array(im).astype(np.float32) / 255.0
    x = ((x - 0.5) / 1.0).transpose(2, 0, 1)[None]
    p = sess.run(None, {iname: x})[0][0, 0].astype(np.float64)
    p = (p - p.min()) / (p.max() - p.min() + 1e-8)
    m = np.array(Image.fromarray((p * 255).astype(np.uint8))
                 .resize((GRID, GRID), Image.BOX)).astype(np.float64) / 255.0
    return m > 0.5

def center_crop(im):
    w, h = im.size; s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))

def infer(key, im_square):
    """返回 (pred_lab, fg_model, fg_seg, gt_lab)，带可选缓存。"""
    if key in cache:
        d = cache[key]
        return d[0], d[1].astype(bool), d[2].astype(bool), d[3]
    im = im_square.resize((192, 192), Image.LANCZOS)
    x = np.array(im).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    gt = srgb_to_lab(cell_mean_rgb(im))
    lab, fg_logit = model_sess.run(None, {
        'image': x, 'avail': np.ones((1, 291), bool),
        'cond': np.array([[0.0, float(BUDGET)]], np.float32)})
    pred = lab[0].transpose(1, 2, 0).astype(np.float64)
    fg_model = fg_logit[0] > 0
    fg_seg = seg_mask(im)
    cache[key] = (pred, fg_model, fg_seg, gt)
    return pred, fg_model, fg_seg, gt

def dilate(fg):
    p = np.pad(fg, 1)
    return (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
            | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])

def render_variant(pred, fg, gt):
    """选豆 + 黑边（与 nailong_test.py 一致），返回 (渲染图, 指标dict)。"""
    out = gen.run(pred, fg, image_id='x')
    idx, ofg = out['idx'], out['fg']
    dE = float(bc.ciede2000(gt[ofg], LABP[idx[ofg]]).mean()) if ofg.any() else 99.0
    border = dilate(ofg) & ~ofg
    idx2 = idx.copy(); idx2[border] = black_idx; fg2 = ofg | border
    p = np.pad(fg2, 1)
    nb = p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    fg2 = fg2 & (nb > 0)  # 去孤立豆
    arr = bc.render(idx2, fg2, RGB)
    arr = np.where(fg2[..., None], arr, 255).astype(np.uint8)
    return arr, {'dE': round(dE, 3), 'beads': int(ofg.sum()),
                 'beads_blackborder': int(fg2.sum()),
                 'colors': int(out['record']['colors_used'])}

# ---------------- 用户图 ----------------
UF = os.path.expanduser('~/workspace/user/files')
def open_user(f):
    return Image.open(os.path.join(UF, f)).convert('RGB')

person = open_user('1000059189_4_9yag.jpg')
user_images = [
    ('taishan-nailong', '1000061770_0_fh1g.png', '中心裁方',
     center_crop(open_user('1000061770_0_fh1g.png'))),
    ('double-nailong', '1000061533_1_v7wy.jpg', '裁(75,475,795,1125)再中心裁方',
     center_crop(open_user('1000061533_1_v7wy.jpg').crop((75, 475, 795, 1125)))),
    ('nailong-face-closeup', '1000061534_2_nb9j.png', '左半图(0,0,384,384)（右半为像素版）',
     open_user('1000061534_2_nb9j.png').crop((0, 0, 384, 384))),
    ('nailong-face-screenshot', '1000061530_3_vuki.png',
     '昨晚裁法无记录，按黄色缩略图位置裁(860,240,1120,500)',
     open_user('1000061530_3_vuki.png').crop((860, 240, 1120, 500))),
    ('person-top', '1000059189_4_9yag.jpg', '上下拆分上半(0,0,921,1024)再中心裁方',
     center_crop(person.crop((0, 0, 921, 1024)))),
    ('person-bottom', '1000059189_4_9yag.jpg', '上下拆分下半(0,1024,921,2048)再中心裁方',
     center_crop(person.crop((0, 1024, 921, 2048)))),
]

rows, panels = [], []
for name, fname, crop_desc, im0 in user_images:
    t0 = time.time()
    pred, fg_model, fg_seg, gt = infer('user:' + name, im0)
    chosen, reason, stats = choose_fg(fg_model, fg_seg)
    chosen_filled, n_filled = fill_holes(chosen)
    # 对照：另一掩码若填孔会填多少（看肚皮空洞在哪边）
    _, filled_model = fill_holes(fg_model)
    _, filled_seg = fill_holes(fg_seg)
    row = {'image': name, 'file': fname, 'crop': crop_desc, **stats,
           'choice': reason.split(':')[0], 'reason': reason,
           'filled_holes': n_filled,
           'filled_if_model': filled_model, 'filled_if_seg': filled_seg}
    row_panels = [(f'{name} orig', np.array(im0.resize((312, 312), Image.LANCZOS)))]
    # 额外指标（不上图）：模型FG单独填孔，验证白肚皮空洞靠 fill_holes 本身也能填
    mf_fg, mf_n = fill_holes(fg_model)
    _, mf_metrics = render_variant(pred, mf_fg, gt)
    row['model_plus_fill'] = {'filled': mf_n, **mf_metrics}
    for vn, fg in (('model', fg_model), ('seg', fg_seg), ('auto', chosen_filled)):
        arr, metrics = render_variant(pred, fg, gt)
        row[vn] = metrics
        label = f'{vn} dE={metrics["dE"]:.2f} beads={metrics["beads"]}->{metrics["beads_blackborder"]}'
        if vn == 'auto':
            label = f'auto[{row["choice"]}+fill{n_filled}] ' + label.split(' ', 1)[1]
        row_panels.append((label, arr))
    rows.append(row); panels.append(row_panels)
    print(name, stats, reason, 'filled', n_filled,
          {k: row[k] for k in ('model', 'seg', 'auto')}, f'{time.time()-t0:.1f}s', flush=True)

PW, cols = 340, 4
canvas = Image.new('RGB', (cols * PW, len(panels) * (PW + 30)), (255, 255, 255))
dr = ImageDraw.Draw(canvas)
for i, row_panels in enumerate(panels):
    for j, (label, arr) in enumerate(row_panels):
        canvas.paste(Image.fromarray(arr.astype(np.uint8)).resize(
            (PW, PW), Image.NEAREST if j > 0 else Image.LANCZOS),
            (j * PW, i * (PW + 30) + 26))
        dr.text((j * PW + 6, i * (PW + 30) + 6), label, fill=(0, 0, 0))
out_png = os.path.join(BASE, 'auto-fg-test.png')
canvas.save(out_png); print('saved', out_png, canvas.size)
json.dump({'settings': 'v3-arbitrary新权重, 52格, 限色48, 黑边; auto=choose_fg+fill_holes',
           'rows': rows},
          open(os.path.join(BASE, 'auto-fg-test.json'), 'w'), indent=1, ensure_ascii=False)

# ---------------- 40张真实照片：只算掩码统计+选择 ----------------
IMG = os.path.join(BASE, 'real-eval-images')
manifest = json.load(open(os.path.join(IMG, 'manifest.json')))
real_rows = []
for d in manifest:
    im0 = center_crop(Image.open(os.path.join(IMG, d['file'])).convert('RGB'))
    _, fg_model, fg_seg, _ = infer('real:' + d['file'], im0)
    chosen, reason, stats = choose_fg(fg_model, fg_seg)
    _, n_filled = fill_holes(chosen)
    real_rows.append({'file': d['file'], 'category': d['category'], **stats,
                      'choice': reason.split(':')[0], 'reason': reason,
                      'filled_holes': n_filled})
    print(d['file'], d['category'], stats, '->', reason.split(':')[0], 'filled', n_filled, flush=True)

by_cat = defaultdict(list)
for r in real_rows:
    by_cat[r['category']].append(r)
summary = {}
for cat, rs in sorted(by_cat.items()):
    summary[cat] = {'n': len(rs),
                    'seg': sum(r['choice'] == 'seg' for r in rs),
                    'model': sum(r['choice'] == 'model' for r in rs),
                    'seg_files': [r['file'] for r in rs if r['choice'] == 'seg']}
summary['all'] = {'n': len(real_rows),
                  'seg': sum(r['choice'] == 'seg' for r in real_rows),
                  'model': sum(r['choice'] == 'model' for r in real_rows)}
print(json.dumps(summary, indent=1, ensure_ascii=False))
json.dump({'settings': '52格, 只算掩码统计+choose_fg选择, 未选豆渲染',
           'summary': summary, 'rows': real_rows},
          open(os.path.join(BASE, 'auto-fg-real40.json'), 'w'), indent=1, ensure_ascii=False)

if args.cache:
    packed = {}
    for k, v in cache.items():
        arr = np.empty(len(v), dtype=object); arr[:] = v; packed[k] = arr
    np.savez(args.cache, **packed)
    print('cache saved', args.cache)
