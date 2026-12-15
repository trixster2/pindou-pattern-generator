# -*- coding: utf-8 -*-
"""合并新真人1200 + 旧人像400 -> merged1600/{images512/,face.npz}。

旧400: Haar(frontal_alt2/default, profile兜底) -> YuNet兜底补框(同新数据流程),
检出者同法生成Q图(q_warp复用 face-data-v3/process.py)。
face.npz: files, face_box[N,4]归一化xyxy(无脸全0), split(0train/1val,按
来源x有脸分层90/10), mode=1满格, q_x uint8[N,192,192,3](有Q用Q图,
无Q用原图), q_valid, cat(new/old_portrait), has_face, face_method。
样本按 9train:1val 交错排列, 使 --limit 16 冒烟同时含 train/val。
"""
import os, sys, json, glob, shutil
sys.path.insert(0, os.path.expanduser('~/workspace/beadformer-weights/face-data-v3/.pylibs'))
import numpy as np
import cv2
from PIL import Image

FD = os.path.expanduser('~/workspace/beadformer-weights/face-data-v3')
OLD = os.path.expanduser('~/workspace/beadformer-weights/real-data-v3/images512')
OUT = os.path.join(FD, 'merged1600')
IMG_OUT = os.path.join(OUT, 'images512')
Q_OLD = os.path.join(OUT, 'qimages512_old')
os.makedirs(IMG_OUT, exist_ok=True); os.makedirs(Q_OLD, exist_ok=True)

# 复用 process.py 的 detect/q_warp 定义(不执行其主流程)
src = open(os.path.join(FD, 'process.py')).read()
_OUT_KEEP = OUT; OUT = FD  # process.py 片段以 OUT 拼 cascades 路径
exec(src[src.index('CAS ='):src.index('manifest = json.load')])
OUT = _OUT_KEEP

yunet = cv2.FaceDetectorYN_create(os.path.join(FD, 'face_detection_yunet_2023mar.onnx'),
                                  '', (512, 512), 0.75, 0.3, 5000)

def detect_old(path):
    img = cv2.imread(path)
    if img is None:
        return None, []
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    boxes = [{'x': b[0], 'y': b[1], 'w': b[2], 'h': b[3], 'method': b[4]}
             for b in detect(gray)]
    if not boxes:
        _, dets = yunet.detect(img)
        if dets is not None:
            for d in dets:
                x, y, w, h = [int(round(v)) for v in d[:4]]
                x = max(0, x); y = max(0, y); w = min(w, 512 - x); h = min(h, 512 - y)
                if w >= 32 and h >= 32:
                    boxes.append({'x': x, 'y': y, 'w': w, 'h': h,
                                  'method': 'yunet', 'score': round(float(d[-1]), 3)})
            boxes.sort(key=lambda b: -b['w'] * b['h'])
    return rgb, boxes

records = []  # dict: file, src_img, q_img or None, box or None, method, cat
faces = json.load(open(os.path.join(FD, 'faces.json')))
manifest = json.load(open(os.path.join(FD, 'manifest.json')))
assert len(manifest) == 1200
for r in manifest:
    fn = r['file']; rec = faces[fn]
    q = os.path.join(FD, 'qimages512', fn) if rec.get('q_file') else None
    if q and not os.path.exists(q):
        q = None
    records.append(dict(file=fn, src=os.path.join(FD, 'images512', fn), q=q,
                        box=rec.get('primary'), cat='new'))

old_files = sorted(glob.glob(os.path.join(OLD, 'portrait_*.jpg')))
assert len(old_files) == 400, len(old_files)
old_det = 0; methods = {}
for i, path in enumerate(old_files):
    fn = os.path.basename(path)
    rgb, boxes = detect_old(path)
    box = boxes[0] if boxes else None
    q = None
    if box:
        old_det += 1
        methods[box['method']] = methods.get(box['method'], 0) + 1
        qw, _ = q_warp(rgb, (box['x'], box['y'], box['w'], box['h']))
        q = os.path.join(Q_OLD, fn)
        Image.fromarray(qw).save(q, quality=90)
    records.append(dict(file=fn, src=path, q=q, box=box, cat='old_portrait'))
    if (i + 1) % 100 == 0:
        print(f'old {i+1}/400 det={old_det}', flush=True)
print(f'old detected {old_det}/400 = {old_det/4:.1f}% methods={methods}', flush=True)

n = len(records); assert n == 1600
# 分层 split: 来源 x 有脸, 每层 10% val(seed 0)
rng = np.random.default_rng(0)
split = np.zeros(n, np.int64)
strata = {}
for i, r in enumerate(records):
    strata.setdefault((r['cat'], r['box'] is not None), []).append(i)
for k, idx in sorted(strata.items(), key=str):
    idx = np.array(idx); rng.shuffle(idx)
    nv = int(round(len(idx) * 0.10))
    split[idx[:nv]] = 1
    print(f'stratum {k}: n={len(idx)} val={nv}', flush=True)

# 排序: train/val 各自打乱后 9:1 交错(limit冒烟含val)
tr = np.where(split == 0)[0]; va = np.where(split == 1)[0]
rng.shuffle(tr); rng.shuffle(va)
order = []
ti = vi = 0
while ti < len(tr) or vi < len(va):
    take = tr[ti:ti + 9]; order.extend(take.tolist()); ti += len(take)
    if vi < len(va):
        order.append(int(va[vi])); vi += 1
assert len(order) == n and split[order[:16]].sum() >= 1

files, face_box, q_x, q_valid, cat, has_face, method = [], [], [], [], [], [], []
split_o = split[order]
for j, i in enumerate(order):
    r = records[i]
    dst = os.path.join(IMG_OUT, r['file'])
    if not os.path.exists(dst):
        try:
            os.link(r['src'], dst)
        except OSError:
            shutil.copy2(r['src'], dst)
    files.append(r['file']); cat.append(r['cat'])
    b = r['box']
    if b:
        face_box.append([b['x'] / 512, b['y'] / 512,
                         (b['x'] + b['w']) / 512, (b['y'] + b['h']) / 512])
        has_face.append(1); method.append(b['method'])
    else:
        face_box.append([0, 0, 0, 0]); has_face.append(0); method.append('none')
    qsrc = r['q'] if r['q'] else r['src']
    q_valid.append(1 if r['q'] else 0)
    q_x.append(np.array(Image.open(qsrc).convert('RGB').resize((192, 192), Image.LANCZOS)))
    if (j + 1) % 400 == 0:
        print(f'pack {j+1}/{n}', flush=True)

np.savez_compressed(
    os.path.join(OUT, 'face.npz'),
    files=np.array(files), face_box=np.array(face_box, np.float32),
    split=split_o.astype(np.int64), mode=np.ones(n, np.float32),
    q_x=np.array(q_x, np.uint8), q_valid=np.array(q_valid, np.uint8),
    cat=np.array(cat), has_face=np.array(has_face, np.uint8),
    face_method=np.array(method))
json.dump({'n': n, 'old_detected': old_det, 'old_methods': methods,
           'has_face': int(sum(has_face)), 'q_valid': int(sum(q_valid)),
           'train': int((split_o == 0).sum()), 'val': int((split_o == 1).sum()),
           'val_by_cat': {c: int(((split_o == 1) & (np.array(cat) == c)).sum())
                          for c in sorted(set(cat))},
           'has_face_by_cat': {c: int(sum(h for h, cc in zip(has_face, cat) if cc == c))
                               for c in sorted(set(cat))},
           'q_valid_by_cat': {c: int(sum(v for v, cc in zip(q_valid, cat) if cc == c))
                              for c in sorted(set(cat))}},
          open(os.path.join(OUT, 'stats.json'), 'w'), indent=1, ensure_ascii=False)
print(open(os.path.join(OUT, 'stats.json')).read())
print('face.npz MB', round(os.path.getsize(os.path.join(OUT, 'face.npz')) / 2**20, 1))
