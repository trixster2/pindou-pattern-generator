# -*- coding: utf-8 -*-
"""moran_dctnet 并入真人微调 -> merged3154/{images512/,face.npz}

重要: moran 数据是非配对双域(face_photo 777 真人 / face_cartoon 777 原神卡通,
同名文件不是同一人, 已抽样核对)。故不做真人->卡通硬配对教师(会教错身份),
改为双域自监督并入:
  moran_cartoon: 输入=卡通图, q_x=卡通图(恒等) —— 教大眼/五官清晰/Q版特征渲染
  moran_photo:   输入=真人图, q_x=q_warp Q版变形(同旧流程) —— 真人锚定+Q方向
普通标签阶段两者 gt=原图; --q-label 阶段卡通恒等+真人Q变形, 共同把输出
往五官清晰的 Q 版方向推。

另加五官关键点: YuNet 5 点(右眼/左眼/鼻/右嘴角/左嘴角)对全部 3154 张检测;
YuNet 失败但有 face_box 者按框比例合成关键点(landmark_method=synthetic)。
landmarks [N,5,2] 归一化, 训练脚本据此生成眼/眉/嘴椭圆加权图(loss x6)
与眼部评估指标(眼ΔE/眼对比度比)。
"""
import os, sys, json, glob, shutil, zipfile
sys.path.insert(0, os.path.expanduser('~/workspace/beadformer-weights/face-data-v3/.pylibs'))
import numpy as np
import cv2
from PIL import Image

FD = os.path.expanduser('~/workspace/beadformer-weights/face-data-v3')
OLD = os.path.join(FD, 'merged1600')
MORAN_ZIP = os.path.expanduser(
    '~/workspace/datasets-modelscope/lskhh__moran_dctnet_train_genshin/traindata_genshin_train.zip')
OUT = os.path.join(FD, 'merged3154')
IMG_OUT = os.path.join(OUT, 'images512')
os.makedirs(IMG_OUT, exist_ok=True)

# 复用 q_warp
src = open(os.path.join(FD, 'process.py')).read()
exec(src[src.index('def q_warp'):src.index('manifest = json.load')])

yunet = cv2.FaceDetectorYN_create(os.path.join(FD, 'face_detection_yunet_2023mar.onnx'),
                                  '', (512, 512), 0.6, 0.3, 5000)

def detect_landmarks(img512_bgr):
    """返回 (box xywh, landmarks[5,2]px, score) 或 None。取最大脸。"""
    _, dets = yunet.detect(img512_bgr)
    if dets is None or len(dets) == 0:
        return None
    d = max(dets, key=lambda r: r[2] * r[3])
    x, y, w, h = [float(v) for v in d[:4]]
    lm = np.array(d[4:14], dtype=np.float64).reshape(5, 2)
    return (x, y, w, h), lm, float(d[-1])

def synth_landmarks(box_xyxy_norm):
    x0, y0, x1, y1 = box_xyxy_norm; w, h = x1 - x0, y1 - y0
    return np.array([[x0 + .32 * w, y0 + .42 * h], [x0 + .68 * w, y0 + .42 * h],
                     [x0 + .50 * w, y0 + .62 * h], [x0 + .36 * w, y0 + .82 * h],
                     [x0 + .64 * w, y0 + .82 * h]], dtype=np.float64)

records = []
QMM = np.memmap(os.path.join(OUT,'q_x.dat'), dtype=np.uint8, mode='w+', shape=(3154,192,192,3))
old = np.load(os.path.join(OLD, 'face.npz'))
QMM[:1600] = old['q_x']
for i, fn in enumerate(old['files']):
    fn = str(fn)
    records.append(dict(file=fn, src=os.path.join(OLD, 'images512', fn),
                        q_valid=int(old['q_valid'][i]),
                        box=old['face_box'][i].astype(np.float64)
                        if old['has_face'][i] else None,
                        cat=str(old['cat'][i]), method=str(old['face_method'][i])))
print(f'old {len(records)}', flush=True)

zf = zipfile.ZipFile(MORAN_ZIP)
for domain, cat in (('face_photo', 'moran_photo'), ('face_cartoon', 'moran_cartoon')):
    names = sorted(n for n in zf.namelist() if n.startswith(domain + '/') and n.endswith('.jpg'))
    assert len(names) == 777, (domain, len(names))
    det = 0
    for name in names:
        base = os.path.basename(name)
        fn = f'{cat}_{base}'
        dst = os.path.join(IMG_OUT, fn)
        im = Image.open(zf.open(name)).convert('RGB')
        im512 = im.resize((512, 512), Image.LANCZOS)
        if not os.path.exists(dst):
            im512.save(dst, quality=90)
        bgr = cv2.cvtColor(np.array(im512), cv2.COLOR_RGB2BGR)
        r = detect_landmarks(bgr)
        if r:
            (x, y, w, h), lm, score = r
            box = np.array([x / 512, y / 512, (x + w) / 512, (y + h) / 512])
            box = np.clip(box, 0, 1); det += 1; method = 'yunet'
        else:
            box, method = None, 'none'
        if cat == 'moran_cartoon':
            q192 = np.array(im.resize((192, 192), Image.LANCZOS)); qv = 1
        elif box is not None:
            qw, _ = q_warp(np.array(im512),
                           (box[0] * 512, box[1] * 512,
                            (box[2] - box[0]) * 512, (box[3] - box[1]) * 512))
            q192 = np.array(Image.fromarray(qw).resize((192, 192), Image.LANCZOS)); qv = 1
        else:
            q192 = np.array(im.resize((192, 192), Image.LANCZOS)); qv = 0
        QMM[len(records)] = q192; del q192
        records.append(dict(file=fn, src=dst, q_valid=qv,
                            box=box, cat=cat, method=method))
    print(f'{cat} {len(names)} yunet_det={det} ({det/len(names)*100:.1f}%)', flush=True)

n = len(records); assert n == 3154, n
# 全部样本关键点(YuNet 优先, 失败用框合成, 无框全零)
landmarks = np.zeros((n, 5, 2), np.float32)
lm_valid = np.zeros(n, np.uint8); lm_method = []
stats_lm = {}
for i, r in enumerate(records):
    img = cv2.imread(r['src'])
    res = detect_landmarks(img) if img is not None else None
    if res:
        _, lm, _ = res
        landmarks[i] = (lm / 512).astype(np.float32); lm_valid[i] = 1; m = 'yunet'
        if r['box'] is None:  # 旧无脸样本 YuNet 补检出: 同步补框
            (x, y, w, h), _, _ = res
            r['box'] = np.clip([x/512, y/512, (x+w)/512, (y+h)/512], 0, 1)
            r['method'] = 'yunet_moran_pass'
    elif r['box'] is not None:
        landmarks[i] = synth_landmarks(r['box']).astype(np.float32)
        lm_valid[i] = 1; m = 'synthetic'
    else:
        m = 'none'
    lm_method.append(m)
    stats_lm.setdefault(r['cat'], {}); stats_lm[r['cat']][m] = stats_lm[r['cat']].get(m, 0) + 1
    if (i + 1) % 800 == 0:
        print(f'landmarks {i+1}/{n}', flush=True)
print('landmark methods by cat:', json.dumps(stats_lm), flush=True)

rng = np.random.default_rng(0)
split = np.zeros(n, np.int64); strata = {}
for i, r in enumerate(records):
    strata.setdefault((r['cat'], r['box'] is not None), []).append(i)
for k, idx in sorted(strata.items(), key=str):
    idx = np.array(idx); rng.shuffle(idx)
    split[idx[:int(round(len(idx) * .10))]] = 1
    print(f'stratum {k}: n={len(idx)} val={int(round(len(idx)*.10))}', flush=True)
tr = np.where(split == 0)[0]; va = np.where(split == 1)[0]
rng.shuffle(tr); rng.shuffle(va)
order, ti, vi = [], 0, 0
while ti < len(tr) or vi < len(va):
    take = tr[ti:ti+9]; order.extend(take.tolist()); ti += len(take)
    if vi < len(va):
        order.append(int(va[vi])); vi += 1
order = np.array(order); assert len(order) == n and split[order[:16]].sum() >= 1

files, face_box, q_valid, cat, has_face, method = [], [], [], [], [], []
for i in order:
    r = records[i]
    dst = os.path.join(IMG_OUT, r['file'])
    if not os.path.exists(dst):
        try: os.link(r['src'], dst)
        except OSError: shutil.copy2(r['src'], dst)
    files.append(r['file']); cat.append(r['cat']); method.append(r['method'])
    q_valid.append(r['q_valid'])
    if r['box'] is not None:
        face_box.append(r['box']); has_face.append(1)
    else:
        face_box.append([0, 0, 0, 0]); has_face.append(0)

np.savez_compressed(
    os.path.join(OUT, 'face.npz'),
    files=np.array(files), face_box=np.array(face_box, np.float32),
    split=split[order].astype(np.int64), mode=np.ones(n, np.float32),
    q_x=np.asarray(QMM)[order], q_valid=np.array(q_valid, np.uint8),
    cat=np.array(cat), has_face=np.array(has_face, np.uint8),
    face_method=np.array(method),
    landmarks=landmarks[order], landmark_valid=lm_valid[order],
    landmark_method=np.array(lm_method)[order])
stats = {'n': n, 'train': int((split == 0).sum()), 'val': int((split == 1).sum()),
         'by_cat': {c: int(sum(1 for r in records if r['cat'] == c))
                    for c in sorted(set(cat))},
         'has_face_by_cat': {c: int(sum(h for h, cc in zip(has_face, cat) if cc == c))
                             for c in sorted(set(cat))},
         'q_valid_by_cat': {c: int(sum(v for v, cc in zip(q_valid, cat) if cc == c))
                            for c in sorted(set(cat))},
         'landmark_valid': int(lm_valid.sum()),
         'landmark_methods_by_cat': stats_lm,
         'note': 'moran 非配对双域: cartoon恒等Q标签+photo q_warp, 非硬配对'}
json.dump(stats, open(os.path.join(OUT, 'stats.json'), 'w'), indent=1, ensure_ascii=False)
print(json.dumps(stats, indent=1, ensure_ascii=False))
print('face.npz MB', round(os.path.getsize(os.path.join(OUT, 'face.npz')) / 2**20, 1))
print('images', len(os.listdir(IMG_OUT)))
