import os, sys, json, glob
sys.path.insert(0, os.path.expanduser('~/workspace/beadformer-weights/face-data-v3/.pylibs'))
import numpy as np
import cv2
from PIL import Image, ImageDraw

OUT = os.path.expanduser('~/workspace/beadformer-weights/face-data-v3')
IMG = os.path.join(OUT, 'images512')
QIMG = os.path.join(OUT, 'qimages512'); os.makedirs(QIMG, exist_ok=True)
CAS = os.path.join(OUT, 'cascades')
frontal = cv2.CascadeClassifier(os.path.join(CAS, 'haarcascade_frontalface_alt2.xml'))
frontal2 = cv2.CascadeClassifier(os.path.join(CAS, 'haarcascade_frontalface_default.xml'))
profile = cv2.CascadeClassifier(os.path.join(CAS, 'haarcascade_profileface.xml'))
assert not frontal.empty() and not profile.empty(), 'cascade load failed'

def detect(gray):
    """return list of (x,y,w,h,method), deduped by IoU"""
    eq = cv2.equalizeHist(gray)
    found = []
    for clf, name, sf, mn in [(frontal, 'frontal_alt2', 1.1, 5),
                              (frontal2, 'frontal_default', 1.1, 6)]:
        for (x, y, w, h) in clf.detectMultiScale(eq, sf, mn, minSize=(48, 48)):
            found.append((int(x), int(y), int(w), int(h), name))
    if not found:
        for flip in (False, True):
            g = cv2.flip(eq, 1) if flip else eq
            for (x, y, w, h) in profile.detectMultiScale(g, 1.1, 5, minSize=(48, 48)):
                if flip:
                    x = 512 - x - w
                found.append((int(x), int(y), int(w), int(h), 'profile' + ('_flip' if flip else '')))
    # dedupe IoU>0.4 keep largest
    found.sort(key=lambda b: -b[2] * b[3])
    kept = []
    for b in found:
        dup = False
        for k in kept:
            ix = max(0, min(b[0]+b[2], k[0]+k[2]) - max(b[0], k[0]))
            iy = max(0, min(b[1]+b[3], k[1]+k[3]) - max(b[1], k[1]))
            inter = ix * iy
            union = b[2]*b[3] + k[2]*k[3] - inter
            if union > 0 and inter / union > 0.4:
                dup = True; break
        if not dup:
            kept.append(b)
    return kept

def q_warp(img, box):
    """Upper part (head) enlarged 1.25x vertically + 1.20x horizontally around face
    center, body below chin compressed; bilateral skin smoothing in face region."""
    x, y, w, h = box[:4]
    cx, cy = x + w / 2.0, y + h / 2.0
    pivot = min(500.0, y + h + 0.15 * h)          # chin/neck line in source
    scale = 1.25
    if pivot * scale > 0.85 * 512:
        scale = max(1.0, 0.85 * 512 / pivot)
    pivot_out = pivot * scale
    ys = np.arange(512, dtype=np.float32)
    y_src = np.where(ys < pivot_out, ys / scale,
                     pivot + (ys - pivot_out) * (512 - pivot) / max(1.0, 512 - pivot_out))
    # horizontal factor per output row: 1.20 above pivot, fade to 1.0 below
    fade = np.clip(1.0 - (ys - pivot_out) / max(20.0, 0.6 * h), 0, 1)
    fade = fade * fade * (3 - 2 * fade)            # smoothstep
    hfac = 1.0 + 0.20 * fade
    xs = np.arange(512, dtype=np.float32)
    map_x = (cx + (xs[None, :] - cx) / hfac[:, None]).astype(np.float32)
    map_y = np.repeat(y_src[:, None], 512, axis=1).astype(np.float32)
    warped = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # bilateral skin smoothing: blend inside expanded face ellipse (new head position)
    smooth = cv2.bilateralFilter(warped, 9, 40, 9)
    smooth = cv2.bilateralFilter(smooth, 9, 40, 9)
    mask = np.zeros((512, 512), np.float32)
    new_cy = cy * scale
    cv2.ellipse(mask, (int(cx), int(new_cy)),
                (int(w * 0.75), int(h * 0.85 * scale)), 0, 0, 360, 1.0, -1)
    # restrict to skin-ish pixels (YCrCb) OR central face area
    ycrcb = cv2.cvtColor(warped, cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127])).astype(np.float32) / 255.0
    m = mask * (0.45 + 0.55 * skin)
    m = cv2.GaussianBlur(m, (0, 0), 6)[..., None] * 0.8
    out = warped.astype(np.float32) * (1 - m) + smooth.astype(np.float32) * m
    return np.clip(out, 0, 255).astype(np.uint8), float(scale)

manifest = json.load(open(os.path.join(OUT, 'manifest.json')))
faces = {}
n_det = n_q = 0
methods = {}
for i, r in enumerate(manifest):
    fn = r['file']; path = os.path.join(IMG, fn)
    img = cv2.imread(path)
    if img is None:
        faces[fn] = {'detected': False, 'boxes': [], 'error': 'unreadable'}
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    boxes = detect(gray)
    rec = {'detected': bool(boxes),
           'boxes': [{'x': b[0], 'y': b[1], 'w': b[2], 'h': b[3], 'method': b[4],
                      'x_norm': round(b[0]/512, 4), 'y_norm': round(b[1]/512, 4),
                      'w_norm': round(b[2]/512, 4), 'h_norm': round(b[3]/512, 4)}
                     for b in boxes],
           'primary': None, 'q_file': None}
    if boxes:
        n_det += 1
        methods[boxes[0][4]] = methods.get(boxes[0][4], 0) + 1
        rec['primary'] = rec['boxes'][0]
        q, scale = q_warp(img, boxes[0])
        rec['q_scale_y'] = round(scale, 3)
        qfn = fn
        Image.fromarray(q).save(os.path.join(QIMG, qfn), quality=90)
        rec['q_file'] = qfn
        n_q += 1
    faces[fn] = rec
    if (i + 1) % 200 == 0:
        print('processed', i + 1, '/', len(manifest), 'det', n_det, flush=True)

json.dump(faces, open(os.path.join(OUT, 'faces.json'), 'w'), indent=1)
print('TOTAL', len(manifest), 'detected', n_det, 'q', n_q, 'methods', methods, flush=True)

# QC sheet: 24 sampled detected, original(box)|Q pairs, 6 pair-cols x 4 rows
det_files = [r['file'] for r in manifest if faces[r['file']]['detected']]
rng = np.random.default_rng(7)
sample = [det_files[i] for i in rng.choice(len(det_files), size=min(24, len(det_files)), replace=False)]
T = 170
sheet = Image.new('RGB', (6 * 2 * T, 4 * (T + 16)), (255, 255, 255))
dr = ImageDraw.Draw(sheet)
for idx, fn in enumerate(sample):
    col, row = idx % 6, idx // 6
    orig = Image.open(os.path.join(IMG, fn)).resize((T, T))
    d2 = ImageDraw.Draw(orig)
    b = faces[fn]['primary']
    s = T / 512
    d2.rectangle([b['x']*s, b['y']*s, (b['x']+b['w'])*s, (b['y']+b['h'])*s], outline=(255, 0, 0), width=2)
    qim = Image.open(os.path.join(QIMG, fn)).resize((T, T))
    sheet.paste(orig, (col * 2 * T, row * (T + 16) + 16))
    sheet.paste(qim, (col * 2 * T + T, row * (T + 16) + 16))
    dr.text((col * 2 * T + 2, row * (T + 16) + 3), f'{fn[:16]} orig|Q', fill=(0, 0, 0))
sheet.save(os.path.join(OUT, 'qc.png'))
print('qc saved', sheet.size, 'sample', len(sample), flush=True)
