import os, sys, json
sys.path.insert(0, os.path.expanduser('~/workspace/beadformer-weights/face-data-v3/.pylibs'))
import numpy as np, cv2
from PIL import Image
OUT = os.path.expanduser('~/workspace/beadformer-weights/face-data-v3')
# reuse q_warp from process.py without running its main body
src = open(os.path.join(OUT, 'process.py')).read()
exec(src[src.index('def q_warp'):src.index('manifest = json.load')])

det = cv2.FaceDetectorYN_create(os.path.join(OUT, 'face_detection_yunet_2023mar.onnx'),
                                '', (512, 512), 0.75, 0.3, 5000)
faces = json.load(open(os.path.join(OUT, 'faces.json')))
manifest = json.load(open(os.path.join(OUT, 'manifest.json')))
new = 0
for r in manifest:
    fn = r['file']
    if faces[fn]['detected']:
        continue
    img = cv2.imread(os.path.join(OUT, 'images512', fn))
    if img is None:
        continue
    _, dets = det.detect(img)
    if dets is None or len(dets) == 0:
        continue
    boxes = []
    for d in dets:
        x, y, w, h = [int(round(v)) for v in d[:4]]
        x = max(0, x); y = max(0, y); w = min(w, 512 - x); h = min(h, 512 - y)
        if w < 32 or h < 32:
            continue
        boxes.append({'x': x, 'y': y, 'w': w, 'h': h, 'method': 'yunet',
                      'score': round(float(d[-1]), 3),
                      'x_norm': round(x/512, 4), 'y_norm': round(y/512, 4),
                      'w_norm': round(w/512, 4), 'h_norm': round(h/512, 4)})
    if not boxes:
        continue
    boxes.sort(key=lambda b: -b['w'] * b['h'])
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    b = boxes[0]
    q, scale = q_warp(rgb, (b['x'], b['y'], b['w'], b['h']))
    Image.fromarray(q).save(os.path.join(OUT, 'qimages512', fn), quality=90)
    faces[fn] = {'detected': True, 'boxes': boxes, 'primary': b,
                 'q_file': fn, 'q_scale_y': round(scale, 3)}
    new += 1
json.dump(faces, open(os.path.join(OUT, 'faces.json'), 'w'), indent=1)
tot = sum(1 for v in faces.values() if v['detected'])
print('yunet new', new, 'total detected', tot, '/', len(faces))
