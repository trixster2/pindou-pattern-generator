# -*- coding: utf-8 -*-
"""Create the tiny synthetic smoke fixture shipped with v3.5.

This is NOT training data.  It exists so the complete path (face npz ->
landmark eye mask -> target pooling -> T4 trainer -> checkpoint) can be
exercised without any external dataset.  Real experiments must use the
existing merged3154 face.npz/images512 + beadnet_v3.npz on Kaggle.
"""
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "smoke_data")
IMG = os.path.join(OUT, "images512")
os.makedirs(IMG, exist_ok=True)

N = 12
random.seed(7)
np.random.seed(7)

records = []
for i in range(N):
    bg = (random.randint(210, 250), random.randint(205, 245), random.randint(190, 240))
    im = Image.new("RGB", (512, 512), bg)
    d = ImageDraw.Draw(im)
    skin = random.choice([(241, 194, 165), (224, 172, 138), (198, 143, 109), (247, 209, 181)])
    hair = random.choice([(40, 30, 25), (70, 45, 30), (125, 82, 45), (30, 28, 32)])
    # head / hair
    d.ellipse((105, 40, 407, 405), fill=hair)
    d.ellipse((140, 90, 372, 455), fill=skin)
    # neck / shoulders
    d.rectangle((205, 415, 307, 512), fill=skin)
    d.ellipse((50, 455, 462, 620), fill=(60, 80, 120))
    # eyes: white + dark pupil, deliberately high-contrast 2-3 px at 52 grid
    for cx in (200, 312):
        d.ellipse((cx - 43, 238, cx + 43, 292), fill=(250, 250, 250), outline=(20, 18, 15), width=3)
        d.ellipse((cx - 18, 246, cx + 18, 284), fill=(15, 14, 13))
        d.ellipse((cx - 6, 252, cx + 2, 262), fill=(255, 255, 255))
        d.line((cx - 48, 220, cx + 48, 214), fill=hair, width=6)
    # nose / mouth
    d.line((256, 286, 246, 340), fill=(155, 95, 70), width=4)
    d.arc((210, 330, 302, 396), 15, 165, fill=(120, 35, 35), width=6)
    # light noise so bilinear center/area are not identical
    arr = np.asarray(im, np.uint8).copy()
    noise = np.random.default_rng(i).integers(-6, 7, size=arr.shape, dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    fn = f"smoke_{i:02d}.jpg"
    Image.fromarray(arr).save(os.path.join(IMG, fn), quality=92)
    records.append(fn)

# normalised coordinates in the 512 canvas
face_box = np.array([[0.16, 0.06, 0.84, 0.93]] * N, np.float32)
# YuNet order: right eye, left eye, nose, right mouth corner, left mouth corner
landmarks = np.array([[[0.391, 0.517], [0.609, 0.517], [0.500, 0.633],
                       [0.445, 0.742], [0.555, 0.742]]] * N, np.float32)
# slight per-sample jitter
rng = np.random.default_rng(7)
landmarks += rng.normal(0, 0.006, landmarks.shape).astype(np.float32)
landmarks[..., 0] = np.clip(landmarks[..., 0], 0.05, 0.95)
landmarks[..., 1] = np.clip(landmarks[..., 1], 0.05, 0.95)

split = np.zeros(N, np.int64)
split[[3, 8]] = 1  # 10 train / 2 val
files = list(records)
np.savez_compressed(
    os.path.join(OUT, "face.npz"),
    files=np.array(files),
    face_box=face_box,
    split=split,
    mode=np.ones(N, np.float32),
    landmarks=landmarks,
    landmark_valid=np.ones(N, np.uint8),
    cat=np.array(["smoke"] * N),
    has_face=np.ones(N, np.uint8),
    face_method=np.array(["synthetic"] * N),
)

# old-domain replay smoke: 192px synthetic blocks, full foreground
RN = 16
rx = np.zeros((RN, 192, 192, 3), np.uint8)
for i in range(RN):
    a = np.linspace(40 + 8 * i, 230, 192, dtype=np.float32)
    g = np.stack([a, np.roll(a, 20 + i), np.roll(a, 40 + i)], -1)
    rx[i] = np.clip(g, 0, 255).astype(np.uint8)
rfg = np.ones((RN, 192, 192), np.uint8)
rsplit = np.zeros(RN, np.int64)
rsplit[[2, 9]] = 1
np.savez_compressed(
    os.path.join(OUT, "replay.npz"),
    x=rx, fg=rfg, split=rsplit,
    dom=np.zeros(RN, np.int64), mode=np.zeros(RN, np.float32))

meta = {
    "n_face": N, "train": int((split == 0).sum()), "val": int((split == 1).sum()),
    "n_replay": RN, "note": "synthetic smoke fixture only; never use for metrics",
} 
with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8") as f:
    f.write("# Synthetic smoke fixture\n\n")
    f.write("These 12 drawn faces + 16 synthetic replay tiles are only for a\n")
    f.write("pipeline smoke test. They are not real training/eval data and must\n")
    f.write("never be used to report quality numbers.\n\n")
    f.write("```bash\n")
    f.write("python train_v35_eye_pool.py --allow-random-init --no-grad-ckpt \\\n")
    f.write("  --face-npz smoke_data/face.npz --images smoke_data/images512 \\\n")
    f.write("  --replay-data smoke_data/replay.npz --target-pool eye_softmin \\\n")
    f.write("  --epochs 1 --batch 2 --limit 12 --max-steps 1 --fixed-grid 52 \\\n")
    f.write("  --replay-eval-n 2 --eval-batch 2\n")
    f.write("```\n")
print(json.dumps(meta, ensure_ascii=False))
