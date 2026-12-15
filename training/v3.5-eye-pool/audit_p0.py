# -*- coding: utf-8 -*-
"""P0 upper-bound audit for the "eyes turn into grey blobs" problem.

Before spending T4 hours on any new loss, this script answers four questions on
the real portrait eval set, in one pass:

  1. Physical budget: at 52 / 78 / 104 grid, how many cells do the face and the
     eye ellipses actually cover?  (If an eye is < 2 cells, no network can draw
     a pupil -- it is a canvas limit.)
  2. Label budget: does the *area-average* GT already contain a visible pupil?
     Compare eye-region L* contrast of  area  vs  eye_softmin  vs  eye_center
     targets built from the same 384px image.
  3. Model budget: run v3.3 at 52 / 78 / 104 and on a 1.8x face crop at 52;
     measure predicted eye contrast / eye ΔE / eyeDark against the area GT.
  4. Decoder budget: run the deterministic bead selector (LabelGenV2, budget 48)
     on the predicted Lab and measure eye contrast *after* selection, to see
     whether the pupil survives bead picking or is lost there.

Reading the result (printed as verdict hints at the end):
  - crop52 clearly better than full52       -> P2 (face crop / face specialist)
  - 78/104 clearly better than 52           -> raise grid / recommend higher K
  - GT sharp has pupil, model still grey    -> P1 (this v3.5 target pooling)
  - GT area itself has no pupil             -> canvas/label limit at 52
  - raw Lab has pupil, beads do not         -> fix bead selection / budget

Usage (Kaggle T4, needs the v3.3 init + YuNet onnx + eval images):
  python audit_p0.py \
    --init /kaggle/working/beadformer_v3_face_best.pt \
    --real-dir /kaggle/working/real-eval-images \
    --face-npz /kaggle/working/face.npz \
    --face-images /kaggle/working/images512 \
    --yunet /kaggle/working/face_detection_yunet_2023mar.onnx \
    --out audit_p0.json

Without --yunet / cv2 the script still reports the global GT / model metrics
but marks landmark-based eye metrics as unavailable.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import palette as _palette
import beadcore as bc
from model_v2 import BeadFormerV2
from pooling import target_lab_from_rgb, eye_mask_from_landmarks
from train_v35_eye_pool import ciede2000_torch


def center_crop_square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))


class Yunet(object):
    """Thin wrapper: returns (bbox_norm xyxy, landmarks_norm[5,2]) for the
    largest face, or None.  Prefers cv2.FaceDetectorYN (present on Kaggle)."""

    def __init__(self, model_path):
        self.ok = False
        self.det = None
        if not model_path or not os.path.exists(model_path):
            return
        try:
            import cv2
            self.cv2 = cv2
            self.det = cv2.FaceDetectorYN.create(model_path, '', (512, 512),
                                                 score_threshold=0.6,
                                                 nms_threshold=0.3, top_k=5000)
            self.ok = True
        except Exception as e:
            print(f'WARNING YuNet unavailable: {type(e).__name__}: {e}', flush=True)

    def detect(self, im_rgb):
        if not self.ok:
            return None
        arr = np.asarray(im_rgb.convert('RGB'))[:, :, ::-1].copy()  # BGR
        h, w = arr.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(arr)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: float(r[2] * r[3]))
        x, y, bw, bh = [float(v) for v in f[:4]]
        lm = np.asarray(f[4:14], np.float32).reshape(5, 2)
        box = np.array([x, y, x + bw, y + bh], np.float32) / np.array([w, h, w, h], np.float32)
        lm = lm / np.array([w, h], np.float32)
        return box, lm


def load_model(path, dev):
    model = BeadFormerV2(_palette.LAB.astype(np.float64)).to(dev)
    ck = torch.load(path, map_location=dev, weights_only=False)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    miss, unexp = model.load_state_dict(sd, strict=False)
    if miss or unexp:
        raise RuntimeError(f'init mismatch: missing={miss} unexpected={unexp}')
    model.eval()
    return model


def lab_to_01(x384_rgb):
    return x384_rgb.permute(0, 3, 1, 2) / 255.0


@torch.no_grad()
def predict(model, im384_rgb, grid, dev, budget):
    """im384_rgb: [H,W,3] uint8 -> pred Lab [gh,gw,3], fg logits [gh,gw]."""
    x = torch.tensor(im384_rgb, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
    x = x.to(dev)
    av = torch.ones(1, 291, dtype=torch.bool, device=dev)
    mode = torch.zeros(1, device=dev)
    bt = torch.tensor([float(budget)], device=dev)
    with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
        lab, fg_logit, _ = model(x, av, grid, mode, bt)
    return lab[0].permute(1, 2, 0).float().cpu().numpy(), fg_logit[0].float().cpu().numpy()


def contrast(L):
    L = np.asarray(L, np.float64).reshape(-1)
    if L.size < 2:
        return float('nan')
    return float(L.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True, help='v3.3.0-face best.pt')
    ap.add_argument('--real-dir', default='', help='dir with portrait_00..07.jpg')
    ap.add_argument('--face-npz', default='', help='merged3154 face.npz (pick 12 val/train samples)')
    ap.add_argument('--face-images', default='', help='images512 dir for face-npz files')
    ap.add_argument('--n-portrait', type=int, default=8)
    ap.add_argument('--n-face', type=int, default=12)
    ap.add_argument('--yunet', default='', help='face_detection_yunet_2023mar.onnx')
    ap.add_argument('--grids', type=int, nargs='+', default=[52, 78, 104])
    ap.add_argument('--budget', type=int, default=48)
    ap.add_argument('--softmin-beta', type=float, default=0.15)
    ap.add_argument('--softmin-strength', type=float, default=0.6)
    ap.add_argument('--softmin-cap', type=float, default=20.0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'audit_p0.json'))
    ap.add_argument('--dev', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    dev = args.dev
    print(f'device={dev} init={args.init}', flush=True)
    model = load_model(args.init, dev)
    yunet = Yunet(args.yunet)
    print(f'yunet={"on" if yunet.ok else "off (eye metrics need --yunet + cv2)"}', flush=True)

    # ---- eval items: same construction as eval_face_autofg.py ----
    items = []  # (name, PIL image)
    if args.real_dir:
        for i in range(args.n_portrait):
            p = os.path.join(args.real_dir, f'portrait_{i:02d}.jpg')
            if os.path.exists(p):
                items.append((f'portrait_{i:02d}', center_crop_square(Image.open(p).convert('RGB'))))
            else:
                print(f'WARNING missing {p}', flush=True)
    if args.face_npz and args.face_images and os.path.exists(args.face_npz):
        z = np.load(args.face_npz, allow_pickle=True)
        files = [str(v) for v in np.asarray(z['files']).tolist()]
        split = np.asarray(z['split']).reshape(-1)
        # prefer val samples when available, deterministic stride like eval_face_autofg
        order = [i for i in range(len(files)) if split[i] == 1] or list(range(len(files)))
        k = 0
        while len([1 for n, _ in items if n.startswith('face')]) < args.n_face and order:
            i = order[(k * max(1, len(order) // max(1, args.n_face))) % len(order)]
            k += 1
            p = os.path.join(args.face_images, files[i])
            if os.path.exists(p):
                items.append((f'face{i:02d}', center_crop_square(Image.open(p).convert('RGB'))))
            if k > len(order) * 2:
                break
        z.close()
    if not items:
        raise SystemExit('no eval images found: pass --real-dir and/or --face-npz/--face-images')

    lab_pal = _palette.LAB.astype(np.float64)
    avail = _palette.SETS['avail_291'].copy()
    gen = bc.LabelGenV2(lab_pal, avail, budget_colors=args.budget)
    print(f'eval items: {len(items)} | grids {args.grids} | budget {args.budget}', flush=True)

    rows = []
    for name, im in items:
        im512 = im.resize((512, 512), Image.LANCZOS)
        det = yunet.detect(im512)
        box_n = lm_n = None
        if det is not None:
            box_n, lm_n = det
        im384 = np.asarray(im.resize((384, 384), Image.LANCZOS), np.uint8)
        rgb = torch.tensor(im384, dtype=torch.float32).permute(2, 0, 1)[None]
        lms = lm_n[None].astype(np.float32) if lm_n is not None else None
        lmv = np.ones(1, bool) if lm_n is not None else None

        row = {'image': name, 'has_face': det is not None, 'grids': {}}
        for g in args.grids:
            entry = {}
            gt_area = target_lab_from_rgb(rgb, g, mode='area')[0].numpy()
            gt_sharp = target_lab_from_rgb(
                rgb, g, landmarks=lms, valid=lmv, mode='eye_softmin',
                softmin_beta=args.softmin_beta, softmin_strength=args.softmin_strength,
                softmin_cap=args.softmin_cap)[0].numpy()
            gt_ctr = target_lab_from_rgb(rgb, g, landmarks=lms, valid=lmv,
                                         mode='eye_center')[0].numpy()
            pred, fg_logit = predict(model, im384, g, dev, args.budget)
            dE_map = ciede2000_torch(torch.tensor(pred)[None], torch.tensor(gt_area)[None])[0].numpy()
            entry['gt_dE_vs_area_mean'] = round(float(dE_map.mean()), 3)

            # bead selection on the predicted Lab (full foreground, same as face eval)
            fg_full = np.ones((g, g), bool)
            out = gen.run(pred, fg_full, image_id=name)
            idx, bfg = out['idx'], out['fg']
            bead_L = lab_pal[idx][..., 0]
            entry['beads'] = int(bfg.sum())
            entry['colors'] = int(out['record']['colors_used'])
            entry['bead_dE'] = round(float(out['record']['dE_after']), 3)

            if det is not None:
                em = eye_mask_from_landmarks(lms, lmv, g, 'cpu')[0, 0].numpy() >= 0.3
                x0, y0, x1, y1 = box_n
                ys = (np.arange(g) + 0.5) / g
                yy, xx = np.meshgrid(ys, ys, indexing='ij')
                fm = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
                entry['eye_cells'] = int(em.sum())
                entry['face_cells'] = int(fm.sum())
                if em.sum() >= 1:
                    entry['gt_area_eye_contrast'] = round(contrast(gt_area[..., 0][em]), 2)
                    entry['gt_soft_eye_contrast'] = round(contrast(gt_sharp[..., 0][em]), 2)
                    entry['gt_ctr_eye_contrast'] = round(contrast(gt_ctr[..., 0][em]), 2)
                    entry['gt_area_eye_dark'] = round(float(gt_area[..., 0][em].min()), 1)
                    entry['gt_soft_eye_dark'] = round(float(gt_sharp[..., 0][em].min()), 1)
                    entry['pred_eye_contrast'] = round(contrast(pred[..., 0][em]), 2)
                    entry['pred_eye_dE'] = round(float(dE_map[em].mean()), 2)
                    entry['pred_eye_dark'] = round(float(gt_area[..., 0][em].min()
                                                         - pred[..., 0][em].min()), 1)
                    entry['bead_eye_contrast'] = round(contrast(bead_L[em]), 2)
                    entry['bead_eye_dE'] = round(float(
                        bc.ciede2000(gt_area[em], lab_pal[idx][em]).mean()), 2)
            row['grids'][str(g)] = entry

        # face-crop variant at 52
        if det is not None:
            x0, y0, x1, y1 = box_n
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = min(1.0, max(x1 - x0, y1 - y0) * 1.8)
            sx0, sy0 = cx - side / 2, cy - side / 2
            W, H = im.size
            crop = im.crop((int(sx0 * W), int(sy0 * H),
                            int((sx0 + side) * W), int((sy0 + side) * H)))
            im_c384 = np.asarray(crop.resize((384, 384), Image.LANCZOS), np.uint8)
            g = 52
            pred_c, _ = predict(model, im_c384, g, dev, args.budget)
            # map landmarks into crop coordinates
            lm_c = (lm_n * 512 - np.array([sx0 * W, sy0 * H], np.float32)) / (side * 512)
            lms_c = lm_c[None].astype(np.float32)
            em_c = eye_mask_from_landmarks(lms_c, np.ones(1, bool), g, 'cpu')[0, 0].numpy() >= 0.3
            row['crop52'] = {'eye_cells': int(em_c.sum()),
                             'pred_eye_contrast': round(contrast(pred_c[..., 0][em_c]), 2)
                             if em_c.sum() else None}
        rows.append(row)
        if det is None:
            print(f'  {name:14s} no face -> global only', flush=True)
        else:
            g0 = str(args.grids[0])
            e = row['grids'][g0]
            c = row.get('crop52', {}).get('pred_eye_contrast')
            print(f"  {name:14s} g{g0}: eyeCells={e.get('eye_cells')} faceCells={e.get('face_cells')} "
                  f"GTarea={e.get('gt_area_eye_contrast')} GTsoft={e.get('gt_soft_eye_contrast')} "
                  f"pred={e.get('pred_eye_contrast')} bead={e.get('bead_eye_contrast')} "
                  f"crop52={c}", flush=True)

    # ---- summary ----
    def mean_of(vals):
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return round(float(np.mean(vals)), 3) if vals else None

    faces = [r for r in rows if r['has_face']]
    summary = {'n_images': len(rows), 'n_with_face': len(faces),
               'budget': args.budget, 'grids': {}}
    for g in args.grids:
        gs = str(g)
        es = [r['grids'][gs] for r in faces]
        summary['grids'][gs] = {
            'eye_cells': mean_of([e.get('eye_cells') for e in es]),
            'face_cells': mean_of([e.get('face_cells') for e in es]),
            'gt_area_eye_contrast': mean_of([e.get('gt_area_eye_contrast') for e in es]),
            'gt_soft_eye_contrast': mean_of([e.get('gt_soft_eye_contrast') for e in es]),
            'gt_ctr_eye_contrast': mean_of([e.get('gt_ctr_eye_contrast') for e in es]),
            'pred_eye_contrast': mean_of([e.get('pred_eye_contrast') for e in es]),
            'bead_eye_contrast': mean_of([e.get('bead_eye_contrast') for e in es]),
            'pred_eye_dE': mean_of([e.get('pred_eye_dE') for e in es]),
            'bead_eye_dE': mean_of([e.get('bead_eye_dE') for e in es]),
            'pred_eye_dark': mean_of([e.get('pred_eye_dark') for e in es]),
        }
    if faces:
        summary['crop52_pred_eye_contrast'] = mean_of(
            [r.get('crop52', {}).get('pred_eye_contrast') for r in faces])
    summary['global_dE52'] = mean_of([r['grids'].get('52', {}).get('gt_dE_vs_area_mean') for r in rows])

    print('\n===== SUMMARY (mean over faces) =====', flush=True)
    for g in args.grids:
        s = summary['grids'][str(g)]
        print(f"grid {g:3d}: eyeCells={s['eye_cells']} faceCells={s['face_cells']} | "
              f"GT contrast area/soft/center={s['gt_area_eye_contrast']}/"
              f"{s['gt_soft_eye_contrast']}/{s['gt_ctr_eye_contrast']} | "
              f"pred={s['pred_eye_contrast']} bead={s['bead_eye_contrast']} | "
              f"eyeΔE pred={s['pred_eye_dE']} bead={s['bead_eye_dE']} dark={s['pred_eye_dark']}",
              flush=True)
    if faces:
        print(f"crop52 pred eye contrast = {summary['crop52_pred_eye_contrast']}", flush=True)

    # ---- verdict hints (deterministic thresholds, just pointers) ----
    hints = []
    if faces:
        g52 = summary['grids'].get('52')
        g78 = summary['grids'].get('78')
        g104 = summary['grids'].get('104')
        if g52:
            if g52['eye_cells'] is not None and g52['eye_cells'] < 2:
                hints.append('52格眼区<2格：画布物理上限，优先人脸裁切/更高格数 (P2)')
            gt_a, gt_s = g52['gt_area_eye_contrast'], g52['gt_soft_eye_contrast']
            if gt_a is not None and gt_s is not None:
                if gt_s > gt_a * 1.1:
                    hints.append(f'锐利GT眼区对比度 {gt_s} > area {gt_a}：去均值监督(P1)有可学信号')
                else:
                    hints.append('softmin GT 相对 area 提升很小：检查 landmarks 质量/radius')
            pr, bd = g52['pred_eye_contrast'], g52['bead_eye_contrast']
            if pr is not None and gt_a is not None and pr < gt_a * 0.7:
                hints.append(f'模型预测眼区对比度 {pr} 远低于 GT {gt_a}：P1 目标或容量问题')
            if pr is not None and bd is not None and bd < pr * 0.7:
                hints.append(f'选豆后眼区对比度 {bd} 远低于原始Lab {pr}：先修选豆/限色')
        if g52 and g78 and g52['pred_eye_contrast'] and g78['pred_eye_contrast']:
            if g78['pred_eye_contrast'] > g52['pred_eye_contrast'] * 1.15:
                hints.append('78格明显好于52格：分辨率路线（产品推荐更高格数）(P2/A3)')
        if g104 and g78 and g78['pred_eye_contrast'] and g104['pred_eye_contrast']:
            if g104['pred_eye_contrast'] > g78['pred_eye_contrast'] * 1.15:
                hints.append('104格继续变好：越高格数越有利')
        c52 = summary.get('crop52_pred_eye_contrast')
        if g52 and c52 and g52['pred_eye_contrast'] and c52 > g52['pred_eye_contrast'] * 1.15:
            hints.append('人脸裁切52格明显好于全图52格：P2 人脸裁切/专项模型')
    summary['verdict_hints'] = hints
    print('\n===== VERDICT HINTS =====', flush=True)
    for h in hints:
        print('  - ' + h, flush=True)

    report = {'method': 'P0 audit: GT area/soft/center eye contrast, v3.3 pred at 52/78/104, '
                        'bead selection (LabelGenV2 budget), face-crop 52',
              'config': {'init': args.init, 'grids': args.grids, 'budget': args.budget,
                         'softmin_beta': args.softmin_beta,
                         'softmin_strength': args.softmin_strength,
                         'softmin_cap': args.softmin_cap,
                         'yunet': bool(yunet.ok)},
              'summary': summary, 'rows': rows}
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f'report -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
