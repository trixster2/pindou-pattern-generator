# -*- coding: utf-8 -*-
"""v3.5 preflight: verify data / assets / init weights BEFORE wasting T4 time.

Run this first on Kaggle (or locally against the smoke fixture):

    python data_preflight.py \
      --face-npz /kaggle/working/face.npz \
      --images /kaggle/working/images512 \
      --replay-data /kaggle/working/beadnet_v3.npz \
      --init /kaggle/working/beadformer_v3_face_best.pt \
      --out preflight_v35.json

Checks
  A. palette assets (palette_lab.npy 291x3, sets.npz avail_* tiers)
  B. face.npz contract for v3.5: files/face_box/split/mode/landmarks/
     landmark_valid + images512 files exist; landmark valid rate & eye-distance
     sanity (the eye modes silently fall back to area when landmarks are bad)
  C. replay npz: x/fg/split/dom/mode shapes and both splits non-empty
  D. init checkpoint loads into BeadFormerV2 with zero missing/unexpected keys
  E. target pooling dry-run for the requested arm: finite, right shape, and
     actually differs from the area baseline (guards against a silent no-op)

Exit code 0 = PASS (warnings allowed), 1 = FAIL.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--face-npz', default=os.path.join(ROOT, 'face.npz'))
    ap.add_argument('--images', default=os.path.join(ROOT, 'images512'))
    ap.add_argument('--replay-data', default=os.path.join(ROOT, 'beadnet_v3.npz'))
    ap.add_argument('--init', default='')
    ap.add_argument('--target-pool', default='eye_softmin',
                    choices=('area', 'center', 'eye_center', 'eye_softmin'))
    ap.add_argument('--softmin-beta', type=float, default=0.15)
    ap.add_argument('--softmin-strength', type=float, default=0.6)
    ap.add_argument('--softmin-cap', type=float, default=20.0)
    ap.add_argument('--eye-radius-scale', type=float, default=1.0)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    fails, warns, info = [], [], {}
    def ok(msg): print('  [ OK ] ' + msg, flush=True)
    def warn(msg): warns.append(msg); print('  [WARN] ' + msg, flush=True)
    def fail(msg): fails.append(msg); print('  [FAIL] ' + msg, flush=True)

    # ---------------- A. assets ----------------
    print('[A] palette assets', flush=True)
    try:
        import palette as _palette
        lab = _palette.LAB
        if lab.shape == (291, 3) and np.isfinite(lab).all():
            ok(f'palette_lab.npy {lab.shape} L*[{lab[:, 0].min():.1f},{lab[:, 0].max():.1f}]')
        else:
            fail(f'palette_lab.npy bad shape/values: {lab.shape}')
        sets = _palette.SETS
        tiers = [24, 48, 72, 96, 120, 221, 264, 291]
        miss = [t for t in tiers if f'avail_{t}' not in sets.files]
        if miss:
            fail(f'sets.npz missing avail tiers: {miss}')
        else:
            ok('sets.npz avail_' + '/'.join(map(str, tiers)))
    except Exception as e:
        fail(f'palette assets: {type(e).__name__}: {e}')
        lab = None

    # ---------------- B. face data ----------------
    print(f'[B] face data {args.face_npz}', flush=True)
    face_ok = False
    try:
        if not os.path.exists(args.face_npz):
            raise FileNotFoundError(args.face_npz)
        z = np.load(args.face_npz, allow_pickle=True)
        keys = set(z.files)
        info['face_keys'] = sorted(keys)
        print(f'  keys={sorted(keys)}', flush=True)
        need = ['files', 'split', 'landmarks']
        for k in need:
            if k not in keys:
                fail(f'face.npz missing key {k!r}')
        if not all(k in keys for k in need):
            raise ValueError('missing required keys')
        files = [str(v) for v in np.asarray(z['files']).tolist()]
        n = len(files)
        split = np.asarray(z['split']).reshape(-1)
        if len(split) != n:
            fail(f'split len {len(split)} != files {n}')
        n_tr, n_va = int((split == 0).sum()), int((split == 1).sum())
        info.update(n_face=n, face_train=n_tr, face_val=n_va)
        if n_tr and n_va:
            ok(f'{n} samples, train {n_tr} / val {n_va}')
        else:
            fail(f'bad split train={n_tr} val={n_va}')
        if 'face_box' not in keys and 'face_mask' not in keys:
            fail('no face_box/face_mask -> FaceData will refuse to start')
        else:
            ok('face region key present (' + ('face_box' if 'face_box' in keys else 'face_mask') + ')')
        if 'mode' in keys:
            mode = np.asarray(z['mode']).reshape(-1)
            ok(f'mode values {sorted(set(np.round(mode.astype(float), 3).tolist()))[:6]}')
        else:
            warn('no mode key -> defaults to 0/1 from fg presence')

        lm = np.asarray(z['landmarks'], dtype=np.float32)
        if lm.shape != (n, 5, 2):
            fail(f'landmarks shape {lm.shape} != ({n},5,2)')
        lmv = np.asarray(z['landmark_valid']).astype(bool).reshape(-1) \
            if 'landmark_valid' in keys else np.ones(n, bool)
        if len(lmv) != n:
            fail(f'landmark_valid len {len(lmv)} != {n}')
        valid_rate = float(lmv.mean()) if n else 0.0
        info['landmark_valid_rate'] = round(valid_rate, 4)
        d = np.linalg.norm(lm[:, 1] - lm[:, 0], axis=-1)
        usable = lmv & (d > 0.02) & (d < 0.6) & np.isfinite(lm).all(axis=(1, 2))
        usable_rate = float(usable.mean()) if n else 0.0
        info['landmark_usable_rate'] = round(usable_rate, 4)
        if usable_rate >= 0.85:
            ok(f'landmarks valid {valid_rate*100:.1f}% usable(eye-distance) {usable_rate*100:.1f}%')
        elif usable_rate >= 0.5:
            warn(f'landmarks usable only {usable_rate*100:.1f}% -> eye modes fall back to area on the rest')
        else:
            fail(f'landmarks usable only {usable_rate*100:.1f}% -> eye modes would be near no-op')

        # images exist (check all; 3154 stat calls are cheap)
        missing = [f for f in files if not os.path.exists(os.path.join(args.images, f))]
        if missing:
            fail(f'{len(missing)}/{n} images missing under {args.images} (e.g. {missing[:3]})')
        else:
            ok(f'all {n} images found under {args.images}')
        # one image size probe
        probe = os.path.join(args.images, files[0]) if files else None
        if probe and os.path.exists(probe):
            from PIL import Image
            w, h = Image.open(probe).size
            info['image_size'] = [w, h]
            if (w, h) == (512, 512):
                ok('images are 512x512 (expected)')
            else:
                warn(f'images are {w}x{h}, expected 512x512 (trainer resizes to 384 anyway)')
        z.close()
        face_ok = True
    except Exception as e:
        fail(f'face data: {type(e).__name__}: {e}')

    # ---------------- C. replay ----------------
    print(f'[C] replay data {args.replay_data}', flush=True)
    try:
        if not os.path.exists(args.replay_data):
            warn(f'replay npz missing: {args.replay_data} -> trainer warns and skips replay')
        else:
            zr = np.load(args.replay_data)
            info['replay_keys'] = sorted(zr.files)
            for k in ('x', 'fg', 'split', 'dom'):
                if k not in zr.files:
                    fail(f'replay npz missing key {k!r}')
            if all(k in zr.files for k in ('x', 'fg', 'split', 'dom')):
                rx = zr['x']; rsp = np.asarray(zr['split']).reshape(-1)
                ok(f"replay x={rx.shape} fg={zr['fg'].shape} train {(rsp==0).sum()} val {(rsp==1).sum()} "
                   f"dom={sorted(set(np.asarray(zr['dom']).tolist()))[:8]}")
                if not ((rsp == 0).any() and (rsp == 1).any()):
                    fail('replay npz has an empty split')
                if rx.ndim != 4 or rx.shape[-1] != 3:
                    fail(f'replay x shape {rx.shape} not NHWC 3ch')
            zr.close()
    except Exception as e:
        fail(f'replay data: {type(e).__name__}: {e}')

    # ---------------- D. init weights ----------------
    print(f'[D] init weights {args.init or "(not given)"}', flush=True)
    try:
        from model_v2 import BeadFormerV2
        if lab is None:
            raise RuntimeError('palette not loaded')
        model = BeadFormerV2(lab.astype(np.float64))
        if not args.init:
            warn('no --init given (trainer refuses random init unless --allow-random-init)')
        elif not os.path.exists(args.init):
            fail(f'init not found: {args.init}')
        else:
            ck = torch.load(args.init, map_location='cpu', weights_only=False)
            sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
            missing, unexpected = model.load_state_dict(sd, strict=False)
            info['init_ckpt_keys'] = sorted(ck.keys()) if isinstance(ck, dict) else []
            if missing or unexpected:
                fail(f'init keys mismatch: missing={missing} unexpected={unexpected}')
            else:
                nparam = sum(p.numel() for p in model.parameters()) / 1e6
                ok(f'loads cleanly into BeadFormerV2 ({nparam:.2f}M params)')
    except Exception as e:
        fail(f'init weights: {type(e).__name__}: {e}')

    # ---------------- E. pooling dry-run ----------------
    print(f'[E] target pooling dry-run arm={args.target_pool}', flush=True)
    try:
        from pooling import target_lab_from_rgb
        torch.manual_seed(0)
        rgb = torch.rand(2, 3, 384, 384) * 255.0
        lms = np.array([[[0.39, 0.42], [0.61, 0.42], [0.50, 0.55],
                         [0.44, 0.68], [0.56, 0.68]]] * 2, np.float32)
        valid = np.ones(2, bool)
        area = target_lab_from_rgb(rgb, 52, mode='area')
        got = target_lab_from_rgb(
            rgb, 52, landmarks=lms, valid=valid, mode=args.target_pool,
            softmin_beta=args.softmin_beta, softmin_strength=args.softmin_strength,
            softmin_cap=args.softmin_cap, eye_radius_scale=args.eye_radius_scale)
        if got.shape != (2, 52, 52, 3) or not torch.isfinite(got).all():
            fail(f'pooling output shape/finite bad: {tuple(got.shape)}')
        else:
            diff = float((got - area).abs().max())
            info['pool_diff_vs_area_max'] = round(diff, 4)
            if args.target_pool == 'area':
                ok(f'area baseline max|Δ| vs area = {diff:.4f}')
            elif diff > 1e-3:
                ok(f'{args.target_pool} differs from area (max|ΔLab|={diff:.3f})')
            else:
                fail(f'{args.target_pool} equals area on the probe -> arm would be a silent no-op')
        # degraded path: missing landmarks must not crash and must fall back
        got_none = target_lab_from_rgb(rgb, 52, landmarks=None, valid=None,
                                       mode=args.target_pool)
        if torch.isfinite(got_none).all():
            ok('missing-landmark fallback finite (degrades to area)')
        else:
            fail('missing-landmark fallback produced non-finite values')
    except Exception as e:
        fail(f'pooling dry-run: {type(e).__name__}: {e}')

    info['warnings'] = warns
    info['failures'] = fails
    info['pass'] = len(fails) == 0
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        print(f'report -> {args.out}', flush=True)
    print(('PREFLIGHT PASS' if not fails else f'PREFLIGHT FAIL ({len(fails)} failures)')
          + (f', {len(warns)} warnings' if warns else ''), flush=True)
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
