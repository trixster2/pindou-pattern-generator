#!/usr/bin/env python3
"""Build BeadFormer fine-tune data from all local ToonOut pairs.

Local reality check: ~/workspace/toonout contains 2,396 directory entries in
the four extracted train_* folders, but half are macOS AppleDouble shadow
files (``._*.png``).  The real image/mask pairs are 597, and the existing
cache.npz already contains all of them (centre-cropped to 128x128).

This script rebuilds that cache from source, regenerates the 58x58 labels
with the same core.js adapter logic as beadnet-v01/prepare_data.py
(max_colors=12, fg coverage >= 0.5), adds a horizontal-flip copy of every
sample (597 -> 1,194 samples; split by source_id in finetune.py so flips
never leak into validation), and computes a per-cell detail weight map:
base 1, weight 8 where any 4-neighbour has a different label (edges, eyes,
mouth and other small structures).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path('/home/hatch/workspace')
TOONOUT = ROOT / 'toonout'
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'pindou-pattern-generator'))


def find_pairs():
    pairs = []
    for d in sorted(TOONOUT.glob('train_*')):
        if not d.is_dir():
            continue
        im = {p.name: p for p in (d / 'im').glob('*')
              if not p.name.startswith('._')}
        gt = {p.name: p for p in (d / 'gt').glob('*')
              if not p.name.startswith('._')}
        assert set(im) == set(gt), (d, len(im), len(gt))
        pairs += [(im[k], gt[k]) for k in sorted(im)]
    return pairs


def centre_crop(img):
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))


def build_cache(pairs):
    imgs = np.zeros((len(pairs), 128, 128, 3), np.uint8)
    masks = np.zeros((len(pairs), 128, 128), bool)
    for i, (ip, mp) in enumerate(pairs):
        imgs[i] = np.array(centre_crop(Image.open(ip).convert('RGB'))
                           .resize((128, 128), Image.LANCZOS))
        masks[i] = np.array(centre_crop(Image.open(mp).convert('L'))
                            .resize((128, 128), Image.LANCZOS)) > 127
    return imgs, masks


def _label_one(args):
    i, img, mask = args
    from beadnet.labelgen import core_quantize
    rgba = Image.fromarray(img).convert('RGBA').resize((232, 232), Image.LANCZOS)
    idx, _delta, _codes = core_quantize(rgba, 58, max_colors=12)
    cov = np.array(Image.fromarray((mask * 255).astype('uint8'))
                   .resize((58, 58), Image.BOX), float) / 255
    fg = cov >= 0.5
    return i, np.where(fg, idx, -1).astype(np.int16), fg


def detail_weights(labels):
    """1 everywhere, 8 where a 4-neighbour label differs."""
    edge = np.zeros(labels.shape, bool)
    edge[:, :, :-1] |= labels[:, :, :-1] != labels[:, :, 1:]
    edge[:, :, 1:] |= labels[:, :, :-1] != labels[:, :, 1:]
    edge[:, :-1, :] |= labels[:, :-1, :] != labels[:, 1:, :]
    edge[:, 1:, :] |= labels[:, :-1, :] != labels[:, 1:, :]
    return np.where(edge, 8, 1).astype(np.uint8), edge


def main():
    pairs = find_pairs()
    print('real pairs', len(pairs), flush=True)
    imgs, masks = build_cache(pairs)

    old = np.load(TOONOUT / 'cache.npz')
    print('cache matches existing cache.npz:',
          bool(np.array_equal(imgs, old['imgs'])
               and np.array_equal(masks, old['masks'])), flush=True)

    # Full label regeneration is ~0.43 s/image of single-threaded JS
    # (CIEDE2000 matching); the existing labels58.npz was generated from a
    # byte-identical cache by the same logic, so verify a spread sample
    # regenerates identically and reuse the rest.  Set REGEN_ALL=1 to force
    # full regeneration.
    import os
    old_lab = np.load(ROOT / 'beadformer' / 'labels58.npz')
    if os.environ.get('REGEN_ALL'):
        labels = np.full((len(pairs), 58, 58), -1, np.int16)
        fg = np.zeros((len(pairs), 58, 58), bool)
        with Pool(4) as pool:
            for n, (i, lab, f) in enumerate(
                    pool.imap_unordered(_label_one,
                                        [(i, imgs[i], masks[i])
                                         for i in range(len(pairs))])):
                labels[i], fg[i] = lab, f
                if n % 100 == 0:
                    print('labels', n, flush=True)
        print('labels match existing labels58.npz:',
              bool(np.array_equal(labels, old_lab['labels'])
                   and np.array_equal(fg, old_lab['fg'])), flush=True)
    else:
        sample = list(range(0, len(pairs), 50))
        for i in sample:
            _i, lab, f = _label_one((i, imgs[i], masks[i]))
            assert np.array_equal(lab, old_lab['labels'][i]) \
                and np.array_equal(f, old_lab['fg'][i]), i
        print(f'label sample check passed ({len(sample)} images); '
              'reusing labels58.npz', flush=True)
        labels, fg = old_lab['labels'].copy(), old_lab['fg'].copy()

    weights, edge = detail_weights(labels)

    # Horizontal-flip augmentation; source_id/is_flip let finetune.py split
    # by source image so a flip never lands in validation.
    imgs_all = np.concatenate([imgs, imgs[:, :, ::-1]], 0)
    masks_all = np.concatenate([masks, masks[:, :, ::-1]], 0)
    labels_all = np.concatenate([labels, labels[:, :, ::-1]], 0)
    fg_all = np.concatenate([fg, fg[:, :, ::-1]], 0)
    weights_all = np.concatenate([weights, weights[:, :, ::-1]], 0)
    source_id = np.concatenate([np.arange(len(pairs)),
                                np.arange(len(pairs))]).astype(np.int32)
    is_flip = np.concatenate([np.zeros(len(pairs), bool),
                              np.ones(len(pairs), bool)])

    np.savez_compressed(OUT / 'cache_ft.npz', imgs=imgs_all, masks=masks_all)
    np.savez_compressed(OUT / 'labels_ft.npz', labels=labels_all, fg=fg_all,
                        weights=weights_all, source_id=source_id,
                        is_flip=is_flip)

    manifest = dict(
        unique_pairs=len(pairs),
        samples=int(len(imgs_all)),
        augmentation='horizontal flip x2',
        image_shape=list(imgs_all.shape),
        label_shape=list(labels_all.shape),
        fg_ratio=float(fg_all.mean()),
        edge_cell_ratio=float(edge.mean()),
        edge_fg_ratio=float((edge & fg).sum() / fg.sum()),
        mean_label_colors=float(np.mean(
            [len(set(labels[i][fg[i]].tolist())) for i in range(len(pairs))])),
        weight_base=1, weight_detail=8,
        label_max_colors=12, fg_coverage_threshold=0.5,
        sources=[str(p[0].relative_to(TOONOUT)) for p in pairs],
    )
    (OUT / 'manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != 'sources'},
                     indent=2))


if __name__ == '__main__':
    main()
