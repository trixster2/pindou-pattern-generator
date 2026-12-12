#!/usr/bin/env python3
"""BeadFormer-S fine-tune: detail-weighted, fg-emphasised, colour-sparse.

Differences from the original train.py run:
  * initialised from beadformer_s.pt (acc 0.424 / dE 10.34 / fgIoU 0.917)
  * per-cell detail weights (edge/detail cells x8) on hard + soft CE,
    targeting eyes/mouth and other 1-2 cell structures
  * fg-head BCE weight x3 (fg was predicting almost-full foreground)
  * differentiable colour-usage penalty: sum_c sqrt(usage_c) over fg cells
    (soft colour count; pushes the 22.8 predicted colours toward the
    <=12-colour label budget)
  * soft-label loss restricted to the 16 nearest colours and renormalised
    over *available* colours only (the original soft loss charged mass on
    masked-out colours, which is why the logged loss was ~80,000)
  * mask value -1e4 in model.py (was -1e9, exploding log_softmax)
  * bf16 autocast, batch 12, eval chunked by 32, checkpoint + metrics
    every 25 epochs, best-by-dE checkpoint kept separately
  * split by source_id (500 train sources incl. flips = 1,000 samples,
    97 validation sources, originals only) matching the original split

Run on the AMD GPU image (PyTorch preinstalled):
    PYTORCH_ALLOC_CONF=expandable_segments:True python3 -u finetune.py 2>&1 | tee finetune.log
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BeadFormerS

SET_KEYS = ['24', '48', '72', '96', '120', '221', '264', '291']


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--init', default='beadformer_s.pt')
    ap.add_argument('--out', default='beadformer_ft.pt')
    ap.add_argument('--best', default='beadformer_ft_best.pt')
    ap.add_argument('--eval-every', type=int, default=25)
    ap.add_argument('--eval-chunk', type=int, default=32)
    ap.add_argument('--fg-weight', type=float, default=3.0)
    ap.add_argument('--color-penalty', type=float, default=0.03)
    ap.add_argument('--soft-weight', type=float, default=0.5)
    ap.add_argument('--max-steps', type=int, default=0,
                    help='smoke-test cap on steps per epoch (0 = all)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available()
                    else 'cpu')
    return ap.parse_args()


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    dev = args.device
    if dev == 'cuda':
        print(torch.cuda.get_device_name(0), flush=True)
    torch.manual_seed(0)

    cache = np.load(here / 'cache_ft.npz')
    imgs = cache['imgs']
    lab = np.load(here / 'labels_ft.npz')
    labels, fg, weights = lab['labels'], lab['fg'], lab['weights']
    source_id, is_flip = lab['source_id'], lab['is_flip']
    sets = np.load(here / 'sets.npz')
    LAB = np.load(here / 'palette_lab.npy')

    # Same source split as the original run (seed 0, 500/97), flips of
    # training sources join training; validation is originals only.
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(np.unique(source_id)))
    train_sources, val_sources = set(perm[:500].tolist()), set(perm[500:].tolist())
    tr = np.array([i for i in range(len(imgs))
                   if source_id[i] in train_sources])
    va = np.array([i for i in range(len(imgs))
                   if source_id[i] in val_sources and not is_flip[i]])
    print(f'samples {len(imgs)} train {len(tr)} val {len(va)}', flush=True)

    # Colour distance matrix + top-16 soft targets (tau=5, as before).
    D = np.sqrt(((LAB[:, None] - LAB[None]) ** 2).sum(-1))
    soft_full = np.exp(-D / 5.0)
    soft_full /= soft_full.sum(1, keepdims=True)
    topk_idx = np.argsort(-soft_full, axis=1)[:, :16]
    topk_val = np.take_along_axis(soft_full, topk_idx, axis=1)
    topk_val /= topk_val.sum(1, keepdims=True)
    soft_idx = torch.tensor(topk_idx, dtype=torch.long, device=dev)
    soft_val = torch.tensor(topk_val, dtype=torch.float32, device=dev)

    model = BeadFormerS(LAB).to(dev)
    state = torch.load(here / args.init, map_location=dev, weights_only=True)
    model.load_state_dict(state)
    print('params', sum(p.numel() for p in model.parameters()),
          'init', args.init, flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-6)
    use_amp = dev == 'cuda'

    def evaluate(tag):
        model.eval()
        preds, fg_preds = [], []
        with torch.no_grad():
            for i in range(0, len(va), args.eval_chunk):
                b = va[i:i + args.eval_chunk]
                x = torch.tensor(imgs[b], dtype=torch.float32, device=dev)
                x = x.permute(0, 3, 1, 2) / 255
                av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
                with torch.autocast('cuda', dtype=torch.bfloat16,
                                    enabled=use_amp):
                    logits, fg_logit, _ = model(
                        x, av, 58, torch.ones(len(b), device=dev),
                        torch.zeros(len(b), dtype=torch.long, device=dev))
                preds.append(logits.float().argmax(1).cpu().numpy())
                fg_preds.append(fg_logit.float().cpu().numpy() > 0)
        pred = np.concatenate(preds)
        fgp = np.concatenate(fg_preds)
        yv, mm = labels[va], labels[va] >= 0
        acc = (pred[mm] == yv[mm]).mean()
        d_e = D[pred[mm], yv[mm]].mean()
        colors = np.mean([len(set(pred[j][mm[j]].tolist()))
                          for j in range(len(va))])
        iou = (fgp & fg[va]).sum() / (fgp | fg[va]).sum()
        print(f'{tag} t{time.time() - t0:.0f}s acc{acc:.3f} dE{d_e:.2f} '
              f'colors{colors:.1f} fgIoU{iou:.3f}', flush=True)
        return acc, d_e, colors, iou

    t0 = time.time()
    best_d_e = evaluate('ep0-init')[1]
    torch.save(model.state_dict(), here / args.best)

    for ep in range(args.epochs):
        model.train()
        order = tr[rng.permutation(len(tr))]
        tot = dict(loss=0.0, hard=0.0, soft=0.0, fg=0.0, color=0.0)
        steps = 0
        for i in range(0, len(order), args.batch):
            if args.max_steps and steps >= args.max_steps:
                break
            b = order[i:i + args.batch]
            B = len(b)
            sk = SET_KEYS[rng.integers(len(SET_KEYS))]
            avail = np.tile(sets[f'avail_{sk}'], (B, 1)).copy()
            for j in range(B):  # random exclude 0-5 colours, as before
                cand = np.where(avail[j])[0]
                if len(cand) > 10:
                    ex = rng.choice(cand, size=rng.integers(0, 6),
                                    replace=False)
                    avail[j, ex] = False
            mapping = sets[f'map_{sk}']
            y = labels[b].copy()
            m = y >= 0
            y[m] = mapping[y[m]]

            x = torch.tensor(imgs[b], dtype=torch.float32, device=dev)
            x = x.permute(0, 3, 1, 2) / 255
            yt = torch.tensor(y.astype(np.int64), device=dev)
            ft = torch.tensor(fg[b], dtype=torch.float32, device=dev)
            wt = torch.tensor(weights[b].astype(np.float32), device=dev)
            av = torch.tensor(avail, device=dev)

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                logits, fg_logit, _risk = model(
                    x, av, 58, torch.ones(B, device=dev),
                    torch.zeros(B, dtype=torch.long, device=dev))
                logits = logits.float()
                mask = yt >= 0
                w = wt[mask]
                hard_cells = F.cross_entropy(
                    logits.permute(0, 2, 3, 1)[mask], yt[mask],
                    reduction='none')
                hard = (hard_cells * w).sum() / w.sum()

                # Soft loss over 16 nearest colours, renormalised over
                # colours available in this sample's set.
                logp = F.log_softmax(logits, dim=1).permute(0, 2, 3, 1)
                y_clamped = yt.clamp(min=0)
                idx = soft_idx[y_clamped]              # B,58,58,16
                val = soft_val[y_clamped].clone()
                avail_cells = av[:, None, None, :].expand(B, 58, 58, 291)
                val = val * torch.gather(
                    avail_cells.float(), 3, idx)
                val = val / val.sum(-1, keepdim=True).clamp(min=1e-8)
                soft_cells = -(val * torch.gather(logp, 3, idx)).sum(-1)
                soft = (soft_cells[mask] * w).sum() / w.sum()

                fg_loss = F.binary_cross_entropy_with_logits(
                    fg_logit.float(), ft)

                # Soft colour count over foreground cells.
                probs = F.softmax(logits, dim=1)
                usage = (probs * ft[:, None]).sum((2, 3)) \
                    / ft.sum((1, 2)).clamp(min=1)[:, None]
                color_pen = torch.sqrt(usage + 1e-8).sum(1).mean()

                loss = (hard + args.soft_weight * soft
                        + args.fg_weight * fg_loss
                        + args.color_penalty * color_pen)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
            tot['loss'] += loss.item()
            tot['hard'] += hard.item()
            tot['soft'] += soft.item()
            tot['fg'] += fg_loss.item()
            tot['color'] += color_pen.item()
        sched.step()

        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            print(f"ep{ep + 1} loss{tot['loss'] / max(steps, 1):.3f} "
                  f"hard{tot['hard'] / max(steps, 1):.3f} "
                  f"soft{tot['soft'] / max(steps, 1):.3f} "
                  f"fg{tot['fg'] / max(steps, 1):.3f} "
                  f"colorpen{tot['color'] / max(steps, 1):.2f} "
                  f"lr{sched.get_last_lr()[0]:.2e}", flush=True)
            _acc, d_e, _colors, _iou = evaluate(f'ep{ep + 1}')
            torch.save(model.state_dict(), here / args.out)
            if d_e < best_d_e:
                best_d_e = d_e
                torch.save(model.state_dict(), here / args.best)
                print(f'  new best dE {best_d_e:.2f} -> {args.best}',
                      flush=True)

    print(f'done best_dE {best_d_e:.2f} saved {args.out} / {args.best}',
          flush=True)


if __name__ == '__main__':
    main()
