# -*- coding: utf-8 -*-
"""BeadFormer V3 微调：384 输入 + 真实 2000 张 + 旧域回放。

依据 AUDIT.md（2026-12-14 零样本实测）：stem 全卷积，384 直接进 stem，
特征 48->96，不加层、不改权重结构。78 格 ΔE 2.88->1.53，fgIoU 微降 0.01。

与 train_v3_arbitrary.py 的差异：
  1. 真实图从 images512/ 读图 resize 384（真细节），不用 npz 里 192 的 x 放大；
     gt Lab 由 384 图 adaptive_avg_pool 实时算；fg 用 npz 的 fg512 下采样。
  2. 旧域回放防遗忘动漫/emoji：--replay-data 指向旧 beadnet_v3.npz
     （魔搭实例上已有 arbitrary/data/beadnet_v3.npz，8496 条 192 图，
     放大到 384 只防遗忘、不提供细节）。每 epoch 混入 replay-ratio 比例。
     文件不存在则自动跳过并警告（只靠低 lr 防遗忘）。
  3. fg 头重点：loss_fg = BCE + Dice，权重默认 5（原 3）；fg_head lr x3。
  4. --init 只载权重（忽略 checkpoint 里的 opt/epoch），区别于 --resume 续训。
  5. 评估：真实 val200 @52 与 @78、旧域 val 子集 @32（防遗忘哨兵）；
     best 按 score = dE52 + 2*(1-fgIoU52) 选，兼顾 ΔE 与 fg。

loss = ΔE00(pred,gt)@fg + fg_weight*(BCE+Dice)(fg) + 0.3*CE(291 辅助头)
默认：epochs 15, batch 8, lr 1e-4（384 激活 x4，batch 减半保显存）。
"""
import os, sys, time, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from model_v2 import BeadFormerV2
import palette as _palette

CATS = ['portrait', 'pet', 'food', 'landscape', 'street', 'anime_goods']
DOM_NAMES = {0: "anime", 1: "toonout", 2: "emoji", 3: "composite", 4: "photo"}


# ---------- CIEDE2000（同 train_v3_arbitrary，eps 防 NaN） ----------
def ciede2000_torch(lab1, lab2, eps=1e-8):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = torch.sqrt(a1**2 + b1**2 + eps); C2 = torch.sqrt(a2**2 + b2**2 + eps)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - torch.sqrt(Cb**7 / (Cb**7 + 25.0**7) + eps))
    a1p = (1 + G) * a1; a2p = (1 + G) * a2
    C1p = torch.sqrt(a1p**2 + b1**2 + eps); C2p = torch.sqrt(a2p**2 + b2**2 + eps)
    h1p = _hue_deg(a1p, b1, eps); h2p = _hue_deg(a2p, b2, eps)
    dLp = L2 - L1; dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = torch.where(dhp > 180, dhp - 360, torch.where(dhp < -180, dhp + 360, dhp))
    dhp = torch.where(C1p * C2p == 0, torch.zeros_like(dhp), dhp)
    prod = C1p * C2p
    has_chroma = (prod > 1e-6).float()
    dHp = has_chroma * 2 * torch.sqrt(prod.clamp(min=eps)) * torch.sin(dhp * 3.14159265 / 360)
    Lbp = (L1 + L2) / 2; Cbp = (C1p + C2p) / 2
    hsum = h1p + h2p
    hbp = torch.where(C1p * C2p == 0, hsum,
                      torch.where(torch.abs(h1p - h2p) <= 180, hsum / 2,
                                  torch.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    T = (1 - 0.17 * torch.cos(hbp * 3.14159265 / 180 - 30 * 3.14159265 / 180)
         + 0.24 * torch.cos(2 * hbp * 3.14159265 / 180)
         + 0.32 * torch.cos(3 * hbp * 3.14159265 / 180 + 6 * 3.14159265 / 180)
         - 0.20 * torch.cos(4 * hbp * 3.14159265 / 180 - 63 * 3.14159265 / 180))
    dth = 30 * torch.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * torch.sqrt(Cbp**7 / (Cbp**7 + 25.0**7) + eps)
    Sl = 1 + (0.015 * (Lbp - 50)**2) / torch.sqrt(20 + (Lbp - 50)**2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -torch.sin(2 * dth * 3.14159265 / 180) * Rc
    inner = (dLp / Sl)**2 + (dCp / Sc)**2 + (dHp / Sh)**2 + Rt * (dCp / Sc) * (dHp / Sh)
    return torch.sqrt(inner.clamp(min=0.0) + eps)


def _hue_deg(a, b, eps=1e-8):
    C = torch.sqrt(a**2 + b**2 + eps)
    gray = C <= 1e-3
    ua = torch.where(gray, torch.ones_like(a), a / C.clamp(min=1e-12))
    ub = torch.where(gray, torch.zeros_like(b), b / C.clamp(min=1e-12))
    return torch.atan2(ub, ua) * 180 / 3.14159265 % 360


def srgb_to_lab_torch(rgb255):
    c = rgb255.float() / 255.0
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], device=rgb255.device)
    xyz = (lin @ M.T) / torch.tensor([0.95047, 1.0, 1.08883], device=rgb255.device)
    f = torch.where(xyz > 0.008856, torch.pow(xyz.clamp(min=1e-8), 1 / 3),
                    7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16,
                        500 * (f[..., 0] - f[..., 1]),
                        200 * (f[..., 1] - f[..., 2])], -1)


class RealData:
    """真实 2000：images512 读图 resize 384 预载 uint8（约 884MB RAM）；
    npz 只取 fg512/split/mode/cat，不取 192 的 x（防误用放大图）。"""

    def __init__(self, npz_path, images_dir, files_json, input_size=384, limit=0):
        meta = json.load(open(files_json))
        self.files = meta['files']
        z = np.load(npz_path)
        fg512 = z['fg512']; self.split = z['split']
        self.mode = z['mode']; self.cat = z['cat']
        z.close()
        assert len(self.files) == len(self.split), \
            f"real_files.json {len(self.files)} != npz {len(self.split)}，顺序对不上，停"
        n = limit if limit else len(self.files)
        self.n = n
        # fg512 下采样到 256 存（grid 最大 104，足够；省 400MB RAM）
        fg_t = torch.tensor(fg512[:n].astype(np.float32))[:, None]
        self.fg = (F.interpolate(fg_t, size=(256, 256), mode='area')[:, 0] > 0.5
                   ).numpy().astype(np.uint8)
        del fg512, fg_t
        t0 = time.time()
        self.x = np.zeros((n, input_size, input_size, 3), np.uint8)
        for i in range(n):
            p = os.path.join(images_dir, self.files[i])
            im = Image.open(p).convert('RGB').resize((input_size, input_size), Image.LANCZOS)
            self.x[i] = np.array(im)
            if (i + 1) % 500 == 0:
                print(f'  real images {i+1}/{n} {time.time()-t0:.0f}s', flush=True)
        print(f'real data {n} imgs @{input_size} loaded {time.time()-t0:.1f}s '
              f'train {(self.split[:n]==0).sum()} val {(self.split[:n]==1).sum()}', flush=True)


class ReplayData:
    """旧域回放：beadnet_v3.npz 的 x(192)/fg/split/dom/mode，batch 时放大 384。"""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        self.x = z['x']; self.fg = z['fg']; self.split = z['split']; self.dom = z['dom']
        self.mode = z['mode'] if 'mode' in z.files else None
        z.close()
        print(f'replay data x={self.x.shape} train {(self.split==0).sum()} '
              f'val {(self.split==1).sum()}', flush=True)


def make_batch(items, real, replay, grid, dev, input_size):
    """items: [(kind, idx)] kind 0=real 1=replay。返回 x,gt_lab,fg,mode。"""
    gh, gw = grid if isinstance(grid, (tuple, list)) else (grid, grid)
    xs, fgs, modes = [], [], []
    for kind, idx in items:
        if kind == 0:
            xs.append(torch.tensor(real.x[idx].transpose(2, 0, 1).astype(np.float32)))
            if real.mode[idx] == 1:
                fgs.append(torch.ones(1, 256, 256))
            else:
                fgs.append(torch.tensor(real.fg[idx].astype(np.float32))[None])
            modes.append(float(real.mode[idx]))
        else:
            x192 = torch.tensor(replay.x[idx].transpose(2, 0, 1).astype(np.float32))[None]
            xs.append(F.interpolate(x192, size=(input_size, input_size),
                                    mode='bilinear', align_corners=False)[0])
            fgs.append(torch.tensor(replay.fg[idx].astype(np.float32))[None])
            modes.append(float(replay.mode[idx]) if replay.mode is not None else 0.0)
    xf = torch.stack(xs).to(dev) / 255.0
    cm = F.adaptive_avg_pool2d(xf * 255.0, (gh, gw)).permute(0, 2, 3, 1)
    gt_lab = srgb_to_lab_torch(cm)
    fg = torch.stack([F.interpolate(f[None].to(dev), size=(gh, gw), mode='area')[0, 0]
                      for f in fgs])
    fg = (fg > 0.5).float()
    return xf, gt_lab, fg, torch.tensor(modes, device=dev)


@torch.no_grad()
def evaluate(model, items, real, replay, dev, grid, input_size, batch=16, groups=None):
    model.eval()
    buckets = {}
    for i in range(0, len(items), batch):
        b = items[i:i + batch]
        x, gt, fgt, mode = make_batch(b, real, replay, grid, dev, input_size)
        av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
        lab, fg_logit, _ = model(x, av, grid, mode, torch.zeros(len(b), device=dev))
        d = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())
        m = fgt > 0.5
        fgp = fg_logit > 0
        inter = (fgp & m).sum(dim=(1, 2)).float()
        union = (fgp | m).sum(dim=(1, 2)).float().clamp(min=1)
        iou = inter / union
        des = (d * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1)
        for j in range(len(b)):
            if m[j].sum() == 0:
                continue
            k = groups[b[j][1]] if groups is not None else 'all'
            buckets.setdefault(k, [[], []])
            buckets[k][0].append(float(des[j])); buckets[k][1].append(float(iou[j]))
    model.train()
    allDE = [v for k in buckets for v in buckets[k][0]]
    allIOU = [v for k in buckets for v in buckets[k][1]]
    res = {"dE": float(np.mean(allDE)) if allDE else float("nan"),
           "iou": float(np.mean(allIOU)) if allIOU else float("nan")}
    if groups is not None:
        res["per_group"] = {str(k): dict(dE=round(float(np.mean(v[0])), 2),
                                         iou=round(float(np.mean(v[1])), 3), n=len(v[0]))
                            for k, v in sorted(buckets.items(), key=lambda kv: str(kv[0]))}
    return res


def sample_grid(rng):
    r = rng.random()
    if r < 0.20:
        return int(rng.choice([29, 32, 32]))
    if r < 0.65:
        return int(rng.choice([40, 48, 52, 52, 58, 64]))
    if r < 0.85:
        return int(rng.choice([78, 78, 64]))
    if r < 0.90:
        return int(rng.choice([87, 104]))
    return (int(rng.choice([32, 40, 48, 58])), int(rng.choice([40, 52, 60, 78])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--input-size', type=int, default=384)
    ap.add_argument('--real-npz', default=os.path.join(ROOT, 'beadnet_real_v3.npz'))
    ap.add_argument('--images512', default=os.path.join(ROOT, 'images512'))
    ap.add_argument('--files-json', default=os.path.join(ROOT, 'real_files.json'))
    ap.add_argument('--replay-data', default=os.path.join(ROOT, 'beadnet_v3.npz'),
                    help='旧域 npz；不存在则跳过回放')
    ap.add_argument('--replay-ratio', type=float, default=0.35,
                    help='每 epoch 回放样本数 = 真实 train 数 * ratio/(1-ratio) 近似，0=不回放')
    ap.add_argument('--fg-weight', type=float, default=5.0)
    ap.add_argument('--init', default='', help='只载权重微调（忽略 opt/epoch）')
    ap.add_argument('--resume', default='', help='断点续训（含 opt/epoch）')
    ap.add_argument('--out', default=os.path.join(ROOT, 'beadformer_v3_384_best.pt'))
    ap.add_argument('--last', default=os.path.join(ROOT, 'beadformer_v3_384_last.pt'))
    ap.add_argument('--eval-every', type=int, default=1)
    ap.add_argument('--eval-batch', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='冒烟：只载前 N 张真实图')
    ap.add_argument('--max-steps', type=int, default=0)
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU', flush=True)
    if dev == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0); np.random.seed(0)
    rng = np.random.default_rng(0)

    real = RealData(args.real_npz, args.images512, args.files_json,
                    args.input_size, args.limit)
    replay = None
    if args.replay_ratio > 0 and os.path.exists(args.replay_data):
        replay = ReplayData(args.replay_data)
    else:
        print(f'WARNING no replay data at {args.replay_data}，只靠低 lr 防遗忘', flush=True)

    real_tr = [(0, int(i)) for i in np.where(real.split[:real.n] == 0)[0]]
    real_va = [(0, int(i)) for i in np.where(real.split[:real.n] == 1)[0]]
    replay_tr = [(1, int(i)) for i in np.where(replay.split == 0)[0]] if replay else []
    replay_va = [(1, int(i)) for i in np.where(replay.split == 1)[0][:200]] if replay else []
    n_replay_ep = int(len(real_tr) * args.replay_ratio / max(1 - args.replay_ratio, 1e-6)) \
        if replay else 0
    print(f'real train {len(real_tr)} val {len(real_va)} | replay/epoch {n_replay_ep} '
          f'(pool {len(replay_tr)})', flush=True)

    lab_pal = _palette.LAB.astype(np.float64)
    pal_t = torch.tensor(lab_pal, dtype=torch.float32, device=dev)
    TIERS = [24, 48, 72, 96, 120, 221, 264, 291]
    tier_avail = {}
    sp = _palette.find('sets.npz')
    if sp:
        _s = np.load(sp)
        for t in TIERS:
            tier_avail[t] = _s[f'avail_{t}'].copy()

    model = BeadFormerV2(lab_pal).to(dev)
    # fg 头重点：lr x3；其余 lr
    fg_params = list(model.fg_head.parameters())
    fg_ids = {id(p) for p in fg_params}
    base_params = [p for p in model.parameters() if id(p) not in fg_ids]
    opt = torch.optim.AdamW([
        {'params': base_params, 'lr': args.lr},
        {'params': fg_params, 'lr': args.lr * 3},
    ], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    start_ep, best = 0, float('inf')
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=dev)
        sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f'init weights {args.init} missing={missing} unexpected={unexpected}', flush=True)
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=dev)
        if isinstance(ck, dict) and 'model' in ck:
            model.load_state_dict(ck['model'])
            if 'opt' in ck:
                try: opt.load_state_dict(ck['opt'])
                except Exception: pass
            start_ep = int(ck.get('epoch', 0)); best = float(ck.get('best', float('inf')))
            print(f'resumed {args.resume} @ep{start_ep} best={best:.3f}', flush=True)
    print('params', round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'M', flush=True)

    def run_eval(tag):
        groups = {i: CATS[int(real.cat[i])] for _, i in real_va}
        ev52 = evaluate(model, real_va, real, replay, dev, 52, args.input_size, batch=args.eval_batch, groups=groups)
        ev78 = evaluate(model, real_va, real, replay, dev, 78, args.input_size, batch=args.eval_batch)
        msg = (f"{tag} realVAL52 ΔE={ev52['dE']:.2f} fgIoU={ev52['iou']:.3f} | "
               f"VAL78 ΔE={ev78['dE']:.2f} fgIoU={ev78['iou']:.3f}")
        if replay_va:
            evr = evaluate(model, replay_va, real, replay, dev, 32, args.input_size, batch=args.eval_batch)
            msg += f" | replayVAL32 ΔE={evr['dE']:.2f} fgIoU={evr['iou']:.3f}"
        print(msg, flush=True)
        for k, v in ev52.get('per_group', {}).items():
            print(f"    {k:12s} dE={v['dE']:6.2f} iou={v['iou']:.3f} n={v['n']}", flush=True)
        return ev52

    ev = run_eval(f'ep{start_ep}')
    best = min(best, ev['dE'] + 2 * (1 - ev['iou'])) if start_ep == 0 else best

    t0, nan_skips = time.time(), 0
    for ep in range(start_ep, args.epochs):
        model.train()
        items = list(real_tr)
        if replay and n_replay_ep:
            pick = rng.choice(len(replay_tr), size=min(n_replay_ep, len(replay_tr)),
                              replace=False)
            items += [replay_tr[int(i)] for i in pick]
        rng.shuffle(items)
        tot = {'loss': 0.0, 'dE': 0.0, 'fg': 0.0, 'ce': 0.0}
        steps = 0
        for i in range(0, len(items), args.batch):
            if args.max_steps and steps >= args.max_steps:
                break
            b = items[i:i + args.batch]
            B = len(b)
            grid = sample_grid(rng)
            gh, gw = grid if isinstance(grid, tuple) else (grid, grid)
            x, gt, fgt, mode_t = make_batch(b, real, replay, grid, dev, args.input_size)
            if tier_avail:
                tier = int(rng.choice(TIERS))
                av_np = np.tile(tier_avail[tier], (B, 1)).copy()
                for j in range(B):
                    cand = np.where(av_np[j])[0]
                    if len(cand) > 10:
                        ex = rng.choice(cand, size=int(rng.integers(0, 6)), replace=False)
                        av_np[j, ex] = False
                av = torch.tensor(av_np, device=dev)
                budget_t = torch.full((B,), float(tier), device=dev)
                near = torch.stack([
                    torch.where(av[j])[0][
                        ((gt[j].reshape(-1, 1, 3) -
                          pal_t[torch.where(av[j])[0]].reshape(1, -1, 3)) ** 2).sum(-1).argmin(1)
                    ].reshape(gh, gw) for j in range(B)])
            else:
                av = torch.ones(B, 291, dtype=torch.bool, device=dev)
                budget_t = torch.zeros(B, device=dev)
                near = ((gt.reshape(-1, 1, 3) - pal_t.reshape(1, -1, 3)) ** 2
                        ).sum(-1).argmin(1).reshape(B, gh, gw)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                lab, fg_logit, logits = model(x, av, grid, mode_t, budget_t)
            with torch.autocast('cuda', enabled=False):
                m = fgt > 0.5
                dE_map = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())
                loss_dE = dE_map[m].mean() if m.any() else lab.sum() * 0.0
                bce = F.binary_cross_entropy_with_logits(fg_logit.float(), fgt)
                p = torch.sigmoid(fg_logit.float())
                dice = 1 - (2 * (p * fgt).sum(dim=(1, 2)) + 1) / \
                       (p.sum(dim=(1, 2)) + fgt.sum(dim=(1, 2)) + 1)
                loss_fg = bce + dice.mean()
                ce = F.cross_entropy(logits.float().permute(0, 2, 3, 1)[m], near[m]) \
                    if m.any() else lab.sum() * 0.0
                loss = loss_dE + args.fg_weight * loss_fg + 0.3 * ce
            if not torch.isfinite(loss):
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step(); steps += 1
            tot['loss'] += loss.item(); tot['dE'] += loss_dE.item()
            tot['fg'] += loss_fg.item(); tot['ce'] += ce.item()
            if steps == 1:
                print(f'  first step ok grid={grid} loss={loss.item():.3f} '
                      f'ΔE={loss_dE.item():.2f} fg={loss_fg.item():.3f}', flush=True)
        sched.step()
        print(f"ep{ep+1} t{time.time()-t0:.0f}s steps{steps} skips{nan_skips} "
              f"loss{tot['loss']/max(steps,1):.3f} ΔE{tot['dE']/max(steps,1):.2f} "
              f"fg{tot['fg']/max(steps,1):.3f} ce{tot['ce']/max(steps,1):.3f}", flush=True)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            ev = run_eval(f'  VAL ep{ep+1}')
            score = ev['dE'] + 2 * (1 - ev['iou'])
            ck = dict(model=model.state_dict(), opt=opt.state_dict(),
                      epoch=ep + 1, best=best, input_size=args.input_size)
            torch.save(ck, args.last)
            if np.isfinite(score) and score < best:
                best = score; ck['best'] = best
                torch.save(ck, args.out)
                print(f'  new best score={best:.3f} (dE52={ev["dE"]:.2f} '
                      f'iou={ev["iou"]:.3f}) -> {args.out}', flush=True)
    print(f'done best score={best:.3f} skips={nan_skips} saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
