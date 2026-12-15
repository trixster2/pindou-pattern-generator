# -*- coding: utf-8 -*-
"""BeadFormer v3 训练：连续 Lab + CIEDE2000 + 显式 mode 条件。

相对 v2 的改动：
  1. 数据用 beadnet_v3.npz：ANIME 域（alpha 零噪声）+ 五域 + **显式 mode 标签**
     （不再从 fg 是否全 1 反推，那等于把答案当条件）。
  2. 评测分域报告（动漫/ToonOut/emoji/合成/照片），混平均会掩盖短板。
  3. NaN 防护：任一步 loss 非有限就跳过该 batch 并计数；只有有限指标才存 best。
  4. 断点续训：--resume 读取 .pt 里的 epoch/optimizer/最佳指标。
  5. 速度：npz 一次性读入内存（npz 每次取成员都会解压全量，实测 14s/次）。

loss = ΔE00(pred_lab, gt_lab)@fg + 3*BCE(fg) + 0.3*CE(291 辅助头)
"""
import os, sys, time, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import BeadFormerV2
from eval_beadformer import LAB, srgb_to_lab, palette_rgb_from_lab
import palette as _palette

ROOT = os.path.dirname(os.path.abspath(__file__))
DOM_NAMES = {0: "anime", 1: "toonout", 2: "emoji", 3: "composite", 4: "photo"}


def ciede2000_torch(lab1, lab2, eps=1e-8):
    """ΔE00（Sharma 2005，可微）。

    数值安全：CIEDE2000 有 5 处 sqrt 参数可能为 0，此时导数无界（0/0）。
    模型初始 a=b=0（tanh(0)=0）、白/黑区域长期 a=b≈0，每处都必须加 eps，
    否则反向传播第一步就 NaN。eps 对 ΔE 数值影响 < 1e-4。
    """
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
    Rt = -torch.sin(2 * dth * 3.14159265 / 180) * Rc      # 因子 2 不能丢
    inner = (dLp / Sl)**2 + (dCp / Sc)**2 + (dHp / Sh)**2 + Rt * (dCp / Sc) * (dHp / Sh)
    return torch.sqrt(inner.clamp(min=0.0) + eps)


def _hue_deg(a, b, eps=1e-8):
    """安全色相角：atan2 在 (0,0) 处导数 NaN。先归一化成单位向量，
    灰格（C<=1e-3）显式置 (1,0)，未选分支不参与反传。"""
    C = torch.sqrt(a**2 + b**2 + eps)
    gray = C <= 1e-3
    ua = torch.where(gray, torch.ones_like(a), a / C.clamp(min=1e-12))
    ub = torch.where(gray, torch.zeros_like(b), b / C.clamp(min=1e-12))
    return torch.atan2(ub, ua) * 180 / 3.14159265 % 360


def srgb_to_lab_torch(rgb255, dev):
    c = rgb255.float() / 255.0
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], device=dev)
    xyz = (lin @ M.T) / torch.tensor([0.95047, 1.0, 1.08883], device=dev)
    f = torch.where(xyz > 0.008856, torch.pow(xyz.clamp(min=1e-8), 1 / 3),
                    7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16,
                        500 * (f[..., 0] - f[..., 1]),
                        200 * (f[..., 1] - f[..., 2])], -1)


class Data:
    """一次性读入内存。npz 每次成员访问都会解压全量（14s/次），必须先取出。"""

    def __init__(self, path):
        z = np.load(path)
        t0 = time.time()
        self.x = z['x']; self.lab = z['lab']; self.fg = z['fg']
        self.split = z['split']; self.dom = z['dom']
        self.mode = z['mode'] if 'mode' in z.files else None
        z.close()
        print(f'data loaded {time.time()-t0:.1f}s  x={self.x.shape}', flush=True)

    def batch(self, b, grid, dev):
        x_np = self.x[b]
        xf = torch.tensor(x_np.transpose(0, 3, 1, 2).astype(np.float32), device=dev) / 255.0
        gh, gw = grid if isinstance(grid, (tuple, list)) else (grid, grid)
        cm = F.adaptive_avg_pool2d(xf * 255.0, (gh, gw)).permute(0, 2, 3, 1)
        gt_lab = srgb_to_lab_torch(cm, dev)
        a = torch.tensor(self.fg[b].astype(np.float32), device=dev)[:, None]
        fg = (F.interpolate(a, size=(gh, gw), mode='area')[:, 0] > 0.5).float()
        if self.mode is not None:
            mode = torch.tensor(self.mode[b].astype(np.float32), device=dev)
        else:
            mode = (fg > 0.5).reshape(len(b), -1).all(dim=1).float()
        return xf, gt_lab, fg, mode


@torch.no_grad()
def evaluate(model, data, idxs, dev, pal_t, grid=32, per_domain=False):
    model.eval()
    buckets = {}
    for i in range(0, len(idxs), 32):
        b = idxs[i:i + 32]
        x, gt, fgt, mode = data.batch(b, grid, dev)
        av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
        lab, fg_logit, _ = model(x, av, grid, mode, torch.zeros(len(b), device=dev))
        with torch.autocast('cuda', enabled=False):
            d = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())
        m = fgt > 0.5
        fgp = fg_logit > 0
        inter = (fgp & m).sum(dim=(1, 2)).float()
        union = (fgp | m).sum(dim=(1, 2)).float().clamp(min=1)
        iou = inter / union
        des = (d * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1)
        doms = data.dom[b] if per_domain else np.zeros(len(b), int)
        for j in range(len(b)):
            if m[j].sum() == 0:
                continue
            k = int(doms[j])
            buckets.setdefault(k, [[], []])
            buckets[k][0].append(float(des[j]))
            buckets[k][1].append(float(iou[j]))
    model.train()
    allDE = [v for k in buckets for v in buckets[k][0]]
    allIOU = [v for k in buckets for v in buckets[k][1]]
    res = {"dE": float(np.mean(allDE)) if allDE else float("nan"),
           "iou": float(np.mean(allIOU)) if allIOU else float("nan")}
    if per_domain:
        res["per_domain"] = {DOM_NAMES.get(k, str(k)): dict(
            dE=round(float(np.mean(v[0])), 2), iou=round(float(np.mean(v[1])), 3), n=len(v[0]))
            for k, v in sorted(buckets.items())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'beadnet_v3.npz'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'beadformer_v3.pt'))
    ap.add_argument('--last', default=os.path.join(ROOT, 'beadformer_v3_last.pt'))
    ap.add_argument('--eval-every', type=int, default=5)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--p58', type=float, default=0.10)
    ap.add_argument('--resume', default='')
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU', flush=True)
    if dev == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0); np.random.seed(0)

    data = Data(args.data)
    tr = np.where(data.split == 0)[0]
    va = np.where(data.split == 1)[0]
    print(f"train {len(tr)} val {len(va)}", flush=True)

    lab_pal = LAB.astype(np.float64)
    lab_pal2 = srgb_to_lab(palette_rgb_from_lab(lab_pal))
    pal_t = torch.tensor(lab_pal2, dtype=torch.float32, device=dev)

    TIERS = [24, 48, 72, 96, 120, 221, 264, 291]
    sp = _palette.find('sets.npz')
    tier_avail = {}
    if sp:
        _s = np.load(sp)
        for t in TIERS:
            tier_avail[t] = _s[f'avail_{t}'].copy()

    model = BeadFormerV2(lab_pal).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    start_ep, best = 0, float('inf')
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=dev)
        if isinstance(ck, dict) and 'model' in ck:
            model.load_state_dict(ck['model'])
            if 'opt' in ck:
                try: opt.load_state_dict(ck['opt'])
                except Exception: pass
            start_ep = int(ck.get('epoch', 0))
            best = float(ck.get('best', float('inf')))
            print(f'resumed from {args.resume} @ep{start_ep} best={best:.2f}', flush=True)
        else:
            model.load_state_dict(ck, strict=False)
            print(f'init weights from {args.resume}', flush=True)
    print('params', round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'M', flush=True)

    rng = np.random.default_rng(0)
    t0, nan_skips = time.time(), 0
    ev = evaluate(model, data, va, dev, pal_t, per_domain=True)
    print(f"ep{start_ep} val ΔE={ev['dE']:.2f} fgIoU={ev['iou']:.3f} {ev.get('per_domain')}", flush=True)

    for ep in range(start_ep, args.epochs):
        model.train()
        order = tr[rng.permutation(len(tr))]
        tot = {'loss': 0.0, 'dE': 0.0, 'fg': 0.0, 'ce': 0.0}
        steps = 0
        for i in range(0, len(order), args.batch):
            if args.max_steps and steps >= args.max_steps:
                break
            b = order[i:i + args.batch]
            B = len(b)
            # 多尺寸微调采样：方形多档 + 非方形（权重偏向未训大尺寸，保留29/32防遗忘）
            _r = rng.random()
            if _r < 0.30:
                grid = int(rng.choice([29, 32, 32]))
            elif _r < 0.75:
                grid = int(rng.choice([40, 48, 52, 58, 64, 78]))
            elif _r < 0.90:
                grid = int(rng.choice([87, 104]))
            else:
                grid = (int(rng.choice([32, 40, 48, 58])), int(rng.choice([40, 52, 60, 78])))
            x, gt, fgt, mode_t = data.batch(b, grid, dev)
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
                near_list = []
                for j in range(B):
                    cand = torch.where(av[j])[0]
                    dj = ((gt[j].reshape(-1, 1, 3) - pal_t[cand].reshape(1, -1, 3)) ** 2).sum(-1)
                    gh, gw = grid if isinstance(grid, tuple) else (grid, grid)
                    near_list.append(cand[dj.argmin(1)].reshape(gh, gw))
                near = torch.stack(near_list)
            else:
                av = torch.ones(B, 291, dtype=torch.bool, device=dev)
                budget_t = torch.zeros(B, device=dev)
                dfull = ((gt.reshape(-1, 1, 3) - pal_t.reshape(1, -1, 3)) ** 2).sum(-1)
                gh, gw = grid if isinstance(grid, tuple) else (grid, grid)
                near = dfull.argmin(1).reshape(B, gh, gw)

            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                lab, fg_logit, logits = model(x, av, grid, mode_t, budget_t)
            with torch.autocast('cuda', enabled=False):
                m = fgt > 0.5
                dE_map = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())
                loss_dE = dE_map[m].mean() if m.any() else lab.sum() * 0.0
                loss_fg = F.binary_cross_entropy_with_logits(fg_logit.float(), fgt)
                ce = F.cross_entropy(logits.float().permute(0, 2, 3, 1)[m], near[m]) if m.any() else lab.sum() * 0.0
                loss = loss_dE + 3.0 * loss_fg + 0.3 * ce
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
        sched.step()
        print(f"ep{ep+1} t{time.time()-t0:.0f}s steps{steps} skips{nan_skips} "
              f"loss{tot['loss']/max(steps,1):.3f} ΔE{tot['dE']/max(steps,1):.2f} "
              f"fg{tot['fg']/max(steps,1):.3f} ce{tot['ce']/max(steps,1):.3f}", flush=True)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            ev = evaluate(model, data, va, dev, pal_t, per_domain=True)
            print(f"  VAL ΔE={ev['dE']:.2f} fgIoU={ev['iou']:.3f}", flush=True)
            for k, v in ev.get('per_domain', {}).items():
                print(f"    {k:10s} dE={v['dE']:6.2f} iou={v['iou']:.3f} n={v['n']}", flush=True)
            ck = dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep + 1, best=best)
            torch.save(ck, args.last)
            if np.isfinite(ev['dE']) and ev['dE'] < best:
                best = ev['dE']
                ck['best'] = best
                torch.save(ck, args.out)
                print(f"  new best ΔE={best:.2f} -> {args.out}", flush=True)
    print(f"done best ΔE={best:.2f} skips={nan_skips} saved {args.out}", flush=True)


if __name__ == '__main__':
    main()
