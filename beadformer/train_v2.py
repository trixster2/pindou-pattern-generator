# -*- coding: utf-8 -*-
"""BeadFormer v2 训练：连续 Lab + CIEDE2000 损失。

loss = ΔE(pred_lab, gt_lab)@fg + 3*BCE(fg) + 0.3*CE(291类辅助头)

性能要点（踩过的坑）：
  npz 是压缩包，`z['x'][b]` 每取一次都会把整个 955MB 数组解压一遍（实测 14s/次）。
  必须先一次性读进内存再用下标切片，否则 GPU 全程空转、时间全花在 zip 解压。
数据: data/beadnet_v2.npz（见 build_dataset_v2.py）。
保存: beadformer_v2.pt（按 val ΔE 最优）+ beadformer_v2_last.pt。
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


def _hue_deg(a, b, eps=1e-8):
    """安全色相角（度）。

    atan2(b,a) 在 (0,0) 处导数 0/0 = NaN，而模型初始 a=b=0、白/黑区域也长期 a=b≈0。
    先把 (a,b) 归一化成单位向量再取 atan2，分母恒为 1；灰格显式置 (1,0) 使
    该处角度为 0 且梯度有界（where 的未选分支不参与反传）。
    """
    C = torch.sqrt(a**2 + b**2 + eps)
    # 阈值必须明显大于 sqrt(eps)≈1e-4，否则灰格(C≈1e-4)仍会走进 a/C 分支,
    # atan2(0,0) 的导数又是 NaN。1e-3 在 Lab 里是不可察觉的色度，视作灰。
    gray = C <= 1e-3
    ua = torch.where(gray, torch.ones_like(a), a / C.clamp(min=1e-12))
    ub = torch.where(gray, torch.zeros_like(b), b / C.clamp(min=1e-12))
    return torch.atan2(ub, ua) * 180 / 3.14159265 % 360


def ciede2000_torch(lab1, lab2, eps=1e-8):
    """lab* [..,3] -> ΔE00 [..]（可微，Sharma 2005）

    数值安全：CIEDE2000 里有 5 处 sqrt，参数为 0 时导数无界（0/0）。
    模型初始时 a=b=0（tanh(0)=0），白/黑区域也长期 a=b≈0，所以每处都必须加 eps，
    否则反向传播第一步就 NaN。eps 对 ΔE 数值影响 < 1e-4，可忽略。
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
    # dHp ∝ sqrt(C1p·C2p)：当某格 a=b=0（灰，模型初始 tanh(0)=0 必然如此）时
    # sqrt 在 0 处导数为无穷 → 整个网络梯度变 NaN。用 clamp+mask 让该项在
    # 灰格上取值与梯度都为 0（物理上也正确：无色相的格子没有色相角差）。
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
    # Sharma 2005: R_T = -sin(2Δθ)·R_C —— 因子 2 不能丢
    Rt = -torch.sin(2 * dth * 3.14159265 / 180) * Rc
    inner = (dLp / Sl)**2 + (dCp / Sc)**2 + (dHp / Sh)**2 + Rt * (dCp / Sc) * (dHp / Sh)
    return torch.sqrt(inner.clamp(min=0.0) + eps)


def srgb_to_lab_torch(rgb255, dev):
    """GPU 版 sRGB→Lab（D65），与 numpy 版同口径，实测 max 差 2e-5"""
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
    """一次性读入内存的容器。npz 每次成员访问都会解压全量，必须提前取出。"""

    def __init__(self, path):
        z = np.load(path)
        t0 = time.time()
        self.x = z['x']            # 955MB，只读
        self.lab = z['lab']
        self.fg = z['fg']
        self.split = z['split']
        self.dom = z['dom']
        z.close()
        print(f'data loaded in {time.time() - t0:.1f}s  x={self.x.shape}', flush=True)

    def batch(self, b, grid, dev, pal_lab2):
        """返回 x, gt_lab, fg, mode（GPU 上现场池化+转 Lab，和 32 网格口径一致）"""
        x_np = self.x[b]
        xf = torch.tensor(x_np.transpose(0, 3, 1, 2).astype(np.float32), device=dev) / 255.0
        cm = F.adaptive_avg_pool2d(xf * 255.0, (grid, grid)).permute(0, 2, 3, 1)
        gt_lab = srgb_to_lab_torch(cm, dev)
        a = torch.tensor(self.fg[b].astype(np.float32), device=dev)[:, None]
        fg = (F.interpolate(a, size=(grid, grid), mode='area')[:, 0] > 0.5).float()
        mode = (fg > 0.5).reshape(len(b), -1).all(dim=1).float()
        return xf, gt_lab, fg, mode


@torch.no_grad()
def evaluate(model, data, idxs, dev, pal_lab2, pal_t, grids=(32,)):
    model.eval()
    des, ious = [], []
    for g in grids:
        for i in range(0, len(idxs), 32):
            b = idxs[i:i + 32]
            x, gt, fgt, mode = data.batch(b, g, dev, pal_lab2)
            av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
            lab, fg_logit, _ = model(x, av, g, mode, torch.zeros(len(b), device=dev))
            d = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())
            m = fgt > 0.5
            des.append(d[m].mean().item())
            fgp = fg_logit > 0
            ious.append(((fgp & m).sum() / (fgp | m).sum().clamp(min=1)).item())
    model.train()
    return float(np.mean(des)), float(np.mean(ious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--init', default='')
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'beadnet_v2.npz'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'beadformer_v2.pt'))
    ap.add_argument('--last', default=os.path.join(ROOT, 'beadformer_v2_last.pt'))
    ap.add_argument('--eval-every', type=int, default=5)
    ap.add_argument('--max-steps', type=int, default=0, help='每 epoch 步数上限，0=全量（冒烟用）')
    ap.add_argument('--p58', type=float, default=0.25,
                    help='网格 58 的采样概率。58 格单步成本是 32 格的 2.9 倍'
                         '（1.305s vs 0.459s @B32），降到 1/8 可再省约 15% 总时间')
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

    sets_path = _palette.find('sets.npz')
    TIERS = [24, 48, 72, 96, 120, 221, 264, 291]
    tier_avail = {}
    if sets_path:
        _s = np.load(sets_path)
        for t in TIERS:
            tier_avail[t] = _s[f'avail_{t}'].copy()
        print(f'sets loaded: {sorted(tier_avail)}', flush=True)
    else:
        print('WARNING sets.npz not found', flush=True)

    model = BeadFormerV2(lab_pal).to(dev)
    if args.init and os.path.exists(args.init):
        model.load_state_dict(torch.load(args.init, map_location=dev), strict=False)
        print('init from', args.init, flush=True)
    print('params', round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'M', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    rng = np.random.default_rng(0)
    t0, best = time.time(), 1e9

    d0, i0 = evaluate(model, data, va, dev, lab_pal2, pal_t)
    print(f"ep0 val ΔE={d0:.2f} fgIoU={i0:.3f}", flush=True)

    for ep in range(args.epochs):
        model.train()
        order = tr[rng.permutation(len(tr))]
        tot = {'loss': 0.0, 'dE': 0.0, 'fg': 0.0, 'ce': 0.0}
        steps = 0
        for i in range(0, len(order), args.batch):
            if args.max_steps and steps >= args.max_steps:
                break
            b = order[i:i + args.batch]
            B = len(b)
            grid = 58 if rng.random() < args.p58 else int(rng.choice([29, 32, 32]))
            x_full, gt_lab, fgt, mode_t = data.batch(b, grid, dev, lab_pal2)
            # 条件真采样：档位 + 排除 0-5 色 + budget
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
                # 辅助头目标：该样本可用色内的最近豆（逐样本，避免 58 网格构造大张量）
                near_list = []
                for j in range(B):
                    cand = torch.where(av[j])[0]
                    d_j = ((gt_lab[j].reshape(-1, 1, 3) - pal_t[cand].reshape(1, -1, 3)) ** 2).sum(-1)
                    near_list.append(cand[d_j.argmin(1)].reshape(grid, grid))
                near = torch.stack(near_list)
            else:
                av = torch.ones(B, 291, dtype=torch.bool, device=dev)
                budget_t = torch.zeros(B, device=dev)
                d_full = ((gt_lab.reshape(-1, 1, 3) - pal_t.reshape(1, -1, 3)) ** 2).sum(-1)
                near = d_full.argmin(1).reshape(B, grid, grid)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                lab, fg_logit, logits = model(x_full, av, grid, mode_t, budget_t)
            # 损失必须在 fp32 里算：ΔE 里有 7 次幂和 sqrt，bf16 会丢精度并产生 NaN
            with torch.autocast('cuda', enabled=False):
                m = fgt > 0.5
                dE_map = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt_lab.float())
                loss_dE = dE_map[m].mean() if m.any() else lab.sum() * 0.0
                loss_fg = F.binary_cross_entropy_with_logits(fg_logit.float(), fgt)
                if m.any():
                    ce_cells = F.cross_entropy(logits.float().permute(0, 2, 3, 1)[m], near[m])
                else:
                    ce_cells = lab.sum() * 0.0
                loss = loss_dE + 3.0 * loss_fg + 0.3 * ce_cells
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); steps += 1
            tot['loss'] += loss.item(); tot['dE'] += loss_dE.item()
            tot['fg'] += loss_fg.item(); tot['ce'] += ce_cells.item()
        sched.step()
        print(f"ep{ep+1} t{time.time()-t0:.0f}s steps{steps} "
              f"loss{tot['loss']/max(steps,1):.3f} ΔE{tot['dE']/max(steps,1):.2f} "
              f"fg{tot['fg']/max(steps,1):.3f} ce{tot['ce']/max(steps,1):.3f}", flush=True)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            dv, iv = evaluate(model, data, va, dev, lab_pal2, pal_t)
            print(f"  VAL ΔE={dv:.2f} fgIoU={iv:.3f}", flush=True)
            torch.save(model.state_dict(), args.last)
            if dv < best:
                best = dv
                torch.save(model.state_dict(), args.out)
                print(f"  new best ΔE={best:.2f} -> {args.out}", flush=True)
    print(f"done best ΔE={best:.2f} saved {args.out} / {args.last}", flush=True)


if __name__ == '__main__':
    main()
