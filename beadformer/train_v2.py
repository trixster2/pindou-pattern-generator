# -*- coding: utf-8 -*-
"""BeadFormer v2 训练：连续 Lab + CIEDE2000 损失。

loss = ΔE(pred_lab, gt_lab)@fg + 3*BCE(fg) + 0.3*CE(291类辅助头)

CIEDE2000 在 torch 里可微实现（Lab 输入，输出标量场）。
数据: data/beadnet_v2.npz（见 build_dataset_v2.py）。
保存: beadformer_v2.pt（按 val ΔE 最优）+ beadformer_v2_last.pt。
"""
import os, sys, time, json, argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import BeadFormerV2
from eval_beadformer import LAB, W

ROOT = os.path.dirname(os.path.abspath(__file__))


def ciede2000_torch(lab1, lab2):
    """lab* [..,3] -> ΔE00 [..]（可微）"""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = torch.sqrt(a1**2 + b1**2); C2 = torch.sqrt(a2**2 + b2**2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - torch.sqrt(Cb**7 / (Cb**7 + 25.0**7)))
    a1p = (1 + G) * a1; a2p = (1 + G) * a2
    C1p = torch.sqrt(a1p**2 + b1**2); C2p = torch.sqrt(a2p**2 + b2**2)
    h1p = torch.atan2(b1, a1p) * 180 / 3.14159265 % 360
    h2p = torch.atan2(b2, a2p) * 180 / 3.14159265 % 360
    dLp = L2 - L1; dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = torch.where(dhp > 180, dhp - 360, torch.where(dhp < -180, dhp + 360, dhp))
    dhp = torch.where(C1p * C2p == 0, torch.zeros_like(dhp), dhp)
    dHp = 2 * torch.sqrt(C1p * C2p) * torch.sin(dhp * 3.14159265 / 360)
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
    Rc = 2 * torch.sqrt(Cbp**7 / (Cbp**7 + 25.0**7))
    Sl = 1 + (0.015 * (Lbp - 50)**2) / torch.sqrt(20 + (Lbp - 50)**2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    # Sharma 2005: R_T = -sin(2Δθ)·R_C —— 因子 2 不能丢（初版漏了，蓝色区会错）
    Rt = -torch.sin(2 * dth * 3.14159265 / 180) * Rc
    inner = (dLp / Sl)**2 + (dCp / Sc)**2 + (dHp / Sh)**2 + Rt * (dCp / Sc) * (dHp / Sh)
    # Rt 项可为负，内层在极端色差下可能为负 → clamp 防 NaN（不是精度问题，是保真问题）
    return torch.sqrt(inner.clamp(min=0.0))


@torch.no_grad()
def evaluate(model, data, idxs, dev):
    model.eval()
    des, ious = [], []
    for i in range(0, len(idxs), 32):
        b = idxs[i:i + 32]
        x = torch.tensor(data['x'][b].transpose(0, 3, 1, 2).astype(np.float32) / 255, device=dev)
        gt = torch.tensor(data['lab'][b], device=dev)           # [B,32,32,3]
        fgt = torch.tensor(data['fg'][b].astype(np.float32), device=dev)
        av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
        mode_eval = (fgt > 0.5).reshape(len(b), -1).all(dim=1).float()
        lab, fg_logit, _logits = model(x, av, 32, mode_eval,
                                       torch.zeros(len(b), device=dev))
        pred_lab = lab.permute(0, 2, 3, 1)                      # [B,32,32,3]
        m = fgt > 0.5
        d = ciede2000_torch(pred_lab, gt)
        des.append(d[m].mean().item())
        fgp = fg_logit > 0
        ious.append(((fgp & m).sum() / (fgp | m).sum().clamp(min=1)).item())
    return float(np.mean(des)), float(np.mean(ious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--init', default='')
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'beadnet_v2.npz'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'beadformer_v2.pt'))
    ap.add_argument('--last', default=os.path.join(ROOT, 'beadformer_v2_last.pt'))
    ap.add_argument('--eval-every', type=int, default=5)
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU', flush=True)
    torch.manual_seed(0); np.random.seed(0)

    data = np.load(args.data)
    tr = np.where(data['split'] == 0)[0]
    va = np.where(data['split'] == 1)[0]
    print(f"train {len(tr)} val {len(va)}", flush=True)

    # 辅助头标签与条件里的 avail：每 batch 现场算（grid 随机，预计算的 32 网格 nearest
    # 用不上且占内存，删）。八档掩码从权重包 sets.npz 读；缺失则退化为全 True 并警告。
    lab_pal = LAB.astype(np.float64)
    sys.path.insert(0, ROOT)
    from eval_beadformer import srgb_to_lab, palette_rgb_from_lab
    RGB_PAL = palette_rgb_from_lab(lab_pal)
    lab_pal2 = srgb_to_lab(RGB_PAL)
    sets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'beadformer-weights', 'sets.npz')
    TIERS = [24, 48, 72, 96, 120, 221, 264, 291]
    tier_avail = {}
    if os.path.exists(sets_path):
        _sets = np.load(sets_path)
        for t in TIERS:
            tier_avail[t] = _sets[f'avail_{t}'].copy()
        print(f'sets loaded: {sorted(tier_avail)}', flush=True)
    else:
        print(f'WARNING sets.npz not found at {sets_path}', flush=True)

    model = BeadFormerV2(lab_pal).to(dev)
    if args.init and os.path.exists(args.init):
        model.load_state_dict(torch.load(args.init, map_location=dev), strict=False)
        print('init from', args.init, flush=True)
    print('params', sum(p.numel() for p in model.parameters()), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    rng = np.random.default_rng(0)
    t0 = time.time()
    best = 1e9

    d0, i0 = evaluate(model, data, va, dev)
    print(f"ep0 val ΔE={d0:.2f} fgIoU={i0:.3f}", flush=True)

    for ep in range(args.epochs):
        model.train()
        order = tr[rng.permutation(len(tr))]
        tot = {'loss': 0.0, 'dE': 0.0, 'fg': 0.0, 'ce': 0.0}
        steps = 0
        for i in range(0, len(order), args.batch):
            b = order[i:i + args.batch]
            B = len(b)
            # 随机网格 29/32/58。多网格标签必须和输入同源：从输入图按目标网格
            # 自适应平均池化（面积均值）得到每格色，再转 Lab。与 32 标签池化
            # 的区别：池化的是"颜色矩阵"（已做过一次取样，会混色错位）；
            # 直接对原图池化才是每格真实颜色。不对齐 = 学错位目标，必须现场算。
            grid = int(rng.choice([29, 32, 32, 58]))
            x_np = data['x'][b]                       # [B,192,192,3] uint8
            x_full = torch.tensor(x_np.transpose(0, 3, 1, 2).astype(np.float32) / 255, device=dev)
            # 每格平均色（RGB 0-255），与数据集构建时的 BOX 32 口径一致
            cm_rgb = F.adaptive_avg_pool2d(
                torch.tensor(x_np.transpose(0, 3, 1, 2).astype(np.float32), device=dev),
                (grid, grid)).permute(0, 2, 3, 1).cpu().numpy()
            from eval_beadformer import srgb_to_lab as s2l
            gt_lab = torch.tensor(s2l(cm_rgb.astype(np.float64)).astype(np.float32), device=dev)
            # 前景：32 标签按面积缩放（仅 mask，颜色不参与，错位影响小；阈值 0.5）
            a_big = torch.tensor(data['fg'][b].astype(np.float32), device=dev)[:, None]
            fgt = (F.interpolate(a_big, size=(grid, grid), mode='area')[:, 0] > 0.5).float()
            # 辅助头标签：目标网格每格最近豆（现场算，避免池化错位）
            # mode 语义固定为输出模式:0=去背景,1=满格。dom 只是数据域(0Toon/1Emoji/
            # 2Composite/3Photo),不能用它冒充 mode。当前训练样本按 fg 是否全满
            # 推断真实模式:fg 全 1=full(1),否则 strip(0);eval 也用同一口径。
            pal_t = torch.tensor(lab_pal2, device=dev)
            fg_full = (fgt > 0.5).reshape(B, -1).all(dim=1)
            mode_t = fg_full.float()
            # 条件真采样（审核 P1）：档位随机 + 排除 0-5 色 + budget + mode
            # 按样本逐个算最近可用色，避免 58 网格构造 [16,3364,291] 三维的显存峰值。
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
                    candidates = torch.where(av[j])[0]
                    d_j = ((gt_lab[j].reshape(-1, 1, 3) - pal_t[candidates].reshape(1, -1, 3)) ** 2).sum(-1)
                    near_list.append(candidates[d_j.argmin(1)].reshape(grid, grid))
                near = torch.stack(near_list)
            else:
                av = torch.ones(B, 291, dtype=torch.bool, device=dev)
                budget_t = torch.zeros(B, device=dev)
                d_full = ((gt_lab.reshape(-1, 1, 3) - pal_t.reshape(1, -1, 3)) ** 2).sum(-1)
                near = d_full.argmin(1).reshape(len(b), grid, grid)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                lab, fg_logit, logits = model(x_full, av, grid, mode_t, budget_t)
                pred_lab = lab.permute(0, 2, 3, 1).float()
                m = fgt > 0.5
                dE_map = ciede2000_torch(pred_lab, gt_lab.float())
                loss_dE = dE_map[m].mean()
                loss_fg = F.binary_cross_entropy_with_logits(fg_logit.float(), fgt)
                ce_cells = F.cross_entropy(logits.float().permute(0, 2, 3, 1)[m], near[m])
                loss = loss_dE + 3.0 * loss_fg + 0.3 * ce_cells
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); steps += 1
            tot['loss'] += loss.item(); tot['dE'] += loss_dE.item()
            tot['fg'] += loss_fg.item(); tot['ce'] += ce_cells.item()
        sched.step()
        tag = f"ep{ep+1} t{time.time()-t0:.0f}s loss{tot['loss']/max(steps,1):.3f} ΔE{tot['dE']/max(steps,1):.2f} fg{tot['fg']/max(steps,1):.3f} ce{tot['ce']/max(steps,1):.3f}"
        print(tag, flush=True)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            dv, iv = evaluate(model, data, va, dev)
            print(f"  VAL ΔE={dv:.2f} fgIoU={iv:.3f}", flush=True)
            torch.save(model.state_dict(), args.last)
            if dv < best:
                best = dv
                torch.save(model.state_dict(), args.out)
                print(f"  new best ΔE={best:.2f} -> {args.out}", flush=True)
    print(f"done best ΔE={best:.2f} saved {args.out} / {args.last}", flush=True)


if __name__ == '__main__':
    main()
