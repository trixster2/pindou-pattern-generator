# -*- coding: utf-8 -*-
"""阶段三：偏好/RL 微调（实验，低 lr，从 v3.4 best 初始化）。

方法：REINFORCE 风格奖励加权。每个 batch 前向两次：
  - 确定性预测 lab0（eval 模式关 dropout）
  - 探索预测 lab1 = lab0 + 高斯噪声 sigma（只扰动眼区，模拟眼珠画法探索）
奖励 r = 眼区 L 标准差增益 - 0.1*ΔE 增量（相对 lab0，gt 为参照）。
loss = 主 loss（同 train_v3_face_q 的 ΔE 项简化版） - rl_weight * r_detached * MSE(lab, lab1_target)
直觉：探索出更高眼对比且不伤 ΔE 的画法被拉近，反之推远。
这是轻量偏好优化，不是完整 PPO；lr 必须小（默认 1e-5），best 仍按 val 综合分存，
跑坏了丢弃即可，v3.4 best 不受影响。冒烟：--limit 64 --epochs 1 --max-steps 2。
"""
import os, sys, argparse
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
# 复用主脚本的数据/评估/ΔE 工具
import train_v3_face_q as T
import numpy as np, torch, torch.nn.functional as F
from model_v2 import BeadFormerV2, remap_state_dict
import palette as _palette

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--face-npz', required=True); ap.add_argument('--images', required=True)
    ap.add_argument('--replay-data', default=''); ap.add_argument('--init', required=True)
    ap.add_argument('--epochs', type=int, default=4); ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-5); ap.add_argument('--input-size', type=int, default=384)
    ap.add_argument('--rl-weight', type=float, default=0.5); ap.add_argument('--sigma', type=float, default=6.0)
    ap.add_argument('--q-prob', type=float, default=0.5); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'beadformer_v3_rl_best.pt'))
    ap.add_argument('--last', default=os.path.join(ROOT, 'beadformer_v3_rl_last.pt'))
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; T.setup_cuda(dev)
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    face = T.FaceData(args.face_npz, args.images, '', args.input_size, args.limit, seed=args.seed)
    replay = T.ReplayData(args.replay_data) if args.replay_data and os.path.exists(args.replay_data) else None
    face_tr = [(0, int(i)) for i in np.where(face.split == 0)[0]]
    face_va = [(0, int(i)) for i in np.where(face.split == 1)[0]]
    model = BeadFormerV2(_palette.LAB.astype(np.float64)).to(dev)
    if dev == 'cuda': T.enable_tr_grad_checkpoint(model)
    ck = torch.load(args.init, map_location=dev)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    print('init missing/unexpected', model.load_state_dict(remap_state_dict(sd), strict=False), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = T.make_grad_scaler(dev); best = float('inf')
    for ep in range(args.epochs):
        model.train(); items = list(face_tr); rng.shuffle(items)
        tot_r = tot_l = 0.0; steps = 0
        for i in range(0, len(items), args.batch):
            if args.max_steps and steps >= args.max_steps: break
            b = items[i:i+args.batch]; grid = 52
            x, gt, fgt, face_frac, mode_t, feat_frac, eye_frac, kpts = T.make_batch(
                b, face, replay, grid, dev, args.input_size, q_prob=args.q_prob, rng=rng, train=True)
            av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
            with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                lab, fg_logit, _ = model(x, av, grid, mode_t, torch.zeros(len(b), device=dev), kpts=kpts)
            lab = lab.float(); m = fgt > 0.5
            dE = T.ciede2000_torch(lab.permute(0,2,3,1), gt.float())
            loss_dE = dE[m].mean() if m.any() else lab.sum()*0
            eye_mask = (eye_frac >= 0.3) & m
            with torch.no_grad():
                noise = torch.randn_like(lab) * args.sigma
                noise[:, 1:] *= 0.3  # 主要扰动 L
                lab1 = lab.detach() + noise * eye_mask.unsqueeze(1).float()
                dE1 = T.ciede2000_torch(lab1.permute(0,2,3,1), gt.float())
                def eye_std(L):
                    mm = eye_mask.float(); mean = (L*mm).sum((1,2))/mm.sum((1,2)).clamp(min=1)
                    return (((L-mean.view(-1,1,1))**2)*mm).sum((1,2)).div(mm.sum((1,2)).clamp(min=1)).sqrt().mean()
                r = (eye_std(lab1[:,0]) - eye_std(lab.detach()[:,0])) / 18.0 \
                    - 0.1 * (dE1[m].mean() - dE.detach()[m].mean())
                r = torch.clamp(r, -1, 1)
            # 奖励为正拉近探索画法，为负推远（MSE 加权）
            pref = -r.detach() * F.mse_loss(lab, lab1, reduction='none').mean(dim=(1,2,3)).mean() / 100.0
            loss = loss_dE + args.rl_weight * pref
            if not torch.isfinite(loss): opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                opt.zero_grad(set_to_none=True); scaler.update(); continue
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tot_r += float(r); tot_l += float(loss); steps += 1
            if steps == 1: print(f'first rl step loss={float(loss):.3f} reward={float(r):.3f}', flush=True)
        print(f'rl ep{ep+1} steps{steps} loss{tot_l/max(steps,1):.3f} reward{tot_r/max(steps,1):.3f}', flush=True)
        if face_va:
            ev = T.evaluate(model, face_va, face, replay, dev, 52, args.input_size, batch=2)
            score = ev['dE'] + 0.5*ev.get('eye_dE', 0) + 2*max(0, 1.15-ev.get('eye_contrast', 1.15))
            print(f"  VAL52 dE={ev['dE']:.2f} eye_dE={ev['eye_dE']:.2f} eyeContrast={ev['eye_contrast']:.2f} score={score:.3f}", flush=True)
            torch.save(dict(model=model.state_dict(), epoch=ep+1, best=best), args.last)
            if score < best:
                best = score; torch.save(dict(model=model.state_dict(), epoch=ep+1, best=best), args.out)
                print(f'  new rl best {best:.3f} -> {args.out}', flush=True)
    print(f'done rl best={best:.3f}', flush=True)

if __name__ == '__main__':
    main()
