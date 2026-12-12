# -*- coding: utf-8 -*-
"""提速对等实验：同一批数据、同一模型下，对比当前流程的瓶颈分布。
只测时间，不改训练语义（标签与冒烟同口径）。
A: 当前流程（CPU 现场算 cm_rgb → numpy 转 Lab → 逐样本最近邻 → GPU 前向）
B: GPU 直出标签（x float 在 GPU 上池化+转 Lab，最近邻在 GPU）
C: B + torch.compile + channels_last（可选）
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import BeadFormerV2
from train_v2 import ciede2000_torch
from eval_beadformer import LAB, srgb_to_lab, palette_rgb_from_lab

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

ROOT = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(ROOT, "data", "beadnet_v2.npz"))
sets = np.load(os.path.join(ROOT, "beadformer-weights", "sets.npz"))
lab_pal = LAB.astype(np.float64)
lab_pal2 = srgb_to_lab(palette_rgb_from_lab(lab_pal))
TIERS = [24, 48, 72, 96, 120, 221, 264, 291]

model = BeadFormerV2(lab_pal).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
pal_t = torch.tensor(lab_pal2, device=dev)
rng = np.random.default_rng(0)
tr = np.where(data["split"] == 0)[0]


def batch_inputs(grid, B=16, gpu_labels=False):
    b = rng.choice(tr, size=B, replace=False)
    x_np = data["x"][b]
    x_full = torch.tensor(x_np.transpose(0, 3, 1, 2).astype(np.float32) / 255, device=dev)
    if gpu_labels:
        cm = F.adaptive_avg_pool2d(x_full * 255.0, (grid, grid)).permute(0, 2, 3, 1)  # RGB 0-255
        gt_lab = srgb_to_lab_torch(cm)
        fgt = (F.interpolate(torch.tensor(data["fg"][b].astype(np.float32), device=dev)[:, None],
                             size=(grid, grid), mode="area")[:, 0] > 0.5).float()
    else:
        cm_rgb = F.adaptive_avg_pool2d(
            torch.tensor(x_np.transpose(0, 3, 1, 2).astype(np.float32), device=dev),
            (grid, grid)).permute(0, 2, 3, 1).cpu().numpy()
        gt_lab = torch.tensor(srgb_to_lab(cm_rgb.astype(np.float64)).astype(np.float32), device=dev)
        a_big = torch.tensor(data["fg"][b].astype(np.float32), device=dev)[:, None]
        fgt = (F.interpolate(a_big, size=(grid, grid), mode="area")[:, 0] > 0.5).float()
    mode_t = (fgt > 0.5).reshape(B, -1).all(dim=1).float()
    tier = int(rng.choice(TIERS))
    av_np = np.tile(sets[f"avail_{tier}"], (B, 1)).copy()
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
    return x_full, gt_lab, fgt, mode_t, av, budget_t, near


def srgb_to_lab_torch(rgb255):
    """GPU 版 sRGB→Lab，与 eval_beadformer.srgb_to_lab 同口径（D65）"""
    c = rgb255.float() / 255.0
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], device=dev)
    xyz = lin @ M.T
    xyz = xyz / torch.tensor([0.95047, 1.0, 1.08883], device=dev)
    f = torch.where(xyz > 0.008856, xyz ** (1 / 3),
                    7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], -1)


def step_once(m, o, gpu_labels):
    grid = int(rng.choice([29, 32, 32, 58]))
    x_full, gt_lab, fgt, mode_t, av, budget_t, near = batch_inputs(grid, 16, gpu_labels)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lab, fg_logit, logits = m(x_full, av, grid, mode_t, budget_t)
        mm = fgt > 0.5
        dE = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt_lab.float())[mm].mean()
        loss = dE + 3.0 * F.binary_cross_entropy_with_logits(fg_logit.float(), fgt) \
            + 0.3 * F.cross_entropy(logits.float().permute(0, 2, 3, 1)[mm], near[mm])
    o.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    o.step()
    return loss.item()


def bench(name, m, o, gpu_labels, n=6):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(n):
        step_once(m, o, gpu_labels)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"{name}: {dt:.2f}s/step  mem={mem:.2f}GB", flush=True)
    return dt


# 一致性：GPU Lab vs numpy Lab
test_rgb = np.random.default_rng(1).integers(0, 256, size=(4, 3)).astype(np.float32)
g1 = srgb_to_lab_torch(torch.tensor(test_rgb, device=dev)).cpu().numpy()
g2 = srgb_to_lab(test_rgb.astype(np.float64))
print("Lab 一致性 max|GPU-numpy| =", float(np.abs(g1 - g2).max()))

print("== 预热 2 步 ==")
step_once(model, opt, False); step_once(model, opt, False)
bench("A 当前流程(CPU标签)", model, opt, gpu_labels=False)
bench("B GPU直出标签", model, opt, gpu_labels=True)
# batch 48 + compile 试探
model32 = BeadFormerV2(lab_pal).to(dev)
opt32 = torch.optim.AdamW(model32.parameters(), lr=3e-4, weight_decay=0.01)
m_c = torch.compile(model32)
print("== batch48 grid32(固定) GPU标签 ==")
def bench48():
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(4):
        x_full, gt_lab, fgt, mode_t, av, budget_t, near = batch_inputs(32, 48, True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lab, fg_logit, logits = m_c(x_full, av, 32, mode_t, budget_t)
            mm = fgt > 0.5
            dE = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt_lab.float())[mm].mean()
            loss = dE + 3.0 * F.binary_cross_entropy_with_logits(fg_logit.float(), fgt) \
                + 0.3 * F.cross_entropy(logits.float().permute(0, 2, 3, 1)[mm], near[mm])
        opt32.zero_grad(); loss.backward(); opt32.step()
    torch.cuda.synchronize()
    print(f"batch48 compile: {(time.time()-t0)/4:.2f}s/step mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
try:
    bench48()
except Exception as e:
    print("batch48 compile 失败:", type(e).__name__, str(e)[:200])
print("DONE")
