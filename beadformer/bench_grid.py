# -*- coding: utf-8 -*-
"""按网格测步时，定最终训练配置。"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import BeadFormerV2
from train_v2 import ciede2000_torch, Data
from eval_beadformer import LAB, srgb_to_lab, palette_rgb_from_lab
import palette as _palette

ROOT = os.path.dirname(os.path.abspath(__file__))
dev = "cuda"
torch.backends.cudnn.benchmark = True
d = Data(os.path.join(ROOT, "data", "beadnet_v2.npz"))
lab_pal = LAB.astype(np.float64)
lab_pal2 = srgb_to_lab(palette_rgb_from_lab(lab_pal))
pal_t = torch.tensor(lab_pal2, dtype=torch.float32, device=dev)
sets = _palette.SETS
TIERS = [24, 48, 72, 96, 120, 221, 264, 291]
tr = np.where(d.split == 0)[0]
rng = np.random.default_rng(0)
model = BeadFormerV2(lab_pal).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)


def one(grid, B, aux=True, nens=0):
    b = tr[rng.choice(len(tr), size=B, replace=False)]
    x, gt, fgt, mode = d.batch(b, grid, dev, lab_pal2)
    tier = int(rng.choice(TIERS))
    av = torch.tensor(np.tile(sets[f"avail_{tier}"], (B, 1)), device=dev)
    budget_t = torch.full((B,), float(tier), device=dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lab, fg_logit, logits = model(x, av, grid, mode, budget_t)
    with torch.autocast("cuda", enabled=False):
        m = fgt > 0.5
        loss = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())[m].mean()
        loss = loss + 3.0 * F.binary_cross_entropy_with_logits(fg_logit.float(), fgt)
        if aux:
            near_list = []
            for j in range(B):
                cand = torch.where(av[j])[0]
                dd = ((gt[j].reshape(-1, 1, 3) - pal_t[cand].reshape(1, -1, 3)) ** 2).sum(-1)
                near_list.append(cand[dd.argmin(1)].reshape(grid, grid))
            near = torch.stack(near_list)
            loss = loss + 0.3 * F.cross_entropy(logits.float().permute(0, 2, 3, 1)[m], near[m])
    opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


def bench(tag, grid, B, aux=True, n=6):
    for _ in range(2):
        one(grid, B, aux)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(n):
        one(grid, B, aux)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(f"{tag:28s} {dt:5.3f}s/step  {dt/B*1000:6.1f}ms/样本  "
          f"mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    return dt


print("=== 单网格 ===")
bench("grid32 B32 aux", 32, 32, True)
bench("grid32 B32 无aux", 32, 32, False)
bench("grid29 B32 aux", 29, 32, True)
bench("grid58 B32 aux", 58, 32, True)
bench("grid58 B32 无aux", 58, 32, False)
bench("grid58 B16 aux", 58, 16, True)
print("=== 混合(29,32,32,58) ===")
t = 0
for i, g in enumerate([29, 32, 32, 58] * 2):
    t += bench(f"  mix#{i} g{g}", g, 32, True, n=2)
print(f"混合 8 步合计 {t:.2f}s 平均 {t/8:.3f}s/step")
