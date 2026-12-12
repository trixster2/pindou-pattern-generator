# -*- coding: utf-8 -*-
"""同口径对照：传统（真实色卡 k-medoids 全局选色）vs BeadFormer。

两者都输出"真实豆号"，都按 4 邻域约束评估。唯一区别是有没有神经网络。
指标：
  dE      = 每格原色 -> 该格豆色的 CIEDE2000（感官保真，越小越好；这是用户真正看得见的）
  ncol    = 实际用豆色数
  iso     = 孤立豆率（四邻域无同色）
  legal   = 1 - iso  （能不能真的拼上板）
"""
import os, sys, json
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_beadformer import (LAB, SETS, W, ROOT, ciede2000, srgb_to_lab,
                             palette_rgb_from_lab, preprocess, cell_means, run)
from eval3 import isolated_ratio, cm_any, gt_at, IMGS

RGB = palette_rgb_from_lab(LAB)
LABP = srgb_to_lab(RGB)


def kmedoids(cell_lab, k, seed=0, iters=40):
    """真实色卡全局选色：从 291 颗里挑 k 颗，最小化总 CIEDE2000。
    k-medoids 而非 k-means —— 因为豆色不能是"平均色"，必须是货架上有的那 291 颗。"""
    n = len(cell_lab)
    d = ciede2000(cell_lab[:, None, :], LABP[None, :, :])   # (n,291)
    # 确定性贪心初始化：每步挑"总误差下降最多"的那颗豆（标准 k-medoids 贪心）
    cur = np.full(n, np.inf)
    sel = []
    for _ in range(k):
        gain = np.minimum(cur[:, None], d).sum(0)     # 加入 j 之后的总误差
        gain[sel] = np.inf                            # 已选的不许重复选
        j = int(gain.argmin())
        sel.append(j)
        cur = np.minimum(cur, d[:, j])
    sel = np.array(sel)
    for _ in range(iters):
        changed = False
        for i in range(len(sel)):
            base = d[:, sel].copy()
            base[:, i] = np.inf
            cand_err = d + base.min(1)[:, None]      # 用候选 t 替换 sel[i] 的总误差
            tot = cand_err.sum(0)
            tot[sel] = np.inf                        # 不许和别的已选豆撞车
            best = int(tot.argmin())
            if tot[best] < cand_err[:, sel[i]].sum() - 1e-9:
                sel[i] = best; changed = True
        if not changed:
            break
    sel = np.unique(sel)
    assign = d[:, sel].argmin(1)
    return sel[assign]


def iso_fg(grid, fg):
    """只在格子内统计孤立豆：前景格的四邻域里没有同色前景格 => 孤立（上不了板）"""
    g = grid.copy()
    iso = np.ones(g.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        s = np.roll(np.roll(g, dy, 0), dx, 1)
        sf = np.roll(np.roll(fg, dy, 0), dx, 1)
        iso &= ~((s == g) & sf & fg)
    return float(iso[fg].mean()) if fg.any() else 0.0


def main():
    rows = []
    for path, label in IMGS:
        if not os.path.exists(path):
            continue
        rgb = preprocess(path)
        cm = cell_means(rgb, 32)
        cm_lab = srgb_to_lab(cm)
        im = Image.open(path).convert("RGBA")
        a32 = np.array(im.resize((32, 32), Image.BOX))[..., 3]
        has_alpha = bool((np.array(im)[..., 3] < 250).any())
        fg = (a32 > 128) if has_alpha else np.ones((32, 32), bool)
        pts = cm_lab[fg]

        rec = {"img": label}
        for k in (12, 24):
            idx = kmedoids(pts, k)
            pred = np.full((32, 32), -1, np.int64)
            pred[fg] = idx
            dE = float(ciede2000(LABP[pred[fg]], cm_lab[fg]).mean())
            iso = iso_fg(np.where(pred < 0, -10**6, pred), fg)
            rec[f"trad{k}"] = dict(dE=round(dE, 2), ncol=int(len(np.unique(idx))), iso=round(iso, 3))
            print(f"{label:15s} 传统 k={k:2d}  dE={dE:5.2f} ncol={len(np.unique(idx)):2d} iso={iso:.3f}")

        # BeadFormer FT125：291 档 & 24 档
        for tier in (24, 291):
            logits, fgmap, _ = run(os.path.join(W, "beadformer_ft_best.pt"), rgb,
                                   SETS[f"avail_{tier}"], 32, 0.0, float(tier))
            pred = logits.argmax(0).reshape(32, 32)
            dE = float(ciede2000(LABP[pred], cm_lab).mean())
            iso = iso_fg(pred, fg)
            rec[f"bf{tier}"] = dict(dE=round(dE, 2), ncol=int(len(np.unique(pred))), iso=round(iso, 3))
            print(f"{label:15s} BeadFormer 档={tier:3d} dE={dE:5.2f} ncol={len(np.unique(pred)):2d} iso={iso:.3f}")
        rows.append(rec)

    with open(os.path.join(ROOT, "eval_compare.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    print("\n===== 汇总（5 张图平均，dE 越小越好）=====")
    keys = ["trad12", "trad24", "bf24", "bf291"]
    names = {"trad12": "传统 12 色(真卡)", "trad24": "传统 24 色(真卡)",
             "bf24": "BeadFormer 24档", "bf291": "BeadFormer 291档"}
    for k in keys:
        dEs = [r[k]["dE"] for r in rows]
        isos = [r[k]["iso"] for r in rows]
        ncs = [r[k]["ncol"] for r in rows]
        print(f"  {names[k]:20s} dE={np.mean(dEs):5.2f}  ncol={np.mean(ncs):4.1f}  孤立豆={np.mean(isos):.3f}")


if __name__ == "__main__":
    main()
