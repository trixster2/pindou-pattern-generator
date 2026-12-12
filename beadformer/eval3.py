# -*- coding: utf-8 -*-
"""失败模式的定量归因：孤立豆率 / 前景头 IoU / 色偏 / 多网格(58)是否真训过。"""
import os, sys, json
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_beadformer import (LAB, SETS, W, ROOT, ciede2000, srgb_to_lab,
                             palette_rgb_from_lab, preprocess, cell_means, run)

RGB = palette_rgb_from_lab(LAB)
LABP = srgb_to_lab(RGB)
IMGS = [
    (r"D:\Atry\pixelrow\user_test.jpg", "real_photo"),
    (r"D:\Atry\pixelrow\emoji_raw\woman-student_1f469-200d-1f393.png", "emoji_student"),
    (r"D:\Atry\pixelrow\emoji_raw\honeybee_1f41d.png", "emoji_bee"),
    (r"D:\Atry\pixelrow\emoji_raw\red-heart_2764-fe0f.png", "emoji_heart"),
    (r"D:\Atry\pixelrow\emoji_raw\woman-singer_1f469-200d-1f3a4.png", "emoji_singer"),
]


def cm_any(rgb, g):
    """非整除网格（58/29）用 BOX 箱式重采样，等价于面积均值"""
    return np.array(Image.fromarray(rgb).resize((g, g), Image.BOX)).astype(np.float32)


def isolated_ratio(grid):
    """四邻域里没有任何同色邻居的格子比例（颜色孤立，仅诊断，不是物理约束）。

    注意：禁止用 np.roll —— 它把首尾粘在一起（左↔右、上↔下），边界格
    会被错误地算成"有邻居"。这里用 padding 显式处理边界：边界格的
    图外邻居不存在，不算同色。
    """
    g = grid
    p = np.pad(g, 1, mode="constant", constant_values=-9999)
    same = np.zeros_like(g, bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        s = p[1 + dy:1 + dy + g.shape[0], 1 + dx:1 + dx + g.shape[1]]
        same |= (s == g)
    return float((~same).mean())


def gt_at(cm_lab, tier, g):
    mask = SETS[f"avail_{tier}"]
    idx = np.where(mask)[0]
    d = ciede2000(cm_lab.reshape(-1, 1, 3), LABP[idx].reshape(1, -1, 3))
    j = d.argmin(1)
    return idx[j].reshape(g, g)


def up(img32, k):
    return np.array(Image.fromarray(img32).resize((32 * k, 32 * k), Image.NEAREST))


def main():
    out = []
    tiles = []
    for path, label in IMGS:
        if not os.path.exists(path):
            continue
        rgb = preprocess(path)
        im = Image.open(path).convert("RGBA")
        a32 = np.array(im.resize((32, 32), Image.LANCZOS))[..., 3]
        has_alpha = bool((np.array(im)[..., 3] < 250).any())
        fg_gt = (a32 > 128) if has_alpha else np.ones((32, 32), bool)

        # ---- grid 32 ----
        cm = cell_means(rgb, 32)
        gt = gt_at(srgb_to_lab(cm), 291, 32)
        logits, fg, risk = run(os.path.join(W, "beadformer_ft_best.pt"), rgb, SETS["avail_291"], 32, 0.0, 291.0)
        pred = logits.argmax(0).reshape(32, 32)
        fg_prob = 1 / (1 + np.exp(-fg.reshape(32, 32)))
        fg_pred = fg_prob > 0.5
        inter = (fg_pred & fg_gt).sum(); union = (fg_pred | fg_gt).sum()
        fg_iou = inter / union if union else float("nan")
        iso_pred = isolated_ratio(pred)
        iso_gt = isolated_ratio(gt)
        # 色偏：前景平均色差（系统性偏向）
        bias = LABP[pred][fg_gt].mean(0) - LABP[gt][fg_gt].mean(0)

        # ---- grid 58（验证"多网格 29/58"是否真训过）----
        cm58 = cm_any(rgb, 58)
        gt58 = gt_at(srgb_to_lab(cm58), 291, 58)
        lg58, _, _ = run(os.path.join(W, "beadformer_ft_best.pt"), rgb, SETS["avail_291"], 58, 0.0, 291.0)
        pred58 = lg58.argmax(0).reshape(58, 58)
        acc58 = float((pred58 == gt58).mean())
        n58 = int(len(np.unique(pred58)))
        acc32_all = float((pred == gt).mean())
        iso58 = isolated_ratio(pred58)

        # ---- grid 29 ----
        cm29 = cm_any(rgb, 29)
        gt29 = gt_at(srgb_to_lab(cm29), 291, 29)
        lg29, _, _ = run(os.path.join(W, "beadformer_ft_best.pt"), rgb, SETS["avail_291"], 29, 0.0, 291.0)
        pred29 = lg29.argmax(0).reshape(29, 29)
        acc29 = float((pred29 == gt29).mean())
        n29 = int(len(np.unique(pred29)))

        rec = dict(img=label, acc32=round(acc32_all, 3), fg_iou=round(float(fg_iou), 3),
                   iso_pred=round(iso_pred, 3), iso_gt=round(iso_gt, 3),
                   dL=round(float(bias[0]), 1), da=round(float(bias[1]), 1), db=round(float(bias[2]), 1),
                   acc58=round(acc58, 3), n58=n58, iso58=round(iso58, 3),
                   acc29=round(acc29, 3), n29=n29)
        out.append(rec)
        print(f"{label:15s} acc32={acc32_all:.3f} fgIoU={fg_iou:.3f} "
              f"孤立豆 pred={iso_pred:.3f} gt={iso_gt:.3f} 色偏(L,a,b)=({bias[0]:+.1f},{bias[1]:+.1f},{bias[2]:+.1f}) "
              f"| 58格 acc={acc58:.3f} n={n58} iso={iso58:.3f} | 29格 acc={acc29:.3f} n={n29}")
        tiles.append((label, rgb, gt, pred, fg_pred, np.ones((32, 32), bool)))

    with open(os.path.join(ROOT, "eval_diag.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("\n== 汇总 ==")
    print("  mean acc@32 =", round(np.mean([r["acc32"] for r in out]), 3))
    print("  mean fgIoU  =", round(np.mean([r["fg_iou"] for r in out]), 3))
    print("  mean 孤立豆 pred =", round(np.mean([r["iso_pred"] for r in out]), 3),
          " gt =", round(np.mean([r["iso_gt"] for r in out]), 3))
    print("  grid58 mean acc =", round(np.mean([r["acc58"] for r in out]), 3),
          " grid29 mean acc =", round(np.mean([r["acc29"] for r in out]), 3))

    # 放大墙：输入 / GT / 预测 / 前景头
    k = 4
    S = 32 * k
    wall = Image.new("RGB", (5 * S, len(tiles) * S), (255, 255, 255))
    for r, (label, rgb, gt, pred, fgp, _) in enumerate(tiles):
        wall.paste(Image.fromarray(rgb).resize((S, S), Image.LANCZOS), (0, r * S))
        wall.paste(Image.fromarray(up(RGB[gt].astype(np.uint8), k)), (S, r * S))
        wall.paste(Image.fromarray(up(RGB[pred].astype(np.uint8), k)), (2 * S, r * S))
        fimg = np.zeros((32 * 32 * 3,), np.uint8).reshape(32, 32, 3)
        fimg[fgp] = (255, 255, 255); fimg[~fgp] = (30, 30, 30)
        wall.paste(Image.fromarray(up(fimg, k)), (3 * S, r * S))
        # 差异图：全灰，错格标红
        diff = np.full((32, 32, 3), 220, np.uint8)
        diff[pred != gt] = (220, 40, 40)
        wall.paste(Image.fromarray(up(diff, k)), (4 * S, r * S))
    p = os.path.join(ROOT, "beadformer_diag_wall.png")
    wall.save(p)
    print("wall ->", p)


if __name__ == "__main__":
    main()
