# -*- coding: utf-8 -*-
"""标签稳定性实验：同一张图，三种合理降采样/两种对齐，重建出几份"都正确"的真值。
它们之间的一致率 = 291 档 acc 的噪声上限。任何模型都不可能超过它。
"""
import os, sys, json, itertools
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_beadformer import (LAB, SETS, W, ROOT, ciede2000, srgb_to_lab,
                             palette_rgb_from_lab, preprocess)
from eval3 import IMGS

RGB = palette_rgb_from_lab(LAB)
LABP = srgb_to_lab(RGB)


def gt_of(cm_lab, tier, g):
    idx = np.where(SETS[f"avail_{tier}"])[0]
    d = ciede2000(cm_lab.reshape(-1, 1, 3), LABP[idx].reshape(1, -1, 3))
    return idx[d.argmin(1)].reshape(g, g), d.min(1).mean()


def variants(rgb):
    """同一张图，5 种都合理的"32 格取样 + 取色"做法"""
    out = {}
    im = Image.fromarray(rgb)
    out["area"] = np.array(im.resize((32, 32), Image.BOX)).astype(np.float32)
    out["bilinear"] = np.array(im.resize((32, 32), Image.BILINEAR)).astype(np.float32)
    out["lanczos"] = np.array(im.resize((32, 32), Image.LANCZOS)).astype(np.float32)
    # 偏移半格（模拟"格子对齐差半格"这种完全正常的情况）
    a = np.array(rgb).astype(np.float32)
    sh = np.roll(a, 2, axis=0)
    out["area_shift2"] = np.array(Image.fromarray(sh.astype(np.uint8)).resize((32, 32), Image.BOX)).astype(np.float32)
    # 9 宫格中心取样（很多真实做法就是取格中心）
    c = np.array(im.resize((32, 32), Image.NEAREST)).astype(np.float32)
    out["nearest"] = c
    return out


def main():
    rows = []
    for path, label in IMGS:
        if not os.path.exists(path):
            continue
        rgb = preprocess(path)
        im = Image.open(path).convert("RGBA")
        a32 = np.array(im.resize((32, 32), Image.BOX))[..., 3]
        fg = (a32 > 128) if (np.array(im)[..., 3] < 250).any() else np.ones((32, 32), bool)
        vs = variants(rgb)
        for tier in (24, 291):
            gts = {k: gt_of(srgb_to_lab(v), tier, 32)[0] for k, v in vs.items()}
            keys = list(gts)
            accs = []
            for i, j in itertools.combinations(keys, 2):
                accs.append(float((gts[i][fg] == gts[j][fg]).mean()))
            # 任一份 vs 其余多数投票（人类标注员之间也会这样收敛）
            stack = np.stack([gts[k] for k in keys])
            maj = np.array([np.bincount(stack[:, y, x]).argmax() for y in range(32) for x in range(32)]).reshape(32, 32)
            maj_acc = np.mean([float((gts[k][fg] == maj[fg]).mean()) for k in keys])
            rec = dict(img=label, tier=tier, agree=round(float(np.mean(accs)), 3),
                       worst=round(float(np.min(accs)), 3), best=round(float(np.max(accs)), 3),
                       vs_majority=round(float(maj_acc), 3))
            rows.append(rec)
            print(f"{label:15s} tier={tier:3d}  两两一致率 均值={np.mean(accs):.3f} "
                  f"(最差 {np.min(accs):.3f} / 最好 {np.max(accs):.3f})  "
                  f"每份 vs 多数投票={maj_acc:.3f}")

    with open(os.path.join(ROOT, "eval_labelnoise.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("\n===== 结论 =====")
    for tier in (24, 291):
        sub = [r for r in rows if r["tier"] == tier]
        print(f"  tier={tier:3d}: 同一张图的 5 种合法做法之间只有 "
              f"{np.mean([r['agree'] for r in sub]):.3f} 的格子色号相同 "
              f"-> 这就是 acc 的天花板")
    print("\n参考：BeadFormer 实测 acc@291 = 0.229, 微调 = 0.243（5 图平均）")


if __name__ == "__main__":
    main()
