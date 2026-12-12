# -*- coding: utf-8 -*-
"""BeadFormer 分档公平复测 + 可视化墙。

关键修正：GT 必须与该档位同口径 —— 在某档位下，正确色号是"该档可用色集合里
CIEDE2000 最近的那颗"，不是 291 档的全集最近邻。否则低档位会被无端判错。
"""
import os, sys, json
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_beadformer import (LAB, SETS, W, ROOT, ciede2000, srgb_to_lab,
                             palette_rgb_from_lab, preprocess, cell_means, run)

TIERS = [24, 48, 72, 96, 120, 221, 264, 291]
IMGS = [
    (r"D:\Atry\pixelrow\user_test.jpg", "real_photo"),
    (r"D:\Atry\pixelrow\emoji_raw\woman-student_1f469-200d-1f393.png", "emoji_student"),
    (r"D:\Atry\pixelrow\emoji_raw\woman-student-dark-skin-tone_1f469-1f3ff-200d-1f393.png", "student_dark"),
    (r"D:\Atry\pixelrow\emoji_raw\honeybee_1f41d.png", "emoji_bee"),
    (r"D:\Atry\pixelrow\emoji_raw\red-heart_2764-fe0f.png", "emoji_heart"),
    (r"D:\Atry\pixelrow\emoji_raw\woman-singer_1f469-200d-1f3a4.png", "emoji_singer"),
]

RGB_PAL = palette_rgb_from_lab(LAB)
LAB_PAL = srgb_to_lab(RGB_PAL)   # 自洽往返，避免原 palette_lab 与反推 RGB 不一致


def gt_at_tier(cm_lab, tier):
    """该档位下的正确色号矩阵 + 该档位的理论量化误差下限"""
    mask = SETS[f"avail_{tier}"]
    idx = np.where(mask)[0]
    d = ciede2000(cm_lab.reshape(-1, 1, 3), LAB_PAL[idx].reshape(1, -1, 3))
    j = d.argmin(1)
    return idx[j].reshape(32, 32), d.min(1).reshape(32, 32)


def main():
    rows = []
    ckpts = [("beadformer_s.pt", "S300"), ("beadformer_ft_best.pt", "FT125")]
    tiles = []
    for ck_name, ck_label in ckpts:
        ck = os.path.join(W, ck_name)
        for path, label in IMGS:
            if not os.path.exists(path):
                print("miss", path); continue
            rgb = preprocess(path)
            cm = cell_means(rgb, 32)
            cm_lab = srgb_to_lab(cm)
            im = Image.open(path).convert("RGBA")
            a = np.array(im.resize((32, 32), Image.LANCZOS))[..., 3]
            fg = a > 128 if (a < 250).any() else np.ones((32, 32), bool)

            for tier in TIERS:
                gt, dmin = gt_at_tier(cm_lab, tier)
                logits, fgmap, risk = run(ck, rgb, SETS[f"avail_{tier}"], 32, 0.0, float(tier))
                pred = logits.argmax(0).reshape(32, 32)
                acc = float((pred[fg] == gt[fg]).mean())
                dE = float(ciede2000(LAB_PAL[pred], LAB_PAL[gt]).mean())
                ncol = int(len(np.unique(pred)))
                rows.append(dict(ck=ck_label, img=label, tier=tier, acc=round(acc, 3),
                                 dE=round(dE, 2), ncol=ncol,
                                 floor=round(float(dmin.mean()), 2)))
                print(f"{ck_label:6s} {label:15s} tier={tier:3d} acc={acc:.3f} "
                      f"dE={dE:5.2f} ncol={ncol:2d} (该档位理论下限 dE={dmin.mean():4.2f})")

            if tier == 291:
                tiles.append((label, ck_label, rgb, gt, pred, fg))

    with open(os.path.join(ROOT, "eval_tiers.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    # 按档位汇总（每个档位对 6 张图取平均）
    print("\n== 按档位汇总（两权重平均） ==")
    for tier in TIERS:
        sub = [r for r in rows if r["tier"] == tier]
        if sub:
            print(f"  tier={tier:3d}  acc={np.mean([r['acc'] for r in sub]):.3f}  "
                  f"dE={np.mean([r['dE'] for r in sub]):5.2f}  "
                  f"ncol={np.mean([r['ncol'] for r in sub]):4.1f}")

    # -=---- 可视化墙: 每行 [输入128 / GT色号 / S300预测 / FT125预测]
    S = 128
    cols = 4
    n = len(IMGS)
    wall = Image.new("RGB", (cols * S, n * S), (255, 255, 255))
    idx_by = {(t[0], t[1]): t for t in tiles}
    for r, (path, label) in enumerate(IMGS):
        if not os.path.exists(path):
            continue
        rgb = preprocess(path)
        wall.paste(Image.fromarray(rgb), (0, r * S))
        gt = gt_at_tier(srgb_to_lab(cell_means(rgb, 32)), 291)[0]
        wall.paste(Image.fromarray(RGB_PAL[gt].astype(np.uint8)), (S, r * S))
        for c, ck_label in enumerate(["S300", "FT125"], start=2):
            t = idx_by.get((label, ck_label))
            if t:
                wall.paste(Image.fromarray(RGB_PAL[t[4]].astype(np.uint8)), (c * S, r * S))
    out = os.path.join(ROOT, "beadformer_wall.png")
    wall.save(out)
    print("\nwall ->", out)


if __name__ == "__main__":
    main()
