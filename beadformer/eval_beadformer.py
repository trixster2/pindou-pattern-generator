# -*- coding: utf-8 -*-
"""BeadFormer-S 权重诚实复测：OOD 真实图上的色号准确率 / ΔE / 色数 / 色数预算遵守。

口径说明（全部写死，可复核）：
  GT      = 128->32 每格 4x4 均值 RGB，对 291 档全色卡做 CIEDE2000 最近邻
  pred    = 模型 logits argmax（不可用色已由模型内部 -1e9 屏蔽）
  acc     = pred 色号 == GT 色号的格子比例
  dE_quant= 格子原色 RGB 到 pred 色号真实色的 CIEDE2000（量化误差，越小越像原图）
  dE_gt   = pred 色号色 vs GT 色号色的 CIEDE2000（是否挑对了豆子）
  n_col   = 输出里实际出现的不同色号数
"""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import palette as _palette  # noqa: E402  统一资产路径（开发目录/仓库克隆都能跑）
W = os.path.dirname(_palette.find("palette_lab.npy"))
sys.path.insert(0, W)
try:
    from model import BeadFormerS  # noqa: E402
except Exception:                     # 仓库克隆里没有 v1 模型文件时不该拖垮 v2
    BeadFormerS = None

LAB = _palette.LAB.astype(np.float64)   # (291,3) Lab
SETS = _palette.SETS
# 从 Lab 反推 sRGB 不可逆，故另建一份 RGB：用 sets 里没有，改由 util 生成
SRGB = np.load(os.path.join(W, "palette_rgb.npy")) if os.path.exists(os.path.join(W, "palette_rgb.npy")) else None


# ---------------- CIEDE2000 (Sharma 2005, 向量化) ----------------
def ciede2000(lab1, lab2):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1); C2 = np.hypot(a2, b2)
    Cb = (C1 + C2) / 2.0
    G = 0.5 * (1 - np.sqrt(Cb**7 / (Cb**7 + 25.0**7)))
    a1p = (1 + G) * a1; a2p = (1 + G) * a2
    C1p = np.hypot(a1p, b1); C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, np.where(dhp < -180, dhp + 360, dhp))
    dhp = np.where(C1p * C2p == 0, 0.0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lbp = (L1 + L2) / 2
    Cbp = (C1p + C2p) / 2
    hsum = h1p + h2p
    hbp = np.where(C1p * C2p == 0, hsum,
                   np.where(np.abs(h1p - h2p) <= 180, hsum / 2,
                            np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp**7 / (Cbp**7 + 25.0**7))
    Sl = 1 + (0.015 * (Lbp - 50)**2) / np.sqrt(20 + (Lbp - 50)**2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dLp / Sl)**2 + (dCp / Sc)**2 + (dHp / Sh)**2 + Rt * (dCp / Sc) * (dHp / Sh))


def srgb_to_lab(rgb):
    """rgb float (…,3) 0..255 -> Lab"""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ M.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], -1)


def palette_rgb_from_lab(lab):
    """Lab -> sRGB（291 色卡需要真实 RGB 来画图与算量化误差）"""
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    def finv(t):
        return np.where(t**3 > 0.008856, t**3, (t - 16 / 116) / 7.787)
    xyz = np.stack([finv(fx) * 0.95047, finv(fy) * 1.0, finv(fz) * 1.08883], -1)
    M = np.array([[3.2404542, -1.5371385, -0.4985314],
                  [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    lin = xyz @ M.T
    lin = np.clip(lin, 0, 1)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(c * 255.0, 0, 255)


def preprocess(path, size=128):
    im = Image.open(path).convert("RGBA")
    arr0 = np.array(im)
    has_alpha = bool((arr0[..., 3] < 250).any())
    w, h = im.size
    if has_alpha:
        side = max(w, h)
        canvas = Image.new("RGBA", (side, side), (255, 255, 255, 255))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2), im)
        im = canvas
    else:
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        im = im.crop((left, top, left + side, top + side))
    return np.array(im.convert("RGB").resize((size, size), Image.LANCZOS))


def cell_means(rgb, g=32):
    c = rgb.shape[0] // g
    a = rgb.astype(np.float32)
    return a.reshape(g, c, g, c, 3).mean(axis=(1, 3))


@torch.no_grad()
def run(ckpt, rgb128, avail, grid=32, mode=0.0, max_colors=0.0):
    net = BeadFormerS(LAB, 192)
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    net.eval()
    x = torch.from_numpy(rgb128.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    a = torch.from_numpy(avail.astype(bool))[None]
    g = torch.tensor(grid)
    m = torch.tensor(mode)
    mc = torch.tensor(max_colors)
    logits, fg, risk = net(x, a, g, m, mc)
    return logits[0].numpy(), fg[0].numpy(), risk[0].numpy()


def main():
    rgb_pal = palette_rgb_from_lab(LAB)
    np.save(os.path.join(W, "palette_rgb.npy"), rgb_pal)
    lab_pal = srgb_to_lab(rgb_pal)  # 自洽：用于画图后反算

    imgs = [  # noqa: E305
        (r"D:\Atry\pixelrow\user_test.jpg", "user_test(真实照片)"),
        (r"D:\Atry\pixelrow\emoji_raw\woman-student_1f469-200d-1f393.png", "emoji女学生"),
        (r"D:\Atry\pixelrow\emoji_raw\woman-student-medium-skin-tone_1f469-1f3fd-200d-1f393.png", "emoji女学生(中肤色)"),
        (r"D:\Atry\pixelrow\emoji_raw\woman-student-dark-skin-tone_1f469-1f3ff-200d-1f393.png", "emoji女学生(深肤色)"),
        (r"D:\Atry\pixelrow\emoji_raw\honeybee_1f41d.png", "emoji蜜蜂"),
        (r"D:\Atry\pixelrow\emoji_raw\red-heart_2764-fe0f.png", "emoji红心"),
    ]

    ckpts = [("beadformer_s.pt", "S-300轮"), ("beadformer_ft_best.pt", "微调ep125")]
    avail291 = SETS["avail_291"]
    rows = []
    for ck_name, ck_label in ckpts:
        ck = os.path.join(W, ck_name)
        for path, label in imgs:
            if not os.path.exists(path):
                print("skip missing", path); continue
            rgb = preprocess(path)
            cm = cell_means(rgb, 32)                       # (32,32,3)
            lab_cm = srgb_to_lab(cm)
            # GT: 291 档 CIEDE2000 最近邻
            d = ciede2000(lab_cm.reshape(-1, 1, 3), lab_pal.reshape(1, -1, 3))
            gt = d.argmin(1).reshape(32, 32)
            logits, fg, risk = run(ck, rgb, avail291, 32, 0.0, 0.0)
            pred = logits.argmax(0).reshape(32, 32)
            n_col = len(np.unique(pred))
            # 前景：GT 非白/非透明区域（用原图 alpha 或非白判定）
            im = Image.open(path).convert("RGBA")
            a = np.array(im.resize((32, 32), Image.LANCZOS))[..., 3]
            fg_gt = a > 128 if (a < 250).any() else np.ones((32, 32), bool)
            acc = float((pred[fg_gt] == gt[fg_gt]).mean())
            dE_gt = float(ciede2000(lab_pal[pred], lab_pal[gt]).mean())
            dE_quant = float(ciede2000(lab_pal[pred], lab_cm).mean())
            # 同一张图跑 24 档预算
            logits24, _, _ = run(ck, rgb, SETS["avail_24"], 32, 0.0, 24.0)
            pred24 = logits24.argmax(0).reshape(32, 32)
            n24 = len(np.unique(pred24))
            acc24 = float((pred24[fg_gt] == gt[fg_gt]).mean())
            rows.append(dict(ck=ck_label, img=label, acc=round(acc, 3), dE_gt=round(dE_gt, 2),
                             dE_quant=round(dE_quant, 2), n_col=n_col,
                             acc24=round(acc24, 3), n24=n24))
            print(f"{ck_label:8s} {label:22s} acc={acc:.3f} dE_gt={dE_gt:5.2f} "
                  f"dE_quant={dE_quant:5.2f} n_col={n_col:3d} | 24档 acc={acc24:.3f} n={n24}")
    with open(os.path.join(ROOT, "eval_result.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    # 汇总
    for ck in {r["ck"] for r in rows}:
        sub = [r for r in rows if r["ck"] == ck]
        print(f"\n[{ck}] mean acc={np.mean([r['acc'] for r in sub]):.3f} "
              f"dE_gt={np.mean([r['dE_gt'] for r in sub]):.2f} "
              f"n_col={np.mean([r['n_col'] for r in sub]):.1f} "
              f"| 24档 acc={np.mean([r['acc24'] for r in sub]):.3f}")


if __name__ == "__main__":
    main()
