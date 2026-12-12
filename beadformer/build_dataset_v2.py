# -*- coding: utf-8 -*-
"""BeadNet v2 数据集构建（按 IO_CONTRACT_v2）。

三个域，**全部零噪声掩码**（不用 outline 教师）：
  TOONOUT    HF joelseytre/toonout 597 对（自带 gt）
  EMOJI      OpenMoji 精选 2104 张（自带 alpha）
  COMPOSITE  精选 emoji 贴在真实照片切片上（教抗背景）
  PHOTO      本地真实照片（满格模式，整幅前景，不猜掩码）

标签 = 每格连续 Lab（格均值色），不是色号。选豆在推理时由 beadcore 做。
划分按 source_id 分组防泄漏；翻转副本同源不跨集。
"""
import os, sys, json, glob, random, hashlib, tarfile
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_beadformer import srgb_to_lab

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data")
TOONOUT_DIR = os.path.join(ROOT, "toonout")
CURATED = os.path.join(ROOT, "curated_emoji.json")
IN = 192
GRID = 32
SEED = 20261212


def squareify(im):
    arr = np.array(im.convert("RGBA"))
    has_alpha = bool((arr[..., 3] < 250).any())
    w, h = im.size
    if has_alpha:
        side = max(w, h)
        canvas = Image.new("RGBA", (side, side), (255, 255, 255, 255))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2), im)
        im = canvas
    else:
        side = min(w, h)
        l, t = (w - side) // 2, (h - side) // 2
        im = im.crop((l, t, l + side, t + side))
    return im


def to_sample(im_sq, fg_override=None):
    """正方形图 -> (x IN, lab GRID, fg GRID)"""
    rgb = im_sq.convert("RGB")
    if fg_override is None:
        a = np.array(im_sq.convert("RGBA").resize((GRID, GRID), Image.BOX))[..., 3]
        has_alpha = bool((np.array(im_sq)[..., 3] < 250).any())
        fg = (a > 128) if has_alpha else np.ones((GRID, GRID), bool)
    else:
        fg = fg_override
    x = np.array(rgb.resize((IN, IN), Image.LANCZOS))
    cm = np.array(rgb.resize((GRID, GRID), Image.BOX)).astype(np.float32)
    lab = srgb_to_lab(cm).astype(np.float32)
    return x, lab, fg.astype(np.uint8)


def group_key(name):
    base = os.path.basename(name).split("_")[0]
    for t in ("-dark-skin-tone", "-medium-dark-skin-tone", "-medium-light-skin-tone",
              "-medium-skin-tone", "-light-skin-tone"):
        base = base.replace(t, "")
    return base


def split_of(group):
    h = int(hashlib.md5(group.encode("utf-8")).hexdigest()[:8], 16) % 1000 / 1000.0
    return 0 if h < 0.80 else (1 if h < 0.90 else 2)


def load_toonout_pairs():
    """解 tar：找 im/ + gt/ 目录，配对。找不到就返回空（插槽就绪，有数据就吃）。"""
    pairs = []
    for tar_path in sorted(glob.glob(os.path.join(TOONOUT_DIR, "*.tar"))):
        try:
            tf = tarfile.open(tar_path, "r")
            names = tf.getnames()
            ims = {os.path.basename(n): n for n in names if "/im/" in n and not os.path.basename(n).startswith("._")}
            gts = {os.path.basename(n): n for n in names if "/gt/" in n and not os.path.basename(n).startswith("._")}
            common = sorted(set(ims) & set(gts))
            print(f"  {os.path.basename(tar_path)}: {len(common)} 对")
            for k in common:
                pairs.append((tf.extractfile(ims[k]).read(), tf.extractfile(gts[k]).read(), k))
        except Exception as e:
            print(f"  {os.path.basename(tar_path)} 读取失败: {type(e).__name__} {str(e)[:60]}")
    return pairs


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    np.random.seed(SEED)

    X, LAB, FG, SPLIT, DOM = [], [], [], [], []
    groups = {}

    def add(x, lab, fg, src, dom):
        if src not in groups:
            groups[src] = split_of(src)
        X.append(x); LAB.append(lab); FG.append(fg)
        SPLIT.append(groups[src]); DOM.append(dom)

    # ---------- TOONOUT ----------
    print("== ToonOut ==")
    try:
        pairs = load_toonout_pairs()
    except Exception as e:
        pairs = []
        print("  ToonOut 加载失败:", e)
    import io as _io
    for img_b, gt_b, name in pairs:
        try:
            im = Image.open(_io.BytesIO(img_b)).convert("RGBA")
            gt = Image.open(_io.BytesIO(gt_b)).convert("L")
            im = squareify(im)
            # gt 同步裁方+缩放：先按原尺寸裁方比例，再 BOX 到 32
            w, h = gt.size
            s = min(w, h)
            gt_sq = gt.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
            gt32 = np.array(gt_sq.resize((GRID, GRID), Image.BOX)) > 127
            x, lab, fg = to_sample(im, gt32)
            src = "toon_" + group_key(name)
            add(x, lab, fg, src, 0)
            add(x[:, ::-1].copy(), lab[:, ::-1].copy(), fg[:, ::-1].copy(), src, 0)
        except Exception:
            continue
    print(f"  ToonOut 入库 {len(X)} 条")

    # ---------- EMOJI（精选） ----------
    print("== Emoji 精选 ==")
    curated = []
    if os.path.exists(CURATED):
        curated = [r["path"] for r in json.load(open(CURATED, encoding="utf-8"))]
    if not curated:
        curated = sorted(glob.glob(r"D:\Atry\pixelrow\emoji_raw\*.png"))
    n0 = len(X)
    for p in curated:
        try:
            im = Image.open(p).convert("RGBA")
            if min(im.size) < 32:
                continue
            im = squareify(im).filter(ImageFilter.SMOOTH)
            x, lab, fg = to_sample(im)
            src = "emoji_" + group_key(p)
            add(x, lab, fg, src, 1)
            add(x[:, ::-1].copy(), lab[:, ::-1].copy(), fg[:, ::-1].copy(), src, 1)
        except Exception:
            continue
    print(f"  Emoji 入库 {len(X)-n0} 条")

    # ---------- COMPOSITE ----------
    print("== Composite ==")
    photos = sorted(glob.glob(os.path.join(r"D:\doload", "*.jpg"))) + \
             sorted(glob.glob(os.path.join(r"D:\doload", "*.jpeg"))) + \
             sorted(glob.glob(os.path.join(r"D:\doload", "*.png")))
    photos = [p for p in photos if os.path.getsize(p) > 40000]
    pat = []
    for p in photos[:30]:
        try:
            pat.append(squareify(Image.open(p).convert("RGBA")).convert("RGB"))
        except Exception:
            pass
    n0 = len(X)
    if pat:
        for p in curated:
            try:
                fgim = Image.open(p).convert("RGBA")
                if min(fgim.size) < 48:
                    continue
                fgim = squareify(fgim)
                bg = rng.choice(pat).resize((IN, IN), Image.LANCZOS)
                bg = bg.filter(ImageFilter.GaussianBlur(rng.choice([0, 0, 1.2])))
                if rng.random() < 0.5:
                    side = rng.randint(IN // 2, IN)
                    x0, y0 = rng.randint(0, IN - side), rng.randint(0, IN - side)
                    bg = bg.crop((x0, y0, x0 + side, y0 + side)).resize((IN, IN), Image.LANCZOS)
                side = int(IN * rng.uniform(0.55, 0.92))
                layer = Image.new("RGBA", (IN, IN), (0, 0, 0, 0))
                f2 = fgim.resize((side, side), Image.LANCZOS)
                layer.paste(f2, (rng.randint(0, IN - side), rng.randint(0, IN - side)), f2)
                comp = Image.alpha_composite(bg.convert("RGBA"), layer)
                x, lab, fg = to_sample(comp.convert("RGB").convert("RGBA"))
                add(x, lab, fg, "comp_" + group_key(p), 2)
            except Exception:
                continue
    print(f"  Composite 入库 {len(X)-n0} 条")

    # ---------- PHOTO（满格模式） ----------
    print("== Photo 满格 ==")
    n0 = len(X)
    for p in photos:
        try:
            im = squareify(Image.open(p).convert("RGBA"))
            x, lab, fg = to_sample(im)   # 无 alpha → 整幅前景
            src = "photo_" + os.path.basename(p)
            add(x, lab, fg, src, 3)
            w, h = im.size
            for _ in range(3):
                s = int(min(w, h) * rng.uniform(0.62, 1.0))
                l, t = rng.randint(0, max(0, w - s)), rng.randint(0, max(0, h - s))
                x2, lab2, fg2 = to_sample(im.crop((l, t, l + s, t + s)))
                add(x2, lab2, fg2, src, 3)
        except Exception:
            continue
    print(f"  Photo 入库 {len(X)-n0} 条")

    X = np.stack(X); LAB = np.stack(LAB); FG = np.stack(FG)
    SPLIT = np.array(SPLIT, np.int8); DOM = np.array(DOM, np.int8)
    print("\n总样本", X.shape, "lab", LAB.shape)
    names = {0: "toonout", 1: "emoji", 2: "composite", 3: "photo"}
    for s, nm in ((0, "train"), (1, "val"), (2, "test")):
        m = SPLIT == s
        comp = {names[d]: int((DOM[m] == d).sum()) for d in range(4)}
        print(f"  {nm}: {int(m.sum())}  {comp}")

    out = os.path.join(OUT, "beadnet_v2.npz")
    np.savez_compressed(out, x=X, lab=LAB, fg=FG, split=SPLIT, dom=DOM)
    meta = dict(n=int(len(X)), input=IN, grid=GRID, seed=SEED,
                train=int((SPLIT == 0).sum()), val=int((SPLIT == 1).sum()), test=int((SPLIT == 2).sum()))
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved ->", out, f"({os.path.getsize(out)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
