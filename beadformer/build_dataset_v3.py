# -*- coding: utf-8 -*-
"""BeadNet v3 数据集构建：在 v2 基础上加 ANIME 域 + 显式 mode 标签。

相对 v2 的改动（都有审核依据）：
  1. 新增 ANIME 域：HF `nobg/anime-segmentation-rgba`（CC0，alpha 已烘焙，
     掩码零噪声）。解决"ToonOut 只有 597 对撑不起模型"的根本约束。
  2. `mode` 改为**显式标签**（0=去背景 / 1=满格），不再从 fg 是否全 1 反推。
     反推等于把答案当条件（标签泄漏）。
  3. composite 用 alpha_composite 合成（不平方 alpha），fg 取贴图真实轮廓。
  4. 四域分组键统一，背景照片池与 photo 域物理隔离。

输出：data/beadnet_v3.npz + meta.json
"""
import os, sys, json, glob, random, hashlib, tarfile, re, io
import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_beadformer import srgb_to_lab

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data")
TOONOUT_DIR = os.path.join(ROOT, "toonout")
ANIMESEG_DIR = os.path.join(ROOT, "animeseg")
CURATED = os.path.join(ROOT, "curated_emoji.json")
IN = 192
GRID = 32
SEED = 20261212

DOM = dict(ANIME=0, TOONOUT=1, EMOJI=2, COMPOSITE=3, PHOTO=4)


def squareify(im):
    """补白边成正方形（白边只给颜色占位，透明度另行处理）"""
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


def alpha32_of(im_raw, grid=GRID):
    """原始图（未补白）的 alpha 缩到 grid；无 alpha 返回 None"""
    a = np.array(im_raw.convert("RGBA"))[..., 3]
    if (a >= 250).all():
        return None
    h, w = a.shape
    side = max(h, w)
    canvas = np.zeros((side, side), np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = a
    return np.array(Image.fromarray(canvas).resize((grid, grid), Image.BOX)) > 128


def to_sample(im_sq, fg):
    rgb = im_sq.convert("RGB")
    x = np.array(rgb.resize((IN, IN), Image.LANCZOS))
    cm = np.array(rgb.resize((GRID, GRID), Image.BOX)).astype(np.float32)
    return x, srgb_to_lab(cm).astype(np.float32), fg.astype(np.uint8)


def group_key(name):
    base = os.path.basename(name)
    base = re.sub(r"^\d+(\.\d+)?_", "", base)
    base = base.split("_")[0].split(".")[0]
    for t in ("-dark-skin-tone", "-medium-dark-skin-tone", "-medium-light-skin-tone",
              "-medium-skin-tone", "-light-skin-tone"):
        base = base.replace(t, "")
    return base


def split_of(group):
    h = int(hashlib.md5(group.encode("utf-8")).hexdigest()[:8], 16) % 1000 / 1000.0
    return 0 if h < 0.80 else (1 if h < 0.90 else 2)


def load_anime_parquet():
    """读 animeseg/*.parquet（HF nobg/anime-segmentation-rgba）。
    每行 target_rgba 是带 alpha 的成品图 —— 图与掩码同源，零噪声。"""
    items = []
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("  !! pyarrow 缺失，跳过 parquet")
        return items
    files = sorted(glob.glob(os.path.join(ANIMESEG_DIR, "*.parquet")))
    for f in files:
        try:
            pf = pq.ParquetFile(f)
            for rg in range(pf.metadata.num_row_groups):
                d = pf.read_row_group(rg).to_pydict()
                for i in range(len(d["stem"])):
                    items.append((d["target_rgba"][i]["bytes"], str(d["stem"][i])))
        except Exception as e:
            print(f"  {os.path.basename(f)} 读取失败: {type(e).__name__} {str(e)[:50]}")
    return items


def load_anime_zip(seen_stems):
    """读 skytnt imgs-masks.zip（图 + 掩码成对）。
    与 parquet 同源，按 stem 跳过已存在的，避免同一张图跨集泄漏。"""
    out = []
    zp = os.path.join(ANIMESEG_DIR, "imgs-masks.zip")
    if not os.path.exists(zp):
        return out
    try:
        import zipfile
        with zipfile.ZipFile(zp) as z:
            names = z.namelist()
            imgs = {os.path.basename(n).rsplit(".", 1)[0]: n for n in names
                    if n.startswith("imgs/") and not n.endswith("/")}
            msks = {os.path.basename(n).rsplit(".", 1)[0]: n for n in names
                    if n.startswith("masks/") and not n.endswith("/")}
            for stem in sorted(set(imgs) & set(msks)):
                if stem in seen_stems:
                    continue
                out.append((z.read(imgs[stem]), z.read(msks[stem]), stem))
    except Exception as e:
        print(f"  imgs-masks.zip 读取失败: {type(e).__name__} {str(e)[:60]}")
    return out


def load_toonout_pairs():
    pairs = []
    for tar_path in sorted(glob.glob(os.path.join(TOONOUT_DIR, "*.tar"))):
        try:
            tf = tarfile.open(tar_path, "r")
            names = tf.getnames()
            ims = {os.path.basename(n): n for n in names if "/im/" in n and not os.path.basename(n).startswith("._")}
            gts = {os.path.basename(n): n for n in names if "/gt/" in n and not os.path.basename(n).startswith("._")}
            for k in sorted(set(ims) & set(gts)):
                pairs.append((tf.extractfile(ims[k]).read(), tf.extractfile(gts[k]).read(), k))
        except Exception:
            continue
    return pairs


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    np.random.seed(SEED)

    X, LAB, FG, SPLIT, DOMS, MODE = [], [], [], [], [], []
    groups = {}

    def add(x, lab, fg, src, dom, mode):
        if src not in groups:
            groups[src] = split_of(src)
        X.append(x); LAB.append(lab); FG.append(fg)
        SPLIT.append(groups[src]); DOMS.append(dom); MODE.append(mode)

    # ---------- ANIME（主域，alpha 零噪声）----------
    print("== ANIME ==")
    anime = load_anime_parquet()
    print(f"  parquet 得到 {len(anime)} 张")
    seen_stems = set(s for _, s in anime)
    anime_zip = load_anime_zip(seen_stems)
    print(f"  imgs-masks 补充 {len(anime_zip)} 张（去重后）")
    n0 = len(X)
    for b, stem in anime:
        try:
            im = Image.open(io.BytesIO(b)).convert("RGBA")
            fg32 = alpha32_of(im)
            if fg32 is None or fg32.mean() < 0.03 or fg32.mean() > 0.97:
                continue
            x, lab, fg = to_sample(squareify(im), fg32)
            src = "anime_" + str(stem)
            add(x, lab, fg, src, DOM["ANIME"], 0)
            add(x[:, ::-1].copy(), lab[:, ::-1].copy(), fg[:, ::-1].copy(), src, DOM["ANIME"], 0)
        except Exception:
            continue
    for ib, mb, stem in anime_zip:
        try:
            im = Image.open(io.BytesIO(ib)).convert("RGBA")
            mk = Image.open(io.BytesIO(mb)).convert("L")
            if mk.size != im.size:
                mk = mk.resize(im.size, Image.NEAREST)
            w, h = im.size
            s = min(w, h)
            box = ((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)
            im_sq = im.crop(box)
            mk_sq = mk.crop(box)
            fg32 = np.array(mk_sq.resize((GRID, GRID), Image.BOX)) > 127
            if fg32.mean() < 0.03 or fg32.mean() > 0.97:
                continue
            x, lab, fg = to_sample(squareify(im_sq), fg32)
            src = "animezip_" + str(stem)
            add(x, lab, fg, src, DOM["ANIME"], 0)
            add(x[:, ::-1].copy(), lab[:, ::-1].copy(), fg[:, ::-1].copy(), src, DOM["ANIME"], 0)
        except Exception:
            continue
    print(f"  ANIME 入库 {len(X)-n0} 条")

    # ---------- TOONOUT ----------
    print("== TOONOUT ==")
    n0 = len(X)
    for img_b, gt_b, name in load_toonout_pairs():
        try:
            im = Image.open(io.BytesIO(img_b)).convert("RGBA")
            gt = Image.open(io.BytesIO(gt_b)).convert("L")
            w, h = gt.size
            s = min(w, h)
            gt_sq = gt.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
            gt32 = np.array(gt_sq.resize((GRID, GRID), Image.BOX)) > 127
            if gt32.mean() < 0.03:
                continue
            x, lab, fg = to_sample(squareify(im), gt32)
            src = "toon_" + group_key(name)
            add(x, lab, fg, src, DOM["TOONOUT"], 0)
            add(x[:, ::-1].copy(), lab[:, ::-1].copy(), fg[:, ::-1].copy(), src, DOM["TOONOUT"], 0)
        except Exception:
            continue
    print(f"  TOONOUT 入库 {len(X)-n0} 条")

    # ---------- EMOJI ----------
    print("== EMOJI ==")
    curated = []
    if os.path.exists(CURATED):
        curated = [r["path"] for r in json.load(open(CURATED, encoding="utf-8"))]
    if not curated:
        curated = sorted(glob.glob(r"D:\Atry\pixelrow\emoji_raw\*.png"))
    n0 = len(X)
    for p in curated:
        try:
            im_raw = Image.open(p).convert("RGBA")
            if min(im_raw.size) < 32:
                continue
            fg32 = alpha32_of(im_raw)
            if fg32 is None:
                continue
            im = squareify(im_raw).filter(ImageFilter.SMOOTH)
            x, lab, fg = to_sample(im, fg32)
            src = "emoji_" + group_key(p)
            add(x, lab, fg, src, DOM["EMOJI"], 0)
            add(x[:, ::-1].copy(), lab[:, ::-1].copy(), fg[:, ::-1].copy(), src, DOM["EMOJI"], 0)
        except Exception:
            continue
    print(f"  EMOJI 入库 {len(X)-n0} 条")

    # ---------- COMPOSITE ----------
    print("== COMPOSITE ==")
    photos = sorted(glob.glob(os.path.join(r"D:\doload", "*.jpg"))) + \
             sorted(glob.glob(os.path.join(r"D:\doload", "*.jpeg"))) + \
             sorted(glob.glob(os.path.join(r"D:\doload", "*.png")))
    photos = [p for p in photos if os.path.getsize(p) > 40000]
    bg_photos = photos[30:] if len(photos) > 35 else []
    pat = []
    for p in bg_photos[:30]:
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
                bg = rng.choice(pat).resize((IN, IN), Image.LANCZOS)
                bg = bg.filter(ImageFilter.GaussianBlur(rng.choice([0, 0, 1.2])))
                if rng.random() < 0.5:
                    sc = rng.randint(IN // 2, IN)
                    x0, y0 = rng.randint(0, IN - sc), rng.randint(0, IN - sc)
                    bg = bg.crop((x0, y0, x0 + sc, y0 + sc)).resize((IN, IN), Image.LANCZOS)
                side = int(IN * rng.uniform(0.55, 0.92))
                r = side / max(fgim.size)
                f2 = fgim.resize((max(1, int(fgim.size[0] * r)), max(1, int(fgim.size[1] * r))),
                                 Image.LANCZOS)
                ox = rng.randint(0, max(0, IN - f2.size[0]))
                oy = rng.randint(0, max(0, IN - f2.size[1]))
                layer = Image.new("RGBA", (IN, IN), (0, 0, 0, 0))
                layer.alpha_composite(f2, (ox, oy))       # 不平方 alpha
                comp = Image.alpha_composite(bg.convert("RGBA"), layer)
                cov = np.array(layer.resize((GRID, GRID), Image.BOX))[..., 3]
                fg32 = cov > 128
                if fg32.mean() < 0.03:
                    continue
                x, lab, fg = to_sample(comp.convert("RGB").convert("RGBA"), fg32)
                add(x, lab, fg, "emoji_" + group_key(p), DOM["COMPOSITE"], 0)
            except Exception:
                continue
    print(f"  COMPOSITE 入库 {len(X)-n0} 条")

    # ---------- PHOTO（满格）----------
    print("== PHOTO (满格) ==")
    n0 = len(X)
    for p in photos[:30]:
        try:
            im = squareify(Image.open(p).convert("RGBA"))
            full = np.ones((GRID, GRID), bool)
            x, lab, fg = to_sample(im, full)
            src = "photo_" + os.path.basename(p)
            add(x, lab, fg, src, DOM["PHOTO"], 1)
            w, h = im.size
            for _ in range(3):
                s = int(min(w, h) * rng.uniform(0.62, 1.0))
                l, t = rng.randint(0, max(0, w - s)), rng.randint(0, max(0, h - s))
                x2, lab2, fg2 = to_sample(im.crop((l, t, l + s, t + s)), full)
                add(x2, lab2, fg2, src, DOM["PHOTO"], 1)
        except Exception:
            continue
    print(f"  PHOTO 入库 {len(X)-n0} 条")

    X = np.stack(X); LAB = np.stack(LAB); FG = np.stack(FG)
    SPLIT = np.array(SPLIT, np.int8); DOMS = np.array(DOMS, np.int8); MODE = np.array(MODE, np.int8)
    names = {v: k for k, v in DOM.items()}
    print("\n总样本", X.shape)
    for s, nm in ((0, "train"), (1, "val"), (2, "test")):
        m = SPLIT == s
        comp = {names[d]: int((DOMS[m] == d).sum()) for d in sorted(set(DOMS[m].tolist()))}
        print(f"  {nm}: {int(m.sum())}  {comp}")
    print("mode 分布: strip(0)=", int((MODE == 0).sum()), " full(1)=", int((MODE == 1).sum()))

    out = os.path.join(OUT, "beadnet_v3.npz")
    np.savez_compressed(out, x=X, lab=LAB, fg=FG, split=SPLIT, dom=DOMS, mode=MODE)
    meta = dict(n=int(len(X)), input=IN, grid=GRID, seed=SEED, version="v3",
                train=int((SPLIT == 0).sum()), val=int((SPLIT == 1).sum()),
                test=int((SPLIT == 2).sum()),
                domains={names[d]: int((DOMS == d).sum()) for d in sorted(set(DOMS.tolist()))},
                full=int((MODE == 1).sum()), strip=int((MODE == 0).sum()))
    json.dump(meta, open(os.path.join(OUT, "meta_v3.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved ->", out, f"({os.path.getsize(out)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
