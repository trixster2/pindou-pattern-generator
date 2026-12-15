"""S0 dataset generation script (one-off, NOT a generic CLI).

WARNING: this is the exact script that produced ../dataset/ on 2026-12-13.
Paths are hard-coded (~/workspace/.scratch-beadnet/data must contain
mard.csv, twemoji-master/, toonout/) and running it OVERWRITES
../dataset/{samples.jsonl,palettes.json,images/}. It does not implement
the generic --images/--palette CLI, three-teacher consensus, edging or
shape masks described in earlier drafts of README_DATA.md.
Teacher: single algorithm (mask-weighted cell mean -> CIE76 Lab nearest).
"""
def main():
    import csv, json, math, os, random, re, tarfile, collections
    import numpy as np
    from PIL import Image

    random.seed(20261213); np.random.seed(20261213)
    ROOT = os.path.expanduser("~/workspace/your_files/beadnet-v2/dataset")
    IMG = os.path.join(ROOT, "images")
    os.makedirs(IMG, exist_ok=True)
    TMP = os.path.expanduser("~/workspace/.scratch-beadnet/data")

    # ---------- color utils ----------
    def srgb_to_lab(rgb):
        rgb = np.asarray(rgb, dtype=np.float64) / 255.0
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        M = np.array([[0.4124,0.3576,0.1805],[0.2126,0.7152,0.0722],[0.0193,0.1192,0.9505]])
        xyz = lin @ M.T
        xyz = xyz / np.array([0.95047, 1.0, 1.08883])
        f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16/116)
        L = 116 * f[...,1] - 16
        a = 500 * (f[...,0] - f[...,1]); b = 200 * (f[...,1] - f[...,2])
        return np.stack([L, a, b], axis=-1)

    # ---------- palette ----------
    SERIES = list("ABCDEFGHM")
    rows = []
    with open(os.path.join(TMP, "mard.csv")) as fh:
        for r in csv.reader(fh):
            if len(r) < 5: continue
            code = r[0].strip()
            m = re.match(r"^([A-Z]+)(\d+)$", code)
            if not m or m.group(1) not in SERIES: continue
            rows.append((code, m.group(1), int(m.group(2)), [int(r[2]), int(r[3]), int(r[4])]))
    rows.sort(key=lambda x: (SERIES.index(x[1]), x[2]))
    assert len(rows) == 221, len(rows)
    codes = [r[0] for r in rows]
    rgb = np.array([r[3] for r in rows], dtype=np.float64)
    lab_raw = srgb_to_lab(rgb)
    lab_norm = np.stack([lab_raw[:,0]/100, lab_raw[:,1]/128, lab_raw[:,2]/128], axis=1)
    chroma = np.hypot(lab_raw[:,1], lab_raw[:,2])
    attrs = np.stack([
        np.array([1.0 if r[1]=="H" else 0.0 for r in rows]),          # achromatic
        np.array([1.0 if r[1]=="G" else 0.0 for r in rows]),          # skin/earth
        ((lab_raw[:,0] > 75) & (chroma < 35)).astype(float),          # pastel/light
        (lab_raw[:,0] < 25).astype(float),                            # dark
    ], axis=1)

    def palette_entry(idxs):
        return {
            "codes": [codes[i] for i in idxs],
            "lab": [[round(float(x),4) for x in lab_norm[i]] for i in idxs],
            "rgb": [[round(float(x/255),4) for x in rgb[i]] for i in idxs],
            "attrs": [[float(x) for x in attrs[i]] for i in idxs],
        }

    # nested approximate tiers: priority by within-series fraction (stratified)
    by_series = collections.defaultdict(list)
    for i, r in enumerate(rows): by_series[r[1]].append(i)
    prio = []
    for s, idxs in by_series.items():
        for k, i in enumerate(idxs):
            prio.append((k / max(1, len(idxs)-1), SERIES.index(s), i))
    prio.sort()
    order = [i for _,_,i in prio]
    # force white/black first
    for code in ["H7", "H2"]:
        i = codes.index(code); order.remove(i); order.insert(0, i)
    palettes = {"mard221": palette_entry(list(range(221)))}
    tier_idxs = {}
    for n in [24,48,72,96,120]:
        idxs = sorted(order[:n])
        tier_idxs[n] = idxs
        palettes[f"mard{n}_approx"] = palette_entry(idxs)
    tier_idxs[221] = list(range(221))
    with open(os.path.join(ROOT, "palettes.json"), "w") as fh:
        json.dump(palettes, fh, ensure_ascii=False)
    print("palettes done", {k: len(v["codes"]) for k,v in palettes.items()})

    # ---------- collect sources ----------
    sources = []  # dict: id, dataset, rgba (256x256x4 uint8), mask (256x256 float), style
    # Twemoji
    tw_files = sorted(os.listdir(os.path.join(TMP, "twemoji-master/assets/72x72")))
    random.shuffle(tw_files)
    tw_kept = 0
    for fn in tw_files:
        if tw_kept >= 2500: break
        try:
            im = Image.open(os.path.join(TMP, "twemoji-master/assets/72x72", fn)).convert("RGBA")
        except Exception:
            continue
        a = np.asarray(im)[:,:,3]
        cov = (a > 128).mean()
        if cov < 0.02 or cov > 0.98: continue
        im256 = im.resize((256,256), Image.LANCZOS)
        sources.append({"id": f"twemoji_{fn[:-4]}", "dataset": "twemoji",
                        "rgba": np.asarray(im256), "mask": np.asarray(im256)[:,:,3].astype(np.float32)/255,
                        "style": 0})
        tw_kept += 1
    print("twemoji kept", tw_kept)

    # ToonOut
    toon_dir = os.path.join(TMP, "toonout_extract")
    os.makedirs(toon_dir, exist_ok=True)
    for fn in sorted(os.listdir(os.path.join(TMP, "toonout"))):
        if fn.endswith(".tar"):
            try:
                with tarfile.open(os.path.join(TMP, "toonout", fn)) as tf:
                    tf.extractall(toon_dir)
            except Exception as e:
                print("tar fail", fn, e)
    pairs = []
    for dirpath, dirs, files in os.walk(toon_dir):
        if os.path.basename(dirpath) == "im":
            gt_dir = os.path.join(os.path.dirname(dirpath), "gt")
            for fn in files:
                if fn.startswith("._") or not fn.lower().endswith((".png",".jpg",".jpeg")): continue
                gt = os.path.join(gt_dir, fn)
                if os.path.exists(gt):
                    pairs.append((os.path.join(dirpath, fn), gt))
    print("toonout pairs found", len(pairs))
    toon_kept = 0
    for imp, gtp in pairs:
        try:
            im = Image.open(imp).convert("RGB").resize((256,256), Image.LANCZOS)
            gt = Image.open(gtp).convert("L").resize((256,256), Image.LANCZOS)
        except Exception:
            continue
        rgba = np.dstack([np.asarray(im), np.full((256,256),255,np.uint8)])
        sources.append({"id": f"toonout_{toon_kept:04d}", "dataset": "toonout",
                        "rgba": rgba, "mask": np.asarray(gt).astype(np.float32)/255,
                        "style": 1})
        toon_kept += 1
    print("toonout kept", toon_kept)

    # ---------- split by source ----------
    ids = [s["id"] for s in sources]
    rng = random.Random(42); rng.shuffle(ids)
    val_ids = set(ids[:int(len(ids)*0.1)])
    print("sources", len(sources), "val sources", len(val_ids))

    # ---------- save images ----------
    def save_image(src, flip=False):
        rgba = src["rgba"][:, ::-1] if flip else src["rgba"]
        # composite on white (train.py converts to RGB; white bg is unambiguous)
        a = rgba[:,:,3:4].astype(np.float32)/255
        rgb_img = (rgba[:,:,:3]*a + 255*(1-a)).astype(np.uint8)
        im = Image.fromarray(rgb_img).resize((192,192), Image.LANCZOS)
        name = src["id"] + ("_flip" if flip else "")
        if src["dataset"] == "twemoji":
            path = f"images/{name}.png"; im.save(os.path.join(ROOT, path), optimize=True)
        else:
            path = f"images/{name}.jpg"; im.save(os.path.join(ROOT, path), quality=88)
        return path

    # ---------- teacher labeling ----------
    GRIDS = [29,32,50,52,58,64]
    TIERS = [24,48,72,96,120,221]
    TIER_W = [1,1,2,2,2,4]

    def make_label(src, grid, tier, flip=False):
        rgba = src["rgba"][:, ::-1] if flip else src["rgba"]
        mask = src["mask"][:, ::-1] if flip else src["mask"]
        # cell means via resize of premultiplied color and mask
        a = mask
        premul = rgba[:,:,:3].astype(np.float32) * a[:,:,None]
        pm = np.asarray(Image.fromarray(premul.astype(np.uint8)).resize((grid,grid), Image.BOX), dtype=np.float32)
        # BOX on uint8 premul loses precision; recompute with float resize via PIL mode F per channel
        chans = []
        for c in range(3):
            chans.append(np.asarray(Image.fromarray(premul[:,:,c], mode="F").resize((grid,grid), Image.BOX)))
        pm = np.stack(chans, axis=-1)
        am = np.asarray(Image.fromarray(a, mode="F").resize((grid,grid), Image.BOX))
        # full-frame mean color (for full-bg mode)
        full = np.stack([np.asarray(Image.fromarray(rgba[:,:,c].astype(np.float32), mode="F").resize((grid,grid), Image.BOX)) for c in range(3)], axis=-1)
        bg_mode = random.choice([0,0,0,1])  # 0 remove, 1 full
        if bg_mode == 0:
            occ = am > 0.35
            cell_rgb = np.where(am[:,:,None] > 1e-6, pm / np.maximum(am[:,:,None],1e-6), 255)
        else:
            occ = np.ones((grid,grid), bool)
            # composite scene: where alpha low use white (twemoji) / scene color (toonout, alpha=1)
            cell_rgb = full * np.minimum(1, am[:,:,None]*3) + 255*(1-np.minimum(1, am[:,:,None]*3)) if src["dataset"]=="twemoji" else full
        cell_lab = srgb_to_lab(np.clip(cell_rgb,0,255).reshape(-1,3))
        idxs = tier_idxs[tier]
        pal_lab = lab_raw[idxs]
        # random unavailable 0-5 within palette
        n_un = random.randint(0,5)
        un_pos = random.sample(range(len(idxs)), n_un) if n_un else []
        avail = np.ones(len(idxs), bool); avail[un_pos] = False
        # distance to available colors
        d = ((cell_lab[:,None,:] - pal_lab[None,:,:])**2).sum(-1)
        d[:, ~avail] = 1e18
        choice = d.argmin(1).reshape(grid,grid)
        # maxColors cap via greedy merge of rarest colors
        cap = random.choice([16,24,24,32,48])
        target = np.where(occ, choice, -1)
        while True:
            used, counts = np.unique(target[target>=0], return_counts=True)
            if len(used) <= cap or len(used) <= 2: break
            rare = used[counts.argmin()]
            others = used[used != rare]
            dd = ((pal_lab[rare] - pal_lab[others])**2).sum(-1)
            target[target == rare] = others[dd.argmin()]
        # detail weight: edge cells (neighbor differs) x8
        w = np.ones((grid,grid), dtype=int)
        edge = np.zeros((grid,grid), bool)
        edge[:-1] |= target[:-1] != target[1:]; edge[1:] |= target[:-1] != target[1:]
        edge[:,:-1] |= target[:,:-1] != target[:,1:]; edge[:,1:] |= target[:,:-1] != target[:,1:]
        w[edge & (target>=0)] = 8
        bead_mm = random.choice([2.6,2.6,2.6,5.0])
        cond = [
            round(math.log2(grid/52),4), round(math.log2(grid/52),4),
            bead_mm/5.0, round(grid*bead_mm/10/20,4), round(grid*bead_mm/10/20,4),
            cap/64.0, float(bg_mode), tier/221.0, 0.0, 0.5,
        ]
        return {
            "grid_hw": [grid,grid], "cond": cond,
            "palette_id": "mard221" if tier==221 else f"mard{tier}_approx",
            "unavailable_mask": [bool(not x) for x in avail],
            "target_codes": target.astype(int).tolist(),
            "detail_weight": w.tolist(),
            "_bg": bg_mode, "_tier": tier, "_cap": cap,
        }

    samples = []
    stats = collections.Counter()
    for src in sources:
        split = "val" if src["id"] in val_ids else "train"
        img_path = save_image(src)
        n_cond = 3
        for k in range(n_cond):
            grid = random.choice(GRIDS)
            tier = random.choices(TIERS, weights=TIER_W)[0]
            lab = make_label(src, grid, tier)
            s = {"image": img_path, "source_id": src["id"], "dataset": src["dataset"],
                 "split": split, "style_id": src["style"], **lab}
            samples.append(s)
            stats[("grid",grid)] += 1; stats[("tier",tier)] += 1
            stats[("bg",lab["_bg"])] += 1; stats[("split",split)] += 1
            stats[("dataset",src["dataset"])] += 1
        if src["dataset"] == "toonout":
            # one flipped sample, same source/split
            flip_path = save_image(src, flip=True)
            grid = random.choice(GRIDS); tier = random.choices(TIERS, weights=TIER_W)[0]
            lab = make_label(src, grid, tier, flip=True)
            samples.append({"image": flip_path, "source_id": src["id"], "dataset": src["dataset"],
                            "split": split, "style_id": src["style"], **lab})
            stats[("grid",grid)] += 1; stats[("tier",tier)] += 1
            stats[("bg",lab["_bg"])] += 1; stats[("split",split)] += 1
            stats[("dataset",src["dataset"])] += 1; stats[("flip",1)] += 1

    random.shuffle(samples)
    with open(os.path.join(ROOT, "samples.jsonl"), "w") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open("/home/hatch/workspace/.scratch-beadnet/stats.json","w") as fh:
        json.dump({f"{k[0]}={k[1]}":v for k,v in stats.items()}, fh, indent=1)
    print("samples", len(samples))
    print(stats)
    print("images saved", len(os.listdir(IMG)))


if __name__ == "__main__":
    main()
