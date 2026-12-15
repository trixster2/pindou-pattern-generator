"""BeadNet V2 training entry (S0/S1), speed-optimized. Run on a cloud GPU:

    pip install torch timm pillow numpy
    python train.py --data ./data                 # S0 defaults (fast)
    python train.py --data ./data --config large --no-freeze-backbone

Speed defaults (see 训练优化说明.md): s0 config (d=256, 4 layers, 192px),
frozen backbone + per-image FPN feature cache, uint8 image RAM cache,
curriculum grid sizes, torch.compile (best-effort), channels_last,
fused AdamW, OneCycle LR, EMA weights, early stop on val dE, eval every
2 epochs. Every optimization has a --no-* switch.

Data layout (produced by labelgen, multi-condition sampling):
    data/
      samples.jsonl   # one line per sample: image, mask, grid_hw, cond,
                      # style_id, palette_id, target_codes (h x w ints, -1=empty)
      palettes.json   # palette_id -> {codes:[...], lab:[[...]], rgb:[[...]], attrs:[[...]]}
"""
import argparse, copy, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image
from model import BeadNetV2, CONFIGS


# ---------------------------------------------------------------- dataset
class BeadDataset(Dataset):
    """Images pre-resized once and kept as uint8 in RAM (no per-epoch JPEG
    decode); palettes/targets pre-converted to tensors."""
    def __init__(self, root, samples, palettes, img_size=192, cache_images=True):
        self.root, self.samples, self.palettes = root, samples, palettes
        self.img_size = img_size
        self.feat_cache = None   # dict image_path -> fp16 FPN tokens
        self._img_cache = {} if cache_images else None
        self._pal_cache = {}
        for s in samples:  # pre-convert targets once
            s["_target_t"] = torch.tensor(s["target_codes"], dtype=torch.long)
            s["_weight_t"] = torch.tensor(
                s.get("detail_weight", np.ones(s["grid_hw"])), dtype=torch.float32)

    def _image(self, path):
        if self._img_cache is not None and path in self._img_cache:
            arr = self._img_cache[path]
        else:
            img = Image.open(os.path.join(self.root, path)).convert("RGB") \
                       .resize((self.img_size, self.img_size))
            arr = np.asarray(img, np.uint8).copy()          # HWC uint8
            if self._img_cache is not None:
                self._img_cache[path] = arr
        return torch.from_numpy(arr).permute(2, 0, 1)       # uint8 CHW

    def _palette(self, pid):
        if pid not in self._pal_cache:
            pal = self.palettes[pid]
            colors = np.concatenate([pal["lab"], pal["rgb"], pal["attrs"]],
                                    axis=1).astype(np.float32)
            self._pal_cache[pid] = torch.from_numpy(colors)
        return self._pal_cache[pid]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        pal = self._palette(s["palette_id"])
        item = {
            "image": self._image(s["image"]),               # uint8, scaled on GPU
            "image_path": s["image"],
            "palette": pal,
            "palette_id": s["palette_id"],
            "palette_mask": torch.tensor(s.get("unavailable_mask",
                                               [False] * len(pal))),
            "cond": torch.tensor(s["cond"], dtype=torch.float32),
            "style_id": s["style_id"],
            "grid_hw": tuple(s["grid_hw"]),
            "target": s["_target_t"],
            "detail_weight": s["_weight_t"],
        }
        if self.feat_cache is not None:
            item["image_tokens"] = self.feat_cache[s["image"]].float()
        return item


def collate(batch):
    out = {"grid_hw": batch[0]["grid_hw"],
           "palette_id": batch[0]["palette_id"],
           "style_id": torch.tensor([b["style_id"] for b in batch])}
    for k in ("image", "palette", "palette_mask", "cond", "target", "detail_weight"):
        out[k] = torch.stack([b[k] for b in batch])
    if "image_tokens" in batch[0]:
        out["image_tokens"] = torch.stack([b["image_tokens"] for b in batch])
    return out


class CurriculumBucketSampler(Sampler):
    """Batches share (grid, palette) so tensors stack. Curriculum: early
    epochs only small grids (29/32), then medium, then all -- decoder cost
    scales with cell count, so early epochs are several times cheaper."""
    STAGES = [(0.0, (29, 32)), (0.35, (29, 32, 50, 52)), (0.7, None)]  # None=all

    def __init__(self, samples, batch, epochs, curriculum=True, shuffle=True, drop_last=True):
        self.samples, self.batch, self.epochs = samples, batch, epochs
        self.curriculum, self.shuffle, self.drop_last = curriculum, shuffle, drop_last
        self.epoch = 0

    def set_epoch(self, ep):
        self.epoch = ep

    def _allowed(self):
        if not self.curriculum:
            return None
        frac = self.epoch / max(1, self.epochs)
        allowed = None
        for start, grids in self.STAGES:
            if frac >= start:
                allowed = grids
        return allowed

    def __iter__(self):
        allowed = self._allowed()
        buckets = {}
        for i, s in enumerate(self.samples):
            g = s["grid_hw"][0]
            if allowed is not None and g not in allowed:
                continue
            buckets.setdefault((tuple(s["grid_hw"]), s["palette_id"]), []).append(i)
        batches = []
        for ids in buckets.values():
            if self.shuffle:
                random.shuffle(ids)
            # drop_last=False (val): keep partial batches, else batch=32 over
            # 36 (grid,palette) buckets silently drops ~70% of val samples
            step = self.batch
            last = len(ids) - self.batch + 1 if self.drop_last else len(ids)
            for j in range(0, max(last, 0), step):
                batches.append(ids[j:j + self.batch])
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        allowed = self._allowed()
        counts = {}
        for s in self.samples:
            g = s["grid_hw"][0]
            if allowed is not None and g not in allowed:
                continue
            k = (tuple(s["grid_hw"]), s["palette_id"])
            counts[k] = counts.get(k, 0) + 1
        return sum((c // self.batch if self.drop_last else -(-c // self.batch))
                   for c in counts.values())


# ---------------------------------------------------------------- helpers
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def preprocess(img_uint8, channels_last=False):
    """uint8 (B,3,H,W) -> ImageNet-normalized float (pretrained ConvNeXt
    expects this; plain /255 degrades frozen-backbone features)."""
    x = img_uint8.float() / 255.0
    x = (x - _MEAN.to(x.device)) / _STD.to(x.device)
    return x.to(memory_format=torch.channels_last) if channels_last else x

class EMA:
    """Exponential moving average of weights; eval/checkpoint use EMA,
    usually worth ~0.5-1pt acc and lets LR be larger (estimate)."""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.keys = [k for k, p in model.named_parameters() if p.requires_grad]

    @torch.no_grad()
    def update(self, model):
        msd, ssd = model.state_dict(), self.shadow.state_dict()
        for k in self.keys:   # frozen backbone etc. never change: skip
            ssd[k].mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)


def loss_fn(logits, fg, risk, batch):
    target = batch["target"]
    fg_target = (target >= 0).float()
    ce = F.cross_entropy(logits.permute(0, 3, 1, 2), target.clamp(min=0),
                         reduction="none")
    w = batch["detail_weight"] * fg_target
    color_loss = (ce * w).sum() / w.sum().clamp(min=1)
    fg_loss = F.binary_cross_entropy_with_logits(fg, fg_target)
    return color_loss + 3.0 * fg_loss, color_loss.detach(), fg_loss.detach()


@torch.no_grad()
def evaluate(model, dl, palettes_lab, device, amp_dtype, use_amp):
    """Returns acc and mean Lab-distance dE approx on filled cells."""
    model.eval()
    model.clear_palette_cache()  # weights changed since last eval; cached
    # palette tokens would be stale
    acc_n = acc_d = 0
    de_sum = 0.0
    for b in dl:
        b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
             for k, v in b.items()}
        img = preprocess(b["image"])
        with torch.autocast(device, dtype=amp_dtype, enabled=use_amp):
            logits, fg, _ = model(img, b["palette"], b["palette_mask"],
                                  b["cond"], b["style_id"], b["grid_hw"],
                                  image_tokens=b.get("image_tokens"))
        pred = logits.argmax(-1)
        target = b["target"]
        filled = target >= 0
        acc_n += ((pred == target) & filled).sum().item()
        acc_d += filled.sum().item()
        # palettes.json lab is normalized (L/100, a/128, b/128); denormalize
        # so dE is on the real CIE76 scale (comparable to BeadFormer 9.69)
        lab = torch.tensor(palettes_lab[b["palette_id"]], dtype=torch.float32,
                           device=device) * torch.tensor(
                               [100.0, 128.0, 128.0], device=device)
        de = (lab[pred.clamp(min=0)] - lab[target.clamp(min=0)]).norm(dim=-1)
        de_sum += (de * filled).sum().item()
    model.clear_palette_cache()
    model.train()
    return {"acc": acc_n / max(acc_d, 1), "dE_approx": de_sum / max(acc_d, 1)}


@torch.no_grad()
def build_feature_cache(model, ds, device, batch=None):
    if batch is None:
        batch = 64 if device == "cuda" else 8  # CPU activations OOM at 64
    """Precompute FPN tokens per unique image (frozen backbone only).
    Stored fp16 on CPU; ~0.4MB/image at 192px/d=256 (estimate)."""
    model.eval()
    paths = sorted({s["image"] for s in ds.samples})
    cache = {}
    for j in range(0, len(paths), batch):
        chunk = paths[j:j + batch]
        imgs = preprocess(torch.stack([ds._image(p) for p in chunk]).to(device))
        toks = model.encode_image_cached(imgs).half().cpu()
        for p, t in zip(chunk, toks):
            cache[p] = t
    model.train()
    print(f"feature cache: {len(cache)} images, "
          f"{sum(t.numel() for t in cache.values()) * 2 / 1e6:.0f} MB (fp16)")
    return cache


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--config", default="s0", choices=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3,
                    help="peak LR for OneCycle (larger batch + frozen backbone)")
    ap.add_argument("--out", default="./ckpt")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--early-stop-patience", type=int, default=8,
                    help="stop after N evals without val dE improvement")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--freeze-backbone", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--feature-cache", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--curriculum", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cache-images", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="auto",
                    help="'auto' resumes from <out>/beadnet_v2_state.pt if "
                         "present, 'none' starts fresh, or give a path")
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.get_device_capability()[0] >= 8
                 else torch.float16)
    print("device:", device, "amp:", amp_dtype, "config:", args.config)

    samples = [json.loads(l) for l in open(os.path.join(args.data, "samples.jsonl"))]
    palettes = json.load(open(os.path.join(args.data, "palettes.json")))
    if all(s.get("split") in ("train", "val") for s in samples):
        # dataset already split by source_id (flips share split); honor it.
        # Re-splitting by image path would leak flip copies across sets.
        train_s = [s for s in samples if s["split"] == "train"]
        val_s = [s for s in samples if s["split"] == "val"]
        overlap = ({s.get("source_id", s["image"]) for s in train_s}
                   & {s.get("source_id", s["image"]) for s in val_s})
        assert not overlap, f"train/val source leak: {len(overlap)} sources"
    else:
        rng = random.Random(42)
        src = sorted({s.get("source_id", s["image"]) for s in samples})
        rng.shuffle(src)
        val_src = set(src[:max(1, len(src) // 10)])
        train_s = [s for s in samples
                   if s.get("source_id", s["image"]) not in val_src]
        val_s = [s for s in samples
                 if s.get("source_id", s["image"]) in val_src]
    img_size = CONFIGS[args.config]["img_size"]
    train_ds = BeadDataset(args.data, train_s, palettes, img_size, args.cache_images)
    val_ds = BeadDataset(args.data, val_s, palettes, img_size, args.cache_images)
    print(f"samples train {len(train_s)} val {len(val_s)} img {img_size}px")

    model = BeadNetV2.from_config(
        args.config, freeze_backbone=args.freeze_backbone,
        channels_last=args.channels_last and use_amp).to(device)
    if args.channels_last and use_amp:
        model = model.to(memory_format=torch.channels_last)
    print("params(M):", sum(p.numel() for p in model.parameters()) / 1e6,
          "trainable(M):",
          sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6)

    feat_cache = None
    if args.feature_cache and args.freeze_backbone:
        feat_cache = build_feature_cache(model, train_ds, device)
        val_cache = build_feature_cache(model, val_ds, device)
        feat_cache.update(val_cache)
    elif args.feature_cache:
        print("feature cache skipped: backbone not frozen (tokens would go stale)")

    if feat_cache is not None:
        train_ds.feat_cache = feat_cache
        val_ds.feat_cache = feat_cache

    train_sampler = CurriculumBucketSampler(train_s, args.batch, args.epochs,
                                            curriculum=args.curriculum)
    val_sampler = CurriculumBucketSampler(val_s, args.batch, args.epochs,
                                          curriculum=False, shuffle=False,
                                          drop_last=False)
    dl_kw = dict(collate_fn=collate, num_workers=args.num_workers,
                 pin_memory=use_amp, persistent_workers=args.num_workers > 0)
    train_dl = DataLoader(train_ds, batch_sampler=train_sampler, **dl_kw)
    val_dl = DataLoader(val_ds, batch_sampler=val_sampler, **dl_kw)

    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.05, fused=use_amp)
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.05)
    total_steps = 0
    for _ep in range(args.epochs):
        train_sampler.set_epoch(_ep)
        total_steps += len(train_sampler)
    total_steps = max(1, total_steps)
    train_sampler.set_epoch(0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None

    train_model = model
    if args.compile and use_amp:
        try:
            train_model = torch.compile(model, dynamic=True)  # grid/palette
            # sizes vary per bucket; static compile recompiles per shape
            print("torch.compile enabled")
        except Exception as e:  # compile is best-effort, never fatal
            print("torch.compile unavailable, continuing eager:", e)

    palettes_lab = {pid: p["lab"] for pid, p in palettes.items()}
    best_de, bad_evals, start_epoch = float("inf"), 0, 0
    state_path = os.path.join(args.out, "beadnet_v2_state.pt")
    resume = state_path if args.resume == "auto" else args.resume
    if resume != "none" and os.path.exists(resume):
        ck = torch.load(resume, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ema is not None and "ema_trainable" in ck:
            sd = ema.shadow.state_dict(); sd.update(ck["ema_trainable"])
            ema.shadow.load_state_dict(sd)
        start_epoch, best_de = ck["epoch"] + 1, ck.get("best_de", float("inf"))
        bad_evals = ck.get("bad_evals", 0)
        print(f"resumed {resume} at epoch {start_epoch} best_dE~{best_de:.2f}")
    for ep in range(start_epoch, args.epochs):
        train_sampler.set_epoch(ep)
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in train_dl:
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items()}
            img = preprocess(b["image"],
                             channels_last=args.channels_last and use_amp)
            with torch.autocast(device, dtype=amp_dtype, enabled=use_amp):
                logits, fg, risk = train_model(
                    img, b["palette"], b["palette_mask"], b["cond"],
                    b["style_id"], b["grid_hw"],
                    image_tokens=b.get("image_tokens"))
                loss, _, _ = loss_fn(logits.float(), fg.float(), risk.float(), b)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            tot += loss.item(); nb += 1
        msg = f"epoch {ep} loss {tot / max(nb, 1):.4f} {time.time() - t0:.0f}s"
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            eval_model = ema.shadow if ema is not None else model
            m = evaluate(eval_model, val_dl, palettes_lab, device, amp_dtype, use_amp)
            msg += f" | val acc {m['acc']:.4f} dE~{m['dE_approx']:.2f}"
            if m["dE_approx"] < best_de - 1e-4:
                best_de, bad_evals = m["dE_approx"], 0
                torch.save(eval_model.state_dict(),
                           os.path.join(args.out, "beadnet_v2_best.pt"))
            else:
                bad_evals += 1
        print(msg, flush=True)
        torch.save(model.state_dict(), os.path.join(args.out, "beadnet_v2_last.pt"))
        state = {"model": model.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "epoch": ep,
                 "best_de": best_de, "bad_evals": bad_evals,
                 "config": args.config, "epochs": args.epochs}
        if ema is not None:  # only trainable keys move; frozen = pretrained
            state["ema_trainable"] = {k: ema.shadow.state_dict()[k]
                                      for k in ema.keys}
        torch.save(state, state_path)
        if bad_evals >= args.early_stop_patience:
            print(f"early stop (val dE no gain x{bad_evals})")
            break
    print("done. best val dE~:", best_de)


if __name__ == "__main__":
    main()
