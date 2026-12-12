# BeadFormer-S fine-tune package

Goal: recover 1-2 cell facial detail (eyes/mouth), fix near-full foreground,
and pull predicted colour count (22.8) toward the <=12 label budget.

## Data reality check
`~/workspace/toonout` holds 597 real image/mask pairs, not ~1,198: half of
the 2,396 files are macOS `._*.png` AppleDouble shadows. The old
`cache.npz` already contained all 597. This package rebuilds the cache from
source (verified byte-identical), regenerates 58x58 labels via the core.js
adapter (verified identical to `labels58.npz`), then adds a horizontal-flip
copy of every sample: **1,194 samples** (597 unique). Split is by source_id:
500 train sources x2 (original+flip) = 1,000 train, 97 val originals —
same split as the original run, no flip leakage.

## Files
- `cache_ft.npz` — imgs (1194,128,128,3) uint8, masks (1194,128,128) bool
- `labels_ft.npz` — labels (1194,58,58) int16 (-1 = background), fg bool,
  weights uint8 (1 base / 8 detail-edge), source_id, is_flip
- `sets.npz`, `palette_lab.npy` — MARD set availability/mapping, Lab palette
- `model.py` — BeadFormerS with mask value -1e4 (was -1e9)
- `beadformer_s.pt` — init weights (acc 0.424 / dE 10.34 / fgIoU 0.917)
- `finetune.py` — training script (see header for loss changes)
- `prepare_ft_data.py`, `manifest.json` — data provenance

## Loss changes vs original train.py
- detail weights x8 on edge/detail cells (hard + soft CE)
- fg BCE weight x3
- colour-usage penalty 0.03 * sum_c sqrt(usage_c) over fg cells
- soft loss: top-16 nearest colours, renormalised over available colours
  (original charged soft mass on masked colours -> loss ~80,000)
- lr 1e-4 cosine to 1e-6, 200 epochs, batch 12, bf16 autocast,
  eval chunk 32 every 25 epochs, best-by-dE checkpoint kept

## Run (AMD GPU image, PyTorch preinstalled)
```
tar xzf beadformer_ft.tar.gz && cd beadformer_ft
PYTORCH_ALLOC_CONF=expandable_segments:True python3 -u finetune.py 2>&1 | tee finetune.log
```
Outputs: `beadformer_ft.pt` (latest), `beadformer_ft_best.pt` (best val dE).
Estimated time: 1,000 train samples = 84 steps/epoch at the previous run's
~0.20 s/step -> ~17 s/epoch, 200 epochs ~56 min + 9 evals. Fits one
billed hour if started promptly; watch ep25/50 trend for early stopping
(best checkpoint is already saved, so stopping early loses nothing).

## Caveats
- Detail weight 8 applies to 82.6% of fg cells (any neighbour label change
  at 58x58 with 12 colours), so emphasis is broad, not face-specific.
- Labels are capped at 12 colours by the generator; detail already merged
  away in labels cannot be recovered by weighting.
- Flip augmentation doubles samples but not unique content (597 sources).
