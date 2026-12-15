# Synthetic smoke fixture

These 12 drawn faces + 16 synthetic replay tiles are only for a
pipeline smoke test. They are not real training/eval data and must
never be used to report quality numbers.

```bash
python train_v35_eye_pool.py --allow-random-init --no-grad-ckpt \
  --face-npz smoke_data/face.npz --images smoke_data/images512 \
  --replay-data smoke_data/replay.npz --target-pool eye_softmin \
  --epochs 1 --batch 2 --limit 12 --max-steps 1 --fixed-grid 52 \
  --replay-eval-n 2 --eval-batch 2
```
