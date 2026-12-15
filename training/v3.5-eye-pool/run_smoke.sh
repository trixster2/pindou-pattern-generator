#!/bin/bash
# 本地/云端 CPU 冒烟：只验证 数据->landmark眼区->目标池化->训练->checkpoint 全链路，
# 数值无意义（合成 fixture，12 张图 + 16 回放块）。
set -x
set -o pipefail
cd "$(dirname "$0")"
python -u data_preflight.py --face-npz smoke_data/face.npz --images smoke_data/images512 \
  --replay-data smoke_data/replay.npz --target-pool eye_softmin --out smoke_preflight.json || true
python -u train_v35_eye_pool.py --allow-random-init --no-grad-ckpt \
  --face-npz smoke_data/face.npz --images smoke_data/images512 \
  --replay-data smoke_data/replay.npz --target-pool eye_softmin \
  --epochs 1 --batch 2 --limit 12 --max-steps 1 --fixed-grid 52 \
  --replay-eval-n 2 --eval-batch 2 \
  --out smoke_best.pt --last smoke_last.pt 2>&1 | tee smoke_train.log
echo "SMOKE exit=$?"
ls -lh smoke_*.pt smoke_*.log smoke_*.json 2>/dev/null
