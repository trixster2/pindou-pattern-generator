#!/bin/bash
# v3.5 去均值监督三臂消融（Kaggle T4，顺序跑；每臂 6-8 epoch 约 40-60 分钟）
# 变量都可用环境变量覆盖，默认按 Kaggle 拼回分卷后的 /kaggle/working 布局。
set -x
set -o pipefail
cd "$(dirname "$0")"

FACE=${FACE:-/kaggle/working/face.npz}
IMG=${IMG:-/kaggle/working/images512}
REPLAY=${REPLAY:-/kaggle/working/beadnet_v3.npz}
INIT=${INIT:-/kaggle/working/beadformer_v3_face_best.pt}
EPOCHS=${EPOCHS:-8}
LR=${LR:-2e-5}
ARMS=${ARMS:-"center eye_center eye_softmin"}
OUTDIR=${OUTDIR:-./results_v35}
mkdir -p "$OUTDIR"

ls -lh "$FACE" "$REPLAY" "$INIT" || exit 1
ls "$IMG" | head -3; echo "images: $(ls "$IMG" | wc -l)"

# 0) 预检：数据契约 / init 键 / 目标池化非空转（任一 FAIL 直接停）
python -u data_preflight.py --face-npz "$FACE" --images "$IMG" \
  --replay-data "$REPLAY" --init "$INIT" --target-pool eye_softmin \
  --out "$OUTDIR/preflight_v35.json" || { echo "PREFLIGHT_FAILED"; exit 1; }

for ARM in $ARMS; do
  echo "================ ARM $ARM ================"
  python -u train_v35_eye_pool.py \
    --face-npz "$FACE" --images "$IMG" --replay-data "$REPLAY" \
    --init "$INIT" --epochs "$EPOCHS" --batch 2 --lr "$LR" \
    --replay-ratio 0.35 --target-pool "$ARM" \
    --softmin-beta 0.15 --softmin-strength 0.6 --softmin-cap 20.0 \
    --save-epoch-weights \
    --out "$OUTDIR/beadformer_v35_${ARM}_best.pt" \
    --last "$OUTDIR/beadformer_v35_${ARM}_last.pt" \
    2>&1 | tee "$OUTDIR/train_v35_${ARM}.log"
  echo "ARM $ARM exit=$?"
done

zip -j "$OUTDIR/v35_results.zip" "$OUTDIR"/*.pt "$OUTDIR"/*.log "$OUTDIR"/*.json 2>/dev/null || true
ls -lh "$OUTDIR"
echo "V35_DONE"
