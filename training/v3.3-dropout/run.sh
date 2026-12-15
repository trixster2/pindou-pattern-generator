#!/bin/bash
# v3.3 dropout 单独一轮：起点 v3.3.0-face，dropout 0.1->0.2，其余配方与 v3.3 原训练一致
# （merged3154 + replay0.35，无 kp_stem / 无 eye-contrast loss / 无 Q 标签，隔离变量）
set -x
set -o pipefail
cd "$(dirname "$0")"
FACE=${FACE:-../face.npz}; IMG=${IMG:-../images512}; REPLAY=${REPLAY:-../beadnet_v3.npz}
INIT=${INIT:-../beadformer_v3_face_best.pt}
ls -lh "$FACE" "$REPLAY" "$INIT" && ls "$IMG" | head -3 && ls "$IMG" | wc -l
python -u train_v3_dropout.py --face-npz "$FACE" --images "$IMG" --replay-data "$REPLAY" \
  --init "$INIT" --epochs 6 --batch 2 --lr 2e-5 --dropout 0.2 \
  --replay-ratio 0.35 \
  --out beadformer_v3_dropout_best.pt --last beadformer_v3_dropout_last.pt 2>&1 | tee train_dropout.log
echo "DROPOUT_DONE exit=$?"
zip -j v33_dropout_results.zip beadformer_v3_dropout_best.pt beadformer_v3_dropout_last.pt train_dropout.log || true
ls -lh *.pt *.log v33_dropout_results.zip 2>/dev/null
