#!/bin/bash
# Kaggle T4 连跑三阶段：v3.4主训 -> dropout版 -> RL版。不早停，best各自兜底。
set -x
cd "$(dirname "$0")"
FACE=${FACE:-../face.npz}; IMG=${IMG:-../images512}; REPLAY=${REPLAY:-../beadnet_v3.npz}
INIT=${INIT:-../beadformer_v3_face_best.pt}
python -u train_v3_face_q.py --face-npz "$FACE" --images "$IMG" --replay-data "$REPLAY" \
  --init "$INIT" --epochs 12 --warmup-epochs 2 --batch 2 --lr 5e-5 --q-prob 0.5 \
  --eye-contrast-weight 0.5 --replay-ratio 0.35 --patience 0 \
  --out beadformer_v3_face_q_best.pt --last beadformer_v3_face_q_last.pt 2>&1 | tee train_v34.log
echo "STAGE1_DONE exit=$?"
python -u train_v3_face_q.py --face-npz "$FACE" --images "$IMG" --replay-data "$REPLAY" \
  --init beadformer_v3_face_q_best.pt --epochs 6 --warmup-epochs 0 --batch 2 --lr 2e-5 \
  --q-prob 0.5 --eye-contrast-weight 0.5 --dropout 0.2 --weight-decay 0.05 --label-smoothing 0.05 --patience 0 \
  --out beadformer_v3_dropout_best.pt --last beadformer_v3_dropout_last.pt 2>&1 | tee train_dropout.log
echo "STAGE2_DROPOUT_DONE exit=$?"
python -u train_v3_pref.py --face-npz "$FACE" --images "$IMG" --replay-data "$REPLAY" \
  --init beadformer_v3_face_q_best.pt --epochs 4 --batch 2 --lr 1e-5 \
  --out beadformer_v3_rl_best.pt --last beadformer_v3_rl_last.pt 2>&1 | tee train_rl.log
echo "STAGE3_RL_DONE exit=$?"
zip -j v34_results.zip beadformer_v3_face_q_best.pt beadformer_v3_dropout_best.pt \
  beadformer_v3_rl_best.pt train_v34.log train_dropout.log train_rl.log || true
ls -lh *.pt *.log v34_results.zip
