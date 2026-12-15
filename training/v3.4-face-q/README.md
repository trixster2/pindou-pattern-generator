# v3.4-face-q 训练包（用户 2026-12-15 一次性审批连跑）

起点 v3.3.0-face best.pt，目标眼珠可见。**不早停**（--patience 0 默认关），每 epoch 存 last、综合分最优存 best，best 兜底。

## 三阶段连跑（Kaggle T4，同一会话顺序执行，run_all.sh）
1. **v3.4 主训** 12 epoch：阶段A 2ep 只训 kp_stem（lr3e-4）→ 阶段B 10ep 全网（lr5e-5 cosine），
   q-prob 0.5 采样 Q 标签（现有 q_x 大头变形 + moran 卡通恒等；DCT 标签见下），
   眼区对比度 loss 权重2.0 warmup2ep，kp dropout0.1/jitter0.01，replay0.35，batch2 fp16。
2. **dropout 版** 从阶段1 best 继续 6 epoch：dropout0.2 + weight-decay0.05 + label-smoothing0.05，
   lr2e-5，warmup-epochs0。防过拟合对照，best 单独存 beadformer_v3_dropout_best.pt。
3. **RL/偏好版** 从阶段1 best 继续 4 epoch：train_v3_pref.py，lr1e-5，rl-weight0.5，
   眼区探索奖励。best 单独存 beadformer_v3_rl_best.pt。跑坏丢弃不影响阶段1。

每阶段日志 tee 到 train_*.log；里程碑报 ep1/阶段A结束/ep5/ep12 日志原文（含 eyeΔE/eyeContrast）。

## 数据复用（不用重传）
Kaggle 已有私有数据集：face.npz 7卷 / images512 4卷 / beadnet_v3 replay 7卷（v3-face-batch*）。
本轮只补传：本脚本包 zip + v3.3 best.pt 2卷（v3.4-upload/）。
合并后路径约定：/kaggle/working/{face.npz, images512/, beadnet_v3.npz, beadformer_v3_face_best.pt}
（images512.zip 解压后目录内含 3154 张图；若多一层目录，--images 指向含 jpg 的那层）。

## DCT Q 标签（可选增强，未生成）
build_dct_q_labels.py 需 DCT-Net 源码+TF 环境，本机无此环境未生成，不造假。
默认 q_x 已含大头 Q 变形 + moran 卡通大眼恒等。DCT 标签生成后 npz 多 q_dct_x 键，
训练脚本自动优先读它，命令不变。

## 冒烟（本机 CPU 已过）
- 零初始化：kpts=-1 与 v3.3 diff=0.0；kp_stem 384 参数；旧权重 missing 仅 kp_stem 两键。
- 主训 limit64/2epoch/max-steps2：阶段A/B 均跑通，ep0 ΔE0.70 eyeContrast1.03。
- RL limit32/1步：loss5.131 reward0.152，best 落盘。
- scaler inf 补丁沿用 v3.3 patched 版。

## 成功标准
真人20张 ≥14 张眼珠明确可见（一票否决）；eyeContrast≥1.15；成品ΔE≤5.85；
replayVAL32≤1.15；奶龙完整性不丢。评估大字切图给用户判读。
