# v3.3 dropout 微调包（单独一轮，看有没有改善）

起点 **v3.3.0-face** best.pt（SHA256 e5e32f44…），只改一件事：
Transformer dropout **0.1 → 0.2**。其余与 v3.3 原训练配方一致，
隔离变量，避免重蹈 v3.4 多件套混在一起、说不清谁的功劳/锅。

## 与 v3.4 dropout 阶段的区别
- 起点直接 v3.3（不是 v3.4 主训的 best 拷贝）
- 无 kp_stem、无 eye-contrast loss、无 Q 标签采样
  ——v3.4 每 epoch skips=390 的确定性溢出正是这批新增件引入的；
  v3.3 原训练全程 skips 仅 11→19，steps 2182/2183。
- 不叠 weight-decay 0.05 / label-smoothing 0.05（保持原 0.01 / 0）

## scaler 溢出修复
- GradScaler `init_scale=64, growth_interval=2000`
  （默认 65536，v3.3 日志里最终稳定在 32–64；从 64 起步省掉开头一串 inf-skip）
- inf-skip 时强制 backoff：手动 `unscale_()` 后 `update()` 不会自动降 scale，
  显式 `update(new_scale=max(scale*0.5, 1.0))`
- grad clip 1.0 保留（原有）
- `--init` 文件不存在直接报错退出，拒绝随机权重开跑（上次 dropout 阶段的坑）

## 训练设置（run.sh，Kaggle T4）
- 数据：merged3154（face.npz + images512/，train2838/val316）+ replay beadnet_v3.npz 0.35
- 6 epoch，batch2，lr 2e-5 cosine→1e-6，fp16 + mem-efficient SDPA + 梯度检查点，384 输入
- 不早停；ep0 先评估 v3.3 基线，best 只有打赢基线才落盘
  （best 未落盘 = 没改善，init 即最优，如实报告）
- 预计时长：v3.3 原训练约 355s/epoch → 6 epoch 约 36 分钟 + 评估（估算，以 ep1 实测为准）

## 数据复用（不用重传）
Kaggle 已有私有数据集：face.npz / images512 / beadnet_v3 replay（v3-face-batch*）。
本轮只补传：本包 zip + v3.3 best.pt 2 卷（v3.3-dropout-upload/）。
路径约定：/kaggle/working/{face.npz, images512/, beadnet_v3.npz, beadformer_v3_face_best.pt}
合并权重：cat beadformer_v3_face_best.pt.part00 beadformer_v3_face_best.pt.part01 > beadformer_v3_face_best.pt
拼回 SHA256 应为 e5e32f4465fbfa15bdb4fc32d2a67517062602a182009f06ea8c32fd23a08665

## 开跑与里程碑
bash run.sh
- ep0 基线应复现 v3.3：faceVAL52 ΔE≈0.74 eyeΔE≈1.23 eyeContrast≈1.05 replayVAL32≈1.00
- ep1 门槛：steps≈2183、skips 个位数~十几（若 skips≥50 立刻停报，不要带病连跑）
- 每 epoch 报 VAL 日志原文；完成下载 v33_dropout_results.zip

## 成功标准（与 v3.3 对比）
真人20 成品 ΔE < 5.337 且眼珠可见 >10/20，或 eyeContrast 明显 >1.05；
奶龙完整性不丢、replayVAL32 不退化。评估大字切图，视觉+ΔE 双口径。
实验权重不上线，登记版本后再议。
