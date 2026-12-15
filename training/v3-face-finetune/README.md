# V3 真人脸部微调最终包（Kaggle T4）

384 输入 + 真人 1600（面部 loss 加权 ×3）+ 旧域回放 35%，微调 BeadFormer V3。
`model_v2.py` / `palette.py` / `assets/` 与 384 版一致，权重结构不变。
默认即 T4 配置：batch2、lr5e-5（fg_head ×3）、fp16+GradScaler、SDPA
mem-efficient 开/flash 关/math 开、model.tr 梯度检查点、expandable_segments。

## 数据（已落盘，2026-12-14）

新真人 1200（face-data-v3）+ 旧人像 400（real-data-v3 portrait_*）合并 1600，
统一图目录 `images512/`（512² JPEG，1600 张）+ `face.npz`：

| 键 | 形状/说明 |
|---|---|
| `files` | (1600,) 相对文件名，配合 `--images images512` |
| `face_box` | (1600,4) float32 归一化 xyxy 主脸框；无脸全 0（249 张） |
| `split` | 0=train 1440 / 1=val 160，按 来源×有脸 分层 90/10（val: new120/old40） |
| `mode` | 全 1 满格（无 fg 掩码） |
| `q_x` | (1600,192,192,3) uint8 Q 版标签图；无 Q 者为原图 resize192 |
| `q_valid` | (1600,) uint8，1=真 Q 标签，0=q_x 为原图（--q-label 下 gt=原图恒等） |
| `cat`/`has_face`/`face_method` | 来源 new/old_portrait、检出标记、检出方法 |

检出率：新 1022/1200（85.2%）；旧 400 本次补检（Haar frontal/profile →
YuNet 兜底，同新数据流程）**329/400（82.2%）**：frontal_default157、
frontal_alt2 71、yunet85、profile16。检出的旧图同法生成 Q 图
（q_warp 头部放大+皮肤平滑），故合并 **has_face = q_valid = 1351/1600
（84.4%）**。无脸 249 张面部权重退化为 1、Q 模式下为恒等标签，仍参与训练。
样本按 9train:1val 交错排列，`--limit 16` 冒烟含 train15/val1。
构建脚本 `build_face_npz.py`（可复现合并过程）。

## 上传分卷（v3-face-upload/，每卷 40MiB）

`images512.zip`、`face.npz`、`beadnet_v3.npz`（旧域回放）、
`beadformer_v3_384_best.pt`（init 权重）各切 `.part00/.part01/...`，
另有 `SHA256SUMS`（整文件校验）、`MANIFEST.txt` 与本 README 副本。
Kaggle 上先拼回（分卷与脚本 zip 同数据集上传时）：

```bash
cd /kaggle/working
for f in images512.zip face.npz beadnet_v3.npz beadformer_v3_384_best.pt; do
  cat /kaggle/input/<数据集>/$f.part* > $f
done
sha256sum -c /kaggle/input/<数据集>/SHA256SUMS   # 在拼回目录执行
unzip -q images512.zip        # -> images512/ 1600 张
unzip -q /kaggle/input/<数据集>/v3-face-finetune.zip   # 脚本包(未分卷)
```

## Kaggle 开跑（两阶段建议）

每 epoch 样本 ≈ 1440 真人 + 776 回放（35%），batch2 约 1108 步/epoch。

**阶段一（先跑，保真人像）**：普通标签，epochs15：

```bash
cd /kaggle/working/v3-face-finetune
python -u train_v3_face.py \
  --face-npz /kaggle/working/face.npz \
  --images /kaggle/working/images512 \
  --replay-data /kaggle/working/beadnet_v3.npz \
  --init /kaggle/working/beadformer_v3_384_best.pt \
  --epochs 15 --batch 2 --lr 5e-5 --replay-ratio 0.35 \
  2>&1 | tee train_face.log
```

**阶段二（可选，Q 版风格）**：在阶段一 best 上 `--q-label` 短跑
（gt 换 Q 标签，产物自动改名 `beadformer_v3_face_q_best.pt`；
q_valid=0 的 249 张为恒等标签起锚定作用）。建议 epochs 6~8、lr 3e-5，
避免 Q 变形过强伤真人像；与阶段一产物同 val 对比后再定用哪个：

```bash
python -u train_v3_face.py --q-label \
  --face-npz /kaggle/working/face.npz \
  --images /kaggle/working/images512 \
  --replay-data /kaggle/working/beadnet_v3.npz \
  --init beadformer_v3_face_best.pt \
  --epochs 8 --batch 2 --lr 3e-5 --replay-ratio 0.35 \
  2>&1 | tee train_face_q.log
```

断点续训：`--resume beadformer_v3_face_last.pt`（去掉 `--init`，其余同上）。
Kaggle 镜像预装 torch；缺 PIL 时 `pip install pillow`。

## 里程碑日志（盯这些行）

`device cuda Tesla T4` → `SDPA flash=False mem_efficient=True math=True` →
`config batch=2 ... lr=5e-05 ... face_weight=3.0` →
`face region src=box:face_box has_face 84.4% cover ...` →
`q_valid 1351/1600 (84.4%)` → `face train 1440 val 160 | replay/epoch 776` →
`init weights ... missing=[]` → `ep0 faceVAL52 ΔE=... faceΔE=...`（零样本基线）→
`first micro ok ... face_frac=...` → `first step ok scaler=...` →
每 epoch `epN ... faceΔE...` + `cuda mem peak` + `VAL epN`（含 new/old 分组、
replayVAL32 哨兵）→ `done best score=`

异常：`has_face` 不是 84.4%（数据拼错/版本不对）；`WARNING no replay data`
（回放路径错）；scaler 持续下跌（fp16 溢出）；`skips` 增长（NaN 步）；
replayVAL32 ΔE 大幅恶化（遗忘，回放比例/lr 需调）。

## 训练设置（默认）

- 网格采样：29/32 20%、40–64 45%、78 20%、87/104 5%、非方形 10%
- 色卡档位采样（24…291）+ 随机缺色；CE 辅助头 0.3；面部权重
  w=1+2·face_frac（软占比），回放样本权重恒 1，Dice 不加权
- fg loss 权重 5、fg_head lr×3；cosine 衰减到 1e-6
- best 按 score=ΔE52+0.5·面部ΔE52+2(1−fgIoU52)（真人 val160）选；
  注意 mode=1 满格，fgIoU 反映的是"满格不漏"而非去背景能力

## 本地冒烟（真实数据，CPU，2026-12-14 已过）

`--limit 16 --epochs 1 --max-steps 1 --fixed-grid 52 --replay-eval-n 8`
（batch2/lr5e-5 默认，init=384 best，含回放；val 仅 1 张，数值只验通路）：

1. 普通：`has_face 93.8% cover 16.3%`，`q_valid 15/16`，
   `init ... missing=[] unexpected=[]`，
   `ep0 faceVAL52 ΔE=0.78 faceΔE=1.19 fgIoU=1.000 | replayVAL32 ΔE=1.56`，
   `first micro ok loss=0.966 ΔE=0.85 faceΔE=0.80 face_frac=0.052`，
   `first step ok`，ep1 VAL 正常，skips=0，last.pt 落盘，exit 0
   （1 步未超 ep0 基线，best 按设计不写）。
2. `--q-label`：`q-label gt from q_x`，`ep0 ΔE=11.18 faceΔE=11.58`
   （Q 标签差异如期显现），`first micro loss=6.587 ΔE=5.99 faceΔE=17.41`，
   1 步 skips=0，last_q.pt 落盘，exit 0。

注：CPU 冒烟不验证 T4 fp16/SDPA/显存；上 Kaggle 先看 `first step ok`
与首 epoch `cuda mem peak`（T4 16GB，batch2+检查点预期远低于上限）。

## moran 并入版（2026-12-14 晚，merged3154，替代 merged1600）

moran_dctnet_train_genshin 实为**非配对双域**（face_photo 777 真人 /
face_cartoon 777 原神卡通，同名非同一人，已抽样核对），不做硬配对教师。
并入方式：moran_cartoon 输入=卡通、q_x=卡通恒等（教大眼/五官清晰/Q版渲染）；
moran_photo 输入=真人、q_x=q_warp Q变形（锚定+Q方向）。总 3154 张
（new1200+old400+moran_photo777+moran_cartoon777），train2838/val316，
q_valid 2877/3154。构建：`build_moran_npz.py`（卡通关键点低阈值 YuNet
0.35/0.2 补检 + 194 张中心先验，见 stats.json）。

五官加权：face.npz 新增 `landmarks`(N,5,2) YuNet 五点 + `landmark_valid`
（2955/3154=93.7%）。训练 w=1+2·face_frac+5·feat_frac（眼/眉/嘴椭圆，
`--feat-weight` 默认 6，眼格总权重约 ×8）。评估新增眼部指标：
eyeΔE / eyeContrast（预测眼区 L 标准差/gt，<1 眼珠抹平）/ eyeDark
（gt 最小 L−预测最小 L，>0 眼珠不够黑）；best score 含
0.5·eyeΔE+2·max(0,1−eyeContrast)。

开跑命令同上，仅数据换 merged3154 的 face.npz+images512（分卷已更新）；
样本近翻倍，建议阶段一 epochs 10~12、阶段二 --q-label epochs 6。
