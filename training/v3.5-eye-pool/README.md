# BeadFormer V3.5 — 去均值监督（detail-preserving target pooling）

针对 v3.3/v3.4 的遗留短板「眼珠糊成灰斑」：**只改每格的监督目标构造，不改网络、不改 loss、不改选豆**。
v3.3 用 `adaptive_avg_pool2d(RGB) -> Lab` 生成 gt，1–2 像素的眼珠被周围皮肤平均掉，模型被奖励去拟合灰均值；
v3.5 把「384 图 → 网格 Lab 目标」这一步换成可选的保细节池化，其余配方（384 输入、batch 2、fp16+GradScaler、
mem-efficient SDPA、`model.tr` 梯度检查点、replay 0.35、五官权重、best score）与 v3.3 完全一致，保证单变量可比。

## 四个实验臂（`--target-pool`）

| 臂 | 目标构造 | 说明 |
|---|---|---|
| `area` | 整格面积平均（原 v3.3 行为） | 基线；ep0 == v3.3，用于校验管线逐位一致 |
| `center` | 每格中心双线性采样 | 全局锐化对照（A1） |
| `eye_center` | 眼区椭圆内取中心采样，其余 area | 只对眼睛去均值 |
| `eye_softmin` | 眼区椭圆内 L* 用 smooth-min 保留暗部（`-1/β·log(mean(exp(-βL)))`），a/b* 仍 area | **主线推荐（A2）**；β=0.15、strength=0.6、cap=20 |

眼区椭圆与 v3.3 的五官加权同源（YuNet 五点，眼距 d 为尺，rx=0.30d、ry=0.17d，软边 1−r²）。
`landmarks` 无效/缺失时自动退化为 area（不会崩）。验证/评估**始终按 area 口径**计算，所有数字与 v3.3 直接可比。

## 文件清单

| 文件 | 作用 |
|---|---|
| `pooling.py` | 目标池化核心：`area / center / eye_center / eye_softmin`，输入 0..255 RGB，返回 Lab |
| `train_v35_eye_pool.py` | 全新训练脚本（由 `train_v3_face.py` 派生，接入 `--target-pool`） |
| `data_preflight.py` | 上 T4 前预检：色卡资产 / face.npz 键与关键点可用率 / 图片 / 回放 / init 权重 / 池化非空转 |
| `audit_p0.py` | P0 上限审计：52/78/104 格眼区格数、area vs softmin GT 对比度、v3.3 预测、选豆后、人脸裁切52 |
| `run_all.sh` | 预检 + 三臂顺序训练 + 打包结果（T4 一键） |
| `run_smoke.sh` | CPU 冒烟（合成 fixture） |
| `model_v2.py` `palette.py` `beadcore.py` `assets/` | 与 v3.3 相同的模型/色卡/选豆引擎与资产（`palette_lab.npy`、`sets.npz`） |
| `smoke_data/` | 12 张合成脸 + 16 块合成回放 + `face.npz`/`replay.npz`，**只用于冒烟，禁止用于指标** |
| `make_smoke_data.py` | 生成 `smoke_data/` 的脚本（可复现） |

## 数据（与 v3.3 同一份，已在 Kaggle 私有数据集）

训练需要 4 个文件（与 `training/v3-face-finetune/README.md` 的 merged3154 上传分卷一致，每卷 40MiB）：

- `face.npz`：merged3154（new1200 + old400 + moran_photo777 + moran_cartoon777，train 2838 / val 316），
  键：`files / face_box / split / mode / landmarks(N,5,2) / landmark_valid / cat` 等
- `images512/`：3154 张 512² JPEG（由 `images512.zip` 解出）
- `beadnet_v3.npz`：旧域回放（x 192 / fg / split / dom / mode）
- `beadformer_v3_face_best.pt`：v3.3.0-face 生产权重（init）

> 本分支**不打包** 300MB+ 的数据本体（仓库策略同 INDEX.md：大 npz/图片走 Kaggle 私有数据集）。
> 本分支已打包的数据 = `smoke_data/`（可跑通全链路）+ `assets/`（色卡与档位）。

Kaggle 拼回（与 v3.3 相同）：

```bash
cd /kaggle/working
for f in images512.zip face.npz beadnet_v3.npz beadformer_v3_face_best.pt; do
  cat /kaggle/input/<数据集>/$f.part* > $f
done
sha256sum -c /kaggle/input/<数据集>/SHA256SUMS
unzip -q images512.zip
unzip -q /kaggle/input/<数据集>/v3.5-eye-pool.zip   # 本目录
```

## 上 T4：推荐顺序

### 0) 预检（1 分钟）

```bash
cd /kaggle/working/v3.5-eye-pool
python -u data_preflight.py \
  --face-npz /kaggle/working/face.npz --images /kaggle/working/images512 \
  --replay-data /kaggle/working/beadnet_v3.npz \
  --init /kaggle/working/beadformer_v3_face_best.pt \
  --target-pool eye_softmin --out preflight_v35.json
```

必须看到 `PREFLIGHT PASS`，重点核对：`landmarks valid ~93.7%`、`usable ~93.7%`、`init loads cleanly`、
`eye_softmin differs from area`、`PREFLIGHT PASS`。任何 `[FAIL]` 先修数据/路径再开训。

### 1) P0 审计（约 20–30 分钟，先跑再决定训不训）

```bash
python -u audit_p0.py \
  --init /kaggle/working/beadformer_v3_face_best.pt \
  --real-dir /kaggle/working/real-eval-images \
  --face-npz /kaggle/working/face.npz --face-images /kaggle/working/images512 \
  --yunet /kaggle/working/face_detection_yunet_2023mar.onnx \
  --out audit_p0.json
```

看结尾 `VERDICT HINTS`：

- `GTsoft > GTarea` 明显（≥10%）→ 去均值监督有可学信号，跑 P1（本包三臂）
- `78/104 预测对比度 > 52` → 分辨率路线，产品侧推荐更高格数
- `crop52 > 全图52` → 人脸裁切 / 人脸专项模型（P2）
- `GTarea 本身无眼珠` → 52 格画布物理上限，别再只训 52
- `原始 Lab 有、选豆后没了` → 先修选豆/限色预算

### 2) 三臂消融（T4 单卡，每臂 6–8 epoch）

```bash
cd /kaggle/working/v3.5-eye-pool
bash run_all.sh 2>&1 | tee run_all.log
```

等价单臂命令（便于并行拆 Kaggle 会话；`ARMS` 可只给一个）：

```bash
python -u train_v35_eye_pool.py \
  --face-npz /kaggle/working/face.npz --images /kaggle/working/images512 \
  --replay-data /kaggle/working/beadnet_v3.npz \
  --init /kaggle/working/beadformer_v3_face_best.pt \
  --epochs 8 --batch 2 --lr 2e-5 --replay-ratio 0.35 \
  --target-pool eye_softmin \
  --softmin-beta 0.15 --softmin-strength 0.6 --softmin-cap 20.0 \
  --save-epoch-weights \
  --out results_v35/beadformer_v35_eye_softmin_best.pt \
  --last results_v35/beadformer_v35_eye_softmin_last.pt \
  2>&1 | tee results_v35/train_v35_eye_softmin.log
```

- `--init` 默认拒绝随机开跑（只有本地冒烟才加 `--allow-random-init`）。
- 断点续训：`--resume <last.pt>`（去掉 `--init`，其余同臂参数不变）。
- 不要叠加关键点/对比度 loss/RL（v3.4 已证伪）；一次只动 `--target-pool` 一个变量。
- 冒烟：`bash run_smoke.sh`（CPU 数分钟；合成数据，数值无意义）。

## 盯这些日志行

`device cuda Tesla T4` → `SDPA flash=False mem_efficient=True math=True` →
`config ... target_pool=eye_softmin beta=0.15 strength=0.6 cap=20.0` →
`face npz ... keys=[...]` → `face region src=box:face_box has_face 100.0%` →
`landmarks valid 2955/3154 (93.7%)` → `face train 2838 val 316 | replay/epoch ...` →
`init weights ... missing=[] unexpected=[]` → `ep0 faceVAL52 ΔE=... eyeContrast=...`（零样本基线）→
`first micro ok grid=... loss=... ΔE=... faceΔE=...` → `first step ok scaler=...` →
每 epoch `epN ... faceΔE ...` + `cuda mem peak` + `VAL epN`（52/78 两档 + `eyeΔE/eyeContrast/eyeDark` + 分组 + replayVAL32）→
`new best score=...` → `done best score=...`

异常对照：

| 现象 | 含义 / 处理 |
|---|---|
| `WARNING npz 无 landmarks` / `usable` 很低 | 用错数据（拿成 1600 版 face.npz）或关键点坐标坏 → 换 merged3154 |
| `init 权重键不匹配` | `--init` 不是 v3.3.0-face `best.pt` 或文件损坏 |
| `skips` 持续增长 / scaler 掉到 1 | fp16 溢出；本脚本已 `init_scale=64` + inf 时显式回退，仍持续则降 lr |
| `replayVAL32 ΔE` 明显变差 | 旧域遗忘：回放比例/lr 需回调 |
| `eyeContrast` 长期 < 1.0 | 眼珠仍被抹平：看 P0 结论，不要继续盲加 loss |

## 产物与选型

- `beadformer_v35_<arm>_best.pt`：按 score（`ΔE52 + 0.5·faceΔE52 + 0.5·eyeΔE52 + 2·max(0, 1.15−eyeContrast) + 0.1·max(0, eyeDark) + 2·(1−fgIoU52)`）选出的 best；含 `target_pool` 等元信息。
- `beadformer_v35_<arm>_last.pt`：可续训（含 opt/scaler/epoch）。
- `epochs_v35_<arm>/epN.pt`：每 epoch 纯模型权重（`--save-epoch-weights`），便于人工挑候选。
- 所有 arm 的 val 指标均按 **area 目标**评估，可与 v3.3 日志直接对比。

**上线门槛（任一臂达标才考虑替换 v3.3）**：

1. 20 张真人评测最终选豆图「眼珠可见数」由 10/20 提升到 **≥ 14/20**
2. `eyeContrast ≥ 1.15`，`eyeDark` 下降（眼珠更黑）
3. 43 张自动抠图成品 ΔE **≤ 5.85**（不劣于 v3.3 的 5.69 量级）
4. replay 旧域 ΔE 退化 ≤ 1.15×，非人脸/奶龙无退化
5. 孤立豆仍为 0

## 本地冒烟（合成 fixture，不替代 T4 验证）

```bash
python data_preflight.py --face-npz smoke_data/face.npz --images smoke_data/images512 \
  --replay-data smoke_data/replay.npz --target-pool eye_softmin
python train_v35_eye_pool.py --allow-random-init --no-grad-ckpt \
  --face-npz smoke_data/face.npz --images smoke_data/images512 \
  --replay-data smoke_data/replay.npz --target-pool eye_softmin \
  --epochs 1 --batch 2 --limit 12 --max-steps 1 --fixed-grid 52 \
  --replay-eval-n 2 --eval-batch 2
```

冒烟只验证链路（能出 `first micro ok` / `first step ok` / `VAL` / `done`），不验证 T4 fp16/SDPA/显存与画质。
