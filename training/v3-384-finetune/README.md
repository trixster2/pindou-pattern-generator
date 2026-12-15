# V3 384 输入微调包（魔搭开跑）

384 输入 + 真实 2000 张 + 旧域回放，微调 BeadFormer V3。
依据：384 零样本实测 78 格 ΔE 2.88→1.53，fgIoU 微降 0.01，微调修 fg 头+校准。
stem 全卷积直接喂 384（特征 48→96），不加层、不改权重结构。

## 文件传输清单（分开传，npz 太大不进 zip）

| 文件 | 大小 | 说明 |
|---|---|---|
| `v3-384-finetune.zip` | ~70KB | 本包：脚本+assets+real_files.json |
| `beadnet_real_v3.npz` | 209MB | 真实数据标签（fg512/split/mode/cat），单独传 |
| `images512/` | 135MB | 真实图 512 中心裁，单独传（可先 zip 再传） |
| `beadformer_v3_arbitrary_last.pt` | 43MB | 初始化权重（最新任意尺寸微调版） |
| `beadnet_v3.npz`（旧域回放） | ~1.2GB | **魔搭实例上已有** `arbitrary/data/beadnet_v3.npz`，不用传；不在了脚本自动跳过回放并警告 |

本机源路径：
- npz：`~/workspace/beadformer-weights/real-data-v3/beadnet_real_v3.npz`
- images512：`~/workspace/beadformer-weights/real-data-v3/images512/`
- 权重：`~/workspace/beadformer-weights/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt`

## 魔搭开跑命令

```bash
# 解压后目录结构（/mnt/workspace 下）：
#   v3-384-finetune/{train_v3_384.py,model_v2.py,palette.py,assets/,real_files.json}
#   beadnet_real_v3.npz  images512/  beadformer_v3_arbitrary_last.pt
cd /mnt/workspace/v3-384-finetune
nohup python -u train_v3_384.py \
  --real-npz ../beadnet_real_v3.npz \
  --images512 ../images512 \
  --replay-data ../arbitrary/data/beadnet_v3.npz \
  --init ../beadformer_v3_arbitrary_last.pt \
  --epochs 15 --batch 8 --lr 1e-4 \
  > train384.log 2>&1 &
tail -f train384.log
```

不用重装 torch（镜像预装）；缺 PIL 时 `pip install pillow`。

## 训练设置

- 真实图从 images512 resize 384（真细节，不用 192 放大），gt Lab 由 384 图实时算，fg 用 fg512 下采样
- 旧域回放：每 epoch 混入约 35% 旧域样本（192 放大 384，只防遗忘动漫/emoji）
- fg 重点：loss_fg = BCE+Dice，权重 5（原 3）；fg_head lr ×3
- 网格采样：29/32 20%、40–64 45%、78 20%、87/104 5%、非方形 10%
- 评估每 epoch：真实 val200 @52/@78（分六类）+ 旧域 val200 @32 防遗忘哨兵
- best 按 score = ΔE52 + 2×(1−fgIoU52) 选；产物 `beadformer_v3_384_best.pt` / `_last.pt`
- 断点续训：加 `--resume beadformer_v3_384_last.pt`（去掉 --init）
- 预估：每 epoch 约 2770 样本 / batch8 ≈ 347 步，15 epoch ≈ 5200 步，A10 约 30–70 分钟（未实测，单次 4 小时额度内）

## 里程碑日志（盯这些行）

`device cuda` → `real data 2000 imgs @384` → `init weights ... missing=[]` →
`ep0 realVAL52 ΔE=...`（零样本基线）→ `first step ok` → 每 epoch `epN ... loss` + `VAL epN` → `done best score=`

## 本地冒烟（已过，CPU）

limit64/batch2/1步：init 权重 strict 对齐 missing=[]，ep0 VAL52 ΔE1.64，
first step loss6.822 ΔE1.55 fg1.030，前向反向+checkpoint 落盘正常。
注：本地 6GB 内存 eval 需 --eval-batch 2；魔搭 32GB 用默认 8 无碍。
