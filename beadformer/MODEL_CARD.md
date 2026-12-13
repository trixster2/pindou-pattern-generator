# BeadFormer v3 · 模型卡

> 全自研、本地训练、无任何预训练权重。输出"每格连续颜色 + 前景"，色号由结构化色卡确定性选出。

---

## 1. 基本信息

| 项 | 值 |
|---|---|
| 权重 | `beadformer/weights/beadformer_v3.pt`（14.9 MB，纯 state_dict） |
| 参数量 | 3,718,183（3.72 M） |
| 架构 | CNN stem + 4 层 Transformer 编码器（d=192，6 头，FFN 768） |
| 输入 | RGB 192×192（居中裁方，/255） |
| 输出 | `lab [3,G,G]`（L=100·sigmoid，a/b=128·tanh）+ `fg [G,G]` |
| 网格 | **29 / 32**（58 未训练） |
| 训练 | 60 epoch，batch 32，AdamW 3e-4，cosine，RTX 4060 Laptop 8GB，约 1.8 小时 |
| 许可 | 代码 MIT；权重随本项目发布，训练数据许可见 `docs/DATASET.md` |

## 2. 训练数据

五域共 **10,848 条**（`beadnet/data/beadnet_v3.npz`，用 `build_dataset_v3.py` 重建）：

| 域 | 条数 | 掩码来源 | 许可 |
|---|---|---|---|
| ANIME（anime-segmentation-rgba） | 2216 | 原始 alpha | CC0 |
| TOONOUT | 2200 | 自带人审 gt | CC-BY-4.0 |
| EMOJI（OpenMoji 精选） | 4208 | 自带 alpha | CC-BY-SA |
| COMPOSITE（emoji×照片背景） | 2104 | 贴图 alpha | 同上 |
| PHOTO | 120 | 满格（不猜掩码） | 自有 |

划分 train 8719 / val 1008 / test 1121；**按主体分组**，翻转副本同组，防跨集泄漏。
`mode`（去背景 / 满格）是**显式标签**，不从前景反推。

## 3. 指标

### 3.1 验证集（1008 条，模型层）

| 域 | ΔE(CIEDE2000) | fgIoU |
|---|---|---|
| anime | 0.99 | 0.937 |
| toonout | 1.28 | 0.923 |
| emoji | 0.48 | 0.962 |
| composite | 0.99 | 0.925 |
| photo | 0.64 | 1.000 |
| **ALL** | **0.83** | **0.943** |

### 3.2 测试集（选豆 + 物理修复之后）

budget = 24 色：

| 域 | 模型 ΔE | 真值 ΔE（用完美取色） | 实用色数 | 孤立豆 |
|---|---|---|---|---|
| anime | 5.10 | 5.10 | 22.5 | 0 |
| composite | 5.73 | 5.73 | 14.6 | 0 |
| emoji | 5.19 | 5.19 | 15.2 | 0 |
| photo | 4.71 | 4.72 | 13.6 | 0 |
| toonout | 5.10 | 5.11 | 23.7 | 0 |
| **ALL** | **5.25** | **5.25** | — | **0** |

**关键结论：模型 ΔE == 真值 ΔE。** 模型取色已精确到"量化到 24 色后与完美取色无差别"，
余下误差完全是 24 色的量化下限。

### 3.3 预算扫描（100 张测试图）

| K | 12 | 24 | 48 | 96 | 291 |
|---|---|---|---|---|---|
| 模型 ΔE | 5.83 | 5.62 | 5.58 | 5.58 | 5.58 |
| 真值 ΔE | 5.85 | 5.64 | 5.60 | 5.60 | 5.60 |

48 色之后加色零收益。残差来自**空间分辨率**（每格 6×6 像素的平均混色），不是色数。

## 4. 怎么用

```python
import torch, sys
sys.path.insert(0, 'beadnet')          # 需要 model_v2.py / palette.py / beadcore.py
from model_v2 import BeadFormerV2
import palette as pal

model = BeadFormerV2(pal.LAB).eval()
model.load_state_dict(torch.load('beadformer/weights/beadformer_v3.pt', map_location='cpu'))

x = torch.rand(1, 3, 192, 192)                       # 归一化后的参考图
avail = torch.ones(1, 291, dtype=torch.bool)         # 色卡可用掩码
lab, fg, logits = model(x, avail, 32, torch.zeros(1), torch.zeros(1))
# lab: [1,3,32,32]  fg: [1,32,32]  logits: [1,291,32,32]（辅助头，不要用它出色号）
```

色号必须走确定性流程（`beadnet/beadcore.py`）：

```python
import beadcore as bc
gen = bc.LabelGenV2(pal.LAB, avail.numpy()[0], budget_colors=24, smooth=False)
out = gen.run(lab[0].permute(1,2,0).numpy(), fg[0].numpy() > 0)
# out['idx'] 色号矩阵（-1=空）；out['record'] 含 ΔE / 色数 / 约束审计
```

或直接用接入层：`curl -X POST /api/beadformer/pattern`（见 `beadformer_api.py`）。

## 5. 训练配置

```
loss = ΔE00(pred_lab, gt_lab)[fg] + 3.0 × BCE(fg) + 0.3 × CE(291 辅助头)
优化器 AdamW(lr 3e-4, wd 0.01)，cosine 到 1e-6，梯度裁剪 1.0
bf16 autocast 前向；损失在 fp32 计算
每 batch 随机：网格 {29,32}（58 概率 0）、色卡档位 24…291、随机排除 0-5 色
```

**数值安全**：CIEDE2000 有 5 处 `sqrt`、1 处 `atan2`，参数为 0 时导数发散。
模型初始 `tanh(0)=0` 会让全图 a=b=0，直接触发 NaN。已用"归一化色度向量 + 灰格硬置 (1,0) + 各处 eps"修掉，
并有用 Sharma 标准向量校验的回归测试（`beadnet/test_v2_fixes.py`）。

## 6. 已知局限

1. **不支持 58 格**（2×2 标准板）。58 单步成本是 32 格的 2.9 倍，本轮砍掉，需单独短训。
2. **照片域样本薄**（120 条）。`fgIoU 1.000` 是满格模式不抠图，不代表真实照片抠图能力。
3. **割点偏高**（toonout 10.6/张）：细发丝、细肢体的固有结构，已加豆加固但未消除。
4. **不要开 despeckle/removeStray**：实测 ΔE 从 6.91 涨到 11.28（46 格被改），观感换保真，需用户自选。
5. **位置编码占 39.1% 参数**（87×87 存在，只用得到 29/32）。裁到 58×58 可省 21.7%，是下一步最划算的优化。

## 7. 复现

```powershell
$py = 'D:\GPT-SoVITS\GPT-SoVITS-v2pro-20250604\runtime\python.exe'
cd beadnet
& $py test_v2_fixes.py; & $py test_p0_round2.py; & $py test_p0_round3.py   # 12 项回归
& $py build_dataset_v3.py                                                  # 建集
& $py train_v3.py --epochs 60 --batch 32 --p58 0                           # 训练
& $py eval_final.py --ckpt beadformer_v3.pt --split 2 --budget 24          # 成品指标
```
