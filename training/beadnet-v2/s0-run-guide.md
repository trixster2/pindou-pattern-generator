# BeadNet V2 S0 开跑指南（魔搭 ModelScope，已开通）

魔搭免费 GPU 已开通：额度 36 小时，8 核 / 32GB 内存，显存页面表格写 24G、
提示写 32G（启动后以 `nvidia-smi` 为准），单次最长运行 4 小时，镜像自带
PyTorch（ubuntu22.04-cuda13.0.3-py312-torch2.13.0）。S0 估算 20–45 分钟
（未实测），一次跑完绰绰有余；万一中断，每轮都存了断点状态可续训。

## 开跑前已验过的（2026-12-13 晚，脚本全面核对后）

- 数据集 8496 条与 `train.py` 字段对齐：`cond` 10 维、6 种网格
  （29/32/50/52/58/64）、6 套色板（MARD 221 + 24/48/72/96/120 近似档）、
  色板向量 Lab3+RGB3+attrs4=10 维与 `PaletteEncoder(in_dim=10)` 对上；
  目标形状、色号范围、禁用色未被使用、图片存在，零错误。
- `train.py` 按数据集 `split` 字段分集（train 7652 / val 844，
  按 source_id 划分、翻转不跨集，代码里有泄漏断言）。
- 每轮步数（batch=32，train 子集实算）：课程前期（29/32 格）76 步，
  中期（+50/52）148 步，后期全网格 222 步；val 评估保留全部 844 条
  （含不足 32 的尾批）。
- 本地无 GPU、未真跑过 GPU 前向/反向；首次上 GPU 仍可能暴露运行时问题，
  把完整日志发回来即可。常见开关：`--no-compile`（compile 报错时）、
  `--num-workers 0`（worker/共享内存报错时）。

## 准备文件（两个已交付的包）

- `beadnet-v2.zip` → 解压出 `beadnet-v2/code/`（model.py、train.py）
- `beadnet-v2-dataset.zip`（61MB）→ 解压出 `dataset/`（samples.jsonl、palettes.json、images/）

把两个包上传到魔搭 Notebook 的工作目录并解压到同一层，结构为
`beadnet-v2/code/` 与 `dataset/` 并排。checkpoint 放在 `--out` 目录，
会话结束前记得下载回来（免费实例单次最长 4 小时，别把产物只留在实例里）。

## 命令（魔搭 Notebook 的终端里）

```bash
# 1) 依赖：魔搭镜像已预装 torch，不要重装；只补 timm
pip install timm pillow numpy

# 2) 权重下载走国内镜像（ConvNeXt-Tiny 预训练权重首次运行自动下载）
export HF_ENDPOINT=https://hf-mirror.com

# 3) 开跑（默认即 S0：d=256、解码器4层、192px、冻结骨干+特征缓存、60轮、早停）
cd beadnet-v2/code
python train.py --data ../../dataset --out ../../ckpt --num-workers 2
```

说明：

- `--num-workers 2` 是特意调小的：特征缓存约 1GB 量级，worker 太多容易把
  共享内存撑爆，2 个足够，数据已驻留内存。
- 正常日志顺序：`device: cuda` → `samples train 7652 val 844` →
  `params(M): …` → `feature cache: 2998 images, … MB` → 每轮
  `epoch N loss …`，偶数轮带 `val acc … dE~…`（dE 为真实 CIE76 尺度，
  可与 BeadFormer-S 的 9.69 对照；acc 对照 0.452）。
- 中断续训：重跑同一条命令即可，默认 `--resume auto` 会从
  `ckpt/beadnet_v2_state.pt` 恢复模型/优化器/调度器/EMA 继续；
  想从头跑加 `--resume none`（并换一个 `--out` 目录）。
- 产物在 `ckpt/`：`beadnet_v2_best.pt`（val dE 最好的 EMA 权重）、
  `beadnet_v2_last.pt`（最后一轮权重）、`beadnet_v2_state.pt`（断点状态）。
  跑完把 best/last 和完整日志下载回来发我，判读 S0 是否过关。

## 备注

- Kaggle notebook（`beadnet-v2/kaggle/`）是备用路线，自带数据下载与软标签
  损失，但 cond 定义与本数据集路线不同，两条路线的 checkpoint 不互通。
- AutoDL / AMD 同样能跑同一条命令（AMD 用预装 ROCm torch，别重装），
  魔搭额度够用时优先魔搭。
