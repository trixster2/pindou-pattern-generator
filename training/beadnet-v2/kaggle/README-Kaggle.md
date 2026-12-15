# BeadNet V2 在 Kaggle 免费 GPU 上运行说明

## 准备账号

1. 打开 https://www.kaggle.com 注册/登录（可用 Google 账号）。
2. **手机号验证**：Kaggle 免费 GPU 需要先验证手机号。头像菜单 → Settings → Phone Verification，按提示填手机号收验证码。没验证的话 Accelerator 里选不了 GPU。
3. 免费额度：每周约 30 小时 GPU，单次 session 最长 12 小时。本 notebook 默认 100 epochs 小数据 S0 验证，并内置 10 小时时间预算保护和断点续训，跑不完下次接着跑。

## 导入 notebook

1. Kaggle 首页左上角 **Create → New Notebook**，或进入 https://www.kaggle.com/code 点 New Notebook。
2. 菜单 **File → Import Notebook**，上传 `beadnet_v2_kaggle.ipynb`。
3. 右侧 **Settings** 面板：
   - **Accelerator**：选 **GPU T4 x2**（没有就选 P100；本代码只用单卡，T4 x2 也只用一张）。
   - **Internet**：选 **On**（要下载 ToonOut、Twemoji、MARD 色板和预训练权重；不开会直接报错）。

## 运行

1. 点顶部 **Run All**（或逐个 cell 运行，方便看每步输出）。
2. 依次会：装 timm → 下载 MARD 221 色板 → 下载 ToonOut（约 597 对图+mask）与 Twemoji（默认取 1500 张）→ 生成教师标签与多条件采样 → 训练。
3. 每轮打印：`loss / acc / dE~（ΔE 近似）/ fgIoU / colors（平均色数）/ max24 acc（硬限 24 色后）`。
4. 想后台跑：点右上角 **Save Version → Save & Run All (Commit)**，关掉网页也会继续跑，跑完在版本页下载结果。注意 Commit 模式同样受 12 小时上限约束。

## 下载结果

运行产物在 `/kaggle/working/`：

- `beadnet_v2_best.pt` — 验证 acc 最高的权重（含色号表）
- `beadnet_v2_last.pt` — 最后一轮完整状态（续训用）
- `history.json` — 每轮指标

交互模式下：右侧 Output 面板或 File 菜单里下载。Commit 模式下：在版本页的 Output 区下载。

## 断点续训

- 同一个 session 里中断后重新 Run All：自动从 `/kaggle/working/beadnet_v2_last.pt` 续训。
- 跨 session 续训：把 `beadnet_v2_last.pt` 上传成 Kaggle Dataset 挂到 notebook 上（右侧 Add Input），代码会自动在 `/kaggle/input/` 下找到并续训。注意总 epochs 以配置 cell 的 `EPOCHS` 为准，续训前可把它改大。

## 可调参数（notebook 第一个 cell）

| 参数 | 默认 | 说明 |
|---|---:|---|
| `EPOCHS` | 100 | S0 验证轮数 |
| `BATCH` | 16 | 显存不够改 8 |
| `TWEMOJI_CAP` | 1500 | Twemoji 取样数，调大更慢但数据更多 |
| `CONDS_PER_TOONOUT` | 4 | 每张图多条件采样数 |
| `GRID_SIZES` | 29/32/50/52/58/64 | 训练网格尺寸池 |
| `TIERS` | 24/48/72/96/120/221 | MARD 档位子集池 |

## 注意事项

- **Internet 必须开**，否则数据和预训练权重都下不来。
- GPU 额度每周刷新，跑大实验前先用默认配置确认管线通，再调大 `TWEMOJI_CAP` / `EPOCHS`。
- ToonOut 的图片/mask 配对靠文件名启发式匹配，notebook 会打印配对数量；如果 with mask 数量异常低，把打印结果发回来再调整。
- ΔE 指标是 CIE76 Lab 距离近似，不是 CIEDE2000，和 BeadFormer 文档里的 ΔE 口径略有差别，对比时注意。
- 数据授权：ToonOut 与 Twemoji 图形为 CC-BY 4.0，MARD 色板数据来自 beadcolors（MIT）。发布模型或数据时保留署名。
- 对照基线：BeadFormer-S acc 0.452 / ΔE 9.69 / fgIoU 0.926；传统算法 ΔE 6.03。S0 先验证管线，扩数据在 S1。
