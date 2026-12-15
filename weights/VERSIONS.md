# BeadFormer 权重版本登记表

> 登记日期：2026-12-14。日期均为 Asia/Shanghai (CST)。hash 为 SHA256。
> 状态定义：**生产** = 当前线上/生成器使用；**实验** = 已训完未上线；**基线** = 历史对照保留；**第三方** = 外部模型非自训。
> 归档目录 `versions/<版本>/` 内为指向原文件的软链接，原文件不移动、不删除。

## 版本总览

| 版本 | 日期 | 来源 | 训练数据 | 关键指标 | 状态 |
|---|---|---|---|---|---|
| v3.0.0-base | 2026-12-12 前后训（方案文档 12-12），12-14 00:21 从 GitHub 取得 | 用户 GitHub 仓库 `trixster2/pindou-pattern-generator` 分支 `beadnet-v1`，`beadformer/weights/beadformer_v3.pt` | 10,848 条五域（anime/toonout/emoji/composite/photo），60 epoch，只训 29/32 网格，192 输入 | 模型卡自报 budget24 ΔE 5.25、孤立豆 0（未独立全量复现）；本机 CPU 推理 ΔE 2.5–4.97（3 图） | 基线 |
| v3.1.0-arbitrary | 2026-12-14 01:46 微调完成 | v3.0.0-base 初始化，魔搭 ModelScope 免费 A10 微调 20 epoch，lr 1e-4 | S0 数据集 8,496 条多条件（Twemoji+ToonOut，多尺寸采样 29–104+非方形），192 输入 | VAL ΔE_lab 0.68→**0.55**、fgIoU **0.969**；同分布 val60 成品 ΔE **4.781**（旧 4.992）；真实照片 40 张 ΔE 6.442（与旧基本打平）；52/58 格改善、29/32 略退化 | 基线（曾为生产，2026-12-15 08:10 被 v3.3.0-face 替换上线，动态 ONNX 保留作回滚） |
| v3.2.0-384-real | 2026-12-14 18:46 训练完成（best 在 ep14） | v3.1.0-arbitrary 初始化，Kaggle T4 微调 15 epoch，batch2 lr 5e-5，fp16+mem-efficient SDPA+梯度检查点 | 真实照片 2,000 张（Openverse 开放授权，人像/宠物/食物/风景/街景/动漫周边，384 输入），**无 replay** | 真实 val200：VAL52 ΔE_lab 1.91→**0.99**、VAL78→0.98、fgIoU 0.724；真实 40 图成品 ΔE 6.402→**6.124**、Lab ΔE 降 45%、豆数砍半；但旧域 val60 ΔE 4.795→5.160（遗忘）、浅色主体过度抠除（白肚皮消失） | 实验（用户决定暂不上线，先用旧权重做完美产品；待 replay 混旧域再训） |
| v3.3.0-face | 2026-12-15 00:44 下载（best 在 ep11，12 epoch 跑满） | v3.2.0-384-real 初始化，Kaggle T4 微调 12 epoch，batch2 lr 5e-5，384 输入，face_weight=3.0 feat_weight=6.0，replay_ratio=0.35 | 真人/moran 合并 3,154 张（train 2838/val 316，landmarks valid 93.7%）+ replay 旧域每轮 1,528 | 训练日志：faceVAL52 ΔE_lab ep0 0.79→best ep11 **0.74**、faceΔE 0.91→**0.84**、eyeΔE 1.30→**1.23**、eyeContrast 1.06→1.05、VAL78 ΔE 0.77→**0.71**、replayVAL32 ΔE 1.33→**1.00**；自动 FG 43 张评估（52 格 budget48，`finetune-face-autofg-eval.json`）：成品 ΔE 均值 **5.694 最低**（旧 192 为 5.956、v3.2-384 为 5.818；真人 20 张 5.337），去背景恢复（自动 FG 选分割 23/43、成品豆数均值 1,771），但眼珠仍不清晰；384 动态 ONNX 已导出并通过 CPU 验证（`onnx/verify_face_v330.json`） | **生产**（2026-12-15 08:10 上线 Netlify https://grand-wisp-dbba21.netlify.app，部署 v6，52 格验证 860 颗/24 色；首次生成含约 27MB 下载总耗时 24.2s，纯推理本地实测 3.3–4s） |
| third-party-isnet | 2026-12-14 02:46 下载 | rembg ISNet-general-use ONNX（第三方分割模型，非自训） | — | 真实 40 图分割评估：人像/宠物/食物轮廓干净，风景/街景只抠一小块需兜底；CPU 约 3.0 秒/张 | 第三方（自动 FG 评估用；网页端实际用 u2netp 小模型） |

## 文件清单与 hash

### v3.0.0-base
| 文件 | 大小 (bytes) | SHA256 | 说明 |
|---|---|---|---|
| `beadformer_v3.pt` | 14,894,809 | `f3542661973e7d77ff195271771a6c12ff265047707f12f07df26c769cc73af8` | 原始权重；`repo/beadformer/weights/beadformer_v3.pt` 为同一文件副本（hash 一致） |
| `onnx/beadformer_v3_old_grid52.onnx` | 14,718,973 | `b3df75ffff2529cda9c93b6c51fa296fe19f79862da0fd03e76689b1c837fea9` | 固定 52 格导出，opset17 |
| `onnx/beadformer_v3_old_dynamic.onnx` | 15,038,146 | `140881409b78fefe3083221cad992bb8fabfed98b23389c32247dd3be89fc965` | 动态 grid 导出（8–160） |

### v3.1.0-arbitrary（回滚基线）
| 文件 | 大小 (bytes) | SHA256 | 说明 |
|---|---|---|---|
| `v3-arbitrary-result/beadformer_v3_arbitrary_last.pt` | 44,710,365 | `8cdb4ada34e603f25534fbe119aa9b9c8ec311240915c648747dc29d0e5eab0a` | 微调权重（含优化器状态故大于 base）；训练日志 `v3-arbitrary-result/v3_arbitrary.log` |
| `onnx/beadformer_v3_arbitrary_new_grid52.onnx` | 14,718,973 | `6272b5ca10fbbcadc0806ef2720bad146d96917b6794756426a4c237cf24e323` | 固定 52 格导出 |
| `onnx/beadformer_v3_arbitrary_new_dynamic.onnx` | 15,004,436 | `f76114eb409a35ed0d3f1a418825c3c3f233d56c05fbdb28322b17214b567479` | 动态 grid 导出，曾为生成器线上权重，现作回滚 |

ONNX 接口（v3.0/v3.1 通用）：输入 image float32[1,3,192,192] RGB/255、avail bool[1,291]、cond float32[1,2]=[mode,budget]（动态版另加 grid_map）；输出 lab[1,3,H,W]、fg[1,H,W] logit>0 为主体。onnxruntime CPU 与 PyTorch 最大差 lab ≤1.76e-4。

### v3.2.0-384-real（实验）
| 文件 | 大小 (bytes) | SHA256 | 说明 |
|---|---|---|---|
| `v3-384-result/beadformer_v3_384_best.pt` | 44,708,729 | `f0278cf3c7af776f7aca7bcd6548dacb2ac95828be65fba2dbef7a74d78d74f6` | best ep14；训练日志 `v3-384-result/train384.log`；评估 `finetune-384-eval.png/.json` |

注意：v3.2 为 384 输入训练，尚无 ONNX 导出；上线前需导出动态 ONNX 并改前端输入尺寸。

### v3.3.0-face（生产）
| 文件 | 大小 (bytes) | SHA256 | 说明 |
|---|---|---|---|
| `v3-face-result/best.pt` | 44,709,279 | `e5e32f4465fbfa15bdb4fc32d2a67517062602a182009f06ea8c32fd23a08665` | best ep11 score=1.772；训练日志 `v3-face-result/train_face.log`（SHA256 `5d5898b1f3b065d5f52781ec7c617aef20ad0cd02904dcb8fdb11b04fbcd01ff`）；384 输入，2026-12-15 已上线 |
| `onnx/beadformer_v3_face_v330_dynamic.onnx` | 15,058,483 | `97f797829fb118d7148513b3be00e0d172e34355254958eec3cd361a522ebeb8` | 384 输入动态 grid 导出（单文件、无外挂 .data），导出脚本 `onnx/export_face_v330_onnx.py`，验证 `onnx/verify_face_v330.json`；生产，部署包内改名 `assets/beadformer_v3.onnx` |

ONNX 接口（v3.3，与 v3.1 动态版仅 image 尺寸不同）：输入 image float32[1,3,**384,384**] RGB/255、avail bool[1,291]、cond float32[1,2]=[mode,budget]、grid_map float32[1,1,H,W]（动态 H/W 8–160）；输出 lab[1,3,H,W]、fg[1,H,W] logit>0 为主体。无额外层（72/72 权重键与 BeadFormerV2 严格匹配，color_head logits 同旧动态版丢弃）。onnxruntime CPU 与 PyTorch 同输入最大差 lab ≤4.68e-4、fg ≤7.49e-5（29/32/52/58/78/104/40×60 形状全对）。自动 FG 43 张评估：ΔE 均值 5.694 最低、去背景恢复、眼珠仍不清晰（`finetune-face-autofg-eval.json`）。上线清单见 `v330-onnx-上线清单.md`。

### third-party-isnet
| 文件 | 大小 (bytes) | SHA256 | 说明 |
|---|---|---|---|
| `seg-models/isnet-general-use.onnx` | 178,648,008 | `60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a` | 第三方分割模型，171MB，未进网页部署包 |

## 归档结构

```
versions/
  v3.0.0-base/          -> beadformer_v3.pt + old ONNX ×2
  v3.1.0-arbitrary/     -> arbitrary_last.pt + train.log + new ONNX ×2   ← 回滚基线
  v3.2.0-384-real/      -> 384_best.pt + train.log                        ← 实验
  v3.3.0-face/          -> best.pt + train.log + face_v330_dynamic.onnx   ← 生产
  third-party-isnet/    -> isnet-general-use.onnx
```
目录内均为软链接指向原文件，原文件位置不变。

## 不在本目录的权重（备查）
- BeadNet V2 S0：`~/workspace/your_files/beadnet-v2/s0-result/ckpt/beadnet_v2_best.pt`（val acc 0.5933、dE 16.68，管线验证，未上线）
- 历史权重包：`~/workspace/user/files/_____1_83x0.gz`（all-weights，12 个历史权重，无 v3）

### v3.4.0-face-q / RL（实验，fixed2，2026-12-15 评估）
| 版本 | 文件 | 大小 | SHA256 | 指标 |
|---|---|---|---|---|
| v3.4.0-face-q | `v3.4-fixed2-result/beadformer_v3_face_q_best.pt` | 44,717,163 | `c2f7185e3ad079b4c63fa8ef0979bc524f6c1367b1e9c1b636282fac25a54fb4` | 训练 best ep11 faceVAL52 ΔE_lab 0.67、eyeΔE1.17、eyeContrast1.05；真人20成品 ΔE5.384、eyeContrast1.035、眼珠启发可见10/20 |
| v3.4.1-rl | `v3.4-fixed2-result/beadformer_v3_rl_best.pt` | 14,901,477 | `c5d5aae9b9f99ad9e16b6524c00e7dec128e5588cf6badf3ba7bf3fddc081e2e` | RL 4ep 后；真人20成品 ΔE5.451、eyeContrast0.999、眼珠启发可见9/20 |
对照 v3.3 真人20：ΔE5.337、eyeContrast1.054、眼珠启发可见10/20。dropout 阶段无改善未产出 best。实验不上线，生成器生产权重为 v3.3.0-face。评估图 `fixed2-eval-01..04.png`，数据 `finetune-fixed2-eval.json`。
