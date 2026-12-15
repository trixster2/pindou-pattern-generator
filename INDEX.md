# 拼豆项目索引（2026-12-15 打包）

两天工作日志对应文件见 WORKLOG.md。

## 线上
- Cloudflare（无徽章，主推）：https://pindou-generator-amb.pages.dev
- Netlify：https://grand-wisp-dbba21.netlify.app
- 两边均为 v10：双模式（传统/AI整页切换）+ BeadFormer v3.3.0-face（384输入）+ WebGPU优先/WASM多线程回退，页面显示实际引擎。

## 目录
| 目录 | 内容 |
|---|---|
| `generator/` | 生成器静态站完整源码（index.html+assets含fp16/fp32 ONNX、ORT wasm、u2netp；netlify.toml与_headers二选一按平台） |
| `weights/` | 只打包生产权重 v3.3.0-face best.pt+导出脚本（384动态ONNX在 generator/assets/beadformer_v3.onnx，不重复打包）+VERSIONS.md登记表；其余版本只登记不打包 |
| `training/` | 全部训练脚本：任意尺寸/384/真人/v3.4/dropout/BeadNet-V2 |
| `eval/` | 全部评估脚本、对比图（大图转JPG压缩）、结果JSON、真实40图评估集 |
| `data/` | 数据构建脚本+manifest/授权清单（大npz/图片本体未打包，见下） |
| `docs/` | 市场调研、方案、决策、来源清单、DCT/AnimeGAN研究、384零样本 |
| `pages/` | 逐层图解/权重对比/市场报告网页源码 |
| `skills/` | 复用skill：云GPU训练preflight、模型demo QA |

## 权重版本（详见 weights/VERSIONS.md）
- **v3.3.0-face 生产（已打包）**；v3.0.0-base/v3.1.0-arbitrary回滚/v3.2.0-384-real/v3.4/RL 只登记在VERSIONS.md不打包，本地beadformer-weights/仍在；dropout单独轮训练中（包在training/v3.3-dropout）。

## 未打包（大缓存/可再生/第三方，本地仍在）
- 魔搭数据集2.4G（datasets-modelscope/，README在data/，可重下，注意各授权）
- 训练数据本体：real-data-v3 npz+images512、face-data-v3 merged3154、replay npz、beadnet-v2 dataset（构建脚本+manifest已打包，可再生；Kaggle私有数据集已有副本）
- 上传分卷、旧部署zip v2-v9、browser_downloads、space-versions/audits、venv/cache
- 第三方/教师模型权重：ISNet、DCT-Net、AnimeGANv3 全部不打包（研究文档已打包）
- 原GitHub仓库克隆 beadformer-weights/repo（你GitHub已有）
- S0权重131MB（beadnet-v2/s0-result，管线验证）

## 同步GitHub注意
- .pt/.onnx/.wasm 已配 .gitattributes 走 Git LFS，先 `git lfs install`。
- 数据manifest含CC BY/BY-SA attribution，商用保留署名。
