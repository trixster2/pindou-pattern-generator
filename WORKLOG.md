# 两天工作日志 → 文件索引

## 2026-12-13
- 市场调研/MARD/来源清单 → docs/market-research、docs/pindou-pattern-sources
- 神经网络方案/BeadNet V2方案+代码+数据集构建 → docs/pindou-neural-plan、training/beadnet-v2
- S0魔搭训练（acc0.593/dE16.68管线验证）→ training/beadnet-v2/s0-run-guide.md、eval/（S0权重未打包）

## 2026-12-14
- 凌晨 v3任意尺寸微调 VAL dE0.55 → training/arbitrary-size、weights/VERSIONS.md v3.1
- 逐层图解/权重对比网页 → pages/
- 自动FG+填内孔、ISNet评估 → eval/fg_postprocess.py、eval/seg-*、eval/auto-fg-*
- 真实2000张数据 → data/real-data-v3（manifest/构建脚本）
- 生成器上线Netlify、双模式重做、裁剪/性能 → generator/
- 384零样本（78格dE降47%）→ docs/384-zero-shot
- Kaggle 384微调 v3.2 → training/v3-384-finetune、eval/finetune-384-*
- 真人/moran数据+微调包 → data/face-data-v3、training/v3-face-finetune
- 魔搭数据集盘点 → data/modelscope-datasets-README.md
- DCT/AnimeGAN架构研究（教师权重不打包）→ docs/dct-animegan-research
- 权重版本管理 → weights/VERSIONS.md

## 2026-12-15
- v3.3真人微调完成+自动FG评估43张dE5.69最低 → weights/v3.3.0-face、eval/face-autofg-*
- v3.4关键点/Q/RL连跑未赢v3.3（眼珠10/20）→ training/v3.4-face-q、docs/v3.4-face-q-微调方案.md、eval/fixed2-*
- v3.3上线+多线程×6+Cloudflare去徽章 → generator/（_headers/netlify.toml）
- WebGPU/fp16性能版v10双站部署 → generator/assets
- v3.3 dropout单独轮 → training/v3.3-dropout（训练中）
