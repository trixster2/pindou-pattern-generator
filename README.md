# 拼豆图纸生成器 · BeadFormer

把任意图片变成可实际拼制的拼豆图纸。两种模式整页切换：**传统算法**（抠底、下采样、CIEDE2000 配色、限色）与 **AI 权重**（自研 BeadFormer 模型，浏览器本地推理，不上传图片）。

## 线上站点

| 站点 | 地址 | 说明 |
|---|---|---|
| 专业站 | https://pindou-generator-amb.pages.dev | 双模式整页切换，限色/裁剪/导出打印，豆板 16–104 格 |
| 一键模式（抽奖版） | https://pindou-yijian.pages.dev/ | 32 条传统管线 + AI 权重一起按细节打分，随机抽组合重抽，每轮 12–36 张 |
| 专业站（Netlify 镜像） | https://grand-wisp-dbba21.netlify.app | 与专业站同版本 |

建议使用 Edge 或 Chrome 浏览器，以获得 WebGPU 加速；无 WebGPU 时自动回退 WASM 多线程。

## 示例

原图（奶龙）经 AI 权重模式生成的 52×52 图纸：2033 颗、52 色，眼睛绿虹膜与高光、腮红、小嘴均保留，附完整用豆清单。

| 原图 | 生成图纸 |
|---|---|
| ![原图](docs/examples/nailong-original.jpg) | ![图纸](docs/examples/nailong-pattern.jpg) |

## 功能

- **双模式**：传统管线与 AI 模型一键切换，同一张图两种结果对照
- **AI 推理**：BeadFormer v3.3.0-face（384 输入），WebGPU fp16 优先、WASM 多线程回退，全部在浏览器本地运行
- **自动抠图**：u2netp 分割 + 填内孔，主体外背景自动去除
- **色号匹配**：MARD 等 18 个品牌色卡，CIEDE2000 感知色差配色，可选套装与排除色
- **限色与编辑**：颜色数上限、键盘编辑、撤销、深色模式
- **导出**：像素图、打印图、SVG、CSV，附豆子用量统计
- **一键打分**：细节加权 ΔE + 边缘/背景/孤立豆等分项打分，置顶展示每张卡的分项

## 模型

生产权重为 **BeadFormer v3.3.0-face**：连续 Lab 回归 + 确定性选豆，384 输入，真人数据微调。自动抠图 43 张评估集平均 ΔE 5.69（历来最低），真人子集 5.34。v3.1 保留作回滚版本。

路线演进：传统管线定标杆（满格平均 ΔE 6.03）→ outline_net_all 轮廓小网络 → 合成数据失败、真实数据救回 → 色号分类撞一致率天花板（55%）转连续 Lab 回归 → 真实数据 + 384 输入 + 自动抠图上线。权重版本登记见 `weights/VERSIONS.md`（在 pindou-project-20261215 分支）。

## 仓库结构

| 分支 | 内容 |
|---|---|
| `main` | 经典版生成器源码（传统管线） |
| `beadnet-v1` | BeadNet/BeadFormer 训练框架、约束检查与标签生成、方案与审计文档 |
| `pindou-project-20261215` | 完整项目包（2026-12-15 同步）：生成器、训练脚本、评估、数据构建、文档、权重登记 |

`pindou-project-20261215` 分支目录：`generator/` 生成器静态站，`training/` 全部训练脚本，`eval/` 评估脚本与结果，`data/` 数据构建脚本与清单，`docs/` 方案与调研，`weights/` 权重登记表，`pages/` 展示网页，`skills/` 复用 skill。索引见该分支 `INDEX.md`，工作日志见 `WORKLOG.md`。

> 注：二进制权重（.pt/.onnx）走 Git LFS，`.gitattributes` 已配置；克隆后先 `git lfs install`。

## 本地运行

经典版为纯静态页面，直接打开 `web/` 下页面或用任意静态服务器托管即可。AI 模式的静态站源码在 `pindou-project-20261215` 分支的 `generator/` 目录，部署到 Cloudflare Pages / Netlify 时注意跨源隔离头文件（`_headers` 与 `netlify.toml` 按平台二选一）。

## 数据与授权

训练数据来源与授权见项目包 `data/` 下清单；含 CC BY / BY-SA 数据，商用须保留署名。
