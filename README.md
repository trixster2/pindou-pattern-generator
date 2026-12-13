# 拼豆图纸生成器（Pindou Pattern Generator）

<p align="center">
  <b>图片 → 拼豆图纸</b> · 纯本地处理 · 多品牌色卡 · 像素级编辑 · 打印/导出全套<br>
  零前端依赖，一个 <code>python server.py</code> 就能跑；AI 像素化是可选增强。
</p>

![界面截图](docs/screenshot.png)
![深色模式](docs/screenshot-dark.png)

**在线试用（静态版，AI 功能需本地服务）：<https://trixster2.github.io/pindou-pattern-generator/>**

## AI 模型：BeadFormer v3（全自研，已收录权重）

| 项 | 值 |
|---|---|
| 权重 | [`beadformer/weights/beadformer_v3.pt`](beadformer/weights/beadformer_v3.pt)（14.9 MB，3.72 M 参数） |
| 取色误差 | **ΔE 0.83**（验证集五域平均） |
| 前景 | **fgIoU 0.943** |
| 成品（24 色） | ΔE **5.25**，孤立豆 **0** |
| 网格 | 29 / 32 |

模型只出「每格连续 Lab + 前景概率」，**色号由结构化色卡确定性选出**（291 色带色号/工艺/跨品牌对照）。
在 24 色档位，模型 ΔE 与「用完美真值取色」完全相同 —— 说明取色已达天花板，剩余误差是色数预算的物理极限。

- 模型卡：[`beadformer/MODEL_CARD.md`](beadformer/MODEL_CARD.md)
- 数据集说法：[`docs/DATASET.md`](docs/DATASET.md)
- 资产清单：[`docs/ASSETS.md`](docs/ASSETS.md)
- 原理示意：[`docs/demo.html`](docs/demo.html) · 网络结构：[`docs/net.html`](docs/net.html)

专用前端 `web/beadstudio.html`：一次推理返回全部色数档位，滑杆零延迟切换（嵌套取色）。

## 是什么

把任意图片转成**可以照着摆豆子的拼豆图纸**：自动抠背景、按真实品牌色号取色、限色去杂点、
标色号/坐标/拼板分界线，再导出图纸 PNG、1:1 打印图、SVG、像素图和用豆清单 CSV。

内置 18 个品牌/套装色板（MARD 291、Perler、Hama、Artkal、Yant 等），按真实豆径与钉距
计算成品尺寸、颗数、重量、拼板数和预计耗时。

所有图像处理都在浏览器本地完成，图片不会上传；AI 像素化走本机权重，也不联网。

## 快速开始

```bash
# 1. 纯前端（手动模式，无需任何依赖）
#    直接用浏览器打开 web/index.html 即可

# 2. 本地服务（推荐，AI 功能可用时自动启用）
python server.py
# 打开 http://127.0.0.1:8770/
```

AI 像素化需要本机的 `pixelrow` 权重与 `torch` / `onnxruntime`，默认目录 `D:\Atry\pixelrow`，
可用环境变量覆盖：

```bash
set PINDOU_PIXELROW=E:\path\to\pixelrow
set PINDOU_PORT=8770
python server.py
```

权重不可用时界面会明确提示「AI 不可用（手动模式可用）」，其余功能不受影响。

## 功能

**输入与配色**

- 点击 / 拖拽 / 粘贴图片；内置示例图
- 裁剪、亮度/对比度/饱和度、四种背景处理（自动泛洪 / 透明度 / 近白 / 不处理）
- 四种取色：智能（边缘保主色）、主导色、平均色、中位色
- 三种色差算法：CIEDE2000、CIE76、加权 RGB
- 抖动：Floyd–Steinberg / 4×4 有序抖动
- 限色：K-Means 聚类 / 贪心合并；按连通面积去杂色 + 去单像素杂点
- 18 个品牌/套装色板，可逐色排除；支持自定义颜色（仅设计稿）

**编辑**

- 画笔 / 橡皮 / 吸管 / 填充，拖动画线自动补齐断点
- 左右 / 上下镜像落笔
- 撤销 / 重做（200 步）
- **键盘光标**：方向键移动、Home/End、PageUp/PageDown 十格跳，空格/回车落笔，Delete 擦除
- 色号高亮、已拼标记、实时颗数/色数/平均色差

**输出**

- 图纸 PNG（含色号、坐标、网格、分板线、用豆清单）
- 1:1 打印图（按钉距与 DPI 计算，可打印后直接垫在拼板上）
- SVG 矢量图（同色合并 path，可无限放大）
- **纯像素图 PNG**（1 格 = 1 像素，透明底，最近邻放大）
- 用豆清单 CSV（色号/HEX/颗数/占比/重量/需购袋数）
- 工程 JSON 保存/打开，本地自动保存草稿（刷新不丢）

**其它**

- 明暗双主题：首次跟随系统，手动切换后记忆
- 成品物理参数：尺寸、总重、拼板数、预计耗时、熨烫建议
- 最高 600×600 格；超大图纸自动降采样 + 导出尺寸护栏，不会导出空白图
- 支持导入 [Bead Grid Studio](https://github.com/yanying0551/beadgridstudio) 工程 JSON（`version: 1` 的 16/24/32 板）
- 视图：图纸 / 豆子 / 熨烫后 / 色块

## 与 ya-chang、BeadGridStudio 的关系

本项目在实现中**复用了两个开源方案的思路和公开数据契约**，并按 MIT 要求保留署名：

| 来源 | 复用的内容 | 说明 |
| --- | --- | --- |
| [ya-chang/bead-pattern-generator](https://github.com/ya-chang/bead-pattern-generator)（MIT） | CIEDE2000 色差、Sobel 边缘保护抠底、智能降采样、K-Means 限色、去单像素杂点、明暗主题、纯像素图导出、导出尺寸护栏、采样像素上限 | 算法与交互思路；代码按本项目结构重写 |
| [BeadGridStudio](https://github.com/yanying0551/beadgridstudio) | 工程 JSON 数据契约（`version/name/size/cells/updatedAt`）、键盘光标导航、自动保存 flush 与恢复校验思路 | 仅复用公开格式与交互模式，未复制代码（该仓库无开源许可证） |
| [maxcleme/beadcolors](https://github.com/maxcleme/beadcolors)（MIT） | `data/beadcolors/*.csv` 色卡格式与 Perler/Hama/Artkal/Nabbi/Yant 色值 | 数据文件 |

完整许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 快捷键

| 按键 | 作用 |
| --- | --- |
| `B` / `E` / `I` / `G` | 画笔 / 橡皮 / 吸管 / 填充 |
| `T` | 切换深色模式 |
| 方向键、`Home` / `End`、`PageUp` / `PageDown` | 移动键盘光标 |
| `空格` / `Enter` | 在光标格落笔 |
| `Delete` / `Backspace` | 擦除光标格 |
| `Ctrl+Z` / `Ctrl+Shift+Z` / `Ctrl+Y` | 撤销 / 重做 |
| `Esc` | 退出工具与光标 |

## 目录结构

```text
pindou/
├── server.py                 # 标准库 HTTP 服务 + AI 推理接口（可选权重）
├── build_palettes.py         # 由 data/beadcolors/*.csv 生成 web/js/palettes.js
├── data/
│   ├── beadcolors/           # 各品牌色卡 CSV
│   └── pdp_palettes.json     # 色板中间数据
├── web/
│   ├── index.html
│   ├── css/style.css
│   └── js/
│       ├── palettes.js       # 生成物：18 个品牌/套装
│       ├── core.js           # 纯函数：色彩、量化、匹配、限色、物理、BGS 导入
│       ├── render.js         # 画布渲染与 PNG/SVG/CSV/JSON 导出
│       └── app.js            # 界面与交互
├── tests/
│   ├── core.test.js          # Node 单元测试（73 项）
│   └── e2e.py                # Playwright 端到端冒烟测试
└── .github/workflows/pages.yml
```

## 测试

```bash
node tests/core.test.js          # 纯函数单测，无需浏览器
python tests/e2e.py              # 需要先启动 server.py，并安装 playwright 与 pillow
```

端到端测试覆盖：首屏、明暗主题、示例图生成、换品牌/套装、豆径与拼板、四种视图、
画笔/撤销/重做、色号高亮、键盘光标编辑、AI 文生像素画与图片像素化、限色/去杂点/镜像、
自定义色、自动保存恢复、四种导出、工程重载、Bead Grid Studio 导入、600×600 上限、控制台无报错。

## 技术要点

- **色彩**：sRGB → Lab，CIEDE2000（Sharma 2005 标准实现，单测覆盖 26 组标准色对）
- **抠底**：边框 8 点采样背景色 + RGB 欧氏距离 + Sobel 强边缘停止扩散
- **降采样**：均值/主导色/中位色/智能四模式；每格最多 8×8 采样，整图超过 8M 像素自动降级
- **限色**：Lab 空间按用量加权的 K-Means，簇心吸附回真实色号
- **导出**：canvas 边长/面积双重护栏；1:1 打印按 `钉距 / 25.4 × DPI` 计算
- **物理**：圆柱环体积 × 密度估算单颗重量（2.6mm ≈ 0.0101g，5mm ≈ 0.0685g）

## 许可证

[MIT](LICENSE)。第三方许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
