# 第三方声明与许可

本项目（下称「本作品」）以 MIT 许可证发布，同时包含或参考了以下第三方成果。

---

## 1. ya-chang / bead-pattern-generator（MIT）

- 仓库：https://github.com/ya-chang/bead-pattern-generator
- 用途：本作品参考并重写了其以下思路与算法（代码按本项目的 `core.js` / `render.js` /
  `app.js` 结构独立实现，未整段复制）：
  - CIEDE2000 色差与 sRGB → Lab 转换
  - Sobel 梯度边缘保护的洪水填充抠底
  - 智能降采样（边缘保主色）
  - K-Means 限色、去单像素杂点
  - 离屏采样像素上限（`OFF_MAX`）
  - 明暗双主题（跟随系统 + localStorage 记忆）
  - 纯像素图 PNG 导出（`exportRaw`）与导出画布尺寸护栏
- 许可证全文：

```text
MIT License

Copyright (c) 2026 koudouma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. yanying0551 / beadgridstudio（未提供开源许可证）

- 仓库：https://github.com/yanying0551/beadgridstudio
- 说明：该仓库为公开仓库，但**未附带开源许可证**（GitHub API 返回 `license: null`），
  因此本作品**没有复制其任何源代码**。
- 仅参考了以下公开可见的接口与交互模式，并自行独立实现：
  - 工程文件的数据结构约定：`{ version, name, size, cells, updatedAt }`，
    `cells` 为 `size × size` 的 `#rrggbb` / `null` 二维数组（用于「导入 Bead Grid Studio 工程」）
  - 键盘光标导航（方向键 / Home / End / 空格落笔）的编辑模式
  - 自动保存防抖 + 页面隐藏前 flush + 恢复前校验的思路
- 若该仓库后续补充了许可证，请以其官方声明为准。

---

## 3. maxcleme / beadcolors（MIT）

- 仓库：https://github.com/maxcleme/beadcolors
- 用途：`data/beadcolors/*.csv` 采用该仓库的 v3 色卡格式与色值数据（Perler、Hama、Artkal、
  Nabbi、Yant 等）。本项目在其基础上补充了 MARD/COCO 中文色名与套装信息。
- 许可证：MIT，Copyright (c) 2020 maxcleme，全文同第 1 节（仅版权行不同）。

---

## 4. 品牌色卡与商标

`data/beadcolors/*.csv` 与 `web/js/palettes.js` 中的色号、色名与色值整理自各品牌公开色卡，
仅用于配色匹配与设计参考。MARD、Perler、Hama、Artkal、Nabbi、Yant 等名称与色号体系
归各自品牌所有，本项目与上述品牌无隶属或授权关系。

---

## 5. 字体

界面使用系统字体栈（Segoe UI / PingFang SC / Microsoft YaHei 等），不随本项目分发字体文件。
