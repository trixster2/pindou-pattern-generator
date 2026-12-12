# BeadNet v2 输入输出契约（以现网 web 服务器为准）

> 2026-12-13 修订 · 依据 `D:\Atry\pindou\server.py`、`web/js/core.js`、
> `web/js/app.js:777-832`、`web/js/palettes.js` 的真实接口反推，不是新发明格式。
> 前一版（`budget_colors/idx/fg/bill_of_materials` 那套）作废。

---

## 0. 总原则

**AI 只负责产出「像素画 RGBA + 轮廓信息」，选豆和物理全部复用现网 `core.js`。**

- 模型不输出色号——色号由浏览器里的 `core.js match()` 产生，前端本来就能跑。
- 约束不新造一套——用现网已有的 `limitColors / mergeKMeans / despeckle / removeStray / match(delta) / physical()`。
- 接口字段与前端 `app.js` 完全兼容：加字段可以，改字段名不行。

---

## 1. 现网接口（照抄，BeadFormer v2 必须兼容）

### 1.1 `GET /api/ai/status`

```json
{
  "ok": true, "error": "", "torch": "2.0.0+cu118", "cuda": true,
  "pixelrow": "D:\\Atry\\pixelrow",
  "concepts": [{"zh": "...", "en": "..."}]
}
```

前端 `app.js:750` 读 `ok/error/torch/cuda/concepts`。v2 需在 `ok` 基础上加：
`beadnet: { version, model, grids: [29,32,58], palettes: ["mard291", ...] }`。

### 1.2 `POST /api/ai/pixelart`（ToonOut 图 → 拼豆，这是主线）

请求（`app.js:789-791`，`server.py:208-214`）：

```json
{ "image": "<base64 PNG>", "size": 32, "k": 12, "keepBg": false }
```

| 字段 | 现网含义 | v2 扩展 |
|---|---|---|
| `image` | 参考图 base64（前端先 `drawSourceTo(512,512,'contain')`） | 同 |
| `size` | 32 或 64（`server.py:80` 非这两值强制 32） | 允许 29/32/58，64 保留 |
| `k` | 目标色数，现网是 `fill_adaptive` 的 K-means 色数 | **改为预算上限**：最终实际色数 ≤ k（`core.js limitColors/mergeKMeans` 保证） |
| `keepBg` | false=背景透明 / true=白底填充 | 同 |

响应（`server.py:94-103`，前端只用 `png/fgRatio/colors`）：

```json
{
  "w": 32, "h": 32,
  "png": "<base64 RGBA 拼图>",
  "outlinePng": "<base64 轮廓图: 2=白 1=灰 0=黑>",
  "bgProb": 0.0, "fgRatio": 0.42, "colors": 12
}
```

v2 新增（不破坏旧字段）：

```json
{
  "beadnet": {
    "labPng": "<base64 每格预测 Lab→RGB 预览>",   // 模型直出，供核对
    "deltaMean": 5.8,                               // match() 的平均 delta（CIEDE2000）
    "deltaMax": 21.3,
    "pattern": {                                    // core.js 的严格选色结果（可选返回，避免体积爆炸可只回 png）
      "paletteId": "mard291",
      "idx": [/* 长度 w*h, -1=空格，与 core.js match() 一致 */],
      "delta": [/* Float32Array 每格，core.js 原值 */],
      "counts": {"0": 142, "17": 88}                // countColors()
    },
    "constraints": {
      "unsupported": 0, "articulation": 0, "components": 1, "diag_touch": 0
    },
    "physical": { /* core.js physical() 的返回，前端 renderPhys 直接用 */ }
  }
}
```

关键：前端落盘走 `loadDataUrl('data:image/png;base64,' + j.png, ...)`，之后拼豆图纸的
色板匹配、限色、用量统计、物理属性**全在浏览器里 `core.js` 现场算**。所以 v2 的职责
只是「更好的像素画 + 轮廓」，选豆闭环不搬到 Python。

### 1.3 `POST /api/ai/text2pixel`

请求 `{ "text": "..." }`，响应 `{ supported, w, h, png, matched:{en,zh,score}, colors }`。
v2 不动这条线（文生图不在本期范围）。

---

## 2. 色卡严格选择（全部复用 core.js，不进模型）

色板结构（`palettes.js`，每色 `{c, n, h, L, a, b, s, x}`）：

- `c` 色号（如 `MA5`）、`n` 名称、`h` HEX、`L/a/b` Lab、`s` 系列、`x` 特效标记（metallic 等）
- 品牌/套装：`id/name/sizes/sets/colors/xref`（跨品牌色号对照，如 A1→coco E02）

严格选色管线（前端现网已在做，AI 模式必须与手动模式给同一结果）：

```
参考图 RGBA
  → core.quantize(px, gw, gh, cs=4, mode='smart'|'mean'|'dominant', alphaMin=96, grad=Sobel)
  → core.match(cells, gw, gh, palette, {algo:'ciede2000', dither:'none', alphaMin})
  → core.mergeKMeans(idx, palette, k)   // 预算内全局最优限色（主选）
     └ 或 core.limitColors(idx, palette, k)  // 贪心备选
  → core.despeckle(idx, gw, gh, minSize) // 小连通块并色
  → core.removeStray(idx, gw, gh, palette) // 单点噪点并色
  → core.countColors(idx)               // 用量统计 → 用豆清单
  → core.physical({cols, rows, beadKey, boardId, shrinkPct, counts, ratePerMin, materialKey})
```

硬性规则（「严格」体现在这里）：

1. **色号只来自 `palettes.js` 当前品牌套装**，`preparePalette()` 预计算后 `nearest/match` 枚举；
   模型色卡（`palette_lab.npy` 291 维用于 FiLM 条件）必须与 `palettes.js` 的 mard291 同步，
   否则条件与落地不一致——这是 v2 必须校验的一致性（见 §5）。
2. **色数 ≤ k 是硬保证**：`mergeKMeans/limitColors` 在 `counts.size > k` 时合并到 k，
   前端 `S.maxColors` 与服务端 `k` 必须同值。
3. **距离度量默认 `ciede2000`**（`ALGOS.ciede2000`），`match()` 返回每格 `delta`，
   平均/最大 delta 是唯一可信的保真指标。`alphaMin=96`（格内不透明像素 <50% 判空格）。
4. **空格统一 `-1`**（`match` 的 `Int16Array.fill(-1)`、`quantize` 的 `a=0`）；
   抠图模式下 `removeBackground(px,w,h,tol,gradMax=110)` 先把背景像素 alpha 置 0。

### 模型为什么不直接出色号

- 291 分类 acc 有 0.551 天花板（标签自噪声），且档位越细 acc 越低（24档 0.498 → 291档 0.229）。
- 浏览器选豆是精确枚举 + 可审计，搬进网络只会把误差放大成"全错"。
- 分工：**网络估颜色（连续 Lab）→ core.js 选豆（确定性）**。模型头只留 291 类作辅助正则（0.3）。

---

## 3. 物理约束（对齐 core.js 的物理参数，不另造）

`core.js` 已定义拼豆的全部物理量，约束必须引用这些数字：

| 物理量 | core.js 定义 | 代码 |
|---|---|---|
| 豆规格 | 2.6 / 5 / 10 mm 外径、孔径、高度、钉距 pitch、板型 boards | `BEAD_SPECS` |
| 单颗重 | π/4·(D²−d²)·h × 密度(0.93) | `beadWeight()` |
| 熨烫 | 温度/时间/冷却（2.6mm单面 / 5mm分区块） | `spec.iron` |
| 材质 | EVA / 融合豆 / LDPE 熔点区间 | `MATERIALS`（默认 blend） |
| 汇总 | 成品 mm/cm、克重、包数、耗时、拼板数 | `physical()` |

拓扑约束（新加，但输出字段名与远端 `beadnet/constraints.py check()` 对齐）：

| 约束 | 定义 | 字段 | 验收 |
|---|---|---|---|
| P1 支撑 | 四邻域无豆的格熨后脱落 | `isolated` | 0 |
| P3 割点 | 去掉即分裂的单点通路，受力薄弱 | `articulation_count` | 计数报告，修复加固 |
| P2 对角 | 对角只点接触（熔接面≈0）→ 不算连接 | `components` | 4邻域如实报 |
| P4 预算 | 色数 ≤ k、豆数 ↔ 包数/克重/工时 | `colors` / `physical.packs` | ≤ 预算 |

- 修复优先级：**加豆加固 > 删孤豆 > 改色合并**（`despeckle/removeStray` 改色会伤 delta，放最后）。
- 健康度参考远端 `risk_score = isolated*3 + articulation*1.0 + max(0,components-1)*2`，
  `endpoint_count`（邻居数=1 的端点）单列提示。
- `physical()` 的 `shrinkPct≤20%`、`boardsX/Y = ceil(cols/board.cols)` 必须照用，
  不要在 Python 侧再算一遍板数。

> 订正：上一轮"孤立豆 24.7%"用的是同色邻域（颜色孤立），物理上只要四邻域有任意豆就固定。
> 按 P1 口径，填充式轮廓违规率接近 0；真正要卡的是色数预算、割点、板面尺寸。

---

## 4. 模型接口（训练/推理共用，与 §1 对齐）

```
输入:
  x        float32 [N,3,192,192]   参考图 RGB/255（居中裁方；前端已 contain 缩到 512，服务端再裁方）
  avail    bool    [N,291]         目标色板可用掩码（mard291 全量；品牌切换时按 palettes.js 子集生成）
  grid     int                     29/32/58（服务端 size 映射；64 是 32 的 2×2 展开，不单独训）
  mode     float [N,1]             0=去背景(strip) 1=满格(full)。满格时 fg 全 1
  budget   int [N,1]               k（色数预算，仅作条件先验；硬保证在 core.js）

输出:
  lab      float32 [N,3,G,G]       每格预测 Lab（主输出 → toRgb 得像素画）
  fg       float32 [N,G,G]         前景 logit
  risk     float32 [N,3,G,G]       风险图（端点/割点/孤立概率，诊断）
  logits   float32 [N,291,G,G]     辅助分类（屏蔽 -1e4；永不直接出色号）

服务端后处理（Python 只做预处理+渲染，选豆交 core.js）:
  lab→RGB + fg>0 算 alpha → RGBA PNG（与现网 ai_pixelart 的 out 布局一致）
  → 前端 quantize/match/mergeKMeans/... → 图纸 + BOM + physical
```

**不进网络的事**：色号枚举、限色合并、用量统计、板数/克重/工时——全是 `core.js` 已有能力。

---

## 5. 一致性校验（v2 落地时必须先过的门）

| 校验 | 方法 | 不过怎么办 |
|---|---|---|
| palette_lab.npy ↔ palettes.js mard291 | 逐色比对 HEX→Lab 与 npy 行序 | 以 palettes.js 为准重建 npy（色号序 MA1…） |
| sets.npz 八档 ↔ palettes sets | 24/48/…/291 掩码与品牌套装比对 | 以 palettes.js `sets` 为准 |
| ai_pixelart 新旧对照 | 同图跑旧 OutlineNet 与 v2，画对比墙 | v2 ΔE 不劣于旧管线才上线 |
| delta 口径 | 前端 match 的 delta 与 Python CIEDE2000 对同一格核对 | 统一 Sharma 2005 实现 |

---

## 6. 评测口径（与前端 delta 一致，不自创 acc 北极星）

- 主指标：前端 `match().delta` 在前景格的平均/最大 CIEDE2000（服务端用同一 LABP）。
- 物理：`isolated / articulation_count / components / endpoint_count` + `colors ≤ k`。
- 诊断：色号一致率 acc（必须同时报 0.551 天花板）、fgIoU。
- 三域分开报（动漫 / emoji / 照片），混平均会掩盖"照片域为零"。
