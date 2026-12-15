"""前景后处理：填内孔 + 模型FG / ISNet分割掩码自动二选一。

纯 numpy，无 torch/onnx 依赖，可直接复用到推理流水线。

背景（2026-12-13/14 实测）：
- 白色肚皮等主体内部区域会被 FG 判成空洞，黑边还会围着空洞描一圈；
  fill_holes 把不与图像边界连通的非前景（内孔）填回前景。
- ISNet 无条件替换 FG 会翻车：风景/街景/脸特写时它只抠出一小块
  （奶龙脸特写只剩眼睛，233/2704 格）；但模型 FG 几乎满格（没去背景）
  且 ISNet 给出合理主体时（双人照、泰山压顶），ISNet 明显更好。
  choose_fg 用可解释统计量在两者间自动选择，阈值由用户 5 图 +
  real-eval-images 40 张真实照片的掩码统计校准（见 auto-fg-test.json /
  auto-fg-real40.json，由 auto_fg_test.py 生成）。
"""
from collections import deque

import numpy as np

# ---- choose_fg 阈值（校准依据见 auto_fg_test.py 输出）----
SEG_MIN_COV = 0.10       # ISNet 覆盖率低于此 = 只抠到一小块/无主体 -> 回退模型
SEG_MAX_COV = 0.90       # ISNet 几乎满格 = 没抠出背景，不值得换
SEG_MIN_IOU = 0.20       # 与模型FG重叠太低 = 抠的不是模型认为的主体
SEG_MIN_LARGEST = 0.40   # ISNet 最大连通域占其面积比例，低于此 = 碎片化
CLOSE_IOU = 0.65         # 两掩码接近时优先模型FG（保主体完整）
CLOSE_COV_DIFF = 0.15    # 但覆盖率差太大不算接近：模型满格时IoU会被撑高
                         # （泰山压顶 covM=0.954/covS=0.629/IoU=0.652，
                         #   实测应选ISNet，故加此条件）
MODEL_FULL_COV = 0.85    # 模型FG几乎满格 = 基本没去背景


def _components(mask):
    """4-连通域标记。返回 (labels int 数组, 各域大小 list)。"""
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    sizes = []
    cur = 0
    for si in range(h):
        for sj in range(w):
            if not mask[si, sj] or labels[si, sj]:
                continue
            cur += 1
            size = 0
            dq = deque([(si, sj)])
            labels[si, sj] = cur
            while dq:
                i, j = dq.popleft()
                size += 1
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w and mask[ni, nj] \
                            and not labels[ni, nj]:
                        labels[ni, nj] = cur
                        dq.append((ni, nj))
            sizes.append(size)
    return labels, sizes


def fill_holes(fg, max_hole_frac=0.15):
    """填主体内孔：不与图像边界连通的非前景格视为内孔并填上。

    每个内孔连通域单独判断：面积超过 max_hole_frac * 总格数 的不填
    （防止把真镂空/大面积背景误填，如手臂围出的大洞、甜甜圈）。
    默认 0.15：52x52 时单孔上限 405 格，白肚皮实测远小于此。

    返回 (filled_fg, n_filled)：填后的掩码和实际填上的格数。
    """
    fg = np.asarray(fg, bool)
    h, w = fg.shape
    # 从边界出发 flood-fill 背景（4-连通）
    bg = np.zeros((h, w), bool)
    dq = deque()
    border = [(0, j) for j in range(w)] + [(h - 1, j) for j in range(w)] \
        + [(i, 0) for i in range(h)] + [(i, w - 1) for i in range(h)]
    for i, j in border:
        if not fg[i, j] and not bg[i, j]:
            bg[i, j] = True
            dq.append((i, j))
    while dq:
        i, j = dq.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < h and 0 <= nj < w and not fg[ni, nj] and not bg[ni, nj]:
                bg[ni, nj] = True
                dq.append((ni, nj))
    holes = ~fg & ~bg
    if not holes.any():
        return fg.copy(), 0
    labels, sizes = _components(holes)
    cap = max_hole_frac * fg.size
    filled = fg.copy()
    n_filled = 0
    for k, size in enumerate(sizes, start=1):
        if size <= cap:
            filled[labels == k] = True
            n_filled += size
    return filled, int(n_filled)


def mask_stats(fg_model, fg_seg):
    """两掩码的可解释统计量（choose_fg 的判据，也供日志/校准）。"""
    a = np.asarray(fg_model, bool)
    b = np.asarray(fg_seg, bool)
    total = a.size
    inter = int((a & b).sum())
    union = int((a | b).sum())
    _, seg_sizes = _components(b)
    seg_sizes.sort(reverse=True)
    seg_n = int(b.sum())
    return {
        "cov_model": round(float(a.mean()), 4),
        "cov_seg": round(float(b.mean()), 4),
        "iou": round(inter / union, 4) if union else 0.0,
        "seg_in_model": round(inter / seg_n, 4) if seg_n else 0.0,
        "seg_components": len(seg_sizes),
        "seg_largest_frac": round(seg_sizes[0] / seg_n, 4) if seg_n else 0.0,
        "seg_top2_frac": round(sum(seg_sizes[:2]) / seg_n, 4) if seg_n else 0.0,
    }


def choose_fg(fg_model, fg_seg):
    """在模型自带 FG 与 ISNet 分割掩码之间自动二选一。

    返回 (chosen_fg, reason_str, stats_dict)，reason_str 以 'model:' 或
    'seg:' 开头说明选了谁、为什么。规则顺序即优先级：
    1. ISNet 覆盖率太小（只抠一小块，如脸特写只剩眼睛）-> 模型
    2. ISNet 碎片化（最大连通域占比太低）-> 模型
    3. 两掩码 IoU 接近 -> 模型（保主体完整，换了也没收益）
    4. ISNet 几乎满格 -> 模型（没抠出背景）
    5. ISNet 与模型重叠太低 -> 模型（抠的不是主体）
    6. 其余：ISNet 给出合理主体 -> ISNet（模型满格没去背景时尤其如此）
    """
    a = np.asarray(fg_model, bool)
    b = np.asarray(fg_seg, bool)
    s = mask_stats(a, b)

    if s["cov_seg"] < SEG_MIN_COV:
        return a.copy(), (f"model: ISNet覆盖率{s['cov_seg']:.3f}<{SEG_MIN_COV}"
                          "，只抠到一小块，回退模型FG"), s
    if s["seg_largest_frac"] < SEG_MIN_LARGEST:
        return a.copy(), (f"model: ISNet碎片化（{s['seg_components']}个连通域，"
                          f"最大域占比{s['seg_largest_frac']:.2f}<{SEG_MIN_LARGEST}），"
                          "回退模型FG"), s
    if s["iou"] >= CLOSE_IOU and abs(s["cov_model"] - s["cov_seg"]) <= CLOSE_COV_DIFF:
        return a.copy(), (f"model: 两掩码接近（IoU={s['iou']:.3f}>={CLOSE_IOU}，"
                          f"覆盖率差{abs(s['cov_model']-s['cov_seg']):.3f}"
                          f"<={CLOSE_COV_DIFF}），优先模型FG保主体完整"), s
    if s["cov_seg"] > SEG_MAX_COV:
        return a.copy(), (f"model: ISNet覆盖率{s['cov_seg']:.3f}>{SEG_MAX_COV}"
                          "几乎满格，没抠出背景，用模型FG"), s
    if s["iou"] < SEG_MIN_IOU:
        return a.copy(), (f"model: ISNet与模型FG重叠太低（IoU={s['iou']:.3f}"
                          f"<{SEG_MIN_IOU}），抠的不是主体，回退模型FG"), s
    if s["cov_model"] >= MODEL_FULL_COV:
        return b.copy(), (f"seg: 模型FG几乎满格（覆盖率{s['cov_model']:.3f}）"
                          f"没去背景，ISNet主体合理（覆盖率{s['cov_seg']:.3f}，"
                          f"IoU={s['iou']:.3f}），用ISNet"), s
    return b.copy(), (f"seg: ISNet给出清晰主体（覆盖率{s['cov_seg']:.3f}，"
                      f"IoU={s['iou']:.3f}，模型覆盖率{s['cov_model']:.3f}），用ISNet"), s
