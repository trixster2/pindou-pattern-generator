# -*- coding: utf-8 -*-
"""色卡资产路径统一解析。

代码要在两种目录布局下都能跑：
  开发目录:  beadnet/beadformer-weights/{palette_lab.npy, sets.npz, *.pt}
  仓库克隆:  beadformer/assets/{palette_lab.npy, sets.npz}
任何模块都不该硬编码其中一个，否则新克隆 import 就崩（审核 P0-5）。
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
_PARENTS = [ROOT, os.path.dirname(ROOT)]
CANDIDATES = []
for _p in _PARENTS:
    CANDIDATES += [
        os.path.join(_p, "beadformer-weights"),   # 开发目录（beadnet/ 下）
        os.path.join(_p, "assets"),               # beadformer/ 内联资产
        os.path.join(_p, "beadformer", "assets"),  # 仓库克隆：<repo>/beadformer/assets
    ]


def find(name):
    """在候选目录里找资产；找不到返回 None"""
    for d in CANDIDATES:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def _require(name):
    p = find(name)
    if p is None:
        raise FileNotFoundError(
            f"找不到色卡资产 {name}，已查: {CANDIDATES}")
    return p


def load_palette_lab():
    """291×3 Lab（MARD 291 色卡，行序与 palettes.js 的 MA1..MH24 一致）"""
    return np.load(_require("palette_lab.npy")).astype(np.float64)


def load_sets():
    """sets.npz：avail_24..avail_291 可用色掩码 + map_*/dE_*"""
    return np.load(_require("sets.npz"))


def weights_dir():
    """旧 v1 权重（beadformer_s.pt 等）所在目录；没有就返回 None"""
    for d in CANDIDATES:
        if os.path.exists(os.path.join(d, "beadformer_s.pt")):
            return d
    return None


# 便捷：模块级常量（找不到就抛，让问题在 import 时暴露而不是训练到一半）
LAB = load_palette_lab()
SETS = load_sets()
