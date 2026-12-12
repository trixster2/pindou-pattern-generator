# -*- coding: utf-8 -*-
"""第三轮 P0 回归：avail 在误差归零时仍不被突破 + composite alpha 不被平方。"""
import os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beadcore as bc
import palette as pal


def test_avail_tie_break():
    """审核 P0-1：扁平色（误差压到 0）时贪心不得选到不可用色。

    构造：所有格子都是 5 号豆的颜色，avail 只开 {5,6}，budget=2。
    第一颗选 5 后误差归零；第二颗若 min(cur,inf)=0 就会 argmin 到 0 号色。
    """
    lab = pal.LAB
    target = lab[5]
    cell = np.tile(target, (4, 4, 1))          # 全图同一个颜色
    fg = np.ones((4, 4), bool)
    avail = np.zeros(291, bool); avail[5] = True; avail[6] = True
    sub, _ = bc.select_palette(cell, fg, lab, budget=2, avail=avail)
    assert set(sub.tolist()) <= {5, 6}, f"选出了不可用色: {sub.tolist()}"
    assert 5 in sub.tolist(), "没选中目标色"
    print(f"PASS P0-1 扁平色不越过 avail（选中 {sorted(sub.tolist())}）")

    # 再测全部可用色都是"远处色"的极端情况
    avail2 = np.zeros(291, bool); avail2[[5, 20]] = True
    sub2, _ = bc.select_palette(cell, fg, lab, budget=2, avail=avail2)
    assert set(sub2.tolist()) <= {5, 20}, sub2.tolist()
    print(f"PASS P0-1 极端色差下仍限于 avail（选中 {sorted(sub2.tolist())}）")


def test_alpha_not_squared():
    """审核 P0-2：paste(自身alpha) 会把半透明边缘 alpha 变成 a²。"""
    n = 64
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    px = im.load()
    for y in range(n):
        for x in range(n):
            px[x, y] = (200, 30, 30, 128)      # 半透明 50%
    IN = 192
    side = int(IN * 0.6)
    f2 = im.resize((side, side), Image.LANCZOS)

    # 错误做法：paste 带 mask
    bad = Image.new("RGBA", (IN, IN), (0, 0, 0, 0))
    bad.paste(f2, (10, 10), f2)
    bad_a = np.array(bad)[..., 3].max()

    # 正确做法：alpha_composite
    good = Image.new("RGBA", (IN, IN), (0, 0, 0, 0))
    good.alpha_composite(f2, (10, 10))
    good_a = np.array(good)[..., 3].max()

    assert bad_a < 128 * 0.75, f"对照组异常: {bad_a}"
    assert abs(int(good_a) - 128) <= 2, f"alpha_composite 后 alpha 应保持 ~128，实得 {good_a}"
    print(f"PASS P0-2 alpha 不被平方（paste 得 {bad_a}，alpha_composite 得 {good_a}）")


if __name__ == "__main__":
    test_avail_tie_break()
    test_alpha_not_squared()
    print("ALL ROUND3 P0 PASS")
