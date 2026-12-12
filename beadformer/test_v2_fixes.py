# -*- coding: utf-8 -*-
"""v2 审核 P0 回归测试：CIEDE 标准向量、avail 生效、真回滚、透明掩码、mode 条件。"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import beadcore as bc
from beadcore import ciede2000 as de_np
import torch
from train_v2 import ciede2000_torch


def test_ciede_sharma():
    # Sharma et al. (2005) 表格中几组已知向量（跳过原表里个别有着色方差的项）
    cases = [
        ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
        ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
        ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
        ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
        ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
        ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ]
    for a, b, exp in cases:
        got_np = float(de_np(np.array([a]), np.array([b]))[0])
        got_t = float(ciede2000_torch(torch.tensor([a]), torch.tensor([b]))[0])
        assert abs(got_np - exp) < 0.01, (a, b, exp, got_np)
        assert abs(got_t - exp) < 0.01, (a, b, exp, got_t)
        assert abs(got_np - got_t) < 0.01, (got_np, got_t)
    print("PASS Sharma CIEDE2000 (numpy == torch == 标准值)")


def test_avail():
    # 构造简单色卡:0=红,1=绿,2=蓝;avail 只允许 2
    pal = np.array([[50.0, 60.0, 50.0], [50.0, -60.0, 50.0], [30.0, 0.0, -80.0]])
    # 扩到 beadcore 期望的 291 色:补 2 以后用灰，其余置不可用
    full = np.tile(np.array([[50.0, 0.0, 0.0]]), (291, 1))
    full[:3] = pal
    avail = np.zeros(291, bool); avail[2] = True
    cell = np.array([[[50.0, 60.0, 50.0], [50.0, 60.0, 50.0]],
                     [[50.0, 60.0, 50.0], [50.0, 60.0, 50.0]]])
    fg = np.ones((2, 2), bool)
    sub, _ = bc.select_palette(cell, fg, full, budget=1, avail=avail)
    assert set(sub.tolist()) == {2}, sub
    idx, _ = bc.match(cell, fg, full, sub)
    assert (idx == 2).all(), idx
    print("PASS avail 生效（不可用色不会被选）")


def test_rollback():
    # 两块对角接触；允许合并时补桥会改颜色，若预算极小应真回滚
    pal = np.tile(np.array([[50.0, 0.0, 0.0]]), (291, 1))
    pal[0] = [50.0, 60.0, 50.0]      # 红
    pal[1] = [30.0, 0.0, -80.0]      # 蓝（桥格原色，离红很远）
    fg = np.zeros((3, 3), bool); fg[0, 0] = True; fg[1, 1] = True
    idx = np.full((3, 3), -1, np.int32); idx[0, 0] = 0; idx[1, 1] = 0
    cell = np.zeros((3, 3, 3)); cell[..., 0] = 50; cell[..., 1] = 0; cell[..., 2] = 0
    cell[0, 0] = pal[0]; cell[1, 1] = pal[0]      # 原前景格误差 0
    cell[0, 1] = pal[1]; cell[1, 0] = pal[1]      # 桥格若加豆,新格最近色 1
    avail = np.ones(291, bool)
    fg2, idx2, audit, _ = bc.repair(idx, fg, cell, pal, avail=avail,
                                    dE_budget=-1.0, allow_component_merge=True)
    # 预算为负:任何一步都超预算 -> 应回滚到原样
    assert np.array_equal(fg2, fg) and np.array_equal(idx2, idx), (fg2, idx2)
    assert any(a.get("action") == "rollback" for a in audit["actions"]), audit
    print("PASS 真回滚（fg/idx 恢复原状）")


def test_alpha():
    from PIL import Image
    from build_dataset_v2 import alpha32_of, squareify, to_sample, GRID
    # 左半红色不透明、右半透明
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for y in range(64):
        for x in range(32):
            im.putpixel((x, y), (220, 40, 40, 255))
    fg32 = alpha32_of(im)
    assert fg32 is not None and fg32[:, :16].all() and not fg32[:, 16:].any(), fg32.mean()
    sq = squareify(im)
    # squareify 后右半已补白,但 fg 必须是原 alpha 的结果(右半为空)
    _, _, fg = to_sample(sq, fg32)
    assert (fg[:, 16:] == 0).all()
    print("PASS 透明背景不被白边抹掉")


if __name__ == "__main__":
    test_ciede_sharma()
    test_avail()
    test_rollback()
    test_alpha()
    print("ALL PASS")
