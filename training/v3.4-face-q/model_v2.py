# -*- coding: utf-8 -*-
"""BeadFormer v2 —— 连续 Lab 色回归。

与 v1 的区别只有一处，但那是全部：
  v1: 网络直接出 291 类色号（acc 天花板 0.551，档位越细越差）
  v2: 网络出连续 Lab，色号由确定性选豆算法产生（见 beadcore.LabelGenV2）

其余结构沿用验证过的部分：CNN stem(128→32 特征) + 插值到网格 token +
Transformer(d=192,6头,4层) + FiLM 条件注入（色卡掩码/网格/模式/预算）。
输入改 192×192（每格 6px，边界纯度比 128 的 4px 更好）。
"""
import torch, torch.nn as nn, torch.nn.functional as F
from face_adapter import KeypointHeatmapStem


class BeadFormerV2(nn.Module):
    def __init__(self, lab, d=192, ncolors=291, max_grid=87, dropout=0.1):
        super().__init__()
        self.ncolors = ncolors
        self.d = d
        self.max_grid = max_grid
        # 色卡嵌入：Lab 初始化（前 3 维）+ 可学身份嵌入。
        # 必须真正用上：avail 加权平均的色嵌入进 FiLM，模型才知道"哪几颗豆可用"。
        self.color_emb = nn.Embedding(ncolors, d)
        with torch.no_grad():
            self.color_emb.weight[:, :3] = torch.tensor(lab, dtype=torch.float32) / 50.0
            self.color_emb.weight[:, 3:] = torch.randn(ncolors, d - 3) * 0.02
        # 条件编码器：avail 加权色嵌入(d) + mode + budget/291 + grid/87 + has_budget
        self.cond = nn.Sequential(nn.Linear(d + 4, d), nn.GELU(), nn.Linear(d, d))
        # CNN stem 拆三段，kp_stem 残差加在第一段(64ch)后，零初始化
        self.stem0 = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU())
        self.kp_stem = KeypointHeatmapStem(out_ch=64, sigma=0.03)
        self.stem1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, d, 3, stride=2, padding=1), nn.GroupNorm(8, d), nn.GELU(),
        )
        # 兼容旧权重键名 stem.0/1/2 -> stem0, stem.3/4/5 -> stem1.0/1/2, stem.6/7/8 -> stem1.3/4/5
        # 加载时用 remap_state_dict() 转换（见下方），新权重直接用新键名
        layer = nn.TransformerEncoderLayer(d, 6, d * 4, batch_first=True, activation='gelu', dropout=dropout)
        self.tr = nn.TransformerEncoder(layer, 4)
        # 位置编码存为 2D 网格（87×87），forward 时按目标 grid 双线性插值采样，
        # 不再用 [:, :grid*grid] 的"前裁"（前裁会让 58 格拿到 29 格的位置，错位）
        self.pos2d = nn.Parameter(torch.randn(1, d, max_grid, max_grid) * 0.02)
        # 两个头：Lab 回归（主）、前景。risk 头已删（无监督就是死参数）
        self.lab_head = nn.Linear(d, 3)
        self.fg_head = nn.Linear(d, 1)
        # 辅助分类头（仅正则，权重 0.3；永不用它出色号）
        self.color_head = nn.Linear(d, ncolors)

    def forward(self, x, avail, grid, mode, budget, kpts=None):
        """x [B,3,192,192]; avail [B,291] bool;
        grid: int（方形）或 (h, w) 元组（非方形，任意尺寸推理）;
        mode [B] float; budget [B] float（0=不限）。
        返回 lab[B,3,H,W], fg[B,H,W], logits[B,291,H,W]
        注：权重只在 29/32 方形上训过；大尺寸/非方形为零样本外推，
        stem 特征 48x48 是细节上限，grid>48 为上采样。"""
        if isinstance(grid, (tuple, list)):
            gh, gw = int(grid[0]), int(grid[1])
        else:
            gh = gw = int(grid)
        B = x.shape[0]
        feat = self.stem0(x)
        if kpts is not None:
            feat, _ = self.kp_stem(feat, kpts)
        feat = self.stem1(feat)
        feat = F.interpolate(feat, size=(gh, gw), mode='bilinear', align_corners=False)
        pos = F.interpolate(self.pos2d, size=(gh, gw), mode='bilinear',
                            align_corners=False)               # [1,d,H,W]
        tok = feat.flatten(2).transpose(1, 2) + pos.flatten(2).transpose(1, 2)
        # avail 加权色嵌入：可用色越大，嵌入越"实"；除以可用数避免量级爆炸
        emb = self.color_emb.weight                          # [291,d]
        w = avail.float()
        pal_emb = (w.unsqueeze(-1) * emb.unsqueeze(0)).sum(1) / w.sum(1, keepdim=True).clamp(min=1)
        cond_in = torch.cat([
            pal_emb,
            mode.float().reshape(B, 1),
            (budget.float() / 291).reshape(B, 1),
            # cond 网格项用几何平均 sqrt(H*W)/87：方形时与原版 grid/87 逐位一致
            torch.full((B, 1), (gh * gw) ** 0.5 / float(self.max_grid), device=x.device),
            (budget > 0).float().reshape(B, 1),
        ], dim=1)
        tok = tok + self.cond(cond_in).unsqueeze(1)
        tok = self.tr(tok)
        raw = self.lab_head(tok).reshape(B, gh, gw, 3)
        # Lab 合法域限幅：L∈[0,100] (sigmoid)，a/b∈[-128,128] (tanh)。
        # 无界输出会让 CIEDE2000 损失在训练早期爆掉，这就是必须修的地方。
        lab = torch.stack([
            100.0 * torch.sigmoid(raw[..., 0]),
            128.0 * torch.tanh(raw[..., 1]),
            128.0 * torch.tanh(raw[..., 2]),
        ], dim=-1).permute(0, 3, 1, 2)
        fg = self.fg_head(tok).reshape(B, gh, gw)
        logits = self.color_head(tok).reshape(B, gh, gw, self.ncolors).permute(0, 3, 1, 2)
        # 不可用色屏蔽：-1e4（不是 -1e9！fp16 下 -1e9 直接溢出成 -inf → NaN）
        logits = logits.masked_fill(~avail.bool().reshape(B, self.ncolors, 1, 1), -1e4)
        return lab, fg, logits


def remap_state_dict(sd):
    """旧 v3.x stem.* 键 -> 新 stem0/stem1 键；新键原样返回。"""
    out = {}
    for k, v in sd.items():
        if k.startswith('stem.'):
            i = int(k.split('.')[1]); rest = k.split('.', 2)[2]
            if i < 3:
                out[f'stem0.{i}.{rest}'] = v
            else:
                out[f'stem1.{i-3}.{rest}'] = v
        else:
            out[k] = v
    return out
