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


class BeadFormerV2(nn.Module):
    def __init__(self, lab, d=192, ncolors=291):
        super().__init__()
        self.ncolors = ncolors
        # 色卡嵌入：Lab 初始化（前 3 维）+ 可学身份嵌入
        self.color_emb = nn.Embedding(ncolors, d)
        with torch.no_grad():
            self.color_emb.weight[:, :3] = torch.tensor(lab, dtype=torch.float32) / 50.0
            self.color_emb.weight[:, 3:] = torch.randn(ncolors, d - 3) * 0.02
        # 条件编码器：avail(291) + mode + budget/291 + grid/87 + has_budget
        self.cond = nn.Sequential(nn.Linear(ncolors + 4, d), nn.GELU(), nn.Linear(d, d))
        # CNN stem: 192 -> 96 -> 48（stride 2,2），特征图再插值到网格
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, d, 3, stride=2, padding=1), nn.GroupNorm(8, d), nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(d, 6, d * 4, batch_first=True, activation='gelu')
        self.tr = nn.TransformerEncoder(layer, 4)
        self.pos = nn.Parameter(torch.randn(1, 87 * 87, d) * 0.02)
        # 三个头：Lab 回归（主）、前景、风险
        self.lab_head = nn.Linear(d, 3)
        self.fg_head = nn.Linear(d, 1)
        self.risk_head = nn.Linear(d, 3)
        # 辅助分类头（仅正则，权重 0.3；永不用它出色号）
        self.color_head = nn.Linear(d, ncolors)

    def forward(self, x, avail, grid, mode, budget):
        """x [B,3,192,192]; avail [B,291] bool; grid: int 或 [B] tensor;
        mode [B] float; budget [B] float。返回 lab[B,3,G,G], fg[B,G,G], risk[B,3,G,G], logits[B,291,G,G]"""
        B = x.shape[0]
        feat = self.stem(x)                                    # [B,d,48,48]
        feat = F.interpolate(feat, size=(grid, grid), mode='bilinear', align_corners=False)
        tok = feat.flatten(2).transpose(1, 2) + self.pos[:, :grid * grid]
        cond_in = torch.cat([
            avail.float(),
            mode.float().reshape(B, 1),
            (budget.float() / 291).reshape(B, 1),
            torch.full((B, 1), grid / 87.0, device=x.device),
            (budget > 0).float().reshape(B, 1),
        ], dim=1)
        tok = tok + self.cond(cond_in).unsqueeze(1)
        tok = self.tr(tok)
        raw = self.lab_head(tok).reshape(B, grid, grid, 3)
        # Lab 合法域限幅：L∈[0,100] (sigmoid)，a/b∈[-128,128] (tanh)。
        # 无界输出会让 CIEDE2000 损失在训练早期爆掉，这就是必须修的地方。
        lab = torch.stack([
            100.0 * torch.sigmoid(raw[..., 0]),
            128.0 * torch.tanh(raw[..., 1]),
            128.0 * torch.tanh(raw[..., 2]),
        ], dim=-1).permute(0, 3, 1, 2)
        fg = self.fg_head(tok).reshape(B, grid, grid)
        risk = self.risk_head(tok).reshape(B, grid, grid, 3).permute(0, 3, 1, 2)
        logits = self.color_head(tok).reshape(B, grid, grid, self.ncolors).permute(0, 3, 1, 2)
        # 不可用色屏蔽：-1e4（不是 -1e9！fp16 下 -1e9 直接溢出成 -inf → NaN）
        logits = logits.masked_fill(~avail.bool().reshape(B, self.ncolors, 1, 1), -1e4)
        return lab, fg, risk, logits
