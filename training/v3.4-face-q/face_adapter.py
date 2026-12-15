# -*- coding: utf-8 -*-
"""V3 五官适配层设计（研究稿，未集成产品）。
三件套，全部零初始化残差 -> 插入后与原 V3 逐位一致，可安全热插拔：
1. KeypointHeatmapStem: YuNet 5点 -> 5ch 高斯热图 -> 1x1 conv 适配到 stem 首层输出(64ch)
2. FaceCrossAttn: Transformer 后加一层 cross-attention，query=网格token，
   key/value=stem高分辨率特征(192输入时96x96的64ch / 384时192)投影到192，
   门控只在眼/嘴热图区域打开（五官注意力跳连，学UNet跳连保高频）
3. DistillHead(训练期): 把 token 投影到 DCT block 特征空间(128ch)做特征蒸馏，
   推理期丢弃，零推理成本。
"""
import torch, torch.nn as nn, torch.nn.functional as F

class KeypointHeatmapStem(nn.Module):
    """5点(双眼/鼻/双嘴角)归一化坐标 [B,5,2] -> 热图 [B,5,H,W] -> 残差加到 stem.0 输出。
    参数: Conv2d(5,64,1)=384。零初始化。无脸时坐标全-1 -> 热图全0 -> 无影响。"""
    def __init__(self, out_ch=64, sigma=0.03):
        super().__init__()
        self.proj = nn.Conv2d(5, out_ch, 1)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.sigma = sigma
    def forward(self, feat, kpts):  # feat [B,64,H,W], kpts [B,5,2] in [0,1] or -1
        B, _, H, W = feat.shape
        ys = torch.linspace(0, 1, H, device=feat.device).view(1,1,H,1)
        xs = torch.linspace(0, 1, W, device=feat.device).view(1,1,1,W)
        kx = kpts[:,:,0].view(B,5,1,1); ky = kpts[:,:,1].view(B,5,1,1)
        heat = torch.exp(-((xs-kx)**2 + (ys-ky)**2) / (2*self.sigma**2))
        heat = heat * (kx >= 0).float()
        return feat + self.proj(heat), heat

class FaceCrossAttn(nn.Module):
    """query 网格token [B,N,192]; kv stem高分特征 [B,64,h,w] -> 投影192。
    gate [B,N] 眼/嘴热图采样到网格，0处不改。参数约 192*192*4+64*192 ≈ 160k。"""
    def __init__(self, d=192, kv_ch=64, heads=6):
        super().__init__()
        self.kv_proj = nn.Conv2d(kv_ch, d, 1)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)  # 零残差
    def forward(self, tok, feat_hi, gate):  # gate [B,N] in [0,1]
        kv = self.kv_proj(feat_hi).flatten(2).transpose(1,2)  # [B,hw,192]
        a, _ = self.attn(tok, kv, kv, need_weights=False)
        return tok + gate.unsqueeze(-1) * self.out(a)

class DistillHead(nn.Module):
    """训练期: token[192] -> DCT block_3 特征[128]，与冻结DCT教师特征做cos+L2。
    参数 192*128+128=24.7k。推理丢弃。"""
    def __init__(self, d=192, teacher_ch=128):
        super().__init__()
        self.proj = nn.Linear(d, teacher_ch)
    def forward(self, tok, gh, gw):
        return self.proj(tok).reshape(tok.shape[0], gh, gw, -1).permute(0,3,1,2)

def eye_contrast_loss(lab_pred, eye_mask):
    """眼区L标准差不足惩罚（eyeContrast指标转loss）：目标 std>=18。"""
    L = lab_pred[:,0]  # [B,H,W]
    m = eye_mask.float()
    mean = (L*m).sum((1,2)) / m.sum((1,2)).clamp(min=1)
    var = (((L-mean.view(-1,1,1))**2)*m).sum((1,2)) / m.sum((1,2)).clamp(min=1)
    return F.relu(18.0 - (var.clamp(min=0)+1.0).sqrt()).mean() / 18.0  # +1防sqrt(0)无穷梯度(v3.4 skips根因)

if __name__ == "__main__":
    torch.manual_seed(0)
    B, gh, gw = 2, 52, 52
    feat = torch.randn(B,64,192,192)          # 384输入 stem.0 输出
    kpts = torch.tensor([[[.35,.4],[.65,.4],[.5,.55],[.4,.7],[.6,.7]]]*B)
    ks = KeypointHeatmapStem(); f2, heat = ks(feat, kpts)
    print("heatmap", heat.shape, "zero-init diff", (f2-feat).abs().max().item())
    tok = torch.randn(B, gh*gw, 192)
    gate = F.interpolate(heat.max(1,keepdim=True).values, size=(gh,gw),
                         mode='bilinear', align_corners=False).flatten(1)
    fa = FaceCrossAttn(); t2 = fa(tok, feat, gate)
    print("crossattn", t2.shape, "zero-init diff", (t2-tok).abs().max().item(),
          "params", sum(p.numel() for p in fa.parameters()))
    dh = DistillHead(); print("distill", dh(tok,gh,gw).shape,
          "params", sum(p.numel() for p in dh.parameters()))
    print("kp params", sum(p.numel() for p in ks.parameters()))
    lab = torch.rand(B,3,gh,gw)*100; em = (gate>0.3).reshape(B,gh,gw)
    print("eye_contrast_loss", eye_contrast_loss(lab, em).item())
    # 反向冒烟
    loss = f2.mean()+t2.mean()+dh(tok,gh,gw).mean()
    loss.backward(); print("backward ok")
