"""BeadNet V2 model: palette-set encoder + grid-query decoder.

Key differences from BeadFormer-S:
- Palette is a *set* input (Lab+attrs per color), not a fixed 291-dim head.
  New brands / custom palettes work zero-shot; missing colors = remove from set.
- Grid size is the number of decoder queries (any W x H), smooth resizing.
- Pretrained ConvNeXt-Tiny backbone (timm) with FPN fusion.

Speed options (see 训练优化说明.md):
- CONFIGS: "s0" (d=256, 4 decoder layers, default) vs "large" (d=384, 6 layers).
- freeze_backbone: S0 freezes ConvNeXt+FPN; pair with feature caching in
  train.py (encode_image once per unique image, reuse every epoch).
- encode_image / encode_palette are public so callers can cache tokens and
  pass them back via forward(image_tokens=..., pal_tokens=...).
- Palette token cache: only used in eval mode or when freeze_palette=True,
  because caching detached tokens would cut gradients to PaletteEncoder.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    # S0 validation default: ~2.2x fewer decoder FLOPs than large (estimate)
    "s0":    dict(d=256, n_layers=4, img_size=192),
    "large": dict(d=384, n_layers=6, img_size=256),
}


class PaletteEncoder(nn.Module):
    """Encode a set of colors. Input: (B, P, C) with C = Lab(3)+RGB(3)+attrs."""
    def __init__(self, in_dim=10, d=256):
        super().__init__()
        heads = max(1, d // 32)
        self.mlp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, batch_first=True, norm_first=True)
        self.set_attn = nn.TransformerEncoder(layer, 2)

    def forward(self, colors, mask=None):
        # colors: (B,P,C) float; mask: (B,P) True = unavailable
        x = self.mlp(colors)
        x = self.set_attn(x, src_key_padding_mask=mask)
        return x  # (B,P,d)


class ConditionEncoder(nn.Module):
    """Conditions: log W/H, bead mm, finished cm, max_colors, style id,
    background mode, outline mode/thickness -> FiLM params."""
    def __init__(self, d=256, n_styles=8):
        super().__init__()
        self.style_emb = nn.Embedding(n_styles, 64)
        self.mlp = nn.Sequential(nn.Linear(10 + 64, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, cond, style_id):
        # cond: (B,10) float; style_id: (B,)
        x = torch.cat([cond, self.style_emb(style_id)], dim=-1)
        return self.mlp(x)  # (B,d)


_POS_CACHE = {}


def fourier_pos(h, w, d, device):
    """Normalized coordinate encoding for grid queries (cached per size)."""
    key = (h, w, d, str(device))
    if key in _POS_CACHE:
        return _POS_CACHE[key]
    ys = torch.linspace(0, 1, h, device=device)
    xs = torch.linspace(0, 1, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gx, gy], dim=-1).reshape(-1, 2)  # (H*W,2)
    freqs = 2 ** torch.arange(d // 4, device=device).float()
    ang = coords[:, :, None] * freqs[None, None, :] * math.pi
    enc = torch.cat([ang.sin(), ang.cos()], dim=-1).reshape(h * w, -1)
    enc = enc[:, :d]
    if len(_POS_CACHE) < 64:
        _POS_CACHE[key] = enc
    return enc


class BeadNetV2(nn.Module):
    def __init__(self, d=256, n_layers=4, backbone="convnext_tiny",
                 freeze_backbone=False, freeze_palette=False,
                 palette_cache=True, channels_last=False):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            backbone, pretrained=True, features_only=True,
            out_indices=(1, 2, 3))
        chans = self.backbone.feature_info.channels()
        self.fpn = nn.ModuleList([nn.Conv2d(c, d, 1) for c in chans])
        self.palette_enc = PaletteEncoder(d=d)
        self.cond_enc = ConditionEncoder(d=d)
        heads = max(1, d // 32)
        layer = nn.TransformerDecoderLayer(d, heads, d * 4, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.query_proj = nn.Linear(d, d)
        # norm_first transformer stacks have no final norm; without these,
        # token magnitudes explode (measured logit std ~2000, CE ~400)
        self.pal_norm = nn.LayerNorm(d)
        self.out_norm = nn.LayerNorm(d)
        self.fg_head = nn.Linear(d, 1)
        self.risk_head = nn.Linear(d, 1)
        self.d = d
        self.freeze_backbone = freeze_backbone
        self.freeze_palette = freeze_palette
        self.palette_cache_enabled = palette_cache
        self._palette_cache = {}
        if channels_last:
            self.backbone = self.backbone.to(memory_format=torch.channels_last)
            self.fpn = self.fpn.to(memory_format=torch.channels_last)
        if freeze_backbone:
            self.set_backbone_frozen(True)
        if freeze_palette:
            for p in self.palette_enc.parameters():
                p.requires_grad_(False)

    @classmethod
    def from_config(cls, name="s0", **kw):
        cfg = dict(CONFIGS[name])
        cfg.pop("img_size", None)
        cfg.update(kw)
        return cls(**cfg)

    def set_backbone_frozen(self, frozen=True):
        """Freeze/unfreeze ConvNeXt+FPN. Frozen backbone stays in eval mode
        (no dropout/BN drift) even when the rest of the model trains."""
        self.freeze_backbone = frozen
        for mod in (self.backbone, self.fpn):
            for p in mod.parameters():
                p.requires_grad_(not frozen)
            if frozen:
                mod.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
            self.fpn.eval()
        if self.freeze_palette:
            self.palette_enc.eval()
        return self

    @torch.no_grad()
    def encode_image_cached(self, image):
        """Encode images to FPN tokens without grad (for feature caching).
        Only valid when backbone+FPN are frozen, else cached tokens go stale."""
        return self.encode_image(image)

    def encode_image(self, image):
        feats = self.backbone(image)
        tokens = []
        for f, proj in zip(feats, self.fpn):
            t = proj(f).flatten(2).transpose(1, 2)
            tokens.append(t)
        return torch.cat(tokens, dim=1)  # (B,N,d)

    def encode_palette(self, palette, palette_mask=None, palette_id=None):
        """Encode palette set, with optional token cache.

        Cache is keyed by palette_id (caller-supplied, must uniquely identify
        palette contents + mask) and only active in eval mode or when the
        palette encoder is frozen -- otherwise cached tokens would detach
        gradients. Call clear_palette_cache() after loading new weights."""
        cacheable = (self.palette_cache_enabled and palette_id is not None
                     and (not self.training or self.freeze_palette))
        # Key must include batch shape AND the unavailable mask: same
        # palette_id with different banned colors gives different tokens.
        # Callers must clear_palette_cache() after weight updates (EMA/eval).
        key = None
        if cacheable:
            mask_key = (None if palette_mask is None else
                        hash(palette_mask.detach().cpu().numpy().tobytes()))
            key = (palette_id, tuple(palette.shape), str(palette.device), mask_key)
            if key in self._palette_cache:
                return self._palette_cache[key]
        tokens = self.pal_norm(self.palette_enc(palette, palette_mask))
        if cacheable:
            if len(self._palette_cache) >= 32:
                self._palette_cache.clear()
            self._palette_cache[key] = tokens.detach()
        return tokens

    def clear_palette_cache(self):
        self._palette_cache.clear()

    def forward(self, image, palette, palette_mask, cond, style_id, grid_hw,
                image_tokens=None, pal_tokens=None, palette_id=None):
        """image (B,3,H,W) or None if image_tokens given;
        palette (B,P,C) or None if pal_tokens given;
        palette_mask (B,P) True=unavailable; cond (B,10); style_id (B,);
        grid_hw (h,w) target cells.
        Returns color_logits (B,h,w,P), fg_logits (B,h,w), risk (B,h,w)."""
        if image_tokens is None:
            if self.freeze_backbone:
                with torch.no_grad():
                    img_tokens = self.encode_image(image)
            else:
                img_tokens = self.encode_image(image)
        else:
            img_tokens = image_tokens
        if pal_tokens is None:
            pal_tokens = self.encode_palette(palette, palette_mask, palette_id)
        cond_vec = self.cond_enc(cond, style_id)       # (B,d)
        memory = torch.cat([img_tokens, pal_tokens], dim=1)
        h, w = grid_hw
        pos = fourier_pos(h, w, self.d, img_tokens.device)  # (h*w,d)
        queries = self.query_proj(pos)[None].expand(img_tokens.size(0), -1, -1)
        queries = queries + cond_vec[:, None, :]       # FiLM-style shift
        out = self.out_norm(self.decoder(queries, memory))  # (B,h*w,d)
        # color logits = similarity to each palette color token
        # scale like attention logits; unscaled dot over d=256 saturates CE
        color_logits = torch.einsum("bqd,bpd->bqp", out, pal_tokens) / math.sqrt(self.d)
        if palette_mask is not None:
            color_logits = color_logits.masked_fill(palette_mask[:, None, :], -1e4)
        B = img_tokens.size(0)
        return (color_logits.view(B, h, w, -1),
                self.fg_head(out).view(B, h, w),
                self.risk_head(out).view(B, h, w))
