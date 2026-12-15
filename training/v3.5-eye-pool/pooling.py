# -*- coding: utf-8 -*-
"""Detail-preserving target pooling for BeadFormer V3.

The v3.3 trainer builds its per-cell Lab target with
``adaptive_avg_pool2d(RGB) -> Lab``.  That is a correct area average, but it
also averages a 2-pixel pupil with surrounding skin, so the network is taught
to predict a grey blob.  This module keeps the area-average baseline and adds
three supervised-target variants which can be isolated as separate arms:

    area        : original behaviour (bit-for-bit baseline)
    center      : one bilinear sample at every grid cell centre
    eye_center  : area average outside the landmark eye ellipses;
                  centre sample inside them
    eye_softmin : area average everywhere; L* inside the eye ellipses is
                  smoothed toward a soft minimum (dark pixels survive), a/b*
                  stay area-averaged

All functions operate on RGB in 0..255 and return Lab in the usual
L*=0..100, a*/b* approx -128..128 range.  The eye mask is the same soft
ellipse used by the v3.3 loss/eval (YuNet five-point order).

Only the *training target* changes here.  Model architecture, loss and
inference are untouched, which makes each arm a one-variable experiment.
"""
import numpy as np
import torch
import torch.nn.functional as F

TARGET_MODES = ("area", "center", "eye_center", "eye_softmin")


def _srgb_to_lab_last(rgb255):
    c = rgb255.float() / 255.0
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = torch.tensor(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]],
        device=rgb255.device, dtype=torch.float32)
    xyz = (lin @ m.T) / torch.tensor(
        [0.95047, 1.0, 1.08883], device=rgb255.device, dtype=torch.float32)
    f = torch.where(
        xyz > 0.008856,
        torch.pow(xyz.clamp(min=1e-8), 1.0 / 3.0),
        7.787 * xyz + 16.0 / 116.0)
    return torch.stack(
        [116.0 * f[..., 1] - 16.0,
         500.0 * (f[..., 0] - f[..., 1]),
         200.0 * (f[..., 1] - f[..., 2])],
        dim=-1)


def srgb_to_lab_torch(rgb255):
    """RGB (0..255) -> CIELAB (D65).

    Accepts both NHWC and NCHW and returns the same layout it was given.  The
    v3.3 trainer uses NHWC; the pooling module uses NCHW internally.
    """
    if rgb255.shape[-1] == 3:
        return _srgb_to_lab_last(rgb255)
    if rgb255.ndim == 4 and rgb255.shape[1] == 3:
        # NCHW -> NHWC -> Lab -> NCHW
        return _srgb_to_lab_last(rgb255.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    raise ValueError(f"expected last/channel dim 3, got {tuple(rgb255.shape)}")


def _grid_hw(grid):
    if isinstance(grid, (tuple, list)):
        return int(grid[0]), int(grid[1])
    return int(grid), int(grid)


def center_sample_rgb(rgb255, grid):
    """Sample RGB at cell centres with bilinear interpolation.

    rgb255: [B,3,H,W].  Returns [B,3,gh,gw].  ``padding_mode='border'`` keeps
    edge cells finite and matches the rest of the pipeline's no-crop regime.
    """
    gh, gw = _grid_hw(grid)
    b, _, h, w = rgb255.shape
    ys = (torch.arange(gh, device=rgb255.device, dtype=rgb255.dtype) + 0.5) / gh
    xs = (torch.arange(gw, device=rgb255.device, dtype=rgb255.dtype) + 0.5) / gw
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    g = torch.stack([xx * 2.0 - 1.0, yy * 2.0 - 1.0], dim=-1)
    g = g.unsqueeze(0).expand(b, gh, gw, 2)
    return F.grid_sample(rgb255.float(), g, mode='bilinear',
                         padding_mode='border', align_corners=False)


def eye_mask_from_landmarks(landmarks, valid, grid, device, radius_scale=1.0):
    """YuNet 5-point landmarks -> soft eye mask [B,1,gh,gw] in 0..1.

    Order: right eye, left eye, nose, right mouth corner, left mouth corner.
    The ellipse radii follow the v3.3 trainer: rx=0.30*d, ry=0.17*d, where d
    is the inter-ocular distance.  Invalid/missing/degenerate landmarks produce
    an all-zero mask, never an error.
    """
    gh, gw = _grid_hw(grid)
    lm_np = np.asarray(landmarks, dtype=np.float32)
    if lm_np.size == 0:
        return torch.zeros(1, 1, gh, gw, device=device)
    if lm_np.ndim == 2:
        lm_np = lm_np[None]
    b = len(lm_np)
    valid_np = np.asarray(valid, dtype=bool).reshape(-1)
    if len(valid_np) != b:
        valid_np = np.ones(b, bool)
    ys = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) / gh
    xs = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) / gw
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    lm = torch.as_tensor(lm_np, dtype=torch.float32, device=device)
    out = torch.zeros(b, gh, gw, device=device)
    for i in range(b):
        if not valid_np[i]:
            continue
        re_, le = lm[i, 0], lm[i, 1]
        d = float(torch.linalg.norm(le - re_))
        if not (0.02 < d < 0.6):
            continue
        rx = max(0.30 * d * radius_scale, 1e-4)
        ry = max(0.17 * d * radius_scale, 1e-4)
        for c in (re_, le):
            r2 = ((xx - c[0]) / rx) ** 2 + ((yy - c[1]) / ry) ** 2
            v = (1.0 - r2).clamp(0.0, 1.0)
            out[i] = torch.maximum(out[i], v)
    return out.unsqueeze(1)


def target_lab_from_rgb(rgb255, grid, landmarks=None, valid=None,
                        mode="area", softmin_beta=0.15,
                        softmin_strength=0.6, softmin_cap=20.0,
                        eye_radius_scale=1.0):
    """Build per-cell Lab targets from a 0..255 RGB image batch.

    Args:
      rgb255: [B,3,H,W] float tensor, already resized to the training input.
      grid: int or (gh, gw).
      landmarks, valid: YuNet points [B,5,2], bool mask (only for eye modes).
      mode: one of TARGET_MODES.
      softmin_beta: sharpness of the dark-preserving soft minimum, 0.01..0.30.
      softmin_strength: blend 0..1 toward the soft-min L* inside eye cells.
      softmin_cap: max Lab L* darkening per cell (guards against black sockets).
      eye_radius_scale: enlarge/shrink the eye ellipse, default 1.0.

    Returns:
      [B,gh,gw,3] float LAB.  For mode='area' this is exactly the v3.3
      behaviour; for all other modes it stays finite and in the Lab range.
    """
    if mode not in TARGET_MODES:
        raise ValueError(f"unknown target mode {mode!r}; choose from {TARGET_MODES}")
    gh, gw = _grid_hw(grid)
    rgb255 = rgb255.float()
    area_rgb = F.adaptive_avg_pool2d(rgb255, (gh, gw))
    area_lab = srgb_to_lab_torch(area_rgb).permute(0, 2, 3, 1)  # [B,gh,gw,3]

    if mode == "area":
        return area_lab

    center_rgb = center_sample_rgb(rgb255, grid)
    center_lab = srgb_to_lab_torch(center_rgb).permute(0, 2, 3, 1)
    if mode == "center":
        return center_lab

    # The two eye modes require landmarks.  Degrade to area rather than throw:
    # a dataset with missing landmarks still trains, just as the v3.3 baseline.
    if landmarks is None or valid is None:
        return area_lab
    mask = eye_mask_from_landmarks(
        landmarks, valid, grid, rgb255.device,
        radius_scale=eye_radius_scale)  # [B,1,gh,gw]
    blend = (mask * float(softmin_strength)).clamp(0.0, 1.0)

    if mode == "eye_center":
        return area_lab * (1.0 - blend) + center_lab * blend

    if not (0.01 <= float(softmin_beta) <= 0.30):
        raise ValueError("softmin_beta must be in [0.01, 0.30] for fp32 stability")
    # exp(-beta*L) is well conditioned for L in 0..100 and beta <= 0.30.
    lab_img = srgb_to_lab_torch(rgb255)  # [B,3,H,W]
    l_img = lab_img[:, 0:1]              # [B,1,H,W]
    e = torch.exp(-float(softmin_beta) * l_img)
    e_avg = F.adaptive_avg_pool2d(e, (gh, gw)).clamp(min=1e-30)
    l_soft = -torch.log(e_avg) / float(softmin_beta)
    l_area = area_lab[..., 0:1].permute(0, 3, 1, 2)  # [B,1,gh,gw]
    delta = (l_soft - l_area).clamp(min=-float(softmin_cap), max=0.0)
    l_new = l_area + blend * delta
    out = area_lab.clone()
    out[..., 0:1] = l_new.permute(0, 2, 3, 1)
    return out
