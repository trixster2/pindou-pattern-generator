# -*- coding: utf-8 -*-
"""BeadFormer V3.5 — detail-preserving target pooling experiment.

One-variable change relative to v3.3.0-face: only the per-cell supervision
target is rebuilt from the 384px image before the existing loss.  The model,
loss, bead selection, replay ratio and T4 runtime recipe stay identical.

Target arms (--target-pool):
  area        original adaptive average pool (baseline; ep0 == v3.3)
  center      bilinear centre sample per cell (global sharpening)
  eye_center  centre sample only inside landmark eye ellipses
  eye_softmin smooth-min L* only inside eye ellipses, a/b area-pooled

Why: v3.3 builds gt via adaptive_avg_pool2d(RGB) -> Lab.  A pupil of 1-2
pixels is averaged with skin and the model is rewarded for a grey blob.  The
new targets keep the same image, network and decoder; they only stop the
supervision from erasing the high-contrast dark pupil.

T4 defaults: 384 input, batch 2, fp16 + GradScaler (init scale 64, explicit
backoff on inf), mem-efficient SDPA, per-layer grad checkpoint, replay 0.35.
Start from v3.3 best.pt, 6-8 epochs, lr 2e-5.  Verification always evaluates
against the area target so numbers remain comparable to v3.3.

Data contract is inherited from train_v3_face.py: face.npz + images512 +
beadnet_v3.npz.  The required npz keys for this experiment are
files/face_box/split/mode/landmarks/landmark_valid.  See README.md.
"""
import os

# expandable_segments 必须在 import torch / CUDA 初始化前设好。
for _var in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
    _cur = os.environ.get(_var, "")
    if "expandable_segments" not in _cur:
        os.environ[_var] = (_cur + "," if _cur else "") + "expandable_segments:True"

import sys, time, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from model_v2 import BeadFormerV2
import palette as _palette
from pooling import target_lab_from_rgb

DOM_NAMES = {0: "anime", 1: "toonout", 2: "emoji", 3: "composite", 4: "photo"}


# ---------- CIEDE2000（同 train_v3_384，eps 防 NaN） ----------
def ciede2000_torch(lab1, lab2, eps=1e-8):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = torch.sqrt(a1**2 + b1**2 + eps); C2 = torch.sqrt(a2**2 + b2**2 + eps)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - torch.sqrt(Cb**7 / (Cb**7 + 25.0**7) + eps))
    a1p = (1 + G) * a1; a2p = (1 + G) * a2
    C1p = torch.sqrt(a1p**2 + b1**2 + eps); C2p = torch.sqrt(a2p**2 + b2**2 + eps)
    h1p = _hue_deg(a1p, b1, eps); h2p = _hue_deg(a2p, b2, eps)
    dLp = L2 - L1; dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = torch.where(dhp > 180, dhp - 360, torch.where(dhp < -180, dhp + 360, dhp))
    dhp = torch.where(C1p * C2p == 0, torch.zeros_like(dhp), dhp)
    prod = C1p * C2p
    has_chroma = (prod > 1e-6).float()
    dHp = has_chroma * 2 * torch.sqrt(prod.clamp(min=eps)) * torch.sin(dhp * 3.14159265 / 360)
    Lbp = (L1 + L2) / 2; Cbp = (C1p + C2p) / 2
    hsum = h1p + h2p
    hbp = torch.where(C1p * C2p == 0, hsum,
                      torch.where(torch.abs(h1p - h2p) <= 180, hsum / 2,
                                  torch.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    T = (1 - 0.17 * torch.cos(hbp * 3.14159265 / 180 - 30 * 3.14159265 / 180)
         + 0.24 * torch.cos(2 * hbp * 3.14159265 / 180)
         + 0.32 * torch.cos(3 * hbp * 3.14159265 / 180 + 6 * 3.14159265 / 180)
         - 0.20 * torch.cos(4 * hbp * 3.14159265 / 180 - 63 * 3.14159265 / 180))
    dth = 30 * torch.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * torch.sqrt(Cbp**7 / (Cbp**7 + 25.0**7) + eps)
    Sl = 1 + (0.015 * (Lbp - 50)**2) / torch.sqrt(20 + (Lbp - 50)**2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -torch.sin(2 * dth * 3.14159265 / 180) * Rc
    inner = (dLp / Sl)**2 + (dCp / Sc)**2 + (dHp / Sh)**2 + Rt * (dCp / Sc) * (dHp / Sh)
    return torch.sqrt(inner.clamp(min=0.0) + eps)


def _hue_deg(a, b, eps=1e-8):
    C = torch.sqrt(a**2 + b**2 + eps)
    gray = C <= 1e-3
    ua = torch.where(gray, torch.ones_like(a), a / C.clamp(min=1e-12))
    ub = torch.where(gray, torch.zeros_like(b), b / C.clamp(min=1e-12))
    return torch.atan2(ub, ua) * 180 / 3.14159265 % 360


def srgb_to_lab_torch(rgb255):
    c = rgb255.float() / 255.0
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], device=rgb255.device)
    xyz = (lin @ M.T) / torch.tensor([0.95047, 1.0, 1.08883], device=rgb255.device)
    f = torch.where(xyz > 0.008856, torch.pow(xyz.clamp(min=1e-8), 1 / 3),
                    7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16,
                        500 * (f[..., 0] - f[..., 1]),
                        200 * (f[..., 1] - f[..., 2])], -1)


# ---------- T4 / 通用运行时设置 ----------
def setup_cuda(dev):
    """fp16 + SDPA 后端 + expandable_segments（env 已在文件头设置）。"""
    if dev != 'cuda':
        print('device cpu（冒烟模式；fp16/SDPA/expandable 仅 CUDA 生效）', flush=True)
        return
    print('device cuda', torch.cuda.get_device_name(0), flush=True)
    torch.backends.cudnn.benchmark = True
    # T4 是 Turing，无 TF32/bf16；这两行在 T4 上是 no-op，保留兼容其它卡
    torch.backends.cuda.matmul.allow_tf32 = True
    # SDPA：mem-efficient 开（T4 注意力省显存主力）、flash 关（Turing 不支持）、
    # math 开（兜底，fp32/怪 shape 时不至于无后端可用）
    for name, fn, val in (('flash', 'enable_flash_sdp', False),
                          ('mem_efficient', 'enable_mem_efficient_sdp', True),
                          ('math', 'enable_math_sdp', True)):
        f = getattr(torch.backends.cuda, fn, None)
        if f is not None:
            try:
                f(val)
            except Exception as e:
                print(f'WARNING SDPA {name} 设置失败: {e}', flush=True)
    state = []
    for name, fn in (('flash', 'flash_sdp_enabled'),
                     ('mem_efficient', 'mem_efficient_sdp_enabled'),
                     ('math', 'math_sdp_enabled')):
        f = getattr(torch.backends.cuda, fn, None)
        state.append(f"{name}={f() if f is not None else 'n/a'}")
    print('SDPA ' + ' '.join(state), flush=True)
    print('PYTORCH_CUDA_ALLOC_CONF=' + os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''),
          flush=True)
    # 若 torch 已在 notebook 里先被 import 过、env 没赶上，再试私有 API 补设
    # （分配器已初始化时可能无效，故只警告不报错；脚本直跑时 env 已生效）
    try:
        torch.cuda.memory._set_allocator_settings('expandable_segments:True')
    except Exception as e:
        print(f'note _set_allocator_settings 未生效（env 已设则无碍）: {e}', flush=True)


def enable_tr_grad_checkpoint(model):
    """model.tr（nn.TransformerEncoder）逐层梯度检查点。

    不改权重结构/state_dict，推理行为不变；仅训练且 grad 开启时重算激活。
    use_reentrant=False：保留 dropout RNG 与 autocast 上下文。
    本模型 tr(tok) 无 mask；若传入 mask 则回退原 forward（不检查点）。
    """
    from torch.utils.checkpoint import checkpoint as _ckpt
    tr = model.tr
    orig_forward = tr.forward
    layers = list(tr.layers)
    norm = tr.norm

    def tr_forward(src, mask=None, src_key_padding_mask=None, is_causal=None, **kw):
        if mask is not None or src_key_padding_mask is not None or is_causal:
            return orig_forward(src, mask=mask,
                                src_key_padding_mask=src_key_padding_mask,
                                is_causal=is_causal, **kw)
        out = src
        for layer in layers:
            if tr.training and torch.is_grad_enabled():
                out = _ckpt(layer, out, use_reentrant=False)
            else:
                out = layer(out)
        if norm is not None:
            out = norm(out)
        return out

    tr.forward = tr_forward
    model._tr_grad_ckpt = True
    print(f'grad checkpoint: model.tr {len(layers)} layers (use_reentrant=False)',
          flush=True)


def make_grad_scaler(dev):
    enabled = dev == 'cuda'  # fp16 必须配 scaler；CPU 冒烟禁用
    # init_scale=64：v3.3 日志显示 scaler 很快掉到 32–64，从 64 起步避免
    # 开头反复 inf-skip；growth_interval=2000 降低增长过快的概率。
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled,
                                    init_scale=64.0, growth_interval=2000)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled,
                                         init_scale=64.0, growth_interval=2000)


# ---------- face npz 加载（键名别名兼容，契约见文件头） ----------
def _pick(z, aliases):
    for k in aliases:
        if k in z.files:
            return k
    return None


def _as_uint8_hwc(arr):
    """任意排布的图数组 -> uint8 NHWC(3ch)。float 0-1 自动放大，RGBA 丢 alpha。"""
    a = np.asarray(arr)
    if a.ndim == 3:                       # N,H,W 灰度
        a = np.repeat(a[..., None], 3, axis=-1)
    elif a.ndim == 4 and a.shape[1] in (1, 3, 4) and a.shape[2] > 8 \
            and a.shape[-1] not in (1, 3, 4):
        a = a.transpose(0, 2, 3, 1)       # NCHW -> NHWC
    if a.ndim != 4 or a.shape[-1] not in (1, 3, 4):
        raise ValueError(f'图数组 shape 不认识: {a.shape}（期望 NHWC/NCHW）')
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    a = a[..., :3]
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
        if a.size and float(np.nanmax(a)) <= 1.5:
            a = a * 255.0
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def _resize_imgs_uint8(imgs, size, tag):
    """uint8 NHWC -> (N,size,size,3)，PIL LANCZOS（与 384 版读图一致）。"""
    n = len(imgs)
    if imgs.shape[1] == size and imgs.shape[2] == size:
        return imgs
    out = np.zeros((n, size, size, 3), np.uint8)
    t0 = time.time()
    for i in range(n):
        out[i] = np.array(Image.fromarray(imgs[i]).resize((size, size), Image.LANCZOS))
        if (i + 1) % 500 == 0:
            print(f'  {tag} resize {i+1}/{n} {time.time()-t0:.0f}s', flush=True)
    return out


def _mask_to_256(arr, n, tag):
    """(N,H,W) 掩码（0/1、0/255、float 均可）-> uint8 (N,256,256) 二值。

    存 256：网格最大 104 足够，且省 RAM（同 384 版 fg 处理）。
    分块转换，避免 512 掩码整批 float32 爆内存。
    """
    a = np.asarray(arr)
    if a.ndim == 4:                       # N,1,H,W 或 N,H,W,1
        a = a[:, 0] if a.shape[1] == 1 else a[..., 0]
    if a.ndim != 3 or len(a) != n:
        raise ValueError(f'{tag} shape {a.shape} 与样本数 {n} 对不上')
    out = np.zeros((n, 256, 256), np.uint8)
    for i in range(0, n, 256):
        chunk = a[i:i + 256].astype(np.float32)
        if chunk.size and float(chunk.max()) > 1.5:
            chunk = chunk / 255.0
        t = torch.tensor(chunk)[:, None]
        mode = 'area' if t.shape[-1] >= 256 else 'nearest'
        out[i:i + 256] = (F.interpolate(t, size=(256, 256), mode=mode)[:, 0]
                          > 0.5).numpy().astype(np.uint8)
    return out


def _boxes_to_256(boxes, n, canvas):
    """face 框 [N,4]/[N,K,4] xyxy -> uint8 (N,256,256) 掩码。

    坐标 <=1.5 视为归一化；否则按 canvas 像素画布换算（默认 512，
    数据若是 384 画布像素坐标需传 --box-canvas 384）。
    无效框（全 -1/全 0/退化）跳过，该样本面部权重退化为 1。
    """
    b = np.asarray(boxes, dtype=np.float64)
    if b.ndim == 2:
        b = b[:, None, :]
    if b.ndim != 3 or b.shape[0] != n or b.shape[2] != 4:
        raise ValueError(f'face 框 shape {b.shape} 不认识（期望 [N,4]/[N,K,4]）')
    if b.size and float(np.nanmax(np.abs(b))) > 1.5:
        b = b / float(canvas)
    out = np.zeros((n, 256, 256), np.uint8)
    for i in range(n):
        for x0, y0, x1, y1 in b[i]:
            if not np.all(np.isfinite([x0, y0, x1, y1])):
                continue
            xa, xb = sorted((x0, x1)); ya, yb = sorted((y0, y1))
            ix0 = int(np.clip(np.floor(xa * 256), 0, 256))
            ix1 = int(np.clip(np.ceil(xb * 256), 0, 256))
            iy0 = int(np.clip(np.floor(ya * 256), 0, 256))
            iy1 = int(np.clip(np.ceil(yb * 256), 0, 256))
            if ix1 > ix0 and iy1 > iy0:
                out[i, iy0:iy1, ix0:ix1] = 1
    return out


def _parse_split(z, n, seed):
    k = _pick(z, ['split', 'splits'])
    if k is not None:
        s = np.asarray(z[k])
        if s.dtype.kind in 'USO':
            s = np.array([1 if str(v).strip().lower() in ('val', 'valid', 'test', '1')
                          else 0 for v in s], dtype=np.int64)
        else:
            s = (s.astype(np.float64) > 0.5).astype(np.int64)
        assert len(s) == n, f'split {len(s)} != 样本数 {n}'
        return s
    k = _pick(z, ['is_val', 'is_valid'])
    if k is not None:
        s = np.asarray(z[k]).astype(bool).astype(np.int64)
        assert len(s) == n, f'is_val {len(s)} != 样本数 {n}'
        return s
    print('WARNING npz 无 split/is_val，按 seed 确定性 90/10 切分', flush=True)
    rng = np.random.default_rng(seed)
    s = np.zeros(n, np.int64)
    s[rng.permutation(n)[:max(1, n // 10)]] = 1
    return s


class FaceData:
    """真人数据：图预载 uint8 @input_size；fg/face 掩码存 256 二值。

    q_label=True 时额外要求 Q 版标签（q_x 图或 q_lab），gt/fg/face/mode
    按 q_* 优先切换（见 make_batch）；输入图始终是真人图。
    """

    def __init__(self, npz_path, images_dir, files_json, input_size=384,
                 limit=0, q_label=False, box_canvas=512, seed=0):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(
                f'face npz 不存在: {npz_path}（数据未落盘或 --face-npz 路径不对）')
        z = np.load(npz_path)
        print(f'face npz {npz_path} keys={sorted(z.files)}', flush=True)
        self.q_label = q_label

        x_key = _pick(z, ['x', 'images', 'imgs', 'rgb', 'img'])
        files = None
        if x_key is None:
            if files_json and os.path.exists(files_json):
                meta = json.load(open(files_json))
                files = meta['files'] if isinstance(meta, dict) else meta
            else:
                fk = _pick(z, ['files', 'file', 'names', 'paths', 'filenames'])
                if fk is not None:
                    files = [str(v) for v in np.asarray(z[fk]).tolist()]
            if not files:
                raise ValueError(
                    f'npz 无图数组(x/images)也无文件名(files)，keys={sorted(z.files)}；'
                    '需提供 x 或 files+--images 目录')
        # 样本数：以图/文件名/split 中先出现的为准，其余逐项校验
        if x_key is not None:
            n_all = len(z[x_key])
        elif files is not None:
            n_all = len(files)
        else:
            n_all = len(z['split'])
        self.split = _parse_split(z, n_all, seed)
        n = min(limit, n_all) if limit else n_all
        self.n = n
        self.split = self.split[:n]

        # ---- 输入图（真人图） ----
        t0 = time.time()
        if x_key is not None:
            self.x = _resize_imgs_uint8(_as_uint8_hwc(z[x_key][:n]), input_size, 'face')
        else:
            self.x = np.zeros((n, input_size, input_size, 3), np.uint8)
            for i in range(n):
                p = os.path.join(images_dir, files[i])
                im = Image.open(p).convert('RGB').resize(
                    (input_size, input_size), Image.LANCZOS)
                self.x[i] = np.array(im)
                if (i + 1) % 500 == 0:
                    print(f'  face images {i+1}/{n} {time.time()-t0:.0f}s', flush=True)
        self.files = files[:n] if files else None

        # ---- fg（缺失=满格） ----
        fg_key = _pick(z, ['fg512', 'fg', 'fg_mask', 'person_mask', 'alpha'])
        if fg_key is None and 'mask' in z.files and \
                _pick(z, ['face_mask', 'face_seg', 'facemask', 'face_box',
                          'face_boxes', 'boxes', 'bbox']) is not None:
            fg_key = 'mask'   # 有独立 face 键时，泛名 mask 才敢认作 fg
        self.fg = _mask_to_256(z[fg_key][:n], n, 'fg') if fg_key else None

        # ---- 面部区域：掩码优先，其次框；都没有直接停（加权无从谈起） ----
        face_key = _pick(z, ['face_mask', 'face_seg', 'face_matting', 'facemask'])
        if face_key is None and 'face' in z.files and np.asarray(z['face']).ndim == 3:
            face_key = 'face'
        box_key = _pick(z, ['face_box', 'face_boxes', 'face_bbox', 'boxes',
                            'bbox', 'bboxes'])
        if box_key is None and 'face' in z.files and \
                np.asarray(z['face']).ndim in (2, 3) and \
                np.asarray(z['face']).shape[-1] == 4:
            box_key = 'face'
        if face_key is not None:
            self.face = _mask_to_256(z[face_key][:n], n, 'face_mask')
            face_src = f'mask:{face_key}'
        elif box_key is not None:
            self.face = _boxes_to_256(z[box_key][:n], n, box_canvas)
            face_src = f'box:{box_key}(canvas={box_canvas})'
        else:
            raise ValueError(
                f'npz 无面部框/掩码（face_mask/face_box 等），keys={sorted(z.files)}；'
                '面部加权需要其一，停')
        has_face = self.face.reshape(n, -1).any(axis=1)
        print(f'face region src={face_src} has_face {has_face.mean()*100:.1f}% '
              f'cover {self.face.mean()*100:.1f}% of frame', flush=True)
        if has_face.mean() < 0.5:
            print('WARNING 过半样本无面部区域，查框坐标系/掩码是否对齐', flush=True)

        # ---- mode / cat ----
        mk = _pick(z, ['mode', 'modes'])
        if mk is not None:
            self.mode = np.asarray(z[mk][:n]).astype(np.float32)
            assert len(self.mode) == n
        else:
            self.mode = np.full(n, 0.0 if self.fg is not None else 1.0, np.float32)
        self.cat = None; self.cat_names = None
        ck = _pick(z, ['cat', 'category', 'src', 'source'])
        if ck is not None:
            c = np.asarray(z[ck][:n])
            if c.dtype.kind in 'USO':
                names = sorted(set(str(v) for v in c.tolist()))
                self.cat_names = names
                self.cat = np.array([names.index(str(v)) for v in c], np.int64)
            else:
                self.cat = c.astype(np.int64)
                self.cat_names = [str(i) for i in range(int(self.cat.max()) + 1)] \
                    if n else []

        # ---- Q 版标签（可选模式） ----
        self.q_x = None; self.q_lab = None
        self.q_fg = None; self.q_face = None; self.q_mode = None
        if q_label:
            qx_key = _pick(z, ['q_x', 'q_images', 'q_img', 'q_rgb'])
            qlab_key = _pick(z, ['q_lab', 'qlab'])
            if qx_key is not None:
                self.q_x = _resize_imgs_uint8(
                    _as_uint8_hwc(z[qx_key][:n]), input_size, 'q-label')
                print(f'q-label gt from {qx_key} (image)', flush=True)
            elif qlab_key is not None:
                ql = np.asarray(z[qlab_key][:n], dtype=np.float32)
                if ql.ndim == 4 and ql.shape[1] == 3 and ql.shape[-1] != 3:
                    ql = ql.transpose(0, 2, 3, 1)
                if ql.ndim != 4 or ql.shape[-1] != 3:
                    raise ValueError(f'q_lab shape {ql.shape} 不认识（期望 N,H,W,3）')
                self.q_lab = ql.astype(np.float16)
                print(f'q-label gt from {qlab_key} {ql.shape} (Lab)', flush=True)
            else:
                raise ValueError(
                    f'--q-label 已开但 npz 无 q_x/q_lab，keys={sorted(z.files)}；'
                    '不静默退回真人 gt，停')
            qfg_key = _pick(z, ['q_fg', 'q_fg_mask'])
            if qfg_key is not None:
                self.q_fg = _mask_to_256(z[qfg_key][:n], n, 'q_fg')
            qface_key = _pick(z, ['q_face_mask', 'q_face_seg'])
            if qface_key is not None:
                self.q_face = _mask_to_256(z[qface_key][:n], n, 'q_face_mask')
            qmk = _pick(z, ['q_mode'])
            if qmk is not None:
                self.q_mode = np.asarray(z[qmk][:n]).astype(np.float32)
            elif self.q_fg is None and self.fg is None:
                self.q_mode = np.ones(n, np.float32)  # Q 标签满格
        if 'q_valid' in z.files:
            qv = np.asarray(z['q_valid'][:n]).astype(bool)
            self.q_valid = qv
            print(f'q_valid {qv.sum()}/{n} ({qv.mean()*100:.1f}%)'
                  + ('；q_valid=0 的样本 q_x 为原图，--q-label 下 gt=原图（恒等）'
                     if q_label else ''), flush=True)
        else:
            self.q_valid = None
        if 'landmarks' in z.files:
            self.landmarks = np.asarray(z['landmarks'][:n], dtype=np.float32)
            assert self.landmarks.shape == (n, 5, 2), self.landmarks.shape
            self.landmark_valid = np.asarray(z['landmark_valid'][:n]).astype(bool) \
                if 'landmark_valid' in z.files else np.ones(n, bool)
            print(f'landmarks valid {self.landmark_valid.sum()}/{n} '
                  f'({self.landmark_valid.mean()*100:.1f}%) 五官加权开启', flush=True)
        else:
            self.landmarks = np.zeros((n, 5, 2), np.float32)
            self.landmark_valid = np.zeros(n, bool)
            print('WARNING npz 无 landmarks，五官加权/眼部指标退化为 0', flush=True)
        z.close()
        print(f'face data {n} imgs @{input_size} loaded {time.time()-t0:.1f}s '
              f'train {(self.split==0).sum()} val {(self.split==1).sum()} '
              f'fg={"yes" if self.fg is not None else "full"} '
              f'q_label={q_label}', flush=True)


class ReplayData:
    """旧域回放：beadnet_v3.npz 的 x(192)/fg/split/dom/mode，batch 时放大 384。"""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        self.x = z['x']; self.fg = z['fg']; self.split = z['split']; self.dom = z['dom']
        self.mode = z['mode'] if 'mode' in z.files else None
        z.close()
        print(f'replay data x={self.x.shape} train {(self.split==0).sum()} '
              f'val {(self.split==1).sum()}', flush=True)


def _feat_frac(landmarks, valid, gh, gw, dev):
    """landmarks [B,5,2]归一化(右眼/左眼/鼻/右嘴角/左嘴角) -> (feat,eye) [B,gh,gw]。

    椭圆半径以眼距 d 为尺: 眼 rx=.30d ry=.17d, 眉(眼上方.24d) rx=.32d ry=.11d,
    嘴 rx=.38d ry=.15d。软边: 1-(r^2) 截断。无效/眼距退化 -> 全0。
    """
    B = len(landmarks)
    ys = (torch.arange(gh, device=dev) + .5) / gh
    xs = (torch.arange(gw, device=dev) + .5) / gw
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    feat = torch.zeros(B, gh, gw, device=dev); eye = torch.zeros_like(feat)
    lm = torch.tensor(np.asarray(landmarks), dtype=torch.float32, device=dev)
    for i in range(B):
        if not valid[i]:
            continue
        re_, le, nose, rm, lmth = lm[i]
        d = float(torch.linalg.norm(le - re_))
        if not (0.02 < d < 0.6):
            continue
        parts = []
        for c in (re_, le):  # 眼
            parts.append((c, .30 * d, .17 * d, True))
            parts.append((c + torch.tensor([0., -.24 * d], device=dev),
                          .32 * d, .11 * d, False))  # 眉
        parts.append(((rm + lmth) / 2, .38 * d, .15 * d, False))  # 嘴
        for c, rx, ry, is_eye in parts:
            r2 = ((xx - c[0]) / rx) ** 2 + ((yy - c[1]) / ry) ** 2
            v = (1 - r2).clamp(0, 1)
            feat[i] = torch.maximum(feat[i], v)
            if is_eye:
                eye[i] = torch.maximum(eye[i], v)
    return feat, eye


def make_batch(items, face, replay, grid, dev, input_size,
               target_mode='area', softmin_beta=0.15,
               softmin_strength=0.6, softmin_cap=20.0,
               eye_radius_scale=1.0):
    """items: [(kind, idx)] kind 0=face 1=replay。

    返回 x, gt_lab, fg, face_frac, mode, feat_frac, eye_frac。face_frac 为面部掩码面积池化到
    网格的软占比（回放=0）；gt 在 --q-label 时来自 Q 版标签，输入不变。
    target_mode 只影响由图片构造的 gt；q_lab 是已落盘的 Lab，直接插值。
    验证/评估始终按 area 目标口径计算，保证与 v3.3 数字可比。
    """
    gh, gw = grid if isinstance(grid, (tuple, list)) else (grid, grid)
    xs, gt_imgs, gt_labs, lab_idx, fgs, faces, modes = [], [], [], [], [], [], []
    for kind, idx in items:
        if kind == 0:
            xs.append(torch.tensor(face.x[idx].transpose(2, 0, 1).astype(np.float32)))
            if face.q_label and face.q_x is not None:
                gt_imgs.append(torch.tensor(
                    face.q_x[idx].transpose(2, 0, 1).astype(np.float32)))
            elif face.q_label and face.q_lab is not None:
                gt_imgs.append(None)
                lab_idx.append(len(xs) - 1)
                gt_labs.append(torch.tensor(
                    face.q_lab[idx].astype(np.float32)).permute(2, 0, 1))
            else:
                gt_imgs.append(xs[-1])
            fg_arr = face.q_fg if (face.q_label and face.q_fg is not None) else face.fg
            mode_v = float(face.q_mode[idx]) if (face.q_label and face.q_mode is not None) \
                else float(face.mode[idx])
            if fg_arr is None or mode_v == 1:
                fgs.append(torch.ones(1, 256, 256))
            else:
                fgs.append(torch.tensor(fg_arr[idx].astype(np.float32))[None])
            face_arr = face.q_face if (face.q_label and face.q_face is not None) \
                else face.face
            faces.append(torch.tensor(face_arr[idx].astype(np.float32))[None])
            modes.append(mode_v)
        else:
            x192 = torch.tensor(replay.x[idx].transpose(2, 0, 1).astype(np.float32))[None]
            up = F.interpolate(x192, size=(input_size, input_size),
                               mode='bilinear', align_corners=False)[0]
            xs.append(up); gt_imgs.append(up)
            fgs.append(torch.tensor(replay.fg[idx].astype(np.float32))[None])
            faces.append(torch.zeros(1, 256, 256))
            modes.append(float(replay.mode[idx]) if replay.mode is not None else 0.0)
    xf = torch.stack(xs).to(dev) / 255.0
    # landmarks 先拼好，target pooling 要用眼区；q_lab 不参与池化。
    lms = np.zeros((len(items), 5, 2), np.float32); lmv = np.zeros(len(items), bool)
    for j, (kind, idx) in enumerate(items):
        if kind == 0:
            lms[j] = face.landmarks[idx]; lmv[j] = face.landmark_valid[idx]
    # gt_lab 逐样本拼装：图源走目标池化；q_lab 源插值 Lab。
    gt_lab = torch.zeros(len(xs), gh, gw, 3, device=dev)
    img_idx = [i for i, g in enumerate(gt_imgs) if g is not None]
    if img_idx:
        gt_t = torch.stack([gt_imgs[i] for i in img_idx]).to(dev)
        gt_lab[img_idx] = target_lab_from_rgb(
            gt_t, (gh, gw),
            landmarks=lms[img_idx], valid=lmv[img_idx],
            mode=target_mode, softmin_beta=softmin_beta,
            softmin_strength=softmin_strength, softmin_cap=softmin_cap,
            eye_radius_scale=eye_radius_scale)
    if gt_labs:
        gt_lab[lab_idx] = F.interpolate(
            torch.stack(gt_labs).to(dev), size=(gh, gw),
            mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
    fg = torch.stack([F.interpolate(f[None].to(dev), size=(gh, gw), mode='area')[0, 0]
                      for f in fgs])
    fg = (fg > 0.5).float()
    face_frac = torch.stack([
        F.interpolate(f[None].to(dev), size=(gh, gw), mode='area')[0, 0]
        for f in faces]).clamp(0, 1)
    feat_frac, eye_frac = _feat_frac(lms, lmv, gh, gw, dev)
    return xf, gt_lab, fg, face_frac, torch.tensor(modes, device=dev), feat_frac, eye_frac


@torch.no_grad()
def evaluate(model, items, face, replay, dev, grid, input_size, batch=4, groups=None):
    """整体 ΔE / 面部 ΔE（face_frac>=0.5 的格）/ fgIoU，逐图平均。

    前向走 fp16 autocast（T4 显存），ΔE 以 fp32 计算。
    """
    model.eval()
    buckets = {}
    face_des = []; eye_des = []; eye_crs = []; eye_darks = []
    for i in range(0, len(items), batch):
        b = items[i:i + batch]
        x, gt, fgt, face_frac, mode, feat_frac, eye_frac = make_batch(b, face, replay, grid, dev, input_size)
        av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
            lab, fg_logit, _ = model(x, av, grid, mode, torch.zeros(len(b), device=dev))
        d = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())
        m = fgt > 0.5
        fm = m & (face_frac >= 0.5)
        fgp = fg_logit.float() > 0
        inter = (fgp & m).sum(dim=(1, 2)).float()
        union = (fgp | m).sum(dim=(1, 2)).float().clamp(min=1)
        iou = inter / union
        des = (d * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp(min=1)
        fdes = (d * fm).sum(dim=(1, 2)) / fm.sum(dim=(1, 2)).clamp(min=1)
        em = m & (eye_frac >= 0.3)
        for j in range(len(b)):
            if m[j].sum() == 0:
                continue
            if fm[j].sum() > 0:
                face_des.append(float(fdes[j]))
            if em[j].sum() >= 2:
                eye_des.append(float(d[j][em[j]].mean()))
                gl = gt[j][..., 0][em[j]].float(); pl = lab[j, 0][em[j]].float()
                if float(gl.std()) > 1e-3:
                    eye_crs.append(float(pl.std() / gl.std()))
                eye_darks.append(float(gl.min() - pl.min()))
            k = groups[b[j][1]] if groups is not None else 'all'
            buckets.setdefault(k, [[], []])
            buckets[k][0].append(float(des[j])); buckets[k][1].append(float(iou[j]))
    model.train()
    allDE = [v for k in buckets for v in buckets[k][0]]
    allIOU = [v for k in buckets for v in buckets[k][1]]
    res = {"dE": float(np.mean(allDE)) if allDE else float("nan"),
           "face_dE": float(np.mean(face_des)) if face_des else float("nan"),
           "n_face": len(face_des),
           "eye_dE": float(np.mean(eye_des)) if eye_des else float("nan"),
           "eye_contrast": float(np.mean(eye_crs)) if eye_crs else float("nan"),
           "eye_dark": float(np.mean(eye_darks)) if eye_darks else float("nan"),
           "n_eye": len(eye_des),
           "iou": float(np.mean(allIOU)) if allIOU else float("nan")}
    if groups is not None:
        res["per_group"] = {str(k): dict(dE=round(float(np.mean(v[0])), 2),
                                         iou=round(float(np.mean(v[1])), 3), n=len(v[0]))
                            for k, v in sorted(buckets.items(), key=lambda kv: str(kv[0]))}
    return res


def sample_grid(rng):
    r = rng.random()
    if r < 0.20:
        return int(rng.choice([29, 32, 32]))
    if r < 0.65:
        return int(rng.choice([40, 48, 52, 52, 58, 64]))
    if r < 0.85:
        return int(rng.choice([78, 78, 64]))
    if r < 0.90:
        return int(rng.choice([87, 104]))
    return (int(rng.choice([32, 40, 48, 58])), int(rng.choice([40, 52, 60, 78])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=2, help='Kaggle T4 默认 2')
    ap.add_argument('--grad-accum', type=int, default=1,
                    help='梯度累积步数（有效 batch=batch*accum，默认 1 不累积）')
    ap.add_argument('--lr', type=float, default=2e-5, help='v3.5 推荐从头微调 lr=2e-5')
    ap.add_argument('--input-size', type=int, default=384)
    ap.add_argument('--face-npz', '--real-npz', dest='face_npz',
                    default=os.path.join(ROOT, 'beadnet_face_v3.npz'),
                    help='真人 face npz（含 face 框/掩码）')
    ap.add_argument('--images', '--images512', dest='images',
                    default=os.path.join(ROOT, 'images512'),
                    help='npz 无图数组时按 files 从此目录读图')
    ap.add_argument('--files-json', default=os.path.join(ROOT, 'face_files.json'))
    ap.add_argument('--replay-data', default=os.path.join(ROOT, 'beadnet_v3.npz'),
                    help='旧域 npz；不存在则跳过回放并警告')
    ap.add_argument('--replay-ratio', type=float, default=0.35,
                    help='回放占每 epoch 样本比例，默认 0.35，0=不回放')
    ap.add_argument('--fg-weight', type=float, default=5.0)
    ap.add_argument('--face-weight', type=float, default=3.0,
                    help='面部区域 loss 权重倍数，默认 3')
    ap.add_argument('--feat-weight', type=float, default=6.0,
                    help='五官(眼/眉/嘴)区域 loss 额外权重倍数，默认 6（眼格总约x8）')
    ap.add_argument('--target-pool', choices=('area', 'center', 'eye_center', 'eye_softmin'),
                    default='eye_softmin',
                    help='训练目标构造；area=v3.3 基线，其余为单变量实验臂')
    ap.add_argument('--softmin-beta', type=float, default=0.15,
                    help='soft-min 锐度，0.01..0.30；越大越接近取最暗像素')
    ap.add_argument('--softmin-strength', type=float, default=0.6,
                    help='眼区向 soft-min 混合的比例 0..1，默认 0.6')
    ap.add_argument('--softmin-cap', type=float, default=20.0,
                    help='单格 L* 最多压暗多少，防眼窝发黑，默认 20')
    ap.add_argument('--eye-radius-scale', type=float, default=1.0)
    ap.add_argument('--eye-contrast-target', type=float, default=1.15,
                    help='best 选择里的眼部对比度目标，默认 1.15')
    ap.add_argument('--eye-dark-penalty', type=float, default=0.10,
                    help='best 选择里对“眼珠不够黑”的惩罚系数，默认 0.10')
    ap.add_argument('--q-label', action='store_true',
                    help='Q 版标签模式：gt 用 npz 的 q_x/q_lab，输入仍为真人图')
    ap.add_argument('--box-canvas', type=int, default=512,
                    help='face 框为像素坐标时的画布边长（归一化坐标忽略此项）')
    ap.add_argument('--init', default='', help='v3.3.0-face best.pt；T4 实验必须提供')
    ap.add_argument('--allow-random-init', action='store_true',
                    help='仅本地冒烟：允许不提供 --init 从随机权重开跑')
    ap.add_argument('--resume', default='', help='断点续训（含 opt/epoch）')
    ap.add_argument('--out', default='', help='best 权重路径（默认 v35_<arm>_best.pt）')
    ap.add_argument('--last', default='', help='last 权重路径（默认 v35_<arm>_last.pt）')
    ap.add_argument('--eval-every', type=int, default=1)
    ap.add_argument('--eval-batch', type=int, default=4)
    ap.add_argument('--replay-eval-n', type=int, default=200,
                    help='旧域哨兵评估样本数（CPU冒烟可调小，如8）')
    ap.add_argument('--limit', type=int, default=0, help='冒烟：只载前 N 张真人图')
    ap.add_argument('--max-steps', type=int, default=0, help='每 epoch 优化步上限（冒烟）')
    ap.add_argument('--fixed-grid', type=int, default=0,
                    help='>0 时训练网格固定为此值（冒烟/调试，默认 0=采样）')
    ap.add_argument('--save-epoch-weights', action='store_true',
                    help='每个 eval epoch 另存纯模型权重，便于人工挑候选（不用于续训）')
    ap.add_argument('--no-grad-ckpt', action='store_true', help='关闭 model.tr 梯度检查点')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    if not args.init and not args.resume and not args.allow_random_init:
        raise SystemExit('拒绝随机初始化：T4 实验必须 --init v3.3.0-face best.pt '
                         '（本地冒烟才可加 --allow-random-init）')
    if args.resume and not os.path.exists(args.resume):
        raise FileNotFoundError(f'--resume 不存在: {args.resume}')

    suffix = f'_{args.target_pool}' + ('_q' if args.q_label else '')
    args.out = args.out or os.path.join(ROOT, f'beadformer_v35{suffix}_best.pt')
    args.last = args.last or os.path.join(ROOT, f'beadformer_v35{suffix}_last.pt')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    setup_cuda(dev)
    print(f'config batch={args.batch} accum={args.grad_accum} lr={args.lr} '
          f'epochs={args.epochs} input={args.input_size} fp16={dev == "cuda"} '
          f'target_pool={args.target_pool} beta={args.softmin_beta} '
          f'strength={args.softmin_strength} cap={args.softmin_cap} '
          f'face_weight={args.face_weight} feat_weight={args.feat_weight} q_label={args.q_label} '
          f'replay_ratio={args.replay_ratio}', flush=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    face = FaceData(args.face_npz, args.images, args.files_json,
                    args.input_size, args.limit, q_label=args.q_label,
                    box_canvas=args.box_canvas, seed=args.seed)
    replay = None
    if args.replay_ratio > 0 and os.path.exists(args.replay_data):
        replay = ReplayData(args.replay_data)
    else:
        print(f'WARNING no replay data at {args.replay_data}，只靠低 lr 防遗忘', flush=True)

    face_tr = [(0, int(i)) for i in np.where(face.split == 0)[0]]
    face_va = [(0, int(i)) for i in np.where(face.split == 1)[0]]
    if not face_tr:
        raise ValueError('真人 train 集为空，查 split')
    replay_tr = [(1, int(i)) for i in np.where(replay.split == 0)[0]] if replay else []
    replay_va = [(1, int(i)) for i in np.where(replay.split == 1)[0][:args.replay_eval_n]] if replay else []
    n_replay_ep = int(len(face_tr) * args.replay_ratio / max(1 - args.replay_ratio, 1e-6)) \
        if replay else 0
    print(f'face train {len(face_tr)} val {len(face_va)} | replay/epoch {n_replay_ep} '
          f'(pool {len(replay_tr)})', flush=True)

    lab_pal = _palette.LAB.astype(np.float64)
    pal_t = torch.tensor(lab_pal, dtype=torch.float32, device=dev)
    TIERS = [24, 48, 72, 96, 120, 221, 264, 291]
    tier_avail = {}
    sp = _palette.find('sets.npz')
    if sp:
        _s = np.load(sp)
        for t in TIERS:
            tier_avail[t] = _s[f'avail_{t}'].copy()

    model = BeadFormerV2(lab_pal).to(dev)
    if not args.no_grad_ckpt:
        enable_tr_grad_checkpoint(model)
    # fg 头重点：lr x3；其余 lr
    fg_params = list(model.fg_head.parameters())
    fg_ids = {id(p) for p in fg_params}
    base_params = [p for p in model.parameters() if id(p) not in fg_ids]
    opt = torch.optim.AdamW([
        {'params': base_params, 'lr': args.lr},
        {'params': fg_params, 'lr': args.lr * 3},
    ], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = make_grad_scaler(dev)
    start_ep, best = 0, float('inf')
    if args.init and os.path.exists(args.init):
        ck = torch.load(args.init, map_location=dev)
        sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f'init weights {args.init} missing={missing} unexpected={unexpected}', flush=True)
        if missing or unexpected:
            raise RuntimeError(
                f'v3.3 init 权重键不匹配: missing={missing} unexpected={unexpected}')
    elif args.init:
        raise FileNotFoundError(f'--init 不存在: {args.init}（不要静默随机开跑）')
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=dev)
        if isinstance(ck, dict) and 'model' in ck:
            model.load_state_dict(ck['model'])
            if 'opt' in ck:
                try: opt.load_state_dict(ck['opt'])
                except Exception: pass
            if 'scaler' in ck:
                try: scaler.load_state_dict(ck['scaler'])
                except Exception: pass
            start_ep = int(ck.get('epoch', 0)); best = float(ck.get('best', float('inf')))
            print(f'resumed {args.resume} @ep{start_ep} best={best:.3f}', flush=True)
    print('params', round(sum(p.numel() for p in model.parameters()) / 1e6, 2), 'M', flush=True)
    epoch_dir = os.path.join(
        os.path.dirname(args.out) or ROOT,
        f'epochs_v35_{args.target_pool}' + ('_q' if args.q_label else ''))
    if args.save_epoch_weights:
        os.makedirs(epoch_dir, exist_ok=True)
        print(f'per-epoch model weights -> {epoch_dir}', flush=True)

    def score_of(ev):
        s = ev['dE'] + 2 * (1 - ev['iou'])
        if np.isfinite(ev.get('face_dE', float('nan'))):
            s += 0.5 * ev['face_dE']
        if np.isfinite(ev.get('eye_dE', float('nan'))):
            s += 0.5 * ev['eye_dE']
        if np.isfinite(ev.get('eye_contrast', float('nan'))):
            s += 2.0 * max(0.0, args.eye_contrast_target - ev['eye_contrast'])
        if np.isfinite(ev.get('eye_dark', float('nan'))):
            # eye_dark = gt_min_L - pred_min_L; positive means the eye is not
            # dark enough.  Do not reward darker-than-gt, only penalise deficit.
            s += args.eye_dark_penalty * max(0.0, ev['eye_dark'])
        return s

    def run_eval(tag):
        if not face_va:
            print(f'{tag} 无 val 集，跳过评估', flush=True)
            return {"dE": float('nan'), "face_dE": float('nan'), "eye_dE": float('nan'),
                    "eye_contrast": float('nan'), "eye_dark": float('nan'), "iou": float('nan')}
        groups = None
        if face.cat is not None:
            groups = {i: face.cat_names[int(face.cat[i])]
                      if face.cat_names and int(face.cat[i]) < len(face.cat_names)
                      else str(int(face.cat[i])) for _, i in face_va}
        ev52 = evaluate(model, face_va, face, replay, dev, 52, args.input_size,
                        batch=args.eval_batch, groups=groups)
        ev78 = evaluate(model, face_va, face, replay, dev, 78, args.input_size,
                        batch=args.eval_batch)
        msg = (f"{tag} faceVAL52 ΔE={ev52['dE']:.2f} faceΔE={ev52['face_dE']:.2f}"
               f"(n={ev52['n_face']}) eyeΔE={ev52['eye_dE']:.2f} "
               f"eyeContrast={ev52['eye_contrast']:.2f} eyeDark={ev52['eye_dark']:.1f}"
               f"(n={ev52['n_eye']}) fgIoU={ev52['iou']:.3f} | "
               f"VAL78 ΔE={ev78['dE']:.2f} faceΔE={ev78['face_dE']:.2f} "
               f"eyeΔE={ev78['eye_dE']:.2f} eyeContrast={ev78['eye_contrast']:.2f} "
               f"fgIoU={ev78['iou']:.3f}")
        if replay_va:
            evr = evaluate(model, replay_va, face, replay, dev, 32, args.input_size,
                           batch=args.eval_batch)
            msg += f" | replayVAL32 ΔE={evr['dE']:.2f} fgIoU={evr['iou']:.3f}"
        print(msg, flush=True)
        for k, v in ev52.get('per_group', {}).items():
            print(f"    {k:12s} dE={v['dE']:6.2f} iou={v['iou']:.3f} n={v['n']}", flush=True)
        return ev52

    ev = run_eval(f'ep{start_ep}')
    if start_ep == 0 and np.isfinite(score_of(ev)):
        best = min(best, score_of(ev))

    t0, nan_skips = time.time(), 0
    best_saved = False
    for ep in range(start_ep, args.epochs):
        model.train()
        items = list(face_tr)
        if replay and n_replay_ep:
            pick = rng.choice(len(replay_tr), size=min(n_replay_ep, len(replay_tr)),
                              replace=False)
            items += [replay_tr[int(i)] for i in pick]
        rng.shuffle(items)
        tot = {'loss': 0.0, 'dE': 0.0, 'face_dE': 0.0, 'fg': 0.0, 'ce': 0.0}
        steps = micro = accum_cnt = 0
        opt.zero_grad(set_to_none=True)

        def optimizer_step():
            nonlocal nan_skips, steps, accum_cnt
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
                accum_cnt = 0
                if scaler.is_enabled():
                    scaler.update(new_scale=max(scaler.get_scale() * 0.5, 1.0))
                return False
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            steps += 1; accum_cnt = 0
            return True

        for i in range(0, len(items), args.batch):
            if args.max_steps and steps >= args.max_steps:
                break
            b = items[i:i + args.batch]
            B = len(b)
            grid = args.fixed_grid if args.fixed_grid else sample_grid(rng)
            gh, gw = grid if isinstance(grid, tuple) else (grid, grid)
            x, gt, fgt, face_frac, mode_t, feat_frac, eye_frac = make_batch(
                b, face, replay, grid, dev, args.input_size,
                target_mode=args.target_pool,
                softmin_beta=args.softmin_beta,
                softmin_strength=args.softmin_strength,
                softmin_cap=args.softmin_cap,
                eye_radius_scale=args.eye_radius_scale)
            if tier_avail:
                tier = int(rng.choice(TIERS))
                av_np = np.tile(tier_avail[tier], (B, 1)).copy()
                for j in range(B):
                    cand = np.where(av_np[j])[0]
                    if len(cand) > 10:
                        ex = rng.choice(cand, size=int(rng.integers(0, 6)), replace=False)
                        av_np[j, ex] = False
                av = torch.tensor(av_np, device=dev)
                budget_t = torch.full((B,), float(tier), device=dev)
                near = torch.stack([
                    torch.where(av[j])[0][
                        ((gt[j].reshape(-1, 1, 3) -
                          pal_t[torch.where(av[j])[0]].reshape(1, -1, 3)) ** 2).sum(-1).argmin(1)
                    ].reshape(gh, gw) for j in range(B)])
            else:
                av = torch.ones(B, 291, dtype=torch.bool, device=dev)
                budget_t = torch.zeros(B, device=dev)
                near = ((gt.reshape(-1, 1, 3) - pal_t.reshape(1, -1, 3)) ** 2
                        ).sum(-1).argmin(1).reshape(B, gh, gw)
            # fp16 autocast 前向（T4 无 bf16）；loss 全部 fp32 算
            with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
                lab, fg_logit, logits = model(x, av, grid, mode_t, budget_t)
            with torch.autocast('cuda', enabled=False):
                m = fgt > 0.5
                w = 1.0 + (args.face_weight - 1.0) * face_frac + (args.feat_weight - 1.0) * feat_frac  # 面部x3+五官x6
                dE_map = ciede2000_torch(lab.permute(0, 2, 3, 1).float(), gt.float())
                if m.any():
                    loss_dE = (w[m] * dE_map[m]).sum() / w[m].sum().clamp(min=1e-6)
                    ce_map = F.cross_entropy(
                        logits.float().permute(0, 2, 3, 1).reshape(-1, 291),
                        near.reshape(-1), reduction='none').reshape(B, gh, gw)
                    ce = (w[m] * ce_map[m]).sum() / w[m].sum().clamp(min=1e-6)
                else:
                    loss_dE = lab.sum() * 0.0; ce = lab.sum() * 0.0
                bce_map = F.binary_cross_entropy_with_logits(
                    fg_logit.float(), fgt, reduction='none')
                bce = (w * bce_map).sum() / w.sum().clamp(min=1e-6)
                p = torch.sigmoid(fg_logit.float())
                dice = 1 - (2 * (p * fgt).sum(dim=(1, 2)) + 1) / \
                       (p.sum(dim=(1, 2)) + fgt.sum(dim=(1, 2)) + 1)
                loss_fg = bce + dice.mean()
                loss = loss_dE + args.fg_weight * loss_fg + 0.3 * ce
                fm = m & (face_frac >= 0.5)
                face_dE_v = float(dE_map[fm].detach().mean()) if fm.any() else float('nan')
            if not torch.isfinite(loss):
                nan_skips += 1
                opt.zero_grad(set_to_none=True); accum_cnt = 0
                continue
            scaler.scale(loss / args.grad_accum).backward()
            accum_cnt += 1; micro += 1
            tot['loss'] += loss.item(); tot['dE'] += loss_dE.item()
            tot['fg'] += loss_fg.item(); tot['ce'] += ce.item()
            if np.isfinite(face_dE_v):
                tot['face_dE'] += face_dE_v
            if micro == 1:
                print(f'  first micro ok grid={grid} loss={loss.item():.3f} '
                      f'ΔE={loss_dE.item():.2f} faceΔE={face_dE_v:.2f} '
                      f'fg={loss_fg.item():.3f} face_frac={float(face_frac.mean()):.3f}',
                      flush=True)
            if accum_cnt >= args.grad_accum:
                if optimizer_step() and steps == 1:
                    print(f'  first step ok scaler={scaler.get_scale():.0f}', flush=True)
        if accum_cnt > 0 and not (args.max_steps and steps >= args.max_steps):
            optimizer_step()  # epoch 末尾不足 accum 的尾巴也更新
        sched.step()
        print(f"ep{ep+1} t{time.time()-t0:.0f}s steps{steps} micro{micro} skips{nan_skips} "
              f"loss{tot['loss']/max(micro,1):.3f} ΔE{tot['dE']/max(micro,1):.2f} "
              f"faceΔE{tot['face_dE']/max(micro,1):.2f} "
              f"fg{tot['fg']/max(micro,1):.3f} ce{tot['ce']/max(micro,1):.3f}", flush=True)
        if dev == 'cuda':
            print(f"  cuda mem alloc {torch.cuda.memory_allocated()/2**30:.2f}GiB "
                  f"peak {torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            ev = run_eval(f'  VAL ep{ep+1}')
            score = score_of(ev)
            ck = dict(model=model.state_dict(), opt=opt.state_dict(),
                      scaler=scaler.state_dict(), epoch=ep + 1, best=best,
                      input_size=args.input_size, q_label=args.q_label,
                      face_weight=args.face_weight, feat_weight=args.feat_weight,
                      target_pool=args.target_pool, softmin_beta=args.softmin_beta,
                      softmin_strength=args.softmin_strength,
                      softmin_cap=args.softmin_cap,
                      eye_radius_scale=args.eye_radius_scale)
            torch.save(ck, args.last)
            if args.save_epoch_weights:
                torch.save(dict(model=model.state_dict(), epoch=ep + 1,
                                target_pool=args.target_pool,
                                val=ev), os.path.join(epoch_dir, f'ep{ep + 1}.pt'))
            if np.isfinite(score) and score < best:
                best = score; ck['best'] = best; best_saved = True
                torch.save(ck, args.out)
                print(f'  new best score={best:.3f} (dE52={ev["dE"]:.2f} '
                      f'face_dE52={ev["face_dE"]:.2f} iou={ev["iou"]:.3f}) '
                      f'-> {args.out}', flush=True)
    print(f'done best score={best:.3f} skips={nan_skips} '
          f"best_file={'saved '+args.out if best_saved else 'not written (no epoch beat ep0/resume baseline; init weights remain best)'} "
          f'last={args.last}', flush=True)


if __name__ == '__main__':
    main()
