# -*- coding: utf-8 -*-
"""BeadFormer v3 接入层：把新模型挂到现有前端 /api/ai/pixelart。

设计原则：**不改前端**。前端 (web/js/app.js) 只认这几个字段：
    { w, h, png, outlinePng, bgProb, fgRatio, colors }
所以这里保持完全相同的返回契约，只把内部实现从"OutlineNet + K-means 填色"
换成本项目训练的 BeadFormer v3（连续 Lab + 前景）+ 结构化色卡选豆 + 物理修复。

启用方式：环境变量 BEADNET_DIR 指向 beadnet 工作目录（含权重与 beadcore），
默认 D:\\Atry\\beadnet 或 C:\\Users\\HP\\Desktop\\Atry\\beadnet。
导入失败时 server.py 会自动回退到旧管线，不会把服务弄挂。
"""
import base64
import io
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDS = [os.environ.get('BEADNET_DIR', ''),
          r'C:\Users\HP\Desktop\Atry\beadnet',
          r'D:\Atry\beadnet']
BEADNET = next((p for p in _CANDS if p and os.path.isdir(p)), None)

_state = {'ok': False, 'err': '', 'model': None, 'pal': None,
          'pretty': '', 'device': '', 'gen': None}

# 与 core.js BEAD_SPECS['2.6'] 对齐，仅用于返回物理量
_BEAD = dict(mm=2.6, hole=1.2, height=2.6, density=0.93, pitch=2.6,
             boardCols=25, boardRows=25, ratePerMin=25, packCount=1000)


def _lazy():
    """首次调用才加载 torch / 权重（避免服务启动就卡住）"""
    if _state['model'] is not None or _state['err']:
        return _state
    if not BEADNET:
        _state['err'] = 'BEADNET_DIR 未找到'
        return _state
    try:
        if BEADNET not in sys.path:
            sys.path.insert(0, BEADNET)
        import torch
        from model_v2 import BeadFormerV2
        import palette_struct as ps
        import beadcore as bc

        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        ck_path = os.path.join(BEADNET, 'beadformer_v3.pt')
        if not os.path.exists(ck_path):
            raise FileNotFoundError(ck_path)

        pal = ps.build_mard291(verify=False)
        model = BeadFormerV2(pal.lab).to(dev)
        ck = torch.load(ck_path, map_location=dev)
        model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck,
                              strict=False)
        model.eval()

        avail = np.ones(len(pal), bool)
        _state.update(model=model, pal=pal, bc=bc, ps=ps, torch=torch, dev=dev,
                      avail=avail, ck=ck_path,
                      pretty=f'BeadFormer v3 · {dev.upper()} · {len(pal)} 色 · '
                             f'ΔE0.83/fgIoU0.943')
        _state['ok'] = True
    except Exception as e:
        import traceback
        traceback.print_exc()
        _state['err'] = f'{type(e).__name__}: {e}'
    return _state


def status():
    st = _lazy()
    return {'ok': st['ok'], 'error': st['err'], 'desc': st.get('pretty', ''),
            'weights': st.get('ck', ''), 'device': st.get('dev', ''),
            'torch': getattr(st.get('torch'), '__version__', '')}


def _squareify_rgb(im):
    """与训练完全一致的预处理：透明图补白边 / 不透明图居中裁方 → 返回 (rgb192, fg_from_alpha)"""
    from PIL import Image
    arr = np.array(im.convert('RGBA'))
    has_alpha = bool((arr[..., 3] < 250).any())
    w, h = im.size
    if has_alpha:
        side = max(w, h)
        canvas = Image.new('RGBA', (side, side), (255, 255, 255, 255))
        canvas.paste(im, ((side - w) // 2, (side - h) // 2), im)
        im2 = canvas
        # 原始 alpha（补白前）缩到格数，作为"是否用模型预测前景"的依据
        a = arr[..., 3]
        pad = np.zeros((side, side), np.uint8)
        y0, x0 = (side - h) // 2, (side - w) // 2
        pad[y0:y0 + h, x0:x0 + w] = a
        return im2.convert('RGB'), pad
    side = min(w, h)
    im2 = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    return im2.convert('RGB'), None


def ai_pixelart(img_bytes, size=32, k=24, keep_bg=False):
    """任意图 -> 拼豆色号矩阵 -> RGBA 像素图（与旧 ai_pixelart 同契约）"""
    from PIL import Image
    st = _lazy()
    if not st['ok']:
        raise RuntimeError('BeadFormer 不可用: ' + st['err'])
    torch, model, pal, bc = st['torch'], st['model'], st['pal'], st['bc']

    size = size if size in (29, 32, 64) else 32
    grid = 32 if size == 64 else size

    im = Image.open(io.BytesIO(img_bytes)).convert('RGBA')
    rgb, alpha_src = _squareify_rgb(im)
    x = np.array(rgb.resize((192, 192), Image.LANCZOS)).astype(np.float32) / 255.0
    xt = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(st['dev'])
    av = torch.from_numpy(st['avail'])[None].to(st['dev'])
    mode = torch.ones(1, device=st['dev']) if alpha_src is None else torch.zeros(1, device=st['dev'])
    with torch.no_grad():
        lab, fg_logit, _ = model(xt, av, grid, mode, torch.zeros(1, device=st['dev']))
    cell_lab = lab.permute(0, 2, 3, 1)[0].float().cpu().numpy().astype(np.float64)
    fg = fg_logit[0].cpu().numpy() > 0

    # 若原图带 alpha，用真实 alpha 兜底（模型前景 + 原始 alpha 取交集更稳）
    if alpha_src is not None:
        a32 = np.array(Image.fromarray(alpha_src).resize((grid, grid), Image.BOX)) > 128
        fg = fg & a32

    gen = bc.LabelGenV2(pal.lab, st['avail'], budget_colors=max(2, int(k)), smooth=False)
    out = gen.run(cell_lab, fg, image_id='api')
    idx, fg_r, rec = out['idx'], out['fg'], out['record']

    rgb_out = bc.render(idx, fg_r, pal.rgb.astype(np.uint8))
    if size == 64:                      # 与旧接口一致：64 是 32 的 2×2 展开
        rgb_out = np.repeat(np.repeat(rgb_out, 2, 0), 2, 1)
        fg_r = np.repeat(np.repeat(fg_r, 2, 0), 2, 1)

    out_rgba = np.zeros(rgb_out.shape[:2] + (4,), np.uint8)
    out_rgba[..., :3] = rgb_out
    out_rgba[..., 3] = 255 if keep_bg else np.where(fg_r, 255, 0)

    # 轮廓图沿用旧字段（2=边界/1=内部/0=背景），这里用前景边缘近似
    edge = np.zeros(fg_r.shape, np.uint8)
    edge[fg_r] = 1
    e = fg_r & ~(np.pad(fg_r, 1)[:-2, 1:-1] & np.pad(fg_r, 1)[2:, 1:-1]
                 & np.pad(fg_r, 1)[1:-1, :-2] & np.pad(fg_r, 1)[1:-1, 2:])
    edge[e] = 2
    outline = np.dstack([np.where(edge == 2, 255, np.where(edge == 1, 180, 40)).astype(np.uint8)] * 3
                        + [np.full(edge.shape, 255, np.uint8)])

    bom = pal.bom(idx)
    beads = int(fg_r.sum())
    unit = np.pi / 4 * (_BEAD['mm'] ** 2 - _BEAD['hole'] ** 2) * _BEAD['height'] / 1000 * _BEAD['density']
    return {
        'w': int(out_rgba.shape[1]), 'h': int(out_rgba.shape[0]),
        'png': _b64(out_rgba),
        'outlinePng': _b64(outline),
        'bgProb': 0.0 if alpha_src is not None else 1.0,
        'fgRatio': float(fg_r.mean()),
        'colors': int(rec['colors_used']),
        # 新增（前端不认识也不会坏）
        'beadnet': {
            'model': 'BeadFormer v3', 'grid': int(grid),
            'dE': float(rec['dE_after']), 'beads': beads,
            'grams': round(beads * unit, 2),
            'boards': int(np.ceil(grid / _BEAD['boardCols']) * np.ceil(grid / _BEAD['boardRows'])),
            'minutes': round(beads / _BEAD['ratePerMin'], 1),
            'unsupported': int(rec['constraints_after']['unsupported']),
            'articulation': int(rec['constraints_after']['articulation']),
            'bom': bom,
        },
    }


def _b64(arr_rgba):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr_rgba, 'RGBA').save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()
