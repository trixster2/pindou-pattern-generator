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

# 豆规格：对齐真实产品（Perler/Hama/Artkal 通用）
#   5mm  → 大方针板 29×29 钉，成品 29×5mm ≈ 14.5cm（Perler 官方 5.7in）
#   2.6mm→ 迷你方针板同为 29×29 钉，成品 29×2.6mm ≈ 7.5cm（细节翻倍、尺寸减半）
#   10mm → 大豆板 14×14 钉
# 关键：**板数按 29 对齐**，58×58=4 块、87×87=9 块，接缝才落在板边。
BEADS = {
    '2.6': dict(mm=2.6, hole=1.2, height=2.6, density=0.93, pitch=2.6,
                board=29, ratePerMin=25, packCount=1000, packGram=10,
                name='2.6mm 迷你豆', iron='120–150℃ · 每处 3–5 秒 · 单面'),
    '5': dict(mm=5.0, hole=2.5, height=5.0, density=0.93, pitch=5.0,
              board=29, ratePerMin=60, packCount=1000, packGram=68,
              name='5mm 标准豆', iron='120–150℃ · 每处 5–7 秒 · 可分区块'),
    '10': dict(mm=10.0, hole=5.0, height=10.0, density=0.93, pitch=10.0,
               board=14, ratePerMin=90, packCount=200, packGram=110,
               name='10mm 大豆', iron='110–140℃ · 每处 8–12 秒'),
}
_BEAD = BEADS['5']          # 默认 5mm（29 格最常见的产品配置）


def _phys(beads, grid, bead_key):
    """物理量：单颗重 = π/4·(D²−d²)·h × 密度；板数按 29 对齐。"""
    b = BEADS.get(str(bead_key), _BEAD)
    unit = (np.pi / 4 * (b['mm'] ** 2 - b['hole'] ** 2) * b['height']
            / 1000 * b['density'])
    side = b['board']
    bx = int(np.ceil(grid / side)); by = int(np.ceil(grid / side))
    return dict(beads=int(beads), grams=round(beads * unit, 2), unitGram=round(unit, 4),
                widthMm=round(grid * b['pitch'], 1), heightMm=round(grid * b['pitch'], 1),
                boards=bx * by, boardsX=bx, boardsY=by, boardSide=side,
                boardName=f'{side}×{side} 钉板',
                minutes=round(beads / b['ratePerMin'], 1),
                packs=int(np.ceil(beads / b['packCount'])),
                beadName=b['name'], beadMm=b['mm'], pitch=b['pitch'], iron=b['iron'])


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
    ph = _phys(beads, grid, '5')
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
            'grams': ph['grams'], 'boards': ph['boards'],
            'minutes': ph['minutes'], 'widthMm': ph['widthMm'], 'packs': ph['packs'],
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


# =====================================================================
#  专用前端接口：一次推理，返回全部 K 的成品（MergeTree 嵌套的红利）
# =====================================================================
_KS = [4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 96]


def sample_bytes(which='anime'):
    """给前端"示例图"按钮：**保留 alpha** 的真实图，这样去背景模式才有意义。

    anime → 从 anime-segmentation 的 parquet 取 target_rgba（自带 alpha）
    emoji → 本地 OpenMoji（自带 alpha）
    photo → 本地照片（无 alpha，走满格模式）
    """
    from PIL import Image
    import numpy as np
    if which == 'emoji':
        d = r'D:\Atry\pixelrow\emoji_raw'
        if os.path.isdir(d):
            import glob
            fs = sorted(glob.glob(os.path.join(d, '*.png')))
            if fs:
                # 优先挑一张干净、色彩丰富、无卡片底的表情
                prefer = ['woman-student_1f469', 'honeybee_1f41d', 'red-heart_2764',
                          'woman-singer_1f469', 'sun_2600']
                pick = None
                for p in prefer:
                    hit = [f for f in fs if p in os.path.basename(f)]
                    if hit:
                        pick = hit[0]; break
                if pick is None:
                    pick = fs[len(fs) // 3]
                buf = io.BytesIO()
                Image.open(pick).convert('RGBA').save(buf, format='PNG')
                return buf.getvalue()
    if which == 'anime':
        try:
            import glob
            import pyarrow.parquet as pq
            fs = sorted(glob.glob(os.path.join(BEADNET, 'animeseg', '*.parquet')))
            if fs:
                t = pq.ParquetFile(fs[0]).read_row_group(0).to_pydict()
                best, best_n = 0, -1
                for i in range(min(len(t['stem']), 24)):
                    im = Image.open(io.BytesIO(t['target_rgba'][i]['bytes'])).convert('RGBA')
                    a = np.array(im)
                    vis = a[a[..., 3] > 128][:, :3]
                    if len(vis) == 0:
                        continue
                    n = len(np.unique((vis // 24).astype(np.int32), axis=0))
                    if n > best_n:
                        best, best_n = i, n
                return t['target_rgba'][best]['bytes']
        except Exception:
            pass
    if which == 'photo':
        import glob
        fs = sorted(glob.glob(r'D:\doload\*.jpg'))
        if fs:
            buf = io.BytesIO()
            Image.open(fs[0]).convert('RGBA').save(buf, format='PNG')
            return buf.getvalue()
    # 兜底：数据集里的图（无 alpha）
    d = np.load(os.path.join(BEADNET, 'data', 'beadnet_v3.npz'))
    dom = {'anime': 0, 'toonout': 1, 'emoji': 2, 'composite': 3, 'photo': 4}.get(which, 0)
    ids = np.where((d['split'] == 2) & (d['dom'] == dom))[0]
    if len(ids) == 0:
        ids = np.where(d['split'] == 2)[0]
    buf = io.BytesIO()
    Image.fromarray(d['x'][int(ids[0])]).save(buf, format='PNG')
    return buf.getvalue()


def pattern(img_bytes, grid=32, ks=None, exclude=None, keep_bg=False, bead='5'):
    """参考图 → 结构化成品包：色号矩阵 + 全部 K 变体 + ΔE 曲线 + BOM + 物理量。

    关键：MergeTree 建一次树，任意 K 都是切面，所以滑杆切换不需要重新推理。
    """
    from PIL import Image
    st = _lazy()
    if not st['ok']:
        raise RuntimeError('BeadFormer 不可用: ' + st['err'])
    torch, model, pal, bc = st['torch'], st['model'], st['pal'], st['bc']

    grid = 32 if grid not in (29, 32) else grid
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
    if alpha_src is not None:
        a32 = np.array(Image.fromarray(alpha_src).resize((grid, grid), Image.BOX)) > 128
        fg = fg & a32
    if fg.sum() < 4:
        fg = np.ones_like(fg)

    avail = st['avail'].copy()
    if exclude:
        for c in exclude:
            hit = np.where(pal.codes == c)[0]
            if len(hit):
                avail[hit[0]] = False
    if not avail.any():
        avail = st['avail'].copy()

    tree = bc.MergeTree(cell_lab, fg, pal.lab, avail=avail)
    maxK = int(tree.curve()[0][0])
    want = [k for k in (ks or _KS) if k <= maxK]
    if not want:
        want = [maxK]

    variants = {}
    for K in want:
        reps = tree.reps_at(K)
        idx, _ = bc.match(cell_lab, fg, pal.lab, reps)
        idx = tree.shrink(idx, K)
        fg2, idx2, audit, t2 = bc.repair(idx, fg, cell_lab, pal.lab,
                                         avail=avail, subset=np.unique(reps))
        kept = fg & fg2 & (idx2 >= 0)
        dE = float(bc.ciede2000(cell_lab[kept], pal.lab[idx2[kept]]).mean()) if kept.any() else 0.0
        bom = pal.bom(idx2)
        beads = int(fg2.sum())
        ph = _phys(beads, grid, bead)
        # 干净版：并小块 + 去单点杂色（会牺牲一点 ΔE，但观感更"拼豆"）
        idx_c = bc.despeckle(idx2, fg2, 2, pal.lab)
        idx_c = bc.remove_stray(idx_c, fg2, pal.lab)
        kept_c = fg & fg2 & (idx_c >= 0)
        dE_c = (float(bc.ciede2000(cell_lab[kept_c], pal.lab[idx_c[kept_c]]).mean())
                if kept_c.any() else dE)
        changed = int((idx_c != idx2).sum())
        variants[str(K)] = dict(
            K=K, dE=round(dE, 2), colors=int(len(bom)), beads=beads,
            grams=ph['grams'],
            boards=ph['boards'], boardsX=ph['boardsX'], boardsY=ph['boardsY'],
            minutes=ph['minutes'], packs=ph['packs'],
            widthMm=ph['widthMm'], heightMm=ph['heightMm'],
            unsupported=int(t2['unsupported']), articulation=int(t2['articulation']),
            components=int(t2['components']), added=int(audit['added']),
            idx=[int(v) for v in idx2.reshape(-1)],
            # 干净版（前端"清理杂点"开关用）
            idxClean=[int(v) for v in idx_c.reshape(-1)],
            dEclean=round(dE_c, 2), cleaned=changed,
            bom=bom,
        )

    # 调色板 RGB（前端 canvas 直接用，不再传 PNG，省流量且能叠字）
    return dict(
        grid=int(grid), maxK=maxK, bead=str(bead), beadInfo=BEADS.get(str(bead), _BEAD),
        curve=[[k, round(v, 3)] for k, v in tree.curve()][:60],
        palette=dict(id=pal.id, name='MARD 291', n=len(pal),
                     rgb=[[int(c) for c in pal.rgb[i]] for i in range(len(pal))],
                     codes=[str(c) for c in pal.codes]),
        variants=variants,
        ks=want,
        meta=dict(mode='strip' if alpha_src is not None else 'full',
                  fgRatio=round(float(fg.mean()), 3),
                  bead=_BEAD, engine='BeadFormer v3'),
    )
