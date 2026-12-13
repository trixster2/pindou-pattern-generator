# -*- coding: utf-8 -*-
"""拼豆生成器本地服务。

  静态资源   GET  /            -> web/index.html
             GET  /js/xxx.js   -> web/js/xxx.js
  权重接口   GET  /api/ai/status       权重是否可用 + 文生像素画概念表
             POST /api/ai/pixelart     任意图 -> 轮廓(OutlineNet) + 自适应填色 -> 像素画
             POST /api/ai/text2pixel   文本 -> 32x32 像素画 (Text2Pixel)

权重全部来自 D:\\Atry\\pixelrow，推理在本机完成，不联网。
只用标准库 http.server，无需安装 Flask。
"""
import base64
import io
import json
import os
import sys
import traceback
import warnings

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, 'web')
PIXELROW = os.environ.get('PINDOU_PIXELROW', r'D:\Atry\pixelrow')
PORT = int(os.environ.get('PINDOU_PORT', '8770'))

MIME = {
    '.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8',
    '.png': 'image/png', '.svg': 'image/svg+xml', '.ico': 'image/x-icon',
}

# ---------------------------------------------------------------- 权重懒加载
_state = {'ok': False, 'err': '', 'torch': '', 'outline': None, 't2p': None,
          'v3': None, 'desc': ''}


def _ensure_models():
    """首次调用时才 import torch 并加载权重，避免启动就卡住。

    优先用本项目训练的 BeadFormer v3（连续 Lab + 前景 + 结构化色卡选豆）；
    导入或权重缺失时自动回退到旧的 OutlineNet 管线，保证服务不会起不来。
    """
    if _state['outline'] is not None or _state['err']:
        return _state
    # ---- 1) 先试 BeadFormer v3
    try:
        if HERE not in sys.path:      # 显式加仓目录，避免工作目录不同的启动方式找不到模块
            sys.path.insert(0, HERE)
        import beadformer_api as bf
        st = bf.status()
        if st.get('ok'):
            _state['v3'] = bf
            _state['torch'] = st.get('torch') or '2.x'
            _state['cuda'] = st.get('device') == 'cuda'
            _state['ok'] = True
            _state['desc'] = st.get('desc', '')
            # 文生像素画（text2pixel）与主引擎无关，单独尽量加载，
            # 否则 v3 接管后概念表会变成 0 个（功能看起来像坏了）
            try:
                if PIXELROW not in sys.path:
                    sys.path.insert(0, PIXELROW)
                import t2p_api
                _state['t2p'] = t2p_api
            except Exception as e2:
                print('[ai] text2pixel 不可用:', type(e2).__name__, e2, flush=True)
            print('[ai] 使用', st.get('desc'), flush=True)
            return _state
        print('[ai] BeadFormer v3 不可用，回退旧管线:', st.get('error'), flush=True)
    except Exception as e:
        print('[ai] beadformer_api 导入失败，回退旧管线:', type(e).__name__, e, flush=True)

    # ---- 2) 回退：旧的 OutlineNet 管线
    try:
        if PIXELROW not in sys.path:
            sys.path.insert(0, PIXELROW)
        import torch
        import pipeline
        from model_outline import predict32_bg
        import t2p_api

        model = pipeline.load_model()
        _state['outline'] = (pipeline, predict32_bg, model)
        _state['t2p'] = t2p_api
        _state['torch'] = torch.__version__
        _state['cuda'] = bool(torch.cuda.is_available())
        _state['ok'] = True
    except Exception as e:
        _state['err'] = '%s: %s' % (type(e).__name__, e)
        traceback.print_exc()
    return _state


def _png_b64(arr_rgba):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr_rgba, 'RGBA').save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- 推理
def ai_pixelart(img_bytes, size=32, k=12, keep_bg=False):
    """任意图 -> 像素画。背景格透明（keep_bg=True 时填成白底）。"""
    import numpy as np
    from PIL import Image
    st = _ensure_models()
    if not st['ok']:
        raise RuntimeError('权重不可用: ' + st['err'])

    # BeadFormer v3 优先（返回契约与旧管线完全一致）
    if st.get('v3') is not None:
        return st['v3'].ai_pixelart(img_bytes, size=size, k=k, keep_bg=keep_bg)

    pipeline, predict32_bg, model = st['outline']
    from fill_adaptive import fill_adaptive

    size = 32 if size not in (32, 64) else size
    im = Image.open(io.BytesIO(img_bytes)).convert('RGBA')
    arr128 = pipeline.preprocess_any(im)
    pred, bg_prob = predict32_bg(model, arr128[None])
    outline = pred[0]
    rgb, pal = fill_adaptive(arr128, outline, k=k, out_size=size)

    fg = outline > 0
    if size != 32:
        r = size // 32
        fg = np.repeat(np.repeat(fg, r, axis=0), r, axis=1)
    out = np.zeros((size, size, 4), dtype=np.uint8)
    out[..., :3] = rgb
    out[..., 3] = np.where(fg, 255, 0) if not keep_bg else 255
    return {
        'w': size, 'h': size,
        'png': _png_b64(out),
        'outlinePng': _png_b64(np.dstack([
            np.where(outline == 2, 255, np.where(outline == 1, 180, 40)).astype(np.uint8)
        ] * 3 + [np.full_like(outline, 255, dtype=np.uint8)])),
        'bgProb': float(bg_prob[0]),
        'fgRatio': float(fg.mean()),
        'colors': int(k),
    }


def ai_text2pixel(text):
    import numpy as np
    st = _ensure_models()
    if not st['ok']:
        raise RuntimeError('权重不可用: ' + st['err'])
    t2p = st['t2p']
    r = t2p.generate(text)
    if not r['supported']:
        return {'supported': False, 'matched': r.get('matched'),
                'prompt': r.get('prompt', text)}
    idx = r['idx']
    rgb = r['rgb']
    out = np.zeros((32, 32, 4), dtype=np.uint8)
    out[..., :3] = rgb
    out[..., 3] = np.where(idx > 0, 255, 0)
    m = r.get('matched')
    return {
        'supported': True, 'w': 32, 'h': 32,
        'png': _png_b64(out),
        'matched': {'en': m[0], 'zh': m[1], 'score': m[2]} if m else None,
        'colors': int(len(np.unique(idx[idx > 0]))),
    }


# ---------------------------------------------------------------- HTTP
class Handler(object):
    pass


from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        if os.environ.get('PINDOU_VERBOSE'):
            sys.stderr.write('%s - %s\n' % (self.address_string(), fmt % args))

    # ---- 工具
    def _send(self, code, body, ctype):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False), 'application/json; charset=utf-8')

    def _read_json(self):
        n = int(self.headers.get('Content-Length') or 0)
        if not n:
            return {}
        return json.loads(self.rfile.read(n).decode('utf-8'))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET,POST,OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.send_header('Content-Length', '0')
        self.end_headers()

    # ---- GET
    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/ai/status':
            st = _ensure_models()
            out = {'ok': st['ok'], 'error': st['err'], 'torch': st.get('torch', ''),
                   'cuda': st.get('cuda', False), 'pixelrow': PIXELROW,
                   'engine': ('beadformer-v3' if st.get('v3') is not None else 'outline-net'),
                   'engineDesc': st.get('desc', '')}
            if st['ok']:
                try:
                    out['concepts'] = st['t2p'].concept_list()
                except Exception as e:
                    out['concepts'] = []
                    out['conceptError'] = str(e)
            return self._json(out)
        if path == '/api/ai/concepts':
            st = _ensure_models()
            if not st['ok']:
                return self._json({'error': st['err']}, 503)
            return self._json({'concepts': st['t2p'].concept_list()})
        # 专用前端：示例图（返回原始 PNG 字节）
        if path == '/api/beadformer/sample':
            q = self.path.split('?', 1)[1] if '?' in self.path else ''
            which = 'anime'
            for kv in q.split('&'):
                if kv.startswith('which='):
                    which = kv.split('=', 1)[1]
            st = _ensure_models()
            if st.get('v3') is None:
                return self._send(503, 'beadformer not ready', 'text/plain; charset=utf-8')
            try:
                return self._send(200, st['v3'].sample_bytes(which), 'image/png')
            except Exception as e:
                return self._json({'error': '%s: %s' % (type(e).__name__, e)}, 500)

        rel = 'index.html' if path in ('/', '') else path.lstrip('/')
        full = os.path.normpath(os.path.join(WEB, rel))
        if not full.startswith(os.path.normpath(WEB)) or not os.path.isfile(full):
            return self._send(404, 'not found', 'text/plain; charset=utf-8')
        ext = os.path.splitext(full)[1].lower()
        with open(full, 'rb') as f:
            data = f.read()
        self._send(200, data, MIME.get(ext, 'application/octet-stream'))

    # ---- POST
    def do_POST(self):
        path = self.path.split('?')[0]
        try:
            req = self._read_json()
            if path == '/api/ai/pixelart':
                raw = base64.b64decode(req.get('image', ''))
                if not raw:
                    return self._json({'error': '缺少 image 字段'}, 400)
                return self._json(ai_pixelart(
                    raw, int(req.get('size', 32)), int(req.get('k', 12)),
                    bool(req.get('keepBg', False))))
            # 专用前端主接口：一次推理 → 全部 K 的成品包
            if path == '/api/beadformer/pattern':
                st = _ensure_models()
                if st.get('v3') is None:
                    return self._json({'error': 'beadformer 不可用: ' + st.get('err', '')}, 503)
                raw = base64.b64decode(req.get('image', ''))
                if not raw:
                    return self._json({'error': '缺少 image 字段'}, 400)
                return self._json(st['v3'].pattern(
                    raw, grid=int(req.get('grid', 32)),
                    exclude=req.get('exclude') or None,
                    keep_bg=bool(req.get('keepBg', False)),
                    bead=str(req.get('bead', '5'))))
            if path == '/api/ai/text2pixel':
                text = str(req.get('text', '')).strip()
                if not text:
                    return self._json({'error': '缺少 text 字段'}, 400)
                return self._json(ai_text2pixel(text))
            return self._json({'error': '未知接口'}, 404)
        except Exception as e:
            traceback.print_exc()
            return self._json({'error': '%s: %s' % (type(e).__name__, e)}, 500)


def main():
    if PIXELROW not in sys.path and os.path.isdir(PIXELROW):
        sys.path.insert(0, PIXELROW)
    print('拼豆生成器  http://127.0.0.1:%d/' % PORT, flush=True)
    print('权重目录    %s' % PIXELROW, flush=True)
    if not os.path.isdir(PIXELROW):
        print('  !! 权重目录不存在, AI 像素化不可用(手动模式仍可用)', flush=True)
    print('Ctrl+C 停止', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()


if __name__ == '__main__':
    main()
