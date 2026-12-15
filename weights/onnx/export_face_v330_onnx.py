"""Export v3.3.0-face (384 input) to dynamic-grid ONNX + CPU verification.

Interface identical to existing 192 dynamic ONNX except image is [1,3,384,384]:
  inputs : image float32[1,3,384,384] RGB/255, avail bool[1,291],
           cond float32[1,2]=[mode,budget], grid_map float32[1,1,H,W] ones
  outputs: lab float32[1,3,H,W], fg float32[1,H,W] logit (>0 = subject)
v3.3 checkpoint has no extra layers (72/72 keys match BeadFormerV2, strict load);
color_head logits are dropped exactly as in export_dynamic_onnx.py.
Weights are inlined (no .data sidecar) for single-file frontend use.
Parent stays light; export / ORT / PyTorch run in separate subprocesses because
104-grid attention in ORT peaks ~5.7GB on this VM.
Writes beadformer_v3_face_v330_dynamic.onnx and verify_face_v330.json.
"""
import os, sys, json, hashlib, statistics, time, platform, subprocess, tempfile
import numpy as np

BASE = os.path.expanduser('~/workspace/beadformer-weights')
OUT = os.path.join(BASE, 'onnx')
CKPT = os.path.join(BASE, 'v3-face-result/best.pt')
ONNX_PATH = os.path.join(OUT, 'beadformer_v3_face_v330_dynamic.onnx')


def test_image():
    return np.random.RandomState(0).rand(1, 3, 384, 384).astype(np.float32)


def feeds(gh, gw):
    return {'image': test_image(), 'avail': np.ones((1, 291), dtype=bool),
            'cond': np.array([[0.0, 48.0]], dtype=np.float32),  # mode0 budget48 (eval_face_autofg)
            'grid_map': np.ones((1, 1, gh, gw), dtype=np.float32)}


def ort_session():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    so.enable_cpu_mem_arena = False
    return ort.InferenceSession(ONNX_PATH, sess_options=so,
                                providers=['CPUExecutionProvider'])


# ---------------- workers ----------------
def worker_export():
    import torch, torch.nn as nn, torch.nn.functional as F
    sys.path.insert(0, os.path.join(BASE, 'arbitrary'))
    from model_v2 import BeadFormerV2
    LAB = np.load(os.path.join(BASE, 'arbitrary/assets/palette_lab.npy')).astype(np.float64)

    class DynWrap(nn.Module):  # same wrapper as export_dynamic_onnx.py
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, x, avail, cond, grid_map):
            m = self.m; B = x.shape[0]
            gh, gw = grid_map.shape[-2], grid_map.shape[-1]
            feat = F.interpolate(m.stem(x), size=(gh, gw), mode='bilinear', align_corners=False)
            pos = F.interpolate(m.pos2d, size=(gh, gw), mode='bilinear', align_corners=False)
            tok = feat.flatten(2).transpose(1, 2) + pos.flatten(2).transpose(1, 2)
            w = avail.float()
            pal_emb = (w.unsqueeze(-1) * m.color_emb.weight.unsqueeze(0)).sum(1) \
                / w.sum(1, keepdim=True).clamp(min=1)
            mode, budget = cond[:, 0], cond[:, 1]
            gterm = (torch.sqrt(grid_map.sum()) / float(m.max_grid)).reshape(1, 1).expand(B, 1)
            cond_in = torch.cat([pal_emb, mode.float().reshape(B, 1),
                                 (budget.float() / 291).reshape(B, 1), gterm,
                                 (budget > 0).reshape(B, 1).float()], dim=1)
            tok = m.tr(tok + m.cond(cond_in).unsqueeze(1))
            raw = m.lab_head(tok).reshape(B, gh, gw, 3)
            lab = torch.stack([100.0 * torch.sigmoid(raw[..., 0]),
                               128.0 * torch.tanh(raw[..., 1]),
                               128.0 * torch.tanh(raw[..., 2])], dim=-1).permute(0, 3, 1, 2)
            return lab, m.fg_head(tok).reshape(B, gh, gw)

    m = BeadFormerV2(LAB)
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    assert ck.get('input_size') == 384, ck.get('input_size')
    miss, unexp = m.load_state_dict(ck['model'], strict=False)
    assert not miss and not unexp, (miss, unexp)
    m.eval()
    f = feeds(52, 52)
    from torch.export import Dim
    H = Dim('grid_h', min=8, max=160); W = Dim('grid_w', min=8, max=160)
    torch.onnx.export(
        DynWrap(m).eval(),
        (torch.from_numpy(f['image']), torch.from_numpy(f['avail']),
         torch.from_numpy(f['cond']), torch.from_numpy(f['grid_map'])),
        ONNX_PATH, input_names=['image', 'avail', 'cond', 'grid_map'],
        output_names=['lab', 'fg'], dynamo=True,
        dynamic_shapes={'x': None, 'avail': None, 'cond': None,
                        'grid_map': {2: H, 3: W}})
    # dynamo exporter may spill weights to <file>.data; inline for single-file use
    import onnx
    proto = onnx.load(ONNX_PATH, load_external_data=True)
    onnx.save_model(proto, ONNX_PATH, save_as_external_data=False)
    if os.path.exists(ONNX_PATH + '.data'):
        os.remove(ONNX_PATH + '.data')
    print('RESULT ' + json.dumps(dict(epoch=ck['epoch'], torch=torch.__version__)))


def worker_ort(gh, gw, out_prefix):
    sess = ort_session()
    lab, fg = sess.run(None, feeds(gh, gw))
    np.save(out_prefix + '_lab.npy', lab); np.save(out_prefix + '_fg.npy', fg)
    print('RESULT ' + json.dumps(dict(lab_shape=list(lab.shape), fg_shape=list(fg.shape))))


def worker_torch(gh, gw, out_prefix):
    import torch
    sys.path.insert(0, os.path.join(BASE, 'arbitrary'))
    from model_v2 import BeadFormerV2
    LAB = np.load(os.path.join(BASE, 'arbitrary/assets/palette_lab.npy')).astype(np.float64)
    m = BeadFormerV2(LAB)
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    miss, unexp = m.load_state_dict(ck['model'], strict=False)
    assert not miss and not unexp, (miss, unexp)
    m.eval()
    f = feeds(gh, gw)
    with torch.no_grad():
        lab, fg, _ = m(torch.from_numpy(f['image']), torch.from_numpy(f['avail']),
                       (gh, gw), torch.from_numpy(f['cond'][:, 0]),
                       torch.from_numpy(f['cond'][:, 1]))
    np.save(out_prefix + '_lab.npy', lab.numpy()); np.save(out_prefix + '_fg.npy', fg.numpy())
    print('RESULT ' + json.dumps(dict(ok=True)))


def worker_time(g, runs):
    sess = ort_session()
    f = feeds(g, g)
    for _ in range(3):
        sess.run(None, f)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter(); sess.run(None, f); ts.append(time.perf_counter() - t0)
    print('RESULT ' + json.dumps(dict(
        runs=runs, warmup=3, median_s=round(statistics.median(ts), 4),
        min_s=round(min(ts), 4), max_s=round(max(ts), 4),
        all_s=[round(t, 4) for t in ts])))


def run_worker(args):
    r = subprocess.run([sys.executable, os.path.abspath(__file__)] + args,
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith('RESULT '):
            return json.loads(line[7:])
    raise RuntimeError(f'worker {args} failed rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')


def main():
    exp = run_worker(['--export'])
    size = os.path.getsize(ONNX_PATH)
    sha = hashlib.sha256(open(ONNX_PATH, 'rb').read()).hexdigest()
    print('exported', ONNX_PATH, size, sha, flush=True)

    import onnxruntime as ort
    sess = ort.InferenceSession(ONNX_PATH, providers=['CPUExecutionProvider'])
    sig_in = [(i.name, [str(s) for s in i.shape], i.type) for i in sess.get_inputs()]
    sig_out = [(o.name, [str(s) for s in o.shape], o.type) for o in sess.get_outputs()]
    del sess
    print('inputs', sig_in); print('outputs', sig_out)

    checks = {}
    with tempfile.TemporaryDirectory() as td:
        for gh, gw in [(29, 29), (32, 32), (52, 52), (58, 58), (78, 78), (104, 104), (40, 60)]:
            op, tp = os.path.join(td, 'ort'), os.path.join(td, 'pt')
            r = run_worker(['--ort', str(gh), str(gw), op])
            run_worker(['--torch', str(gh), str(gw), tp])
            dl = float(np.abs(np.load(op + '_lab.npy') - np.load(tp + '_lab.npy')).max())
            df = float(np.abs(np.load(op + '_fg.npy') - np.load(tp + '_fg.npy')).max())
            checks[f'{gh}x{gw}'] = dict(
                lab_shape=r['lab_shape'], fg_shape=r['fg_shape'],
                shape_ok=bool(r['lab_shape'] == [1, 3, gh, gw] and r['fg_shape'] == [1, gh, gw]),
                maxdiff_lab=dl, maxdiff_fg=df)
            print(gh, gw, checks[f'{gh}x{gw}'], flush=True)

    timing = {}
    for g, runs in [(52, 15), (78, 10)]:
        timing[f'grid{g}'] = run_worker(['--time', str(g), str(runs)])
        print('timing', g, timing[f'grid{g}'], flush=True)

    cpu = ''
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip(); break
    except OSError:
        pass
    result = dict(
        version='v3.3.0-face', status='experimental, not deployed',
        source_checkpoint='v3-face-result/best.pt', checkpoint_input_size=384,
        checkpoint_epoch=exp['epoch'],
        extra_layers='none (72/72 state_dict keys match BeadFormerV2; color_head logits dropped as in existing dynamic ONNX)',
        onnx_file='onnx/beadformer_v3_face_v330_dynamic.onnx',
        single_file_no_external_data=not os.path.exists(ONNX_PATH + '.data'),
        size_bytes=size, sha256=sha,
        inputs=[list(s) for s in sig_in], outputs=[list(s) for s in sig_out],
        interface_diff_vs_v310_dynamic='only image size 192x192 -> 384x384; names/types/grid_map dynamic H,W (8-160) unchanged',
        preprocessing='image RGB float32 /255, center-crop square then resize 384x384 (eval used PIL LANCZOS); avail bool[291]; cond=[mode,budget]',
        test_input='np.random.RandomState(0) rand image, avail all True, cond=[0,48]',
        checks=checks, timing_cpu_ort=timing,
        timing_note='local VM CPU onnxruntime CPUExecutionProvider (mem arena/pattern off), NOT browser; browser 384 timing not measured',
        env=dict(python=platform.python_version(), torch=exp['torch'],
                 onnxruntime=ort.__version__, cpu=cpu, cpu_count=os.cpu_count()),
    )
    json.dump(result, open(os.path.join(OUT, 'verify_face_v330.json'), 'w'),
              indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == '--export':
        worker_export()
    elif a and a[0] == '--ort':
        worker_ort(int(a[1]), int(a[2]), a[3])
    elif a and a[0] == '--torch':
        worker_torch(int(a[1]), int(a[2]), a[3])
    elif a and a[0] == '--time':
        worker_time(int(a[1]), int(a[2]))
    else:
        main()
