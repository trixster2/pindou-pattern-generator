import os, sys, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser('~/workspace/beadformer-weights/arbitrary'))
from model_v2 import BeadFormerV2

BASE = os.path.expanduser('~/workspace/beadformer-weights')
OUT = os.path.join(BASE, 'onnx'); os.makedirs(OUT, exist_ok=True)
LAB = np.load(os.path.join(BASE, 'arbitrary/assets/palette_lab.npy')).astype(np.float64)

class DynWrap(nn.Module):
    """grid via grid_map ones [1,1,H,W] dynamic H/W; outputs lab[B,3,H,W], fg[B,H,W]."""
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x, avail, cond, grid_map):
        m = self.m
        B = x.shape[0]
        gh, gw = grid_map.shape[-2], grid_map.shape[-1]
        feat = m.stem(x)
        feat = F.interpolate(feat, size=(gh, gw), mode='bilinear', align_corners=False)
        pos = F.interpolate(m.pos2d, size=(gh, gw), mode='bilinear', align_corners=False)
        tok = feat.flatten(2).transpose(1, 2) + pos.flatten(2).transpose(1, 2)
        emb = m.color_emb.weight
        w = avail.float()
        pal_emb = (w.unsqueeze(-1) * emb.unsqueeze(0)).sum(1) / w.sum(1, keepdim=True).clamp(min=1)
        mode, budget = cond[:, 0], cond[:, 1]
        gterm = (torch.sqrt(grid_map.sum()) / float(m.max_grid)).reshape(1, 1).expand(B, 1)
        cond_in = torch.cat([
            pal_emb,
            mode.float().reshape(B, 1),
            (budget.float() / 291).reshape(B, 1),
            gterm,
            (budget > 0).float().reshape(B, 1),
        ], dim=1)
        tok = tok + m.cond(cond_in).unsqueeze(1)
        tok = m.tr(tok)
        raw = m.lab_head(tok).reshape(B, gh, gw, 3)
        lab = torch.stack([
            100.0 * torch.sigmoid(raw[..., 0]),
            128.0 * torch.tanh(raw[..., 1]),
            128.0 * torch.tanh(raw[..., 2]),
        ], dim=-1).permute(0, 3, 1, 2)
        fg = m.fg_head(tok).reshape(B, gh, gw)
        return lab, fg

def load(path):
    m = BeadFormerV2(LAB)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    if isinstance(sd, dict) and 'state_dict' in sd: sd = sd['state_dict']
    miss, unexp = m.load_state_dict(sd, strict=False)
    print(path, 'missing', miss, 'unexpected', unexp, flush=True)
    m.eval(); return m

torch.manual_seed(0)
x = torch.rand(1, 3, 192, 192)
avail = torch.ones(1, 291, dtype=torch.bool)
cond = torch.tensor([[0.0, 24.0]])
grid_map = torch.ones(1, 1, 52, 52)
SIZES = [29, 32, 52, 58, 78, 104]
results = {}
from torch.export import Dim
for name, path in [('beadformer_v3_old', f'{BASE}/beadformer_v3.pt'),
                   ('beadformer_v3_arbitrary_new', f'{BASE}/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt')]:
    m = load(path); w = DynWrap(m).eval()
    out = os.path.join(OUT, name + '_dynamic.onnx')
    H = Dim('grid_h', min=8, max=160); W = Dim('grid_w', min=8, max=160)
    torch.onnx.export(
        w, (x, avail, cond, grid_map), out,
        input_names=['image', 'avail', 'cond', 'grid_map'],
        output_names=['lab', 'fg'],
        dynamo=True,
        dynamic_shapes={'x': None, 'avail': None, 'cond': None,
                        'grid_map': {2: H, 3: W}},
    )
    print('exported', out, os.path.getsize(out), flush=True)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=['CPUExecutionProvider'])
    sig_in = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    sig_out = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    print(name, sig_in, sig_out, flush=True)
    checks = {}
    for g in SIZES:
        gm = np.ones((1, 1, g, g), dtype=np.float32)
        lab_ort, fg_ort = sess.run(None, {'image': x.numpy(), 'avail': avail.numpy(),
                                          'cond': cond.numpy(), 'grid_map': gm})
        with torch.no_grad():
            lab_pt, fg_pt, _ = m(x, avail, g, cond[:, 0], cond[:, 1])
        dl = float(np.abs(lab_ort - lab_pt.numpy()).max())
        df = float(np.abs(fg_ort - fg_pt.numpy()).max())
        checks[g] = dict(lab_shape=list(lab_ort.shape), fg_shape=list(fg_ort.shape),
                         maxdiff_lab=dl, maxdiff_fg=df)
        print(name, g, lab_ort.shape, fg_ort.shape, 'maxdiff', dl, df, flush=True)
    # non-square spot check
    gm = np.ones((1, 1, 40, 60), dtype=np.float32)
    lab_ort, fg_ort = sess.run(None, {'image': x.numpy(), 'avail': avail.numpy(),
                                      'cond': cond.numpy(), 'grid_map': gm})
    checks['40x60'] = dict(lab_shape=list(lab_ort.shape), fg_shape=list(fg_ort.shape))
    print(name, '40x60', lab_ort.shape, fg_ort.shape, flush=True)
    results[name] = dict(file=out, size=os.path.getsize(out),
                         inputs=[list(map(str, s)) for s in sig_in],
                         outputs=[list(map(str, s)) for s in sig_out],
                         checks=checks)
json.dump(results, open(os.path.join(OUT, 'verify_dynamic.json'), 'w'), indent=1)
print(json.dumps(results, indent=1))
