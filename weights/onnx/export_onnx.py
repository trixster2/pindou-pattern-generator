import os, sys, json
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.expanduser('~/workspace/beadformer-weights/arbitrary'))
from model_v2 import BeadFormerV2

BASE = os.path.expanduser('~/workspace/beadformer-weights')
OUT = os.path.join(BASE, 'onnx'); os.makedirs(OUT, exist_ok=True)
LAB = np.load(os.path.join(BASE,'arbitrary/assets/palette_lab.npy')).astype(np.float64)
print('palette_lab', LAB.shape)

class Wrap(nn.Module):
    def __init__(self, m): super().__init__(); self.m=m
    def forward(self, x, avail, cond):
        # cond [B,2]: mode, budget ; grid fixed 52
        lab, fg, _ = self.m(x, avail, 52, cond[:,0], cond[:,1])
        return lab, fg

def load(path):
    m = BeadFormerV2(LAB)
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
    if isinstance(sd, dict) and 'state_dict' in sd: sd = sd['state_dict']
    print(path, type(ck), list(ck.keys())[:10] if isinstance(ck,dict) else '')
    miss, unexp = m.load_state_dict(sd, strict=False)
    print('missing', miss, 'unexpected', unexp)
    m.eval(); return m

torch.manual_seed(0)
x = torch.rand(1,3,192,192)
avail = torch.ones(1,291,dtype=torch.bool)
cond = torch.tensor([[0.0,24.0]])
results={}
for name, path in [('beadformer_v3_old', f'{BASE}/beadformer_v3.pt'),
                   ('beadformer_v3_arbitrary_new', f'{BASE}/v3-arbitrary-result/beadformer_v3_arbitrary_last.pt')]:
    m = load(path); w = Wrap(m).eval()
    with torch.no_grad(): lab_pt, fg_pt = w(x, avail, cond)
    out = os.path.join(OUT, name+'_grid52.onnx')
    torch.onnx.export(w, (x, avail, cond), out,
        input_names=['image','avail','cond'], output_names=['lab','fg'],
        opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(out, providers=['CPUExecutionProvider'])
    print(name, [(i.name,i.shape,i.type) for i in sess.get_inputs()],
          [(o.name,o.shape,o.type) for o in sess.get_outputs()])
    lab_ort, fg_ort = sess.run(None, {'image':x.numpy(),'avail':avail.numpy(),'cond':cond.numpy()})
    dl = float(np.abs(lab_ort-lab_pt.numpy()).max()); df=float(np.abs(fg_ort-fg_pt.numpy()).max())
    size=os.path.getsize(out)
    print(name, 'size', size, 'maxdiff lab', dl, 'fg', df, 'lab range', lab_ort.min(), lab_ort.max())
    results[name]=dict(file=out,size=size,maxdiff_lab=dl,maxdiff_fg=df)
json.dump(results, open(os.path.join(OUT,'verify.json'),'w'), indent=1)
print(results)
