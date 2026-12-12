# -*- coding: utf-8 -*-
"""最终评测：不只测模型 Lab 误差，还测**选豆 + 物理约束之后**的真实成品指标。

流程（与前端 core.js + beadcore 一致）：
  图 → 模型 lab/fg → 全局选色(带预算, avail) → CIEDE2000 精确匹配 → 物理修复 → 成品

指标分两层：
  模型层  dE_lab   = 预测 Lab vs 格均值 Lab（纯取色能力）
  成品层  dE_bead  = 匹配到真实豆后的 CIEDE2000（用户真正看到的）
          colors / beads / unsupported / components / articulation（能不能拼）
对照基线：只用传统 k-medoids 选色（无模型），同口径。
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v2 import BeadFormerV2
from train_v3 import ciede2000_torch, srgb_to_lab_torch, Data
from eval_beadformer import LAB, srgb_to_lab, palette_rgb_from_lab
import palette as _palette
import beadcore as bc

ROOT = os.path.dirname(os.path.abspath(__file__))
DOM = {0: "anime", 1: "toonout", 2: "emoji", 3: "composite", 4: "photo"}
RGB = palette_rgb_from_lab(LAB.astype(np.float64))
LABP = srgb_to_lab(RGB)


@torch.no_grad()
def predict(model, data, idxs, grid, dev):
    outs = []
    for i in range(0, len(idxs), 32):
        b = idxs[i:i + 32]
        x, gt, fgt, mode = data.batch(b, grid, dev)
        av = torch.ones(len(b), 291, dtype=torch.bool, device=dev)
        lab, fg_logit, _ = model(x, av, grid, mode, torch.zeros(len(b), device=dev))
        outs.append(dict(lab=lab.permute(0, 2, 3, 1).float().cpu().numpy(),
                         fg=(fg_logit.float().cpu().numpy() > 0),
                         gt=gt.cpu().numpy(), fgt=(fgt.cpu().numpy() > 0.5),
                         dom=data.dom[b], b=b))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(ROOT, 'beadformer_v3.pt'))
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'beadnet_v3.npz'))
    ap.add_argument('--grid', type=int, default=32)
    ap.add_argument('--split', type=int, default=2, help='2=test 1=val')
    ap.add_argument('--budget', type=int, default=24)
    ap.add_argument('--n', type=int, default=200, help='每域取样数')
    ap.add_argument('--wall', default=os.path.join(ROOT, 'final_wall.png'))
    args = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = Data(args.data)
    lab_pal = LAB.astype(np.float64)
    model = BeadFormerV2(lab_pal).to(dev)
    ck = torch.load(args.ckpt, map_location=dev)
    model.load_state_dict(ck['model'] if isinstance(ck, dict) and 'model' in ck else ck, strict=False)
    model.eval()
    print("loaded", args.ckpt, flush=True)

    sets = _palette.SETS
    avail = sets['avail_291'].copy()
    gen = bc.LabelGenV2(LABP, avail, budget_colors=args.budget)

    rows = []
    tiles = []
    for dk in sorted(set(data.dom[data.split == args.split].tolist())):
        idxs = np.where((data.split == args.split) & (data.dom == dk))[0][:args.n]
        if len(idxs) == 0:
            continue
        for chunk in predict(model, data, idxs, args.grid, dev):
            for j in range(len(chunk['b'])):
                gt_lab = chunk['gt'][j]                      # (G,G,3)
                pred_lab = chunk['lab'][j]
                fgt = chunk['fgt'][j]
                if fgt.sum() == 0:
                    continue
                m = fgt
                dE_lab = float(ciede2000_torch(
                    torch.tensor(pred_lab)[m], torch.tensor(gt_lab)[m]).mean())
                # 模型 + 选豆 + 物理修复
                out = gen.run(pred_lab, m, image_id=str(chunk['b'][j]))
                rec = out['record']
                # 传统基线（同预算、无模型）
                sub_tr, _ = bc.select_palette(gt_lab, m, LABP, args.budget, avail=avail)
                idx_tr, _ = bc.match(gt_lab, m, LABP, sub_tr)
                dE_tr = float(bc.ciede2000(gt_lab[m], LABP[idx_tr[m]]).mean())
                rows.append(dict(dom=DOM[dk], dE_lab=round(dE_lab, 2),
                                 dE_bead=rec['dE_after'], dE_trad=round(dE_tr, 2),
                                 colors=rec['colors_used'], beads=rec['beads'],
                                 unsupported=rec['constraints_after']['unsupported'],
                                 components=rec['constraints_after']['components'],
                                 articulation=rec['constraints_after']['articulation'],
                                 added=rec['added_beads'], dropped=rec['audit']['dropped']))
                if len(tiles) < 60 and dk in (0, 2, 4):
                    tiles.append((gt_lab, pred_lab, out['idx'], out['fg'], m))

    # 汇总
    print(f"\n{'域':10s}{'n':>5s}{'dE_lab':>8s}{'dE_bead':>9s}{'dE_trad':>9s}{'色数':>6s}{'孤立':>6s}{'割点':>6s}")
    summary = {}
    for dn in [DOM[k] for k in sorted(set(r['dom'] for r in rows))]:
        rr = [r for r in rows if r['dom'] == dn]
        if not rr:
            continue
        s = dict(n=len(rr),
                 dE_lab=round(float(np.mean([r['dE_lab'] for r in rr])), 2),
                 dE_bead=round(float(np.mean([r['dE_bead'] for r in rr])), 2),
                 dE_trad=round(float(np.mean([r['dE_trad'] for r in rr])), 2),
                 colors=round(float(np.mean([r['colors'] for r in rr])), 1),
                 unsupported=round(float(np.mean([r['unsupported'] for r in rr])), 2),
                 articulation=round(float(np.mean([r['articulation'] for r in rr])), 2),
                 components=round(float(np.mean([r['components'] for r in rr])), 2))
        summary[dn] = s
        print(f"{dn:10s}{s['n']:5d}{s['dE_lab']:8.2f}{s['dE_bead']:9.2f}{s['dE_trad']:9.2f}"
              f"{s['colors']:6.1f}{s['unsupported']:6.2f}{s['articulation']:6.2f}")
    allr = rows
    summary['ALL'] = dict(n=len(allr),
                          dE_lab=round(float(np.mean([r['dE_lab'] for r in allr])), 2),
                          dE_bead=round(float(np.mean([r['dE_bead'] for r in allr])), 2),
                          dE_trad=round(float(np.mean([r['dE_trad'] for r in allr])), 2))
    print(f"{'ALL':10s}{summary['ALL']['n']:5d}{summary['ALL']['dE_lab']:8.2f}"
          f"{summary['ALL']['dE_bead']:9.2f}{summary['ALL']['dE_trad']:9.2f}")
    json.dump(dict(summary=summary, per_sample=rows),
              open(os.path.join(ROOT, 'final_eval.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    # 对比墙：GT豆色 / 模型Lab / 模型+选豆（成品）
    if tiles:
        k = 6
        G = args.grid
        S = G * 4
        wall = Image.new('RGB', (3 * S, len(tiles) * S), (250, 250, 250))
        for i, (gt_lab, pred_lab, idx, fg, m) in enumerate(tiles):
            def to_rgb(lab):
                from eval_beadformer import palette_rgb_from_lab as pr
                return pr(np.asarray(lab).reshape(-1, 3)).reshape(lab.shape).astype(np.uint8)
            wall.paste(Image.fromarray(to_rgb(gt_lab)).resize((S, S), Image.NEAREST), (0, i * S))
            wall.paste(Image.fromarray(to_rgb(pred_lab)).resize((S, S), Image.NEAREST), (S, i * S))
            fin = bc.render(idx, fg, RGB)
            wall.paste(Image.fromarray(fin).resize((S, S), Image.NEAREST), (2 * S, i * S))
        wall.save(args.wall)
        print("wall ->", args.wall)


if __name__ == '__main__':
    main()
