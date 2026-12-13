# -*- coding: utf-8 -*-
"""把"清理杂点"开关接到渲染路径（精确替换，避免手改遗漏）。"""
import os

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'beadstudio.html')
s = open(p, encoding='utf-8').read()

reps = [
    # 1) 画布：用 curIdx 而不是 v.idx
    ("  const rgb = S.data.palette.rgb;\n  const dim =",
     "  const IDX = curIdx(v);\n  const rgb = S.data.palette.rgb;\n  const dim ="),
    ("    const ci = v.idx[y*G+x];\n    if(ci<0) continue;",
     "    const ci = IDX[y*G+x];\n    if(ci<0) continue;"),
    ("      const ci = v.idx[y*G+x]; if(ci<0) continue;",
     "      const ci = IDX[y*G+x]; if(ci<0) continue;"),
    # 2) 指标：显示当前版本的 ΔE，并给出干净版提示
    ("  const cls = v.dE<5?'ok':(v.dE<8?'wa':'bd');",
     "  const dE = curDE(v);\n  const cls = dE<5?'ok':(dE<8?'wa':'bd');\n"
     "  const ch = $('cleanHint');\n"
     "  if(ch) ch.textContent = S.opt.clean\n"
     "    ? ('干净版：并小块 + 去单点杂色，ΔE ' + v.dE + ' → ' + v.dEclean +\n"
     "       '（改了 ' + v.cleaned + ' 格）')\n"
     "    : '';"),
    ('<div class="v ${cls}">${v.dE}</div>', '<div class="v ${cls}">${dE}</div>'),
    # 3) 滑杆旁的 ΔE
    ("if(v) $('kHint').textContent = 'ΔE ' + v.dE;",
     "if(v) $('kHint').textContent = 'ΔE ' + curDE(v);"),
    # 4) BOM 高亮 / 导出 也用当前 idx
    ("    const ci = S.data.palette.codes.indexOf(code);",
     "    const ci = S.data.palette.codes.indexOf(code);"),
    ("  for(let y=0;y<G;y++) for(let x=0;x<G;x++){\n    const ci=v.idx[y*G+x]; if(ci<0) continue;",
     "  const IDX = curIdx(v);\n  for(let y=0;y<G;y++) for(let x=0;x<G;x++){\n    const ci=IDX[y*G+x]; if(ci<0) continue;"),
]

miss = []
for a, b in reps:
    if a not in s:
        miss.append(a[:70].replace('\n', '\\n'))
    s = s.replace(a, b, 1)

open(p, 'w', encoding='utf-8').write(s)
print('patched', p, 'size', len(s))
if miss:
    print('未匹配到（需手工确认）:')
    for m in miss:
        print('  ', m)
