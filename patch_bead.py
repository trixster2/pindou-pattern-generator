# -*- coding: utf-8 -*-
"""补齐豆径切换事件绑定。"""
import os

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web', 'beadstudio.html')
s = open(p, encoding='utf-8').read()

anchor = "$('gridSeg').querySelectorAll('button').forEach(b=>{"
if "$('beadSeg').querySelectorAll" in s:
    print('已存在，跳过')
else:
    block = (
        "$('beadSeg').querySelectorAll('button').forEach(b=>{\n"
        "  b.onclick = ()=>{\n"
        "    $('beadSeg').querySelectorAll('button').forEach(x=>x.classList.remove('on'));\n"
        "    b.classList.add('on'); S.bead = b.dataset.b;\n"
        "    if(S.imgUrl) loadFileFromUrl(S.imgUrl);\n"
        "  };\n"
        "});\n"
    )
    if anchor not in s:
        raise SystemExit('找不到 gridSeg 绑定锚点')
    s = s.replace(anchor, block + anchor, 1)
    open(p, 'w', encoding='utf-8').write(s)
    print('已绑定豆径切换')

# 快照模式同步按钮高亮
if "S.bead = S.data.bead || '5';" in s and "beadSeg' ).classList" not in s:
    old = "  S.bead = S.data.bead || '5';"
    new = ("  S.bead = S.data.bead || '5';\n"
           "  [...document.querySelectorAll('#beadSeg button')].forEach(x=>\n"
           "    x.classList.toggle('on', x.dataset.b === S.bead));\n"
           "  [...document.querySelectorAll('#gridSeg button')].forEach(x=>\n"
           "    x.classList.toggle('on', +x.dataset.g === S.grid));")
    s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8').write(s)
    print('已同步快照按钮状态')
