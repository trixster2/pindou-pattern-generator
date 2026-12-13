# -*- coding: utf-8 -*-
import json, re, os
h = open(os.path.join('web', 'studio_demo.html'), encoding='utf-8').read()
m = re.search(r'window\.__PATTERN__=(\{.*?\});window\.__INPUT__', h, re.S)
d = json.loads(m.group(1))
print('grid', d['grid'], 'maxK', d['maxK'], 'ks', d['ks'])
for k in d['ks']:
    v = d['variants'][str(k)]
    print(f"K={k:3d}  dE={v['dE']:5.2f}  clean={v['dEclean']:5.2f}  改动={v['cleaned']:3d}格  "
          f"色数={v['colors']:2d} 豆={v['beads']}")
