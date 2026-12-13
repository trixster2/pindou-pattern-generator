# -*- coding: utf-8 -*-
"""生成 studio_demo.html：把一次真实推理的结果内联进 BeadStudio，便于离线查看/截图。"""
import base64, json, os, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, 'web')
BASE = 'http://127.0.0.1:8770'


def post(path, obj, timeout=180):
    req = urllib.request.Request(BASE + path, data=json.dumps(obj).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main(which='anime', grid=29, out='studio_demo.html', bead='5'):
    raw = urllib.request.urlopen(f'{BASE}/api/beadformer/sample?which={which}', timeout=120).read()
    data = post('/api/beadformer/pattern', {'image': base64.b64encode(raw).decode(), 'grid': grid, 'bead': bead})
    # 把原图也内联，保证快照页完整
    data['inputPng'] = base64.b64encode(raw).decode()

    html = open(os.path.join(WEB, 'beadstudio.html'), encoding='utf-8').read()
    inject = ('<script>window.__PATTERN__=' + json.dumps(data, ensure_ascii=False) +
              ';window.__INPUT__="' + data['inputPng'] + '";</script>\n')
    html = html.replace('<script>\nconst S = {', inject + '<script>\nconst S = {', 1)
    p = os.path.join(WEB, out)
    open(p, 'w', encoding='utf-8').write(html)
    print(f'saved {p}  {os.path.getsize(p)/1e3:.0f} KB')
    v = data['variants'][str(data['ks'][3])]
    print(f"  grid={data['grid']} maxK={data['maxK']} mode={data['meta']['mode']} "
          f"K={v['K']} dE={v['dE']} colors={v['colors']} beads={v['beads']}")


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'anime'
    bead = sys.argv[2] if len(sys.argv) > 2 else '5'
    main(which, bead=bead)
