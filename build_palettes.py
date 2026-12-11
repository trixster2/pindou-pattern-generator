# -*- coding: utf-8 -*-
"""把多来源色卡合并成前端可直接 <script> 引入的 web/js/palettes.js。

数据来源
  data/beadcolors/*.csv        maxcleme/beadcolors (MIT) v3 格式:
                               code,name,symbol,r,g,b,h,s,l,LabL,LabA,LabB,contributor
  data/colorSystemMapping.json hex -> {MARD, COCO, 漫漫, 盼盼, 咪小窝} 五家同色号互查
  data/pdp_palettes.json       MARD / COCO / 优肯(Artkal C) 套装与中文色名

输出结构 (window.PINDOU_PALETTES)
  brands[]  每套色卡: id / name / sizes(mm) / note / sets[] / colors[]
  colors[]  {c:色号, n:色名, h:hex, L,a,b: CIELab(D65), s:系列, x:特殊材质}
  xref      MARD 色号 -> {coco, manman, panpan, mixiaowo} 同色号
"""
import csv, json, os, re, math

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'web', 'js', 'palettes.js')

# ---------------------------------------------------------------- 色号归一
def norm_code(code):
    """MARD 'A01' -> 'A1'; 'ZG04' -> 'ZG4'; 纯数字或已规范的原样返回。"""
    m = re.match(r'^([A-Za-z]+)(\d+)$', code or '')
    if not m:
        return code
    return m.group(1) + str(int(m.group(2)))


# ---------------------------------------------------------------- 色彩空间
def srgb_to_lab(rgb):
    """sRGB(0-255) -> CIELab, D65 白点, 2° 观察者。"""
    def lin(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(v) for v in rgb)
    X = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    Y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    Z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    def f(t):
        return t ** (1 / 3.0) if t > 0.008856 else (7.787 * t + 16 / 116.0)
    fx, fy, fz = f(X / Xn), f(Y / Yn), f(Z / Zn)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def hex_to_rgb(h):
    h = h.lstrip('#')
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


# ---------------------------------------------------------------- 特殊材质
SPECIAL_RULES = [
    ('glow', re.compile(r'glow|luminous|夜光', re.I)),
    ('neon', re.compile(r'neon|fluorescent|fluo\b|荧光', re.I)),
    ('glitter', re.compile(r'glitter|sparkle|闪粉', re.I)),
    ('pearl', re.compile(r'pearl|珠光', re.I)),
    ('transparent', re.compile(r'transparent|translucent|透明', re.I)),
    ('metallic', re.compile(r'metallic|金属', re.I)),
]
# 纯颜色名, 不算特殊材质
NOT_SPECIAL = re.compile(r'marigold|goldenrod|silver lake|gold$|silver$', re.I)
# 品牌内特例: Artkal 的 Silver / Metallic Gold 确为金属材质
ARTKAL_METAL = {'Silver', 'Metallic Gold'}

MARD_SERIES = {
    'A': '黄/橙', 'B': '绿', 'C': '蓝', 'D': '紫', 'E': '粉', 'F': '红',
    'G': '棕/咖啡', 'H': '黑白灰', 'M': '莫兰迪', 'P': '马卡龙', 'Q': '荧光',
    'R': '缤纷', 'T': '透明', 'Y': '夜光', 'ZG': '珠光',
}
MARD_SPECIAL_SERIES = {'Q': 'neon', 'Y': 'glow', 'ZG': 'pearl', 'T': 'transparent'}
# Artkal S 系列前缀
ARTKAL_S_SPECIAL = {'SG': 'glow', 'SL': 'glitter', 'SN': 'neon',
                    'SP': 'pearl', 'ST': 'transparent'}


def detect_special(name, series, brand_id):
    if series in MARD_SPECIAL_SERIES and brand_id.startswith('mard'):
        return MARD_SPECIAL_SERIES[series]
    if brand_id.startswith('artkal') and series in ARTKAL_S_SPECIAL:
        return ARTKAL_S_SPECIAL[series]
    if brand_id.startswith('artkal') and name in ARTKAL_METAL:
        return 'metallic'
    for tag, rx in SPECIAL_RULES:
        if rx.search(name or ''):
            if tag == 'metallic' and NOT_SPECIAL.search(name or ''):
                continue
            return tag
    return ''


def mk(code, name, rgb, series, brand_id):
    L, a, b = srgb_to_lab(rgb)
    return {
        'c': code, 'n': name or '', 'h': '#%02X%02X%02X' % tuple(rgb),
        'L': round(L, 2), 'a': round(a, 2), 'b': round(b, 2),
        's': series or '', 'x': detect_special(name, series or '', brand_id),
    }


# ---------------------------------------------------------------- 读取来源
def read_beadcolors(fname, brand_id, series_of=None):
    path = os.path.join(DATA, 'beadcolors', fname)
    out = []
    for r in csv.reader(open(path, encoding='utf-8')):
        if len(r) < 6:
            continue
        code, name = r[0].strip(), r[1].strip()
        rgb = [int(r[3]), int(r[4]), int(r[5])]
        series = series_of(code) if series_of else re.match(r'^([A-Za-z]*)', code).group(1)
        out.append(mk(code, name, rgb, series, brand_id))
    return out


def series_letters(code):
    m = re.match(r'^([A-Za-z]+)', code or '')
    return m.group(1) if m else ''


brands = []

# ---- 国内五家 (MARD / COCO / 漫漫 / 盼盼 / 咪小窝): 共用同一套 291 色值
csm = json.load(open(os.path.join(DATA, 'colorSystemMapping.json'), encoding='utf-8'))
pdp = json.load(open(os.path.join(DATA, 'pdp_palettes.json'), encoding='utf-8'))

mard_set = next(s for s in pdp if s['brand'] == 'mard' and s['sub_palette'] == '291')
coco_set = next(s for s in pdp if s['brand'] == 'coco')
mard_name = {c['code']: c['name'] for c in mard_set['colors']}
coco_name = {c['code']: c['name'] for c in coco_set['colors']}
# MARD 色值以 pindoupic 色卡为准(国内图纸通用), beadcolors 的扫描值仅作交叉校验
mard_hex = {c['code']: c['hex'] for c in mard_set['colors']}

CN = [
    ('mard', 'MARD', 'MARD'),
    ('coco', 'COCO', 'COCO'),
    ('manman', '漫漫', '漫漫'),
    ('panpan', '盼盼', '盼盼'),
    ('mixiaowo', '咪小窝', '咪小窝'),
]
xref = {}
for bid, bname, csm_key in CN:
    colors = []
    for hx, mp in csm.items():
        raw = mp.get(csm_key)
        if not raw:
            continue
        code = norm_code(raw) if bid == 'mard' else raw
        rgb = hex_to_rgb(mard_hex.get(code, hx) if bid == 'mard' else hx)
        name = mard_name.get(code, '') if bid == 'mard' else coco_name.get(raw, '')
        if not name:
            name = mard_name.get(norm_code(mp.get('MARD', '')), '')  # 借 MARD 中文名
        colors.append(mk(code, name, rgb, series_letters(code), bid))
        if bid == 'mard':
            xref[code] = {k: mp.get(v) for k, v in
                          (('coco', 'COCO'), ('manman', '漫漫'),
                           ('panpan', '盼盼'), ('mixiaowo', '咪小窝')) if mp.get(v)}
    colors.sort(key=lambda c: (series_letters(c['c']), int(re.sub(r'\D', '', c['c']) or 0)))
    brands.append({
        'id': bid, 'name': bname, 'sizes': [2.6, 5.0],
        'note': '国内融合豆通用色号体系, 五家色号可互查',
        'sets': [], 'colors': colors,
    })

# MARD / COCO 套装(新手最常买的规格)
for s in pdp:
    if s['brand'] not in ('mard', 'coco') or not s['colors']:
        continue
    bid = 'mard' if s['brand'] == 'mard' else 'coco'
    b = next(x for x in brands if x['id'] == bid)
    b['sets'].append({'id': s['sub_palette'], 'name': s['sub_palette_name'],
                      'count': len(s['colors']),
                      'codes': [c['code'] for c in s['colors']]})
for b in brands:
    b['sets'].sort(key=lambda s: int(s['id']) if s['id'].isdigit() else 9999)

# ---- 优肯 (Artkal C 系列官方色值, 中文名借用 MARD 最近色)
for s in pdp:
    if s['brand'] != 'youken':
        continue
    bid = 'youken' + s['sub_palette']
    colors = [mk(c['code'], c['name'], c['rgb'], series_letters(c['code']), 'artkal_c')
              for c in s['colors'] if c['rgb']]
    brands.append({
        'id': bid, 'name': s['display_name'], 'sizes': [2.6],
        'note': '优肯 = Artkal C 系列; 中文名为借用 MARD 最近色参考名',
        'sets': [], 'colors': colors,
    })

# ---- 国际品牌 (beadcolors)
INTL = [
    ('perler', 'Perler', 'perler.csv', [5.0], 'Perler 5mm 标准豆'),
    ('perler_mini', 'Perler Mini', 'perler_mini.csv', [2.6], 'Perler 2.6mm 迷你豆'),
    ('perler_caps', 'Perler Caps', 'perler_caps.csv', [5.0], 'Perler 5mm 帽豆, 不可熨烫'),
    ('hama', 'Hama Midi', 'hama.csv', [5.0], 'Hama 5mm 标准豆'),
    ('hama_mini', 'Hama Mini', 'hama_mini.csv', [2.6], 'Hama 2.6mm 迷你豆'),
    ('hama_maxi', 'Hama Maxi', 'hama_maxi.csv', [10.0], 'Hama 10mm 大豆, 幼儿向'),
    ('artkal_s', 'Artkal S', 'artkal_s.csv', [5.0], 'Artkal S 系列 5mm'),
    ('artkal_r', 'Artkal R', 'artkal_r.csv', [5.0], 'Artkal R 系列 5mm'),
    ('artkal_c', 'Artkal C', 'artkal_c.csv', [2.6], 'Artkal C 系列 2.6mm'),
    ('artkal_m', 'Artkal M', 'artkal_m.csv', [2.6], 'Artkal M 系列 2.6mm'),
    ('artkal_a', 'Artkal A', 'artkal_a.csv', [2.6], 'Artkal A 系列 2.6mm 软质'),
    ('nabbi', 'Nabbi', 'nabbi.csv', [5.0], 'Nabbi 5mm'),
    ('yant', 'Yant', 'yant.csv', [2.6], 'Yant 2.6mm'),
]
for bid, bname, fname, sizes, note in INTL:
    brands.append({
        'id': bid, 'name': bname, 'sizes': sizes, 'note': note, 'sets': [],
        'colors': read_beadcolors(fname, bid),
    })
# Perler Caps 整组不可熨烫
for b in brands:
    if b['id'] == 'perler_caps':
        for c in b['colors']:
            c['x'] = 'noniron'

# ---------------------------------------------------------------- 写出
payload = {
    'source': 'maxcleme/beadcolors (MIT) + pindoupic 色卡 + colorSystemMapping',
    'seriesNames': MARD_SERIES,
    'brands': brands,
    'xref': xref,
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as f:
    f.write('// 自动生成, 请勿手改。重新生成: python build_palettes.py\n')
    f.write('window.PINDOU_PALETTES = ')
    json.dump(payload, f, ensure_ascii=False, separators=(',', ':'))
    f.write(';\n')

total = sum(len(b['colors']) for b in brands)
print('brands=%d colors=%d xref=%d -> %s (%.0f KB)' %
      (len(brands), total, len(xref), OUT, os.path.getsize(OUT) / 1024))
for b in brands:
    sp = {}
    for c in b['colors']:
        if c['x']:
            sp[c['x']] = sp.get(c['x'], 0) + 1
    print('  %-12s %-14s %4d 色  套装%d  特殊%s' %
          (b['id'], b['name'], len(b['colors']), len(b['sets']), sp or '-'))
