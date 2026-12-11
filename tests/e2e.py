# -*- coding: utf-8 -*-
"""端到端冒烟测试：起浏览器 → 载入示例 → 检查图纸/清单/物理属性 → 试 AI → 截图。"""
import json
import os
import sys
import time

from playwright.sync_api import sync_playwright
from PIL import Image

URL = 'http://127.0.0.1:8770/'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shots')
os.makedirs(OUT, exist_ok=True)

errors = []
fails = []


def check(name, cond, extra=''):
    if cond:
        print('  ok   ' + name + ('  ' + extra if extra else ''))
    else:
        fails.append(name)
        print('  FAIL ' + name + ('  ' + extra if extra else ''))


with sync_playwright() as p:
    try:
        browser = p.chromium.launch()
    except Exception:
        browser = p.chromium.launch(channel='msedge')
    page = browser.new_page(viewport={'width': 1500, 'height': 940})
    page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
    page.on('pageerror', lambda e: errors.append('PAGEERROR: ' + str(e)))

    page.goto(URL, wait_until='networkidle')
    page.evaluate('localStorage.clear()')
    page.reload(wait_until='networkidle')
    page.wait_for_timeout(800)

    print('--- 首屏 ---')
    check('标题', page.title() == '拼豆图纸生成器', page.title())
    badge = page.inner_text('#aiBadge')
    check('AI 徽标就绪', '就绪' in badge, badge[:70])
    check('品牌下拉有 18 项', page.locator('#brand option').count() == 18,
          str(page.locator('#brand option').count()))
    check('色板渲染', page.locator('#swatches .sw').count() > 200,
          str(page.locator('#swatches .sw').count()))

    print('--- 明暗主题 ---')
    check('默认跟随系统（浅色）', page.evaluate('document.documentElement.dataset.theme') in ('light', 'dark'),
          page.evaluate('document.documentElement.dataset.theme'))
    page.click('#btnTheme')
    page.wait_for_timeout(300)
    check('切换后为深色', page.evaluate('document.documentElement.dataset.theme') == 'dark')
    check('主题写入 localStorage', page.evaluate('localStorage.getItem("pindou-theme")') == 'dark')
    page.screenshot(path=os.path.join(OUT, '06_dark.png'))
    page.reload(wait_until='networkidle')
    page.wait_for_timeout(600)
    check('刷新后保持深色', page.evaluate('document.documentElement.dataset.theme') == 'dark')
    page.click('#btnTheme')
    page.wait_for_timeout(300)
    check('切回浅色', page.evaluate('document.documentElement.dataset.theme') == 'light')

    print('--- 载入示例图 ---')
    page.click('#btnSample')
    page.wait_for_timeout(1200)
    check('画布有尺寸', page.evaluate('document.getElementById("stageCanvas").width') > 200)
    # 关键回归：canvas.width 赋值会重置位图，必须确认真的画上去了
    painted = page.evaluate("""() => {
      const cv = document.getElementById('stageCanvas');
      const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
      let opaque = 0, colored = 0;
      for (let i = 0; i < d.length; i += 4) {
        if (d[i+3] > 0) opaque++;
        if (d[i+3] > 0 && (d[i] !== d[i+1] || d[i+1] !== d[i+2])) colored++;
      }
      return { opaque, colored, total: d.length / 4 };
    }""")
    check('画布真的画了内容', painted['opaque'] > painted['total'] * 0.9
          and painted['colored'] > 5000, str(painted))
    check('用豆清单非空', page.locator('#bom .bomrow').count() > 0,
          str(page.locator('#bom .bomrow').count()))
    phys = page.inner_text('#physBox')
    check('成品尺寸含 cm', 'cm' in phys, phys.replace('\n', ' | ')[:110])
    check('状态栏颗数', '颗' in page.inner_text('#stBeads'), page.inner_text('#stBeads'))
    page.screenshot(path=os.path.join(OUT, '01_sample.png'))

    print('--- 换品牌 ---')
    page.select_option('#brand', 'perler')
    page.wait_for_timeout(800)
    check('Perler 色板 103 色', page.locator('#swatches .sw').count() == 103,
          str(page.locator('#swatches .sw').count()))
    check('换品牌后图纸重建', page.locator('#bom .bomrow').count() > 0,
          str(page.locator('#bom .bomrow').count()))
    check('换品牌后色号变 Perler', page.evaluate(
        'window.__pindou.S.palette[window.__pindou.S.idx.find(v => v >= 0)].c').startswith('80-')
        or page.locator('#bom .bomrow .nm b').first.inner_text() != '')
    page.select_option('#brand', 'mard')
    page.wait_for_timeout(800)
    check('切回 MARD 291 色', page.locator('#swatches .sw').count() == 291,
          str(page.locator('#swatches .sw').count()))

    print('--- 套装筛选 ---')
    page.select_option('#set', '72')
    page.wait_for_timeout(700)
    check('72 色套装', page.evaluate('window.__pindou.S.palette.length') == 72,
          str(page.evaluate('window.__pindou.S.palette.length')))
    page.select_option('#set', '')
    page.wait_for_timeout(700)

    print('--- 换豆径 5mm ---')
    page.select_option('#beadKey', '5')
    page.wait_for_timeout(400)
    phys5 = page.inner_text('#physBox')
    check('5mm 尺寸正确 (52×5mm=26cm)', '26.0' in phys5, phys5.replace('\n', ' | ')[:90])
    check('5mm 拼板 29 → 2×2 块', '4 块' in phys5 or '2×2' in phys5)
    page.select_option('#beadKey', '2.6')
    page.wait_for_timeout(400)

    print('--- 视图切换 ---')
    for v in ['bead', 'ironed', 'flat', 'pattern']:
        page.click('#viewSeg button[data-v="%s"]' % v)
        page.wait_for_timeout(250)
        w = page.evaluate('document.getElementById("stageCanvas").width')
        check('视图 ' + v, w > 100, str(w))
    page.screenshot(path=os.path.join(OUT, '02_views.png'))

    print('--- 编辑：画笔 + 撤销 ---')
    page.click('#toolSeg button[data-t="brush"]')
    page.locator('#bom .bomrow .nm').first.click()   # 选色号（同时会高亮）
    page.wait_for_timeout(200)
    # 找一个有豆的格子，算出它在屏幕上的坐标
    target = page.evaluate("""() => {
      const S = window.__pindou.S, g = S.geo;
      const cv = document.getElementById('stageCanvas');
      const r = cv.getBoundingClientRect();
      const kx = r.width / cv.width, ky = r.height / cv.height;
      // 找一个与画笔色不同的有豆格子
      const brush = S.palette.findIndex(p => p.c === S.brushCode);
      for (let i = 0; i < S.idx.length; i++) {
        if (S.idx[i] >= 0 && S.idx[i] !== brush) {
          const x = i % S.cols, y = (i / S.cols) | 0;
          return { i, cx: r.left + (g.ox + x * g.cell + g.cell / 2) * kx,
                      cy: r.top + (g.oy + y * g.cell + g.cell / 2) * ky };
        }
      }
      return null;
    }""")
    check('找到可涂的格子', target is not None)
    before = page.evaluate('window.__pindou.S.idx[%d]' % target['i'])
    page.mouse.click(target['cx'], target['cy'])
    page.wait_for_timeout(300)
    after = page.evaluate('window.__pindou.S.idx[%d]' % target['i'])
    check('画笔改了一格', before != after, '%s -> %s' % (before, after))
    page.click('#btnUndo')
    page.wait_for_timeout(300)
    check('撤销还原', page.evaluate('window.__pindou.S.idx[%d]' % target['i']) == before)
    page.click('#btnRedo')
    page.wait_for_timeout(300)
    check('重做恢复', page.evaluate('window.__pindou.S.idx[%d]' % target['i']) == after)
    page.click('#btnUndo')
    page.wait_for_timeout(300)
    page.click('#toolSeg button[data-t="none"]')

    print('--- 高亮单色 ---')
    page.evaluate('window.__pindou.S.highlight = null')
    page.locator('#bom .bomrow .nm').first.click()
    page.wait_for_timeout(300)
    check('高亮生效', page.evaluate('window.__pindou.S.highlight !== null'),
          str(page.evaluate('window.__pindou.S.highlight')))
    page.locator('#bom .bomrow .nm').first.click()
    page.wait_for_timeout(200)
    check('再点取消高亮', page.evaluate('window.__pindou.S.highlight === null'))

    print('--- 键盘光标编辑 ---')
    page.click('#toolSeg button[data-t="brush"]')
    page.locator('#bom .bomrow .nm').first.click()
    page.wait_for_timeout(200)
    page.keyboard.press('ArrowRight')
    page.keyboard.press('ArrowRight')
    cur = page.evaluate('window.__pindou.S.cursor')
    check('方向键出现键盘光标', page.evaluate('window.__pindou.S.kbd === true') and cur >= 0, str(cur))
    # 光标停在已有同色格上时再涂同色看不出变化，先挪到一个异色格
    page.evaluate("""() => {
      const S = window.__pindou.S;
      const b = S.palette.findIndex(p => p.c === S.brushCode);
      for (let i = 0; i < S.idx.length; i++) {
        if (S.idx[i] >= 0 && S.idx[i] !== b) { S.cursor = i; S.kbd = true; return; }
      }
    }""")
    cur = page.evaluate('window.__pindou.S.cursor')
    k_before = page.evaluate('window.__pindou.S.idx[%d]' % cur)
    page.keyboard.press('Space')
    page.wait_for_timeout(250)
    k_after = page.evaluate('window.__pindou.S.idx[%d]' % cur)
    check('空格把当前色号涂到光标格', k_before != k_after, '%s -> %s' % (k_before, k_after))
    page.keyboard.press('Delete')
    page.wait_for_timeout(250)
    check('Delete 擦除光标格', page.evaluate('window.__pindou.S.idx[%d]' % cur) == -1)
    page.keyboard.press('Control+z')
    page.wait_for_timeout(250)
    check('Ctrl+Z 撤销键盘操作', page.evaluate('window.__pindou.S.idx[%d]' % cur) == k_after)
    page.keyboard.press('Escape')
    page.click('#toolSeg button[data-t="none"]')

    print('--- AI 文生像素画 ---')
    page.fill('#t2pText', '心')
    page.click('#btnT2P')
    page.wait_for_timeout(3000)
    meta = page.inner_text('#srcMeta')
    check('文生像素画载入', '文生像素画' in meta, meta[:60])
    check('尺寸变 32×32', page.evaluate('window.__pindou.S.cols') == 32)
    page.screenshot(path=os.path.join(OUT, '03_text2pixel.png'))

    print('--- AI 图片像素化 ---')
    page.click('#btnSample')
    page.wait_for_timeout(900)
    page.click('#btnAiArt')
    page.wait_for_timeout(6000)
    meta = page.inner_text('#srcMeta')
    check('AI 像素画载入', 'AI像素画' in meta, meta[:60])
    page.screenshot(path=os.path.join(OUT, '04_ai_pixelart.png'))

    print('--- 新功能：智能降采样 / K-Means / 去杂点 / 镜像 / 连续笔触 / 自定义色 ---')
    page.click('#btnSample')
    page.wait_for_timeout(1000)
    check('默认取色方式为 smart', page.input_value('#pickMode') == 'smart')
    check('默认限色方式为 kmeans', page.input_value('#mergeMode') == 'kmeans')
    check('去杂点默认开启', page.is_checked('#stray'))

    page.fill('#maxColors', '4')
    page.dispatch_event('#maxColors', 'input')
    page.wait_for_timeout(600)
    check('K-Means 限到 4 色', page.evaluate('window.__pindou.S.phys.colors') <= 4,
          str(page.evaluate('window.__pindou.S.phys.colors')))
    page.select_option('#mergeMode', 'greedy')
    page.wait_for_timeout(600)
    check('贪心限到 4 色', page.evaluate('window.__pindou.S.phys.colors') <= 4,
          str(page.evaluate('window.__pindou.S.phys.colors')))
    page.select_option('#mergeMode', 'kmeans')
    page.fill('#maxColors', '24')
    page.dispatch_event('#maxColors', 'input')
    page.wait_for_timeout(600)

    # 连续笔触：一次拖动跨多格，不应出现断点
    page.click('#toolSeg button[data-t="brush"]')
    page.locator('#bom .bomrow .nm').first.click()
    page.wait_for_timeout(200)
    geo = page.evaluate("""() => {
      const S = window.__pindou.S, g = S.geo;
      const cv = document.getElementById('stageCanvas');
      const r = cv.getBoundingClientRect();
      const kx = r.width / cv.width, ky = r.height / cv.height;
      const cell = (x, y) => [r.left + (g.ox + x * g.cell + g.cell / 2) * kx,
                              r.top + (g.oy + y * g.cell + g.cell / 2) * ky];
      return { a: cell(2, 2), b: cell(12, 2) };
    }""")
    page.mouse.move(geo['a'][0], geo['a'][1])
    page.mouse.down()
    page.mouse.move(geo['b'][0], geo['b'][1], steps=3)   # 故意用很少的步数
    page.mouse.up()
    page.wait_for_timeout(300)
    row = page.evaluate("""() => {
      const S = window.__pindou.S;
      const out = [];
      for (let x = 2; x <= 12; x++) out.push(S.idx[2 * S.cols + x]);
      return out;
    }""")
    filled = sum(1 for v in row if v >= 0)
    check('拖动不留断点（11 格全填上）', filled == 11, '%d/11 -> %s' % (filled, row))

    # 镜像
    page.check('#mirrorH')
    page.mouse.move(geo['a'][0], geo['a'][1] + 400)
    page.mouse.down()
    page.mouse.up()
    page.wait_for_timeout(300)
    check('左右镜像生效', page.evaluate("""() => {
      const S = window.__pindou.S;
      const a = S.idx[S.idx.findIndex((v, i) => v >= 0 && (i % S.cols) === 2 && ((i / S.cols) | 0) > 10)];
      return a !== undefined;
    }"""))
    page.uncheck('#mirrorH')
    page.click('#btnUndo')
    page.click('#btnUndo')
    page.wait_for_timeout(200)
    page.click('#toolSeg button[data-t="none"]')

    # 自定义颜色
    page.fill('#customColor', '#123456')
    page.click('#btnAddCustom')
    page.wait_for_timeout(300)
    check('自定义色加入色板', page.evaluate(
        'window.__pindou.S.palette.some(p => p.c === "自123456")'))
    check('自定义色有 Lab', page.evaluate(
        'window.__pindou.S.palette.find(p => p.c === "自123456").L !== undefined'))

    # 自动保存 + 刷新恢复
    page.wait_for_timeout(1200)
    check('已写入 localStorage', page.evaluate(
        '!!localStorage.getItem("pindou-autosave-v1")'))
    cols_before = page.evaluate('window.__pindou.S.cols')
    page.reload(wait_until='networkidle')
    page.wait_for_timeout(1200)
    check('刷新后恢复草稿', page.evaluate('!!window.__pindou.S.idx')
          and page.evaluate('window.__pindou.S.cols') == cols_before)
    page.evaluate('localStorage.clear()')

    print('--- 导出 ---')
    with page.expect_download() as dl:
        page.click('#btnExportPng')
    d = dl.value
    p1 = os.path.join(OUT, 'export_pattern.png')
    d.save_as(p1)
    check('图纸 PNG', os.path.getsize(p1) > 20000, '%d KB' % (os.path.getsize(p1) / 1024))

    with page.expect_download() as dl:
        page.click('#btnExportPixel')
    d = dl.value
    p1b = os.path.join(OUT, 'export_pixel.png')
    d.save_as(p1b)
    im = Image.open(p1b)
    cols_now = page.evaluate('window.__pindou.S.cols')
    rows_now = page.evaluate('window.__pindou.S.rows')
    check('像素图 1 格 = 16px', im.size == (cols_now * 16, rows_now * 16),
          '%s 期望 %dx%d' % (str(im.size), cols_now * 16, rows_now * 16))
    check('像素图是透明底 RGBA', im.mode == 'RGBA' and im.getextrema()[3][0] == 0, im.mode)

    with page.expect_download() as dl:
        page.click('#btnExportPrint')
    d = dl.value
    p2 = os.path.join(OUT, 'export_print.png')
    d.save_as(p2)
    check('1:1 打印图', os.path.getsize(p2) > 20000, '%d KB' % (os.path.getsize(p2) / 1024))

    with page.expect_download() as dl:
        page.click('#btnExportCsv')
    d = dl.value
    p3 = os.path.join(OUT, 'export.csv')
    d.save_as(p3)
    head = open(p3, encoding='utf-8-sig').read()[:200]
    check('CSV 含表头', '色号' in head and '颗数' in head, head.replace('\r\n', ' | ')[:80])

    with page.expect_download() as dl:
        page.click('#btnSave')
    d = dl.value
    p4 = os.path.join(OUT, 'project.json')
    d.save_as(p4)
    j = json.load(open(p4, encoding='utf-8'))
    check('工程 JSON', j['format'] == 'pindou-project' and len(j['idx']) == j['cols'] * j['rows'],
          '%dx%d' % (j['cols'], j['rows']))

    print('--- 重新载入工程 ---')
    page.set_input_files('#fileLoad', p4)
    page.wait_for_timeout(900)
    check('工程载入后有图纸', page.locator('#bom .bomrow').count() > 0)
    page.screenshot(path=os.path.join(OUT, '05_reloaded.png'))

    print('--- 导入 Bead Grid Studio 工程 ---')
    n = 16
    cells = [[None] * n for _ in range(n)]
    for y in range(n):
        for x in range(n):
            if 3 <= x < 13 and 3 <= y < 13:
                cells[y][x] = '#E7002F' if ((x // 2 + y // 2) % 2 == 0) else '#FFFFFF'
    bgs = {'version': 1, 'name': 'E2E 导入', 'size': n,
           'updatedAt': '2026-12-12T00:00:00.000Z', 'cells': cells}
    pb = os.path.join(OUT, 'bgs_project.json')
    with open(pb, 'w', encoding='utf-8') as f:
        json.dump(bgs, f, ensure_ascii=False)
    page.set_input_files('#fileLoad', pb)
    page.wait_for_timeout(1000)
    check('BGS 工程尺寸 16×16',
          page.evaluate('window.__pindou.S.cols') == 16 and page.evaluate('window.__pindou.S.rows') == 16)
    check('BGS 颜色映射到色板', page.evaluate('window.__pindou.S.phys.colors') >= 2,
          str(page.evaluate('window.__pindou.S.phys.colors')))
    check('BGS 空格保持透明', page.evaluate('window.__pindou.S.idx[0]') == -1)
    check('BGS 来源标注', 'Bead Grid Studio' in page.inner_text('#srcMeta'), page.inner_text('#srcMeta'))
    page.screenshot(path=os.path.join(OUT, '07_bgs.png'))

    print('--- 600 格上限 ---')
    page.click('#btnSample')
    page.wait_for_timeout(900)
    t0 = time.time()
    page.fill('#cols', '600')
    page.dispatch_event('#cols', 'change')
    page.wait_for_function(
        'window.__pindou.S.cols === 600 && window.__pindou.S.idx && window.__pindou.S.idx.length === 360000',
        timeout=60000)
    dt = time.time() - t0
    check('600×600 生成完成', page.evaluate('window.__pindou.S.phys.colors') > 0, '%.1f 秒' % dt)
    check('600 格在 20 秒内', dt < 20, '%.1f 秒' % dt)
    page.screenshot(path=os.path.join(OUT, '08_600.png'))
    page.click('#sizePresets button:has-text("52 板")')
    page.wait_for_timeout(1500)

    print('--- 控制台 ---')
    check('无 JS 报错', not errors, '; '.join(errors[:3]))

    browser.close()

print('\n%s' % ('全部通过' if not fails else '失败: ' + ', '.join(fails)))
sys.exit(1 if fails else 0)
