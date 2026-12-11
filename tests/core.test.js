// 核心引擎自测：node tests/core.test.js
const assert = require('assert');
const path = require('path');
const C = require(path.join(__dirname, '..', 'web', 'js', 'core.js'));

let pass = 0, fail = 0;
function t(name, fn) {
  try { fn(); pass++; console.log('  ok  ' + name); }
  catch (e) { fail++; console.log('  FAIL ' + name + '\n       ' + e.message); }
}

console.log('--- CIEDE2000 (Sharma 2005 标准测试对) ---');
// [L1,a1,b1, L2,a2,b2, 期望ΔE]
const SHARMA = [
  [50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425],
  [50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615],
  [50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412],
  [50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000],
  [50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669],
  [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0009, 7.1792],
  [50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195],
  [50.0000, -0.0010, 2.4900, 50.0000, 0.0009, -2.4900, 4.8045],
  [50.0000, -0.0010, 2.4900, 50.0000, 0.0011, -2.4900, 4.7461],
  [50.0000, 2.5000, 0.0000, 50.0000, 0.0000, -2.5000, 4.3065],
  [50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492],
  [50.0000, 2.5000, 0.0000, 61.0000, -5.0000, 29.0000, 22.8977],
  [50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030],
  [50.0000, 2.5000, 0.0000, 58.0000, 24.0000, 15.0000, 19.4535],
  [50.0000, 2.5000, 0.0000, 50.0000, 3.1736, 0.5854, 1.0000],
  [50.0000, 2.5000, 0.0000, 50.0000, 3.2972, 0.0000, 1.0000],
  [60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644],
  [63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630],
  [61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731],
  [35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645],
  [22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373],
  [36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146],
  [90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441],
  [90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381],
  [6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377],
  [2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082],
];
SHARMA.forEach((s, i) => {
  t('pair #' + (i + 1), () => {
    const d = C.ciede2000(s[0], s[1], s[2], s[3], s[4], s[5]);
    assert.ok(Math.abs(d - s[6]) < 1e-4, `got ${d.toFixed(4)} want ${s[6]}`);
  });
});

console.log('--- 色彩空间 ---');
t('白 -> L=100', () => {
  const [L] = C.rgbToLab(255, 255, 255);
  assert.ok(Math.abs(L - 100) < 0.01, 'L=' + L);
});
t('黑 -> L=0', () => {
  const [L] = C.rgbToLab(0, 0, 0);
  assert.ok(Math.abs(L) < 0.01, 'L=' + L);
});
t('hex 往返', () => {
  assert.strictEqual(C.rgbToHex(250, 244, 200), '#FAF4C8');
  assert.deepStrictEqual(C.hexToRgb('#FAF4C8'), [250, 244, 200]);
});

console.log('--- 网格量化 ---');
function makePx(gw, gh, cs, fn) {
  const px = new Uint8ClampedArray(gw * cs * gh * cs * 4);
  for (let y = 0; y < gh * cs; y++) for (let x = 0; x < gw * cs; x++) {
    const i = (y * gw * cs + x) * 4;
    const v = fn(x, y);
    px[i] = v[0]; px[i + 1] = v[1]; px[i + 2] = v[2]; px[i + 3] = v[3];
  }
  return px;
}
t('dominant 取众数色', () => {
  // 4×4 格，每格 4×4 像素；左半红右半蓝
  const px = makePx(4, 4, 4, (x) => (x < 8 ? [255, 0, 0, 255] : [0, 0, 255, 255]));
  const cells = C.quantize(px, 4, 4, 4, 'dominant');
  assert.ok(cells[0].r > 200 && cells[0].b < 50);
  assert.ok(cells[3].b > 200 && cells[3].r < 50);
});
t('mean 取平均色', () => {
  // 2×2 格，每格 2×2 像素；左上格内部黑白各半 -> 平均应为中灰
  const px = makePx(2, 2, 2, (x, y) => ((x + y) % 2 === 0 ? [255, 255, 255, 255] : [0, 0, 0, 255]));
  const cells = C.quantize(px, 2, 2, 2, 'mean');
  assert.ok(Math.abs(cells[0].r - 127.5) < 1, 'r=' + cells[0].r);
});
t('dominant 在同一格内取众数而非平均', () => {
  // 3/4 白 + 1/4 黑 -> dominant 应为白，mean 应为灰
  const px = makePx(1, 1, 2, (x, y) => (x === 0 && y === 0 ? [0, 0, 0, 255] : [255, 255, 255, 255]));
  const dom = C.quantize(px, 1, 1, 2, 'dominant')[0];
  const mean = C.quantize(px, 1, 1, 2, 'mean')[0];
  assert.ok(dom.r > 240, 'dominant r=' + dom.r);
  assert.ok(Math.abs(mean.r - 191.25) < 1, 'mean r=' + mean.r);
});
t('透明过半 -> 空格', () => {
  const px = makePx(2, 1, 2, (x) => (x === 0 ? [255, 0, 0, 255] : [0, 0, 0, 0]));
  const cells = C.quantize(px, 2, 1, 2, 'dominant');
  assert.strictEqual(cells[0].a, 255);
  assert.strictEqual(cells[1].a, 0);
});

console.log('--- 色板匹配 ---');
const PAL = [
  { c: 'W', n: '白', h: '#FFFFFF', L: 100, a: 0, b: 0, s: 'H', x: '' },
  { c: 'K', n: '黑', h: '#000000', L: 0, a: 0, b: 0, s: 'H', x: '' },
  { c: 'R', n: '红', h: '#E7002F', L: 47.6, a: 67.9, b: 49.6, s: 'F', x: '' },
  { c: 'B', n: '蓝', h: '#0F54C0', L: 37.5, a: 21.3, b: -55.4, s: 'C', x: '' },
].map((p) => { const [L, a, b] = C.rgbToLab(...C.hexToRgb(p.h)); return Object.assign(p, { L, a, b }); });

t('纯色精确命中', () => {
  const cells = [{ r: 255, g: 255, b: 255, a: 255 }, { r: 0, g: 0, b: 0, a: 255 },
                 { r: 231, g: 0, b: 47, a: 255 }, { r: 0, g: 0, b: 0, a: 0 }];
  const { idx, delta } = C.match(cells, 2, 2, PAL, { algo: 'ciede2000' });
  assert.deepStrictEqual(Array.from(idx), [0, 1, 2, -1]);
  assert.ok(delta[0] < 0.01 && delta[1] < 0.01 && delta[2] < 0.01);
});
t('三种算法都给出合理结果', () => {
  const cells = [{ r: 240, g: 30, b: 40, a: 255 }];
  for (const algo of ['ciede2000', 'ciede76', 'rgb']) {
    const { idx } = C.match(cells, 1, 1, PAL, { algo });
    assert.strictEqual(idx[0], 2, algo + ' 应选红');
  }
});
t('抖动不越界、不填空格', () => {
  const cells = [];
  for (let i = 0; i < 16; i++) cells.push({ r: 128, g: 128, b: 128, a: 255 });
  cells[5].a = 0;
  for (const dither of ['floyd', 'bayer']) {
    const { idx } = C.match(cells, 4, 4, PAL, { algo: 'ciede2000', dither });
    assert.strictEqual(idx[5], -1, dither + ' 空格被污染');
    for (let i = 0; i < 16; i++) if (i !== 5) assert.ok(idx[i] >= 0 && idx[i] < 4);
  }
});

console.log('--- 后期处理 ---');
t('limitColors 合并到最近色', () => {
  // 3×3：8 个白 + 1 个红；上限 1 色 -> 红并入白（唯一可选项）
  const idx = Int16Array.from([0, 0, 0, 0, 2, 0, 0, 0, 0]);
  C.limitColors(idx, PAL, 1, 'ciede2000');
  assert.strictEqual(new Set(idx).size, 1);
});
t('limitColors 保留用量大的', () => {
  const idx = Int16Array.from([0, 0, 0, 0, 0, 0, 2, 3]);
  C.limitColors(idx, PAL, 2, 'ciede2000');
  const cnt = C.countColors(idx);
  assert.strictEqual(cnt.size, 2);
  assert.strictEqual(cnt.get(0), 6, '白色应保持 6 个');
});
t('despeckle 消除孤立点', () => {
  // 5×1：白白黑白白，黑只有 1 格 -> 阈值 2 时并入白
  const idx = Int16Array.from([0, 0, 1, 0, 0]);
  const out = C.despeckle(idx, 5, 1, 2);
  assert.deepStrictEqual(Array.from(out), [0, 0, 0, 0, 0]);
});
t('despeckle 保留达到阈值的色块', () => {
  // 两端的 0 各有 2 格（>= 阈值 2），应原样保留
  const idx = Int16Array.from([0, 0, 1, 1, 1, 0, 0]);
  const out = C.despeckle(idx, 7, 1, 2);
  assert.deepStrictEqual(Array.from(out), [0, 0, 1, 1, 1, 0, 0]);
});
t('despeckle 两端孤立格也会被并掉', () => {
  const idx = Int16Array.from([0, 1, 1, 1, 0]);
  const out = C.despeckle(idx, 5, 1, 2);
  assert.deepStrictEqual(Array.from(out), [1, 1, 1, 1, 1]);
});
t('floodFill 只填连通区', () => {
  // 3×3，中间一行是墙
  const idx = Int16Array.from([0, 0, 0, 1, 1, 1, 0, 0, 0]);
  const n = C.floodFill(idx, 3, 3, 0, 3);
  assert.strictEqual(n, 3);
  assert.deepStrictEqual(Array.from(idx), [3, 3, 3, 1, 1, 1, 0, 0, 0]);
});

console.log('--- 新增：Sobel / 智能降采样 / 抠底 / K-Means / 去杂点 / 连线 ---');

t('sobelGradient 平坦区为 0', () => {
  const px = makePx(8, 8, 1, () => [128, 128, 128, 255]);
  const g = C.sobelGradient(px, 8, 8);
  let max = 0;
  for (let i = 0; i < g.length; i++) if (g[i] > max) max = g[i];
  assert.strictEqual(max, 0);
});
t('sobelGradient 竖直边缘处有响应', () => {
  const px = makePx(8, 8, 1, (x) => (x < 4 ? [0, 0, 0, 255] : [255, 255, 255, 255]));
  const g = C.sobelGradient(px, 8, 8);
  assert.ok(g[4 * 8 + 3] > 100 || g[4 * 8 + 4] > 100, '边缘梯度=' + g[4 * 8 + 3]);
});

t('smart 模式：边缘格取主导色，平坦格取平均色', () => {
  // 2×1 格，每格 8×8 像素。格0 左半红右半蓝（强边缘）；格1 纯绿（平坦）
  const px = makePx(2, 1, 8, (x) => (x < 8 ? [255, 0, 0, 255] : [0, 255, 0, 255]));
  // 把格1 改成纯色
  for (let y = 0; y < 8; y++) for (let x = 8; x < 16; x++) {
    const i = (y * 16 + x) * 4;
    px[i] = 0; px[i + 1] = 255; px[i + 2] = 0;
  }
  const grad = C.sobelGradient(px, 16, 8);
  const cells = C.quantize(px, 2, 1, 8, 'smart', 96, grad);
  // 格0 是硬边 -> 主导色，应是纯红或纯蓝（不是平均的紫）
  const c0 = cells[0];
  assert.ok((c0.r > 200 && c0.b < 60) || (c0.b > 200 && c0.r < 60),
    '边缘格应为纯色，实际 ' + [c0.r | 0, c0.g | 0, c0.b | 0]);
  // 格1 平坦 -> 平均色 = 纯绿
  assert.ok(cells[1].g > 200 && cells[1].r < 60 && cells[1].b < 60);
});

t('removeBackground 抠掉纯色底且不伤主体', () => {
  // 16×16：外圈白底，中间 6×6 红块
  const px = makePx(16, 16, 1, (x, y) =>
    (x >= 5 && x <= 10 && y >= 5 && y <= 10 ? [255, 0, 0, 255] : [255, 255, 255, 255]));
  const r = C.removeBackground(px, 16, 16, 30);
  assert.ok(r.removed > 150, 'removed=' + r.removed);
  assert.deepStrictEqual(r.bg, [255, 255, 255]);
  // 中心红块必须保留
  const ci = (8 * 16 + 8) * 4;
  assert.strictEqual(r.data[ci + 3], 255, '主体被误抠');
  assert.strictEqual(r.data[ci], 255);
});

t('removeBackground 边缘保护：渐变背景不会一路渗进主体', () => {
  // 背景从白渐变到灰，中间一块深蓝主体
  const px = makePx(24, 24, 1, (x, y) => {
    if (x >= 9 && x <= 14 && y >= 9 && y <= 14) return [10, 20, 120, 255];
    const v = 255 - Math.round(x * 4);
    return [v, v, v, 255];
  });
  const r = C.removeBackground(px, 24, 24, 40);
  const ci = (12 * 24 + 12) * 4;
  assert.strictEqual(r.data[ci + 3], 255, '深蓝主体被误抠');
});

t('mergeKMeans 收敛到不超过 k 色', () => {
  const idx = new Int16Array(400);
  for (let i = 0; i < 400; i++) idx[i] = i % 4;   // 4 色均匀
  C.mergeKMeans(idx, PAL, 2);
  assert.ok(new Set(idx).size <= 2, '用了 ' + new Set(idx).size + ' 色');
});
t('mergeKMeans 不动空格', () => {
  const idx = Int16Array.from([0, 1, 2, 3, -1, -1, 0, 1]);
  C.mergeKMeans(idx, PAL, 2);
  assert.strictEqual(idx[4], -1);
  assert.strictEqual(idx[5], -1);
});
t('mergeKMeans k 大于已用色数时不变', () => {
  const idx = Int16Array.from([0, 1, 2, 3]);
  const before = Array.from(idx);
  C.mergeKMeans(idx, PAL, 10);
  assert.deepStrictEqual(Array.from(idx), before);
});

t('removeStray 消除单像素噪点', () => {
  // 3×3 十字：中心是异色，四邻同色
  const idx = Int16Array.from([0, 0, 0, 0, 3, 0, 0, 0, 0]);
  const out = C.removeStray(idx, 3, 3, PAL, 'ciede2000');
  assert.notStrictEqual(out[4], 3, '噪点未消除');
});
t('removeStray 保留有同色邻居的格', () => {
  const idx = Int16Array.from([0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const out = C.removeStray(idx, 3, 3, PAL, 'ciede2000');
  assert.deepStrictEqual(Array.from(out), Array.from(idx));
});
t('removeStray 不动空格', () => {
  const idx = Int16Array.from([-1, -1, -1, -1, 3, -1, -1, -1, -1]);
  const out = C.removeStray(idx, 3, 3, PAL, 'ciede2000');
  assert.strictEqual(out[4], 3, '邻居不足 2 个应保持原样');
});

t('lineCells 覆盖首尾且连续', () => {
  const pts = C.lineCells(0, 0, 5, 3);
  assert.deepStrictEqual(pts[0], [0, 0]);
  assert.deepStrictEqual(pts[pts.length - 1], [5, 3]);
  for (let i = 1; i < pts.length; i++) {
    const dx = Math.abs(pts[i][0] - pts[i - 1][0]);
    const dy = Math.abs(pts[i][1] - pts[i - 1][1]);
    assert.ok(dx <= 1 && dy <= 1, '第 ' + i + ' 步出现跳格');
  }
});
t('lineCells 单点', () => {
  assert.deepStrictEqual(C.lineCells(3, 3, 3, 3), [[3, 3]]);
});
t('lineCells 水平线长度正确', () => {
  assert.strictEqual(C.lineCells(0, 0, 9, 0).length, 10);
});

console.log('--- 外部工程互操作 / 键盘光标 ---');
function bgsCells(n, fn) {
  return Array.from({ length: n }, (_, y) => Array.from({ length: n }, (_, x) => fn(x, y)));
}
t('parseBeadGridProject 解析 16×16 并归一化大小写', () => {
  const g = C.parseBeadGridProject({
    version: 1, name: '  test  ', size: 16,
    updatedAt: '2026-12-12T00:00:00.000Z',
    cells: bgsCells(16, (x, y) => (x === y ? '#a1b2c3' : null)),
  });
  assert.strictEqual(g.size, 16);
  assert.strictEqual(g.name, 'test');
  assert.strictEqual(g.cells.length, 256);
  assert.strictEqual(g.cells[0], '#A1B2C3');
  assert.strictEqual(g.cells[1], null);
});
t('parseBeadGridProject 接受字符串输入', () => {
  const txt = JSON.stringify({
    version: 1, name: '', size: 24, updatedAt: '2026-12-12T00:00:00Z',
    cells: bgsCells(24, () => null),
  });
  const g = C.parseBeadGridProject(txt);
  assert.strictEqual(g.size, 24);
  assert.strictEqual(g.name, 'Untitled pattern');
});
t('parseBeadGridProject 拒绝错误版本', () => {
  assert.throws(() => C.parseBeadGridProject({ version: 2, name: 'x', size: 16, updatedAt: '2026-01-01T00:00:00Z', cells: bgsCells(16, () => null) }), /版本/);
});
t('parseBeadGridProject 拒绝行数不符', () => {
  assert.throws(() => C.parseBeadGridProject({ version: 1, name: 'x', size: 16, updatedAt: '2026-01-01T00:00:00Z', cells: bgsCells(15, () => null) }), /行数/);
});
t('parseBeadGridProject 拒绝非法色值', () => {
  const cells = bgsCells(16, () => null);
  cells[3][4] = 'red';
  assert.throws(() => C.parseBeadGridProject({ version: 1, name: 'x', size: 16, updatedAt: '2026-01-01T00:00:00Z', cells }), /颜色无效/);
});
t('parseBeadGridProject 拒绝非法时间', () => {
  assert.throws(() => C.parseBeadGridProject({ version: 1, name: 'x', size: 16, updatedAt: 'not-a-date', cells: bgsCells(16, () => null) }), /时间/);
});
t('mapBeadGridToPalette 映射到最近色并保留空格', () => {
  const cells = ['#FFFFFF', null, '#000000', '#E7002F'];
  const r = C.mapBeadGridToPalette(cells, PAL, 'ciede2000');
  assert.deepStrictEqual(Array.from(r.idx), [0, -1, 1, 2]);
  assert.strictEqual(r.colors, 3);
});
t('navTarget 四向移动并夹在边界内', () => {
  assert.deepStrictEqual(C.navTarget({ x: 0, y: 0 }, 'ArrowUp', 5, 3), { x: 0, y: 0 });
  assert.deepStrictEqual(C.navTarget({ x: 0, y: 0 }, 'ArrowLeft', 5, 3), { x: 0, y: 0 });
  assert.deepStrictEqual(C.navTarget({ x: 0, y: 0 }, 'ArrowRight', 5, 3), { x: 1, y: 0 });
  assert.deepStrictEqual(C.navTarget({ x: 4, y: 2 }, 'ArrowDown', 5, 3), { x: 4, y: 2 });
});
t('navTarget 支持 Home/End/PageUp/PageDown', () => {
  assert.deepStrictEqual(C.navTarget({ x: 3, y: 7 }, 'Home', 10, 20), { x: 0, y: 7 });
  assert.deepStrictEqual(C.navTarget({ x: 3, y: 7 }, 'End', 10, 20), { x: 9, y: 7 });
  assert.deepStrictEqual(C.navTarget({ x: 3, y: 7 }, 'PageDown', 10, 20), { x: 3, y: 17 });
  assert.deepStrictEqual(C.navTarget({ x: 3, y: 2 }, 'PageUp', 10, 20), { x: 3, y: 0 });
});
t('navTarget 对未知键返回 null', () => {
  assert.strictEqual(C.navTarget({ x: 0, y: 0 }, 'a', 5, 5), null);
});

console.log('--- 物理属性 ---');
t('2.6mm 单颗 ≈ 0.010g（吻合 10g/1000粒）', () => {
  const g = C.beadWeight(C.BEAD_SPECS['2.6']);
  assert.ok(g > 0.0095 && g < 0.0108, 'got ' + g.toFixed(5));
});
t('5mm 单颗 ≈ 0.068g（吻合 500g≈8000粒）', () => {
  const g = C.beadWeight(C.BEAD_SPECS['5']);
  assert.ok(g > 0.060 && g < 0.072, 'got ' + g.toFixed(5));
  assert.ok(Math.abs(500 / g - 8000) < 1200, '500g 约 ' + Math.round(500 / g) + ' 颗');
});
t('成品尺寸 = 格数 × 钉距', () => {
  const counts = new Map([[0, 100]]);
  const p = C.physical({ cols: 52, rows: 52, beadKey: '2.6', boardId: '50', counts });
  assert.ok(Math.abs(p.widthMm - 52 * 2.6) < 1e-6);
  assert.ok(Math.abs(p.heightCm - 13.52) < 1e-6);
});
t('收缩率生效', () => {
  const counts = new Map([[0, 10]]);
  const a = C.physical({ cols: 50, rows: 50, beadKey: '2.6', boardId: '50', counts });
  const b = C.physical({ cols: 50, rows: 50, beadKey: '2.6', boardId: '50', counts, shrinkPct: 5 });
  assert.ok(Math.abs(b.widthMm / a.widthMm - 0.95) < 1e-9);
});
t('52 钉板钉距 2.7mm', () => {
  const counts = new Map([[0, 10]]);
  const p = C.physical({ cols: 52, rows: 52, beadKey: '2.6', boardId: '52', counts });
  assert.ok(Math.abs(p.widthMm - 52 * 2.7) < 1e-6);
});
t('拼板数向上取整', () => {
  const counts = new Map([[0, 10]]);
  const p = C.physical({ cols: 100, rows: 60, beadKey: '2.6', boardId: '50', counts });
  assert.strictEqual(p.boardsX, 2);
  assert.strictEqual(p.boardsY, 2);
  assert.strictEqual(p.boardsTotal, 4);
});
t('5mm 单板 29×29 不需要拼板', () => {
  const counts = new Map([[0, 10]]);
  const p = C.physical({ cols: 29, rows: 29, beadKey: '5', boardId: '29', counts });
  assert.strictEqual(p.boardsTotal, 1);
  assert.ok(Math.abs(p.widthCm - 14.5) < 1e-6);
});

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
