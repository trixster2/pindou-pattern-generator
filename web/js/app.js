/* 拼豆图纸生成器 —— 界面与交互 */
(function () {
  'use strict';
  const C = window.PindouCore;
  const R = window.PindouRender;
  const P = window.PINDOU_PALETTES;
  const $ = (id) => document.getElementById(id);

  // ============================================================ 状态
  const S = {
    src: null,            // { img, w, h, name }
    crop: null,           // {x,y,w,h} 源图像素
    cols: 52, rows: 52,
    brandId: 'mard', setId: '',
    excluded: new Set(),  // 被排除的色号
    specialOff: new Set(),// 关闭的特殊材质类别
    basePalette: [],      // 当前品牌全色（已 prepare）
    palette: [],          // 生效色板
    cells: null, delta: null,
    idx: null,            // Int16Array，-1=空格
    edits: new Map(),     // 格子 -> 色号（跨重生成保留）
    undo: [], redo: [],
    tool: 'none', brushCode: null,
    cursor: -1,           // 键盘光标格子索引，-1 = 未启用
    kbd: false,           // 是否处于键盘操作态（显示光标环）
    highlight: null,      // 高亮的色号
    done: new Set(),      // 已拼完的色号
    view: 'pattern',
    zoom: 20,
    phys: null,
    ai: { ok: false, concepts: [] },
    geo: null,
  };

  const SAMPLES = 8;      // 每格采样边长（上限，超大图纸会自动降采样）
  const MAX_CELLS = 600;  // 水平/垂直最大格数
  const OFFSCREEN_MAX = 8e6; // 采样画布像素上限，沿用 ya-chang 的 OFF_MAX

  // ============================================================ 主题
  // 明暗双主题：首次访问跟随系统，手动切换后用 localStorage 记忆。
  // 交互与图标思路来自 ya-chang/bead-pattern-generator (MIT)。
  const THEME_KEY = 'pindou-theme';
  const ICON_SUN = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2v2.4M12 19.6V22M4.4 4.4l1.7 1.7M17.9 17.9l1.7 1.7M2 12h2.4M19.6 12H22M4.4 19.6l1.7-1.7M17.9 6.1l1.7-1.7"/></svg>';
  const ICON_MOON = '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z"/></svg>';

  function applyTheme(t) {
    document.documentElement.dataset.theme = t;
    const b = $('btnTheme');
    if (b) {
      b.innerHTML = t === 'dark' ? ICON_SUN : ICON_MOON;
      b.title = (t === 'dark' ? '浅色模式' : '深色模式') + ' (T)';
    }
  }

  function toggleTheme() {
    const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(t);
    try { localStorage.setItem(THEME_KEY, t); } catch (e) { /* 隐私模式忽略 */ }
  }

  function initTheme() {
    let t = null;
    try { t = localStorage.getItem(THEME_KEY); } catch (e) { /* 忽略 */ }
    if (t !== 'dark' && t !== 'light') {
      t = (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) ? 'dark' : 'light';
    }
    applyTheme(t);
  }

  // ============================================================ 工具
  function toast(msg, isErr) {
    const el = $('toast');
    el.textContent = msg;
    el.className = 'toast' + (isErr ? ' err' : '');
    el.hidden = false;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { el.hidden = true; }, isErr ? 4200 : 2200);
  }

  function debounce(fn, ms) {
    let t;
    return function () { clearTimeout(t); t = setTimeout(fn, ms); };
  }

  function brandById(id) { return P.brands.find((b) => b.id === id) || P.brands[0]; }

  // ============================================================ 色板
  function loadBrand() {
    const b = brandById(S.brandId);
    S.basePalette = C.preparePalette(b.colors);
    $('palMeta').textContent = b.name + ' · ' + b.colors.length + ' 色 · ' + b.sizes.join('/') + 'mm';
    const setSel = $('set');
    setSel.innerHTML = '';
    if (b.sets && b.sets.length) {
      $('setWrap').style.display = '';
      const opt0 = document.createElement('option');
      opt0.value = ''; opt0.textContent = '全部 ' + b.colors.length + ' 色';
      setSel.appendChild(opt0);
      b.sets.forEach((s) => {
        const o = document.createElement('option');
        o.value = s.id; o.textContent = s.name + '（' + s.count + ' 色）';
        setSel.appendChild(o);
      });
      setSel.value = S.setId;
    } else {
      $('setWrap').style.display = 'none';
    }
    rebuildPalette();
  }

  function rebuildPalette() {
    const b = brandById(S.brandId);
    const setCodes = S.setId ? new Set((b.sets.find((s) => s.id === S.setId) || {}).codes || []) : null;
    S.palette = S.basePalette.filter((p) => {
      if (setCodes && !setCodes.has(p.c)) return false;
      if (S.excluded.has(p.c)) return false;
      if (p.x && S.specialOff.has(p.x)) return false;
      return true;
    });
    if (!S.palette.length) {
      toast('色板被排空了，已恢复全部色号', true);
      S.excluded.clear();
      S.palette = S.basePalette.slice();
    }
    // 换品牌/换套装/排除色号后，旧索引图可能越界。发现越界就作废，等下一次 regenerate 重建，
    // 否则 renderSwatches / 渲染会拿旧索引去查新色板而抛错。
    if (S.idx) {
      for (let i = 0; i < S.idx.length; i++) {
        if (S.idx[i] >= S.palette.length) { S.idx = null; S.edits.clear(); break; }
      }
    }
    renderSwatches();
  }

  function renderSwatches() {
    const box = $('swatches');
    const used = new Set();
    if (S.idx) {
      for (let i = 0; i < S.idx.length; i++) {
        const v = S.idx[i];
        if (v >= 0 && S.palette[v]) used.add(S.palette[v].c);
      }
    }
    box.innerHTML = '';
    const frag = document.createDocumentFragment();
    S.basePalette.forEach((p) => {
      const d = document.createElement('div');
      const off = S.excluded.has(p.c) || (p.x && S.specialOff.has(p.x));
      d.className = 'sw' + (off ? ' off' : '') + (used.has(p.c) ? ' used' : '');
      d.style.background = p.h;
      d.title = p.c + (p.n ? ' ' + p.n : '') + '  ' + p.h + (p.x ? '  [' + p.x + ']' : '');
      d.dataset.code = p.c;
      d.addEventListener('click', () => {
        if (S.excluded.has(p.c)) S.excluded.delete(p.c); else S.excluded.add(p.c);
        rebuildPalette(); regenerate();
      });
      frag.appendChild(d);
    });
    box.appendChild(frag);
  }

  function renderSpecialFilters() {
    const box = $('specialFilters');
    box.innerHTML = '';
    const kinds = new Map();
    P.brands.forEach((b) => b.colors.forEach((c) => { if (c.x) kinds.set(c.x, (kinds.get(c.x) || 0) + 1); }));
    const LABEL = {
      neon: '荧光', glow: '夜光', pearl: '珠光', glitter: '闪粉',
      transparent: '透明', metallic: '金属', noniron: '不可熨烫',
    };
    // 默认关闭：夜光/珠光/闪粉/透明/金属/不可熨烫（不参与常规配色）
    ['glow', 'pearl', 'glitter', 'transparent', 'metallic', 'noniron'].forEach((k) => S.specialOff.add(k));
    kinds.forEach((n, k) => {
      const btn = document.createElement('button');
      btn.className = 'chipbtn' + (S.specialOff.has(k) ? '' : ' on');
      btn.textContent = (S.specialOff.has(k) ? '✕ ' : '✓ ') + (LABEL[k] || k);
      btn.title = '共 ' + n + ' 色。关闭后不参与匹配';
      btn.addEventListener('click', () => {
        if (S.specialOff.has(k)) S.specialOff.delete(k); else S.specialOff.add(k);
        btn.className = 'chipbtn' + (S.specialOff.has(k) ? '' : ' on');
        btn.textContent = (S.specialOff.has(k) ? '✕ ' : '✓ ') + (LABEL[k] || k);
        rebuildPalette(); regenerate();
      });
      box.appendChild(btn);
    });
  }

  // ============================================================ 图像准备
  /** 源图（应用裁剪）→ 画到 w×h 的工作画布，按 fitMode 适配 */
  function drawSourceTo(w, h, fit) {
    const cv = document.createElement('canvas');
    cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.clearRect(0, 0, w, h);
    if (!S.src) return cv;
    const c = S.crop || { x: 0, y: 0, w: S.src.w, h: S.src.h };
    let dw, dh, dx, dy;
    if (fit === 'stretch') {
      dw = w; dh = h; dx = 0; dy = 0;
    } else {
      const sc = fit === 'contain' ? Math.min(w / c.w, h / c.h) : Math.max(w / c.w, h / c.h);
      dw = c.w * sc; dh = c.h * sc;
      dx = (w - dw) / 2; dy = (h - dh) / 2;
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(S.src.img, c.x, c.y, c.w, c.h, dx, dy, dw, dh);
    return cv;
  }

  /** 亮度/对比度/饱和度 + 背景去除，返回处理后的 ImageData */
  function processPixels(cv) {
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    const img = ctx.getImageData(0, 0, cv.width, cv.height);
    const d = img.data;
    const br = +$('adjB').value, ct = +$('adjC').value, sa = +$('adjS').value;
    const cf = (259 * (ct * 2.55 + 255)) / (255 * (259 - ct * 2.55));
    const sat = 1 + sa / 100;

    if (br || ct || sa) {
      for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] < 8) continue;
        let r = d[i], g = d[i + 1], b = d[i + 2];
        if (br) { r += br * 2.55; g += br * 2.55; b += br * 2.55; }
        if (ct) { r = cf * (r - 128) + 128; g = cf * (g - 128) + 128; b = cf * (b - 128) + 128; }
        if (sa) {
          const gray = 0.299 * r + 0.587 * g + 0.114 * b;
          r = gray + (r - gray) * sat; g = gray + (g - gray) * sat; b = gray + (b - gray) * sat;
        }
        d[i] = r < 0 ? 0 : r > 255 ? 255 : r;
        d[i + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
        d[i + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
      }
    }

    const mode = $('bgMode').value;
    const tol = +$('bgTol').value;
    const W = cv.width, H = cv.height;
    if (mode === 'white') {
      for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] < 8) continue;
        if (d[i] > 255 - tol && d[i + 1] > 255 - tol && d[i + 2] > 255 - tol) d[i + 3] = 0;
      }
      ctx.putImageData(img, 0, 0);
      return img;
    }
    if (mode === 'auto' && tol > 0) {
      // Sobel 边缘保护的洪水填充：背景参考色取边框采样平均，强边缘处停止扩散，
      // 不会像朴素泛洪那样沿抗锯齿边缘渗进主体。
      const r = C.removeBackground(d, W, H, tol, 110);
      const out = new ImageData(r.data, W, H);
      ctx.putImageData(out, 0, 0);
      return out;
    }
    ctx.putImageData(img, 0, 0);
    return img;
  }

  // ============================================================ 生成
  function regenerate() {
    if (!S.src) { renderStage(); return; }
    const cols = S.cols, rows = S.rows;
    // 采样密度：每格最多 8×8 像素；整张离屏画布超过 8M 像素时逐级降采样。
    // 这样 600×600 也能在几秒内跑完，而不是卡住浏览器。
    let cs = SAMPLES;
    while (cs > 2 && cols * cs * rows * cs > OFFSCREEN_MAX) cs--;
    const w = cols * cs, h = rows * cs;
    const cv = drawSourceTo(w, h, $('fitMode').value);
    const img = processPixels(cv);

    S.cells = C.quantize(img.data, cols, rows, cs, $('pickMode').value, 96,
      C.sobelGradient(img.data, w, h));
    const m = C.match(S.cells, cols, rows, S.palette, {
      algo: $('algo').value,
      dither: $('dither').value,
      ditherStrength: +$('ditherS').value / 100,
    });
    let idx = m.idx;
    const maxC = +$('maxColors').value;
    if (maxC > 0) {
      idx = $('mergeMode').value === 'kmeans'
        ? C.mergeKMeans(idx, S.palette, maxC)
        : C.limitColors(idx, S.palette, maxC, $('algo').value);
    }
    const ds = +$('despeckle').value;
    if (ds > 1) idx = C.despeckle(idx, cols, rows, ds);
    if ($('stray').checked) idx = C.removeStray(idx, cols, rows, S.palette, $('algo').value);

    S.delta = m.delta;
    S.idx = idx;
    applyEdits();
    afterGenerate();
  }

  /** 把手工修改覆盖到当前 idx 上 */
  function applyEdits() {
    if (!S.edits.size || !S.idx) return;
    const codeToIdx = new Map(S.palette.map((p, i) => [p.c, i]));
    S.edits.forEach((code, cell) => {
      if (cell >= S.idx.length) return;
      S.idx[cell] = code == null ? -1 : (codeToIdx.has(code) ? codeToIdx.get(code) : S.idx[cell]);
    });
  }

  function afterGenerate() {
    if (S.idx && S.cursor >= S.idx.length) S.cursor = -1;
    if (S.cursor < 0) $('stHover').textContent = '';
    S.phys = computePhys();
    renderStage();
    if (S._fit) { S._fit = false; fitZoom(); }
    renderBom();
    renderPhys();
    renderSwatches();
    updateStatus();
    updateUndoButtons();
    scheduleAutosave();
  }

  function computePhys() {
    const counts = S.idx ? C.countColors(S.idx) : new Map();
    return C.physical({
      cols: S.cols, rows: S.rows,
      beadKey: $('beadKey').value,
      boardId: $('boardId').value,
      shrinkPct: +$('shrink').value,
      materialKey: $('materialKey').value,
      ratePerMin: +$('rate').value,
      counts,
    });
  }

  // ============================================================ 渲染
  function renderStage() {
    const cv = $('stageCanvas');
    $('emptyHint').style.display = S.idx ? 'none' : '';
    if (!S.idx) { cv.width = 1; cv.height = 1; S.geo = null; return; }
    const st = {
      cols: S.cols, rows: S.rows, idx: S.idx, palette: S.palette,
      phys: S.phys, done: S.done, highlight: null,
    };
    let geo, draw;
    if (S.view === 'pattern') {
      const hi = S.highlight ? S.palette.findIndex((p) => p.c === S.highlight) : -1;
      st.highlight = hi >= 0 ? hi : null;
      const opt = {
        cell: S.zoom,
        showCodes: $('showCodes').checked,
        showGrid: $('showGrid').checked,
        showCoords: $('showCoords').checked,
        showBoards: $('showBoards').checked,
        cursor: S.kbd && S.cursor >= 0 ? S.cursor : -1,
      };
      draw = (ctx) => R.drawPattern(ctx, st, opt);
    } else {
      const opt = { cell: S.zoom, mode: S.view, margin: 4 };
      draw = (ctx) => R.drawPreview(ctx, st, opt);
    }
    // 先在离屏画布上量出尺寸，再改 canvas.width/height —— 直接赋值会重置位图，
    // 先画后设尺寸会把刚画的内容全部清空。
    geo = draw(R.newCanvas(8, 8).getContext('2d'));
    cv.width = Math.round(geo.w);
    cv.height = Math.round(geo.h);
    draw(cv.getContext('2d'));
    S.geo = geo;
  }

  function updateStatus() {
    if (!S.idx || !S.phys) {
      ['stSize', 'stBeads', 'stColors', 'stDelta'].forEach((i) => { $(i).textContent = '—'; });
      return;
    }
    $('stSize').textContent = S.cols + ' × ' + S.rows + ' 格';
    $('stBeads').textContent = S.phys.beads + ' 颗';
    $('stColors').textContent = S.phys.colors + ' 色';
    let sum = 0, n = 0, worst = 0;
    for (let i = 0; i < S.idx.length; i++) {
      if (S.idx[i] < 0) continue;
      sum += S.delta[i]; n++;
      if (S.delta[i] > worst) worst = S.delta[i];
    }
    $('stDelta').textContent = n
      ? '平均色差 ' + (sum / n).toFixed(1) + ' · 最大 ' + worst.toFixed(1)
      : '—';
  }

  function renderPhys() {
    const p = S.phys;
    if (!p) return;
    const fmtTime = (m) => (m < 60 ? Math.round(m) + ' 分钟'
      : (m / 60).toFixed(1) + ' 小时');
    $('physBox').innerHTML = [
      ['成品尺寸', '<span class="big">' + p.widthCm.toFixed(1) + ' × ' + p.heightCm.toFixed(1) + '</span> cm'],
      ['格数', p.cols + ' × ' + p.rows],
      ['豆径', p.spec.name],
      ['钉距', p.pitch + ' mm'],
      ['总颗数', '<b>' + p.beads + '</b> 颗'],
      ['颜色数', p.colors + ' 色'],
      ['总重量', '<b>' + p.grams.toFixed(1) + '</b> g（单颗 ' + (p.unitGram * 1000).toFixed(1) + ' mg）'],
      ['需购袋数', p.packs + ' 袋（' + p.spec.packCount + ' 颗/袋）'],
      ['拼板', (p.boardsTotal > 1 ? '<span class="warn">' + p.boardsTotal + ' 块</span>' : '1 块')
        + ' · ' + p.boardsX + '×' + p.boardsY],
      ['拼板规格', p.boardName],
      ['预计耗时', fmtTime(p.minutes)],
    ].map(([k, v]) => '<dt>' + k + '</dt><dd>' + v + '</dd>').join('');

    $('ironBox').innerHTML = [
      ['材质', p.material.name],
      ['熔点', p.material.melt],
      ['建议温度', '<b>' + p.iron.temp + '</b>'],
      ['按压时间', p.iron.time],
      ['要点', '<span style="text-align:left;display:block">' + p.iron.note + '</span>'],
      ['材质说明', '<span style="text-align:left;display:block">' + p.material.note + '</span>'],
    ].map(([k, v]) => '<dt>' + k + '</dt><dd>' + v + '</dd>').join('');
  }

  function renderBom() {
    const box = $('bom');
    box.innerHTML = '';
    if (!S.idx) { $('bomMeta').textContent = ''; return; }
    const items = R.legendItems({ idx: S.idx, palette: S.palette });
    $('bomMeta').textContent = items.length + ' 色 / ' + S.phys.beads + ' 颗';
    const frag = document.createDocumentFragment();
    items.forEach((it) => {
      const row = document.createElement('div');
      row.className = 'bomrow' + (S.highlight === it.code ? ' hi' : '') + (S.done.has(it.code) ? ' done' : '');
      const sw = document.createElement('div');
      sw.className = 'sw2'; sw.style.background = it.hex;
      const nm = document.createElement('div');
      nm.className = 'nm';
      nm.innerHTML = '<b>' + it.code + '</b><i>' + (it.name || '') + '</i>';
      const ct = document.createElement('div');
      ct.className = 'ct'; ct.textContent = it.count;
      ct.title = '点击标记为已拼完';
      row.append(sw, nm, ct);
      row.addEventListener('click', (e) => {
        if (e.target === ct) {
          if (S.done.has(it.code)) S.done.delete(it.code); else S.done.add(it.code);
        } else {
          S.highlight = S.highlight === it.code ? null : it.code;
          S.brushCode = it.code;
        }
        renderBom(); renderStage();
      });
      frag.appendChild(row);
    });
    box.appendChild(frag);
  }

  // ============================================================ 编辑
  function pushEdit(cells, before, after) {
    S.undo.push({ cells, before, after });
    if (S.undo.length > 200) S.undo.shift();
    S.redo.length = 0;
    updateUndoButtons();
  }

  function updateUndoButtons() {
    $('btnUndo').disabled = !S.undo.length;
    $('btnRedo').disabled = !S.redo.length;
  }

  function setCell(i, code) {
    const before = S.idx[i];
    const after = code == null ? -1 : S.palette.findIndex((p) => p.c === code);
    if (after < 0 && code != null) return false;
    if (before === after) return false;
    S.idx[i] = after;
    S.edits.set(i, code);
    return { before, after };
  }

  function cellFromEvent(e) {
    if (!S.geo) return -1;
    const cv = $('stageCanvas');
    const r = cv.getBoundingClientRect();
    const x = (e.clientX - r.left) * (cv.width / r.width);
    const y = (e.clientY - r.top) * (cv.height / r.height);
    const gx = Math.floor((x - (S.geo.ox || 0)) / S.geo.cell);
    const gy = Math.floor((y - (S.geo.oy || 0)) / S.geo.cell);
    if (gx < 0 || gy < 0 || gx >= S.cols || gy >= S.rows) return -1;
    return gy * S.cols + gx;
  }

  let stroke = null;

  /** 一格可能对应多个落点：本体 + 左右/上下镜像 */
  function mirrorTargets(i) {
    const out = [i];
    const mh = $('mirrorH').checked, mv = $('mirrorV').checked;
    if (!mh && !mv) return out;
    const x = i % S.cols, y = (i / S.cols) | 0;
    const add = (xx, yy) => {
      if (xx < 0 || yy < 0 || xx >= S.cols || yy >= S.rows) return;
      const j = yy * S.cols + xx;
      if (!out.includes(j)) out.push(j);
    };
    if (mh) add(S.cols - 1 - x, y);
    if (mv) add(x, S.rows - 1 - y);
    if (mh && mv) add(S.cols - 1 - x, S.rows - 1 - y);
    return out;
  }

  function onPointerDown(e) {
    if (!S.idx || S.tool === 'none') return;
    const i = cellFromEvent(e);
    if (i < 0) return;
    e.preventDefault();
    S.kbd = false;
    S.cursor = i;
    $('stageCanvas').focus({ preventScroll: true });
    if (S.tool === 'pick') {
      const v = S.idx[i];
      if (v >= 0) { S.brushCode = S.palette[v].c; toast('吸取 ' + S.palette[v].c); }
      setTool('brush');
      return;
    }
    if (S.tool === 'fill') {
      const code = S.brushCode;
      const to = code == null ? -1 : S.palette.findIndex((p) => p.c === code);
      if (to < 0) { toast('先选一个色号', true); return; }
      const copy = Int16Array.from(S.idx);
      let n = 0;
      // 镜像开启时对每个落点各填一次
      mirrorTargets(i).forEach((t) => { n += C.floodFill(S.idx, S.cols, S.rows, t, to); });
      const cells = [], before = [], after = [];
      for (let k = 0; k < S.idx.length; k++) {
        if (copy[k] !== S.idx[k]) {
          cells.push(k); before.push(copy[k]); after.push(S.idx[k]);
          S.edits.set(k, S.idx[k] >= 0 ? S.palette[S.idx[k]].c : null);
        }
      }
      if (cells.length) pushEdit(cells, before, after);
      if (n) {
        S.phys = computePhys(); renderStage(); renderBom(); renderPhys(); updateStatus();
        scheduleAutosave();
      }
      return;
    }
    stroke = { cells: [], before: [], after: [], last: null };
    paintAt(i);
    $('stageCanvas').setPointerCapture(e.pointerId);
  }

  function paintAt(i) {
    const code = S.tool === 'eraser' ? null : S.brushCode;
    if (S.tool === 'brush' && code == null) { toast('先在用豆清单里选一个色号', true); S.tool = 'none'; return; }
    const x = i % S.cols, y = (i / S.cols) | 0;
    // 上一格到这一格之间用 Bresenham 补齐，快速拖动不会断点
    const pts = stroke.last ? C.lineCells(stroke.last[0], stroke.last[1], x, y) : [[x, y]];
    stroke.last = [x, y];
    for (const [px, py] of pts) {
      const j = py * S.cols + px;
      for (const t of mirrorTargets(j)) {
        if (stroke.cells.includes(t)) continue;
        const res = setCell(t, code);
        if (res) { stroke.cells.push(t); stroke.before.push(res.before); stroke.after.push(res.after); }
      }
    }
  }

  function onPointerMove(e) {
    const i = cellFromEvent(e);
    if (S.kbd) { S.kbd = false; renderStage(); }
    if (S.idx && i >= 0 && S.geo) {
      const v = S.idx[i];
      const x = (i % S.cols) + 1, y = ((i / S.cols) | 0) + 1;
      $('stHover').textContent = '第 ' + y + ' 行 第 ' + x + ' 列 · '
        + (v >= 0 ? S.palette[v].c + (S.palette[v].n ? ' ' + S.palette[v].n : '') : '空格');
    }
    if (!stroke || i < 0) return;
    paintAt(i);
    renderStage();
  }

  function onPointerUp() {
    if (!stroke) return;
    if (stroke.cells.length) {
      pushEdit(stroke.cells, stroke.before, stroke.after);
      S.phys = computePhys();
      renderStage(); renderBom(); renderPhys(); updateStatus(); renderSwatches();
      scheduleAutosave();
    }
    stroke = null;
  }

  function undo() {
    const op = S.undo.pop();
    if (!op) return;
    op.cells.forEach((c, k) => {
      S.idx[c] = op.before[k];
      const v = op.before[k];
      S.edits.set(c, v >= 0 ? S.palette[v].c : null);
    });
    S.redo.push(op);
    afterGenerate();
  }

  function redo() {
    const op = S.redo.pop();
    if (!op) return;
    op.cells.forEach((c, k) => {
      S.idx[c] = op.after[k];
      const v = op.after[k];
      S.edits.set(c, v >= 0 ? S.palette[v].c : null);
    });
    S.undo.push(op);
    afterGenerate();
  }

  function setTool(t) {
    S.tool = t;
    document.querySelectorAll('#toolSeg button').forEach((b) => b.classList.toggle('on', b.dataset.t === t));
    $('stageCanvas').classList.toggle('painting', t !== 'none');
  }

  // ============================================================ 键盘光标
  // 方向键移动、空格/回车落笔、Delete 擦除。给不方便用鼠标的场景一条完整编辑路径
  // （光标导航思路来自 BeadGridStudio）。
  function initCursor() {
    if (!S.idx) return -1;
    for (let i = 0; i < S.idx.length; i++) if (S.idx[i] >= 0) return i;
    return Math.floor(S.rows / 2) * S.cols + Math.floor(S.cols / 2);
  }

  function showCursorStatus() {
    if (S.cursor < 0 || !S.idx) { $('stHover').textContent = ''; return; }
    const v = S.idx[S.cursor];
    const x = (S.cursor % S.cols) + 1, y = ((S.cursor / S.cols) | 0) + 1;
    $('stHover').textContent = '键盘光标 第 ' + y + ' 行 第 ' + x + ' 列 · '
      + (v >= 0 ? S.palette[v].c + (S.palette[v].n ? ' ' + S.palette[v].n : '') : '空格');
  }

  function moveCursor(key) {
    if (!S.idx) return false;
    if (S.cursor < 0) {
      S.cursor = initCursor();
    } else {
      const p = C.navTarget({ x: S.cursor % S.cols, y: (S.cursor / S.cols) | 0 }, key, S.cols, S.rows);
      if (!p) return false;
      S.cursor = p.y * S.cols + p.x;
    }
    S.kbd = true;
    renderStage();
    showCursorStatus();
    return true;
  }

  function applyAtCursor(erase) {
    if (!S.idx || S.cursor < 0) return;
    const code = erase ? null : S.brushCode;
    if (!erase && code == null) { toast('先在用豆清单里选一个色号', true); return; }
    const cells = [], before = [], after = [];
    for (const t of mirrorTargets(S.cursor)) {
      const res = setCell(t, code);
      if (res) { cells.push(t); before.push(res.before); after.push(res.after); }
    }
    if (!cells.length) return;
    pushEdit(cells, before, after);
    S.phys = computePhys();
    renderStage(); renderBom(); renderPhys(); updateStatus(); renderSwatches();
    showCursorStatus();
    scheduleAutosave();
  }

  // ============================================================ 输入
  function setSource(img, name, keepCrop) {
    S.src = { img, w: img.naturalWidth || img.width, h: img.naturalHeight || img.height, name };
    if (!keepCrop) S.crop = null;
    S.edits.clear(); S.undo.length = 0; S.redo.length = 0; S.done.clear(); S.highlight = null;
    S.cursor = -1; S.kbd = false;
    S._fit = true;      // 新图载入后自动缩放到窗口大小
    drawSrcPreview();
    $('btnCrop').disabled = false;
    $('btnClear').disabled = false;
    $('btnAiArt').disabled = !S.ai.ok;
    $('srcMeta').textContent = name + ' · ' + S.src.w + '×' + S.src.h + ' px'
      + (S.crop ? ' · 已裁剪 ' + S.crop.w + '×' + S.crop.h : '');
  }

  function drawSrcPreview() {
    const cv = $('srcPreview');
    const ctx = cv.getContext('2d');
    const N = 260;
    cv.width = N; cv.height = N;
    ctx.clearRect(0, 0, N, N);
    if (!S.src) return;
    const c = S.crop || { x: 0, y: 0, w: S.src.w, h: S.src.h };
    const sc = Math.min(N / c.w, N / c.h);
    const dw = c.w * sc, dh = c.h * sc;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(S.src.img, c.x, c.y, c.w, c.h, (N - dw) / 2, (N - dh) / 2, dw, dh);
  }

  function loadFile(file) {
    if (!file) return;
    const fr = new FileReader();
    fr.onload = () => {
      const img = new Image();
      img.onload = () => {
        const ratio = img.naturalWidth / img.naturalHeight;
        if ($('lockRatio').checked) {
          S.rows = Math.max(1, Math.min(MAX_CELLS, Math.round(S.cols / ratio)));
          $('rows').value = S.rows;
        }
        setSource(img, file.name);
        regenerate();
      };
      img.onerror = () => toast('图片读取失败', true);
      img.src = fr.result;
    };
    fr.readAsDataURL(file);
  }

  function loadDataUrl(url, name, cols, rows) {
    const img = new Image();
    img.onload = () => {
      if (cols) { S.cols = cols; S.rows = rows; $('cols').value = cols; $('rows').value = rows; }
      setSource(img, name);
      regenerate();
    };
    img.src = url;
  }

  // 简单示例图（程序生成，不依赖外部文件）
  function makeSample() {
    const cv = document.createElement('canvas');
    cv.width = 256; cv.height = 256;
    const g = cv.getContext('2d');
    g.fillStyle = '#ffd43b'; g.fillRect(0, 0, 256, 256);
    // 一只小鸟
    g.fillStyle = '#4dabf7';
    g.beginPath(); g.ellipse(120, 140, 78, 62, 0, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#1c7ed6';
    g.beginPath(); g.ellipse(160, 175, 50, 34, 0.3, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fff';
    g.beginPath(); g.arc(96, 118, 20, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#212529';
    g.beginPath(); g.arc(100, 120, 9, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#f76707';
    g.beginPath(); g.moveTo(42, 132); g.lineTo(8, 146); g.lineTo(44, 158); g.closePath(); g.fill();
    g.fillStyle = '#e8590c';
    g.beginPath(); g.moveTo(150, 110); g.lineTo(196, 84); g.lineTo(186, 128); g.closePath(); g.fill();
    return cv.toDataURL('image/png');
  }

  // ============================================================ AI
  async function aiStatus() {
    const badge = $('aiBadge');
    try {
      const r = await fetch('/api/ai/status');
      const j = await r.json();
      S.ai.ok = !!j.ok;
      S.ai.concepts = j.concepts || [];
      if (j.ok) {
        badge.className = 'sub ok';
        badge.textContent = 'AI 权重就绪 · torch ' + j.torch + (j.cuda ? ' · CUDA' : ' · CPU')
          + ' · ' + S.ai.concepts.length + ' 个文生概念';
        const dl = $('t2pList');
        dl.innerHTML = '';
        S.ai.concepts.forEach((c) => {
          const o = document.createElement('option');
          o.value = c.zh; o.label = c.en;
          dl.appendChild(o);
        });
        $('btnAiArt').disabled = !S.src;
      } else {
        badge.className = 'sub bad';
        badge.textContent = 'AI 权重不可用：' + (j.error || '未知') + '（手动模式可用）';
      }
    } catch (e) {
      S.ai.ok = false;
      badge.className = 'sub bad';
      badge.textContent = '未连接本地服务（AI 不可用，手动模式可用）';
    }
  }

  async function aiPixelArt() {
    if (!S.src || !S.ai.ok) return;
    const size = +$('aiSize').value;
    const btn = $('btnAiArt');
    btn.disabled = true; btn.textContent = '推理中…';
    try {
      const cv = drawSourceTo(512, 512, 'contain');
      const blob = await new Promise((r) => cv.toBlob(r, 'image/png'));
      const buf = await blob.arrayBuffer();
      let bin = '';
      const u8 = new Uint8Array(buf);
      for (let i = 0; i < u8.length; i += 0x8000) bin += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
      const r = await fetch('/api/ai/pixelart', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: btoa(bin), size, k: 12 }),
      });
      const j = await r.json();
      if (j.error) throw new Error(j.error);
      loadDataUrl('data:image/png;base64,' + j.png, 'AI像素画 ' + size + '×' + size, size, size);
      toast('AI 像素化完成 · 前景占比 ' + (j.fgRatio * 100).toFixed(0) + '%');
    } catch (e) {
      toast('AI 像素化失败：' + e.message, true);
    } finally {
      btn.disabled = false; btn.textContent = '图片 → 像素画';
    }
  }

  async function aiText2Pixel() {
    const text = $('t2pText').value.trim();
    if (!text) { toast('先输入一个词', true); return; }
    if (!S.ai.ok) { toast('AI 权重不可用', true); return; }
    const btn = $('btnT2P');
    btn.disabled = true; btn.textContent = '生成中…';
    try {
      const r = await fetch('/api/ai/text2pixel', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      const j = await r.json();
      if (j.error) throw new Error(j.error);
      if (!j.supported) {
        const m = j.matched;
        $('t2pHint').textContent = '「' + text + '」不在 73 个概念里。'
          + (m ? '最接近的是「' + m.zh + '」（相似度 ' + m.score.toFixed(2) + '），可在下拉里选。' : '');
        toast('该词未收录', true);
        return;
      }
      loadDataUrl('data:image/png;base64,' + j.png, '文生像素画「' + (j.matched ? j.matched.zh : text) + '」', 32, 32);
      $('t2pHint').textContent = '已生成「' + (j.matched ? j.matched.zh + ' / ' + j.matched.en : text)
        + '」· ' + j.colors + ' 色';
    } catch (e) {
      toast('生成失败：' + e.message, true);
    } finally {
      btn.disabled = false; btn.textContent = '生成';
    }
  }

  // ============================================================ 裁剪
  let cropState = null;
  function openCrop() {
    if (!S.src) return;
    const cv = $('cropCanvas');
    const ctx = cv.getContext('2d');
    const N = 520;
    cv.width = N; cv.height = N;
    const sc = Math.min(N / S.src.w, N / S.src.h);
    const dw = S.src.w * sc, dh = S.src.h * sc;
    const ox = (N - dw) / 2, oy = (N - dh) / 2;
    cropState = { sc, ox, oy, dw, dh, rect: S.crop ? { ...S.crop } : null, drag: null };
    drawCrop();
    $('cropModal').hidden = false;
  }

  function drawCrop() {
    const cv = $('cropCanvas'), ctx = cv.getContext('2d');
    const cs = cropState;
    ctx.fillStyle = '#111'; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.drawImage(S.src.img, cs.ox, cs.oy, cs.dw, cs.dh);
    if (!cs.rect) return;
    ctx.fillStyle = 'rgba(0,0,0,.55)';
    const r = cs.rect;
    const rx = cs.ox + r.x * cs.sc, ry = cs.oy + r.y * cs.sc;
    const rw = r.w * cs.sc, rh = r.h * cs.sc;
    ctx.fillRect(0, 0, cv.width, ry);
    ctx.fillRect(0, ry + rh, cv.width, cv.height - ry - rh);
    ctx.fillRect(0, ry, rx, rh);
    ctx.fillRect(rx + rw, ry, cv.width - rx - rw, rh);
    ctx.strokeStyle = '#2f6fed'; ctx.lineWidth = 2;
    ctx.strokeRect(rx, ry, rw, rh);
  }

  function cropPointer(e, phase) {
    const cv = $('cropCanvas');
    const b = cv.getBoundingClientRect();
    const px = (e.clientX - b.left) * (cv.width / b.width);
    const py = (e.clientY - b.top) * (cv.height / b.height);
    const cs = cropState;
    const sx = Math.max(0, Math.min(S.src.w, (px - cs.ox) / cs.sc));
    const sy = Math.max(0, Math.min(S.src.h, (py - cs.oy) / cs.sc));
    if (phase === 'down') { cs.drag = { x: sx, y: sy }; cs.rect = { x: sx, y: sy, w: 1, h: 1 }; }
    else if (phase === 'move' && cs.drag) {
      const x0 = Math.min(cs.drag.x, sx), y0 = Math.min(cs.drag.y, sy);
      cs.rect = { x: x0, y: y0, w: Math.max(1, Math.abs(sx - cs.drag.x)), h: Math.max(1, Math.abs(sy - cs.drag.y)) };
      drawCrop();
    } else if (phase === 'up') cs.drag = null;
  }

  // ============================================================ 导出
  function exportState() {
    return { cols: S.cols, rows: S.rows, idx: S.idx, palette: S.palette, phys: S.phys, done: S.done };
  }

  async function exportPng(dpi) {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const b = brandById(S.brandId);
    const title = '拼豆图纸 · ' + S.cols + '×' + S.rows + ' 格 · ' + S.phys.spec.name
      + ' · 成品 ' + S.phys.widthCm.toFixed(1) + '×' + S.phys.heightCm.toFixed(1) + 'cm · ' + b.name;
    const cv = R.exportPatternPNG(exportState(), {
      dpi: dpi || 0, cell: Math.max(18, S.zoom), legend: true, title,
      showCodes: true, showGrid: true, showCoords: true, showBoards: true,
    });
    const blob = await R.canvasToBlob(cv);
    R.download(blob, '拼豆图纸_' + S.cols + 'x' + S.rows + (dpi ? '_1比1' : '') + '.png');
    const m = cv._meta;
    if (m && m.clamped) {
      toast('图纸过大，已自动降到 ' + Math.round(m.cell / m.wanted * 100) + '% 比例导出（'
        + cv.width + '×' + cv.height + ' px）', true);
    } else {
      toast('已导出 ' + cv.width + '×' + cv.height + ' px');
    }
  }

  /** 纯像素图：1 格 = 1 像素，透明底，最近邻放大（ya-chang 的 exportRaw 思路） */
  async function exportPixel() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const cv = R.exportPixelPNG(exportState(), { scale: 16, bg: 'transparent' });
    const blob = await R.canvasToBlob(cv);
    R.download(blob, '像素图_' + S.cols + 'x' + S.rows + '.png');
    toast('已导出像素图 ' + cv.width + '×' + cv.height + '（' + cv._meta.scale + '× 最近邻，透明底）');
  }

  function exportCsv() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const txt = R.toCSV(exportState(), brandById(S.brandId).name);
    R.download(txt, '用豆清单_' + S.cols + 'x' + S.rows + '.csv', 'text/csv;charset=utf-8');
  }

  function exportSvg() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const svg = R.toSVG(exportState(), {
      cell: Math.max(12, S.zoom), showGrid: true, showCodes: $('showCodes').checked,
    });
    R.download(svg, '拼豆图纸_' + S.cols + 'x' + S.rows + '.svg', 'image/svg+xml');
    toast('已导出 SVG（矢量，可无限放大）');
  }

  /** 自定义颜色：加进当前色板（不在任何品牌色卡里，买不到对应豆子，仅供设计稿） */
  function addCustomColor() {
    const hex = $('customColor').value.toUpperCase();
    const code = '自' + hex.slice(1);
    if (S.palette.some((p) => p.c === code)) { toast('这个颜色已经在色板里了'); return; }
    const [L, a, b] = C.rgbToLab(...C.hexToRgb(hex));
    const entry = Object.assign(C.preparePalette([{ c: code, n: '自定义', h: hex, L, a, b, s: '自', x: '' }])[0]);
    S.basePalette.push(entry);
    S.palette.push(entry);
    $('customMeta').textContent = '已加 ' + code;
    renderSwatches();
    if (S.idx) { S.phys = computePhys(); renderBom(); }
    toast('已加入自定义色 ' + code + '（注意：这不是真实豆子色号）');
  }

  // ---- 本地自动保存（刷新不丢稿）
  const LS_KEY = 'pindou-autosave-v1';
  let autosaveTimer = null;

  function writeAutosave() {
    if (!S.idx) return;
    try {
      const txt = R.toJSON(exportState(), {
        brand: S.brandId, set: S.setId, bead: $('beadKey').value, board: $('boardId').value,
        shrink: +$('shrink').value, material: $('materialKey').value,
        savedAt: new Date().toISOString(),
      });
      localStorage.setItem(LS_KEY, txt);
    } catch (e) { /* 存不下就算了，不打断使用 */ }
  }

  function scheduleAutosave() {
    clearTimeout(autosaveTimer);
    autosaveTimer = setTimeout(() => { autosaveTimer = null; writeAutosave(); }, 700);
  }

  /** 页面隐藏 / 刷新 / 关闭前把待写入的草稿立刻落盘（flush 语义来自 BeadGridStudio） */
  function flushAutosave() {
    if (autosaveTimer == null) return;
    clearTimeout(autosaveTimer);
    autosaveTimer = null;
    writeAutosave();
  }

  function restoreAutosave() {
    let txt = null;
    try { txt = localStorage.getItem(LS_KEY); } catch (e) {
      toast('浏览器禁用了本地存储，刷新会丢失草稿', true);
      return false;
    }
    if (!txt) return false;
    let j = null;
    try { j = JSON.parse(txt); } catch (e) { j = null; }
    // 恢复前先校验，坏存档直接丢弃并提示，而不是让界面进入半坏状态
    const bad = !j || j.format !== 'pindou-project' || !Array.isArray(j.idx)
      || !Number.isInteger(j.cols) || !Number.isInteger(j.rows)
      || j.cols < 1 || j.rows < 1 || j.cols > MAX_CELLS || j.rows > MAX_CELLS
      || j.idx.length !== j.cols * j.rows;
    if (bad) {
      try { localStorage.removeItem(LS_KEY); } catch (e) { /* 忽略 */ }
      toast('本地草稿格式无效，已忽略', true);
      return false;
    }
    try {
      const meta = j.meta || {};
      S.brandId = meta.brand || S.brandId;
      S.setId = meta.set || '';
      $('brand').value = S.brandId;
      loadBrand();
      $('set').value = S.setId;
      rebuildPalette();
      const st = R.fromJSON(txt, (p) => {
        const hit = S.palette.find((q) => q.c === p.c);
        if (hit) return hit;
        const base = S.basePalette.find((q) => q.c === p.c);
        if (base) { S.palette.push(base); return base; }
        const np = C.preparePalette([p])[0];
        S.palette.push(np); return np;
      });
      S.cols = st.cols; S.rows = st.rows;
      $('cols').value = S.cols; $('rows').value = S.rows;
      S.idx = st.idx; S.done = st.done; S.edits.clear();
      S.delta = new Float32Array(S.idx.length);
      if (meta.bead) $('beadKey').value = meta.bead;
      if (meta.board) $('boardId').value = meta.board;
      if (meta.material) $('materialKey').value = meta.material;
      if (meta.shrink != null) { $('shrink').value = meta.shrink; }
      syncBoardSelect(); syncLabels();
      $('srcMeta').textContent = '已恢复上次未保存的草稿';
      afterGenerate();
      return true;
    } catch (e) { return false; }
  }

  function saveProject() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const txt = R.toJSON(exportState(), {
      brand: S.brandId, set: S.setId, bead: $('beadKey').value, board: $('boardId').value,
      shrink: +$('shrink').value, material: $('materialKey').value,
    });
    R.download(txt, '拼豆工程_' + S.cols + 'x' + S.rows + '.json', 'application/json');
  }

  function importPindouProject(txt, file) {
    const j = JSON.parse(txt);
    if (j.format !== 'pindou-project') throw new Error('不是拼豆工程文件');
    const meta = j.meta || {};
    S.brandId = meta.brand || S.brandId;
    S.setId = meta.set || '';
    $('brand').value = S.brandId;
    loadBrand();
    $('set').value = S.setId;
    rebuildPalette();
    const st = R.fromJSON(txt, (p) => {
      const hit = S.palette.find((q) => q.c === p.c);
      if (hit) return hit;
      const base = S.basePalette.find((q) => q.c === p.c);
      if (base) { S.palette.push(base); return base; }
      const np = C.preparePalette([p])[0];
      S.palette.push(np); return np;
    });
    S.cols = st.cols; S.rows = st.rows;
    $('cols').value = S.cols; $('rows').value = S.rows;
    S.idx = st.idx; S.done = st.done; S.edits.clear();
    S.delta = new Float32Array(S.idx.length);
    S.cursor = -1; S.kbd = false;
    if (meta.bead) $('beadKey').value = meta.bead;
    if (meta.board) $('boardId').value = meta.board;
    if (meta.material) $('materialKey').value = meta.material;
    if (meta.shrink != null) { $('shrink').value = meta.shrink; $('shrinkV').textContent = meta.shrink + '%'; }
    S.src = null;
    drawSrcPreview();
    $('srcMeta').textContent = '工程载入：' + file.name;
    $('emptyHint').style.display = 'none';
    afterGenerate();
    toast('工程已载入');
  }

  /** 导入 Bead Grid Studio 工程：十六进制格子逐色映射到当前色板 */
  function importBeadGridProject(txt, file) {
    const g = C.parseBeadGridProject(txt);
    const r = C.mapBeadGridToPalette(g.cells, S.palette, $('algo').value);
    S.cols = g.size; S.rows = g.size;
    $('cols').value = S.cols; $('rows').value = S.rows;
    S.idx = r.idx;
    S.delta = new Float32Array(S.idx.length);
    S.edits.clear(); S.undo.length = 0; S.redo.length = 0;
    S.done.clear(); S.highlight = null; S.cursor = -1; S.kbd = false;
    S.src = null;
    drawSrcPreview();
    $('srcMeta').textContent = 'Bead Grid Studio 工程「' + (g.name || file.name) + '」 · ' + g.size + '×' + g.size;
    $('emptyHint').style.display = 'none';
    $('btnCrop').disabled = true;
    $('btnClear').disabled = true;
    $('btnAiArt').disabled = true;
    S._fit = true;
    afterGenerate();
    toast('已导入 BeadGridStudio 工程：' + r.colors + ' 种颜色映射到最接近色号');
  }

  function loadProject(file) {
    if (!file) return;
    const fr = new FileReader();
    fr.onload = () => {
      let j;
      try {
        j = JSON.parse(fr.result);
      } catch (e) {
        toast('载入失败：JSON 解析错误', true);
        return;
      }
      try {
        if (j && j.format === 'pindou-project') importPindouProject(fr.result, file);
        else if (j && j.version === 1 && Array.isArray(j.cells)) importBeadGridProject(fr.result, file);
        else toast('载入失败：无法识别的工程格式', true);
      } catch (e) {
        toast('载入失败：' + e.message, true);
      }
    };
    fr.readAsText(file);
  }

  // ============================================================ 初始化
  function fillSelect(sel, items, cur) {
    sel.innerHTML = '';
    items.forEach(([v, label]) => {
      const o = document.createElement('option');
      o.value = v; o.textContent = label;
      sel.appendChild(o);
    });
    if (cur != null) sel.value = cur;
  }

  function init() {
    initTheme();
    // 品牌
    fillSelect($('brand'), P.brands.map((b) => [b.id, b.name + '（' + b.colors.length + ' 色）']), S.brandId);
    // 算法
    fillSelect($('algo'), Object.keys(C.ALGOS).map((k) => [k, C.ALGOS[k].name]), 'ciede2000');
    // 豆径
    fillSelect($('beadKey'), Object.keys(C.BEAD_SPECS).map((k) => [k, C.BEAD_SPECS[k].name]), '2.6');
    // 材质
    fillSelect($('materialKey'), Object.keys(C.MATERIALS).map((k) => [k, C.MATERIALS[k].name]), 'blend');
    // 尺寸预设
    const presets = [[29, '29 单板(5mm)'], [32, '32'], [50, '50 板'], [52, '52 板'], [58, '58 双板'],
      [64, '64'], [100, '100'], [104, '104 双板']];
    const box = $('sizePresets');
    presets.forEach(([n, label]) => {
      const b = document.createElement('button');
      b.className = 'chipbtn'; b.textContent = label;
      b.addEventListener('click', () => {
        S.cols = n; $('cols').value = n;
        if ($('lockRatio').checked && S.src) {
          const c = S.crop || { w: S.src.w, h: S.src.h };
          S.rows = Math.max(1, Math.min(MAX_CELLS, Math.round(n * c.h / c.w)));
          $('rows').value = S.rows;
        } else { S.rows = n; $('rows').value = n; }
        S.edits.clear(); S._fit = true; regenerate();
      });
      box.appendChild(b);
    });

    renderSpecialFilters();
    loadBrand();
    syncBoardSelect();

    // ---- 事件
    $('drop').addEventListener('click', () => $('fileImg').click());
    $('fileImg').addEventListener('change', (e) => loadFile(e.target.files[0]));
    const dz = $('drop');
    ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('over'); }));
    dz.addEventListener('drop', (e) => loadFile(e.dataTransfer.files[0]));
    window.addEventListener('paste', (e) => {
      const it = Array.from(e.clipboardData.items).find((x) => x.type.startsWith('image/'));
      if (it) loadFile(it.getAsFile());
    });

    $('btnSample').addEventListener('click', () => loadDataUrl(makeSample(), '示例小鸟', 52, 52));
    $('btnClear').addEventListener('click', () => {
      S.src = null; S.crop = null; S.idx = null; S.edits.clear();
      S.undo.length = 0; S.redo.length = 0; S.done.clear();
      S.cursor = -1; S.kbd = false; S.phys = null;
      drawSrcPreview(); renderStage(); renderBom(); updateStatus(); updateUndoButtons();
      $('srcMeta').textContent = '未载入图片';
      $('btnCrop').disabled = $('btnClear').disabled = $('btnAiArt').disabled = true;
    });

    $('btnAiArt').addEventListener('click', aiPixelArt);
    $('btnT2P').addEventListener('click', aiText2Pixel);
    $('t2pText').addEventListener('keydown', (e) => { if (e.key === 'Enter') aiText2Pixel(); });

    const regen = debounce(regenerate, 120);
    ['fitMode', 'bgMode', 'pickMode', 'algo', 'dither', 'mergeMode', 'stray']
      .forEach((id) => $(id).addEventListener('change', regen));
    ['adjB', 'adjC', 'adjS', 'bgTol', 'ditherS', 'maxColors', 'despeckle'].forEach((id) => {
      $(id).addEventListener('input', () => { syncLabels(); regen(); });
    });

    $('cols').addEventListener('change', () => {
      S.cols = Math.max(1, Math.min(MAX_CELLS, +$('cols').value || 1));
      $('cols').value = S.cols;
      if ($('lockRatio').checked && S.src) {
        const c = S.crop || { w: S.src.w, h: S.src.h };
        S.rows = Math.max(1, Math.min(MAX_CELLS, Math.round(S.cols * c.h / c.w)));
        $('rows').value = S.rows;
      }
      S.edits.clear(); S._fit = true; regenerate();
    });
    $('rows').addEventListener('change', () => {
      S.rows = Math.max(1, Math.min(MAX_CELLS, +$('rows').value || 1));
      $('rows').value = S.rows;
      S.edits.clear(); S._fit = true; regenerate();
    });

    $('brand').addEventListener('change', () => {
      S.brandId = $('brand').value; S.setId = ''; S.excluded.clear();
      loadBrand(); regenerate();
    });
    $('set').addEventListener('change', () => { S.setId = $('set').value; rebuildPalette(); regenerate(); });
    $('btnResetEx').addEventListener('click', () => { S.excluded.clear(); rebuildPalette(); regenerate(); });

    $('beadKey').addEventListener('change', () => { syncBoardSelect(); S.phys = computePhys(); renderStage(); renderPhys(); renderBom(); });
    ['boardId', 'materialKey', 'shrink', 'rate'].forEach((id) => $(id).addEventListener('input', () => {
      syncLabels(); S.phys = computePhys(); renderPhys(); renderStage();
    }));

    // 视图
    document.querySelectorAll('#viewSeg button').forEach((b) => b.addEventListener('click', () => {
      S.view = b.dataset.v;
      document.querySelectorAll('#viewSeg button').forEach((x) => x.classList.toggle('on', x === b));
      renderStage();
    }));
    document.querySelectorAll('#toolSeg button').forEach((b) => b.addEventListener('click', () => setTool(b.dataset.t)));
    ['showCodes', 'showGrid', 'showCoords', 'showBoards'].forEach((id) => $(id).addEventListener('change', renderStage));

    $('zoom').addEventListener('input', () => { S.zoom = +$('zoom').value; $('zoomV').textContent = S.zoom + 'px'; renderStage(); });
    $('btnZoomIn').addEventListener('click', () => setZoom(S.zoom + 4));
    $('btnZoomOut').addEventListener('click', () => setZoom(S.zoom - 4));
    $('btnFit').addEventListener('click', fitZoom);

    // 画布交互
    const cv = $('stageCanvas');
    cv.addEventListener('pointerdown', onPointerDown);
    cv.addEventListener('pointermove', onPointerMove);
    cv.addEventListener('pointerup', onPointerUp);
    cv.addEventListener('pointerleave', () => { $('stHover').textContent = ''; });

    $('btnUndo').addEventListener('click', undo);
    $('btnRedo').addEventListener('click', redo);
    $('btnTheme').addEventListener('click', toggleTheme);
    window.addEventListener('keydown', (e) => {
      const tag = (e.target.tagName || '').toUpperCase();
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || e.target.isContentEditable) return;
      const k = e.key;
      if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
      if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
      if (k === 't' || k === 'T') { toggleTheme(); return; }
      if (k === 'Escape') {
        S.kbd = false; S.cursor = -1; setTool('none');
        $('stHover').textContent = ''; renderStage();
        return;
      }
      if (k === 'ArrowUp' || k === 'ArrowDown' || k === 'ArrowLeft' || k === 'ArrowRight'
        || k === 'PageUp' || k === 'PageDown' || k === 'Home' || k === 'End') {
        if (S.idx && moveCursor(k)) e.preventDefault();
        return;
      }
      if (k === 'Enter' || k === ' ') {
        if (tag === 'BUTTON') return;              // 按钮自己响应空格/回车
        if (S.idx && S.cursor >= 0) { applyAtCursor(false); e.preventDefault(); }
        return;
      }
      if (k === 'Delete' || k === 'Backspace') {
        if (S.idx && S.cursor >= 0) { applyAtCursor(true); e.preventDefault(); }
        return;
      }
      if (k === 'b') setTool('brush');
      else if (k === 'e') setTool('eraser');
      else if (k === 'i') setTool('pick');
      else if (k === 'g') setTool('fill');
    });

    $('btnMarkAll').addEventListener('click', () => {
      if (!S.idx) return;
      S.palette.forEach((p) => S.done.add(p.c));
      renderBom(); renderStage();
    });
    $('btnClearDone').addEventListener('click', () => { S.done.clear(); renderBom(); renderStage(); });

    // 导出
    $('btnExportPng').addEventListener('click', () => exportPng(0));
    $('btnExportSvg').addEventListener('click', exportSvg);
    $('btnExportPixel').addEventListener('click', exportPixel);
    $('btnAddCustom').addEventListener('click', addCustomColor);
    $('btnExportPrint').addEventListener('click', () => exportPng(300));
    $('btnExportCsv').addEventListener('click', exportCsv);
    $('btnSave').addEventListener('click', saveProject);
    $('btnLoad').addEventListener('click', () => $('fileLoad').click());
    $('fileLoad').addEventListener('change', (e) => loadProject(e.target.files[0]));
    $('btnPrint').addEventListener('click', () => {
      if (!S.idx) { toast('还没有图纸', true); return; }
      const prev = S.view;
      if (prev !== 'pattern') { S.view = 'pattern'; renderStage(); }
      setTimeout(() => { window.print(); S.view = prev; renderStage(); }, 60);
    });

    // 裁剪
    $('btnCrop').addEventListener('click', openCrop);
    $('btnCropCancel').addEventListener('click', () => { $('cropModal').hidden = true; });
    $('btnCropApply').addEventListener('click', () => {
      if (cropState && cropState.rect && cropState.rect.w > 4 && cropState.rect.h > 4) {
        S.crop = {
          x: Math.round(cropState.rect.x), y: Math.round(cropState.rect.y),
          w: Math.round(cropState.rect.w), h: Math.round(cropState.rect.h),
        };
        S.edits.clear();
        drawSrcPreview();
        $('srcMeta').textContent = S.src.name + ' · 已裁剪 ' + S.crop.w + '×' + S.crop.h;
        regenerate();
      }
      $('cropModal').hidden = true;
    });
    const cc = $('cropCanvas');
    cc.addEventListener('pointerdown', (e) => { cc.setPointerCapture(e.pointerId); cropPointer(e, 'down'); });
    cc.addEventListener('pointermove', (e) => cropPointer(e, 'move'));
    cc.addEventListener('pointerup', (e) => cropPointer(e, 'up'));

    // 页面隐藏 / 关闭前把草稿立刻落盘，避免 700ms 防抖窗口里丢改动
    window.addEventListener('pagehide', flushAutosave);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') flushAutosave();
    });

    syncLabels();
    aiStatus();
    renderStage();
    restoreAutosave();
  }

  function setZoom(z) {
    S.zoom = Math.max(1, Math.min(60, Math.round(z)));
    $('zoom').value = S.zoom; $('zoomV').textContent = S.zoom + 'px';
    renderStage();
  }

  function fitZoom() {
    if (!S.idx) return;
    const wrap = $('canvasWrap');
    const availW = wrap.clientWidth - 60, availH = wrap.clientHeight - 60;
    const m = 44;
    setZoom(Math.floor(Math.min((availW - m) / S.cols, (availH - m) / S.rows)));
  }

  function syncBoardSelect() {
    const spec = C.BEAD_SPECS[$('beadKey').value];
    const cur = $('boardId').value;
    fillSelect($('boardId'), spec.boards.map((b) => [b.id, b.name]), cur);
    if (!spec.boards.some((b) => b.id === cur)) $('boardId').value = spec.boards[0].id;
    $('rate').value = spec.ratePerMin;
    syncLabels();
  }

  function syncLabels() {
    $('adjBv').textContent = $('adjB').value;
    $('adjCv').textContent = $('adjC').value;
    $('adjSv').textContent = $('adjS').value;
    $('bgTolv').textContent = $('bgTol').value;
    $('ditherSv').textContent = $('ditherS').value + '%';
    $('maxColorsV').textContent = $('maxColors').value;
    const ds = +$('despeckle').value;
    $('despeckleV').textContent = ds <= 1 ? '关闭' : '<' + ds + ' 格';
    $('shrinkV').textContent = $('shrink').value + '%';
    $('rateV').textContent = $('rate').value + ' 颗/分';
    $('ditherWrap').style.display = $('dither').value === 'none' ? 'none' : '';
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

  window.__pindou = { S, regenerate };
})();
