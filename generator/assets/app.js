/* 拼豆图纸生成器 —— 界面与交互 */
(function () {
  'use strict';
  const C = window.PindouCore;
  const R = window.PindouRender;
  const P = window.PINDOU_PALETTES;
  const $ = (id) => document.getElementById(id);

  // 事件绑定空守卫 + 初始化分步隔离：单个元素缺失/单步抛错（如新旧文件混缓存）
  // 只跳过该步并报错提示，绝不中断 init 导致整页无响应。
  const on = (id, ev, fn, opts) => {
    const el = typeof id === 'string' ? $(id) : id;
    if (el) el.addEventListener(ev, fn, opts);
    else console.error('[pindou] 缺少元素，未绑定事件:', id, ev);
  };
  let initErrShown = false;
  const step = (name, fn) => {
    try { fn(); } catch (e) {
      console.error('[pindou] 初始化步骤失败:', name, e);
      if (!initErrShown) {
        initErrShown = true;
        try { toast('页面初始化部分失败（' + name + '）：' + e.message + '，请强制刷新（Ctrl+Shift+R）', true); } catch (_) {}
      }
    }
  };

  // ============================================================ 状态
  const S = {
    mode: 'trad',         // 'trad' 传统算法 | 'ai' AI权重，整页切换
    docs: { trad: null, ai: null },  // 两模式各自的图纸（互不覆盖）
    src: null,            // { img, w, h, name }，两模式共用
    srcId: 0,             // 换图/裁剪时递增，AI 推理缓存键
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
    ai: { ok: true, concepts: [] },
    geo: null,
    cells: null,
    aiSetId: '',                 // MARD 档位（''=全部 291）
    aiExcluded: new Set(),       // AI 缺色色号
    aiPalette: null,             // MARD 全 291（AI 图纸渲染/清单/画笔用）
    aiRunning: false, aiQueued: false,
    aiGrid: 52,                  // 上次 AI 生成的格数（改格数时清手工修改）
    boardGrid: 52,               // 豆板（拼板）格数：两模式共用唯一选择，同时定 AI grid / 传统宽 / 实体拼板
  };

  const MODE_LABEL = { trad: '传统算法', ai: 'AI权重' };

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
  }

  // 旧版状态兼容：生产域名可能残留 v3 的 localStorage（主题、自动保存草稿，
  // 草稿含已合并删除的拼板等旧字段）。启动先校验：合法主题迁移沿用，
  // 坏 JSON / 旧 schema 草稿自动重置删除；任何异常只清该键，绝不中断 init。
  const STATE_SCHEMA = 2;   // 当前状态 schema 版本；无此标记的草稿视为旧版过期
  let legacyTheme = null;
  function sanitizeLegacyState(storage) {
    const result = { theme: null, removed: [] };
    let ls = storage;
    if (!ls) { try { ls = window.localStorage; } catch (_) { return result; } }
    if (!ls) return result;
    const safeGet = (k) => { try { return ls.getItem(k); } catch (_) { return null; } };
    const safeRemove = (k) => { try { ls.removeItem(k); result.removed.push(k); } catch (_) {} };
    // 主题：只认 dark/light；旧版 JSON 包裹格式（"dark" / {"theme":"dark"}）解析迁移，
    // 解析不出就重置该键，回到跟随系统。
    try {
      const t = safeGet(THEME_KEY);
      if (t != null) {
        if (t === 'dark' || t === 'light') result.theme = t;
        else {
          let parsed = null;
          try { parsed = JSON.parse(t); } catch (_) { /* 坏值，下面重置 */ }
          const cand = typeof parsed === 'string' ? parsed : (parsed && parsed.theme);
          if (cand === 'dark' || cand === 'light') result.theme = cand;
          safeRemove(THEME_KEY);   // 非当前格式一律清掉，主题只在本会话沿用
        }
      }
    } catch (_) { safeRemove(THEME_KEY); }
    // 自动保存草稿：当前版不恢复草稿。旧 schema（v3 字段）/ 坏 JSON 直接清掉，
    // 不让残留旧字段被任何后续读取误用；当前 schema 才保留。
    try {
      const raw = safeGet(LS_KEY);
      if (raw != null) {
        let draft = null;
        try { draft = JSON.parse(raw); } catch (_) { /* 坏 JSON，下面重置 */ }
        if (!draft || typeof draft !== 'object' || draft.schema !== STATE_SCHEMA) {
          safeRemove(LS_KEY);
        }
      }
    } catch (_) { safeRemove(LS_KEY); }
    // 其余 pindou-* 残留键：值是坏 JSON 的清掉，未知的合法值不动。
    try {
      const keys = [];
      for (let i = 0; i < ls.length; i++) { const k = ls.key(i); if (k) keys.push(k); }
      keys.forEach((k) => {
        if (!k.startsWith('pindou-') || k === THEME_KEY || k === LS_KEY) return;
        const v = safeGet(k);
        if (v != null && (v.startsWith('{') || v.startsWith('['))) {
          try { JSON.parse(v); } catch (_) { safeRemove(k); }
        }
      });
    } catch (_) { /* 枚举失败不影响启动 */ }
    if (result.removed.length) {
      console.warn('[pindou] 已重置旧版/损坏的本地状态:', result.removed.join(', '));
    }
    return result;
  }

  function initTheme() {
    let t = legacyTheme;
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
    if (S.mode !== 'trad') return;   // AI 色板固定 MARD 全色，档位/缺色走 avail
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

  /* 色块 DOM 只在色板变化时重建，平时只更新 off/used 类（291 个节点不再每次生成都重建）。
     点击走 init 里的事件委托。 */
  function buildSwatchDom(box, palette, titleOf) {
    box.innerHTML = '';
    const frag = document.createDocumentFragment();
    palette.forEach((pp) => {
      const d = document.createElement('div');
      d.className = 'sw';
      d.style.background = pp.h;
      d.title = titleOf(pp);
      d.dataset.code = pp.c;
      frag.appendChild(d);
    });
    box.appendChild(frag);
    box._palRef = palette;
    box._palLen = palette.length;
  }
  function usedCodes(idx, palette) {
    const used = new Set();
    if (idx) {
      for (let i = 0; i < idx.length; i++) {
        const v = idx[i];
        if (v >= 0 && palette[v]) used.add(palette[v].c);
      }
    }
    return used;
  }

  function renderSwatches() {
    if (S.mode !== 'trad') { renderAiSwatches(); return; }
    const box = $('swatches');
    if (box._palRef !== S.basePalette || box._palLen !== S.basePalette.length) {
      buildSwatchDom(box, S.basePalette, (pp) =>
        pp.c + (pp.n ? ' ' + pp.n : '') + '  ' + pp.h + (pp.x ? '  [' + pp.x + ']' : '')
        + '（点击=排除/恢复此色）');
    }
    const used = usedCodes(S.idx, S.palette);
    const kids = box.children;
    for (let i = 0; i < kids.length; i++) {
      const pp = S.basePalette[i];
      const off = S.excluded.has(pp.c) || (pp.x && S.specialOff.has(pp.x));
      kids[i].className = 'sw' + (off ? ' off' : '') + (used.has(pp.c) ? ' used' : '');
    }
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

  // ============================================================ AI 色板（MARD 档位/缺色 -> avail）
  function mardBrand() { return brandById('mard'); }
  function aiSetCodes() {
    const b = mardBrand();
    if (!S.aiSetId) return b.colors.map((c) => c.c);
    const set = b.sets.find((x) => x.id === S.aiSetId);
    return set ? set.codes.slice() : b.colors.map((c) => c.c);
  }
  function aiAvailCodes() {
    return aiSetCodes().filter((c) => !S.aiExcluded.has(c));
  }
  function syncAiPalMeta() {
    const avail = aiAvailCodes().length;
    const setN = aiSetCodes().length;
    $('aiPalMeta').textContent = '档位 ' + setN + ' 色 · 缺色 ' + S.aiExcluded.size
      + ' · avail 可用 ' + avail + ' 色';
    const budgetOff = $('aiBudgetOff').checked;
    const budget = +$('aiBudget').value;
    $('aiBudgetV').textContent = budgetOff ? '不限' : Math.min(budget, avail) + ' 色'
      + (budget > avail ? '（受 avail 限制）' : '');
  }
  /* 豆板（拼板）唯一选择：同时决定 AI grid、传统图纸宽、实体拼板规格/钉距。
     以前「豆板格数」与「拼板规格」是两个重复选择，现合并为一处，拼板规格按豆板+豆径推导。 */
  function derivedBoard() {
    const spec = C.BEAD_SPECS[$('beadKey') && $('beadKey').value] || C.BEAD_SPECS['2.6'];
    let board = spec.boards[0];
    if (spec.boards.length > 1) {
      // 2.6mm：25 格用小方板、52 格用加宽板（钉距 2.7），其余格数拼 50 大方板
      board = spec.boards.find((b) => b.cols === S.boardGrid) || spec.boards[1];
    }
    return { spec, board };
  }
  function syncBoardUI(resetRate) {
    const el = $('boardMeta');
    if (!el) return;
    const { spec, board } = derivedBoard();
    if (resetRate) $('rate').value = spec.ratePerMin;
    const bx = Math.max(1, Math.ceil(S.cols / board.cols));
    const by = Math.max(1, Math.ceil(S.rows / board.rows));
    el.textContent = '当前豆板 ' + S.boardGrid + '×' + S.boardGrid + ' 格 · 实体拼板 '
      + board.name + ' · 钉距 ' + (board.pitch || spec.pitch) + 'mm · 当前图纸 '
      + S.cols + '×' + S.rows + ' 需拼板 ' + bx + '×' + by + '=' + (bx * by) + ' 块';
    syncLabels();
  }
  function setBoardGrid(g, opts) {
    opts = opts || {};
    g = Math.max(1, Math.min(MAX_CELLS, Math.round(+g) || 52));
    const changed = g !== S.boardGrid;
    S.boardGrid = g;
    $('aiSize').value = g;
    document.querySelectorAll('#boardSeg button').forEach((b) =>
      b.classList.toggle('on', +b.dataset.g === g));
    if (changed && S.docs.ai) S.docs.ai.stale = true;   // AI 格数变了，旧图纸过期
    if (!opts.keepTradSize) {
      let tradRows = g;
      if ($('lockRatio') && $('lockRatio').checked && S.src) {
        const c = S.crop || { w: S.src.w, h: S.src.h };
        tradRows = clampNum(Math.round(g * c.h / c.w), 1, MAX_CELLS);
      }
      if (S.mode === 'trad') {
        if (g !== S.cols || tradRows !== S.rows) S.edits.clear();
        S.cols = g; S.rows = tradRows;
        $('cols').value = S.cols; $('rows').value = S.rows;
      } else if (S.docs.trad) {
        S.docs.trad.cols = g; S.docs.trad.rows = tradRows;
        if (changed) S.docs.trad.stale = true;
        $('cols').value = g; $('rows').value = tradRows;
      }
    }
    S._fit = true;
    syncBoardUI(false);
    if (!opts.silent) {
      if (S.mode === 'ai') scheduleAi(); else regenerate();
    }
  }
  function renderAiSwatches() {
    const box = $('aiSwatches');
    if (!box || !S.aiPalette) return;
    if (box._palRef !== S.aiPalette || box._palLen !== S.aiPalette.length) {
      buildSwatchDom(box, S.aiPalette, (pp) => pp.c + (pp.n ? ' ' + pp.n : '') + '  ' + pp.h);
    }
    const inSet = new Set(aiSetCodes());
    const aiDoc = S.mode === 'ai' ? S : S.docs.ai;
    const used = aiDoc ? usedCodes(aiDoc.idx, aiDoc.palette || S.aiPalette) : new Set();
    const kids = box.children;
    for (let i = 0; i < kids.length; i++) {
      const pp = S.aiPalette[i];
      const off = !inSet.has(pp.c) || S.aiExcluded.has(pp.c);
      kids[i].className = 'sw' + (off ? ' off' : '') + (used.has(pp.c) ? ' used' : '');
      kids[i].title = pp.c + (pp.n ? ' ' + pp.n : '') + '  ' + pp.h
        + (!inSet.has(pp.c) ? '（不在当前档位）' : S.aiExcluded.has(pp.c) ? '（缺色，点击恢复）' : '（点击标记缺色）');
    }
    syncAiPalMeta();
    if (S.mode === 'ai') syncBrushOptions();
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

  // ============================================================ 生成（传统算法走 Worker）
  function tradOpts() {
    return {
      pickMode: $('pickMode').value, algo: $('algo').value,
      dither: $('dither').value, ditherStrength: +$('ditherS').value / 100,
      mergeMode: $('mergeMode').value,
      maxColors: $('maxColorsOff').checked ? 0 : +$('maxColors').value,  // 0=不限色
      despeckle: +$('despeckle').value, stray: $('stray').checked,
      adjB: +$('adjB').value, adjC: +$('adjC').value, adjS: +$('adjS').value,
      bgMode: $('bgMode').value, bgTol: +$('bgTol').value,
    };
  }
  function tradSample(cols, rows) {
    let cs = SAMPLES;
    while (cs > 2 && cols * cs * rows * cs > OFFSCREEN_MAX) cs--;
    const w = cols * cs, h = rows * cs;
    const cv = drawSourceTo(w, h, $('fitMode').value);
    const img = cv.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, w, h);
    return { px: img.data, w, h, cs };
  }
  function computeTradLocal(cols, rows, palette, opts) {
    const smp = tradSample(cols, rows);
    return C.computeTradFromPixels(smp.px, smp.w, smp.h, cols, rows, smp.cs, palette, opts || tradOpts());
  }

  /* Worker 客户端：量化/匹配/限色/去杂在 assets/compute-worker.js 跑，不卡 UI；
     连续改参数时只保留最新一次请求（旧请求 resolve null，调用方按序号丢弃）；
     Worker 不可用/失败时回退主线程同一份 core 代码。色板在 Worker 内缓存，只在变化时传。 */
  let tradWorker = null, tradWorkerFailed = false, tradWorkerBusy = false;
  let tradQueued = null, tradMsgSeq = 0, workerPaletteKey = null;
  const tradPending = new Map();
  function paletteKeyOf(palette) {
    let h = 2166136261;
    for (const pp of palette) {
      const t = pp.c + pp.h;
      for (let i = 0; i < t.length; i++) { h ^= t.charCodeAt(i); h = Math.imul(h, 16777619); }
    }
    return (h >>> 0).toString(36) + ':' + palette.length;
  }
  function ensureTradWorker() {
    if (tradWorker || tradWorkerFailed || typeof Worker === 'undefined') return tradWorker;
    try {
      tradWorker = new Worker('assets/compute-worker.js?v=20261215-3');
    } catch (e) { tradWorkerFailed = true; return null; }
    tradWorker.onmessage = (e) => {
      const m = e.data || {};
      const pend = tradPending.get(m.id);
      tradPending.delete(m.id);
      tradWorkerBusy = false;
      if (pend) {
        if (m.ok) pend.resolve({ idx: m.idx, delta: m.delta, cells: null });
        else if (/色板缓存/.test(m.error || '') && !pend.retried) {
          workerPaletteKey = null;
          postTrad(pend.req, true).then(pend.resolve, pend.reject);
        } else pend.reject(new Error(m.error || '传统算法 worker 失败'));
      }
      if (tradQueued) {
        const q = tradQueued; tradQueued = null;
        postTrad(q.req, false).then(q.resolve, q.reject);
      }
    };
    tradWorker.onerror = () => {
      tradWorkerFailed = true;
      tradWorkerBusy = false;
      const pendings = Array.from(tradPending.values());
      tradPending.clear();
      if (tradQueued) { pendings.push(tradQueued); tradQueued = null; }
      try { tradWorker.terminate(); } catch (e) { /* ignore */ }
      tradWorker = null;
      pendings.forEach((pend) => {
        try { pend.resolve(computeTradLocal(pend.req.cols, pend.req.rows, pend.req.palette, pend.req.opts)); }
        catch (err) { pend.reject(err); }
      });
    };
    return tradWorker;
  }
  function postTrad(req, retried) {
    return new Promise((resolve, reject) => {
      const smp = tradSample(req.cols, req.rows);
      const key = paletteKeyOf(req.palette);
      const msg = {
        id: ++tradMsgSeq, type: 'trad', px: smp.px.buffer, w: smp.w, h: smp.h,
        cols: req.cols, rows: req.rows, cs: smp.cs, opts: req.opts, paletteKey: key,
      };
      if (key !== workerPaletteKey) { msg.palette = req.palette; workerPaletteKey = key; }
      tradPending.set(msg.id, { resolve, reject, req, retried: !!retried });
      tradWorkerBusy = true;
      tradWorker.postMessage(msg, [smp.px.buffer]);
    });
  }
  /** kind: 'regen'（最新优先，可被更新请求顶掉）| 'compare'（不顶掉） */
  function computeTradAsync(cols, rows, palette, kind) {
    const req = { cols, rows, palette, opts: tradOpts() };
    if (!ensureTradWorker()) {
      return Promise.resolve().then(() => computeTradLocal(cols, rows, palette, req.opts));
    }
    if (tradWorkerBusy && kind !== 'compare') {
      if (tradQueued) tradQueued.resolve(null);
      return new Promise((resolve, reject) => { tradQueued = { req, resolve, reject }; });
    }
    return postTrad(req, false).catch(() => computeTradLocal(cols, rows, palette, req.opts));
  }

  let tradSeq = 0;
  function invalidateTrad() { tradSeq++; const b = $('stBusy'); if (b) b.textContent = ''; }
  function regenerate() {
    if (S.mode === 'ai') { scheduleAi(); return; }
    if (!S.src) { renderStage(); return; }
    const seq = ++tradSeq;
    const cols = S.cols, rows = S.rows, palette = S.palette;
    $('stBusy').textContent = '传统生成中…';
    computeTradAsync(cols, rows, palette, 'regen').then((r) => {
      if (!r || seq !== tradSeq) return;               // 已被更新的请求顶掉
      $('stBusy').textContent = '';
      if (S.mode !== 'trad') { if (S.docs.trad) S.docs.trad.stale = true; return; }
      S.cells = r.cells;
      S.delta = r.delta;
      S.idx = r.idx;
      applyEdits();
      afterGenerate();
    }).catch((e) => {
      if (seq !== tradSeq) return;
      $('stBusy').textContent = '';
      toast('传统生成失败：' + e.message, true);
    });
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

  /* 传统限色实际色数提示：上限是封顶不是目标，实际低于上限时明说，避免以为调大无效 */
  function syncTradColorMeta() {
    const el = $('tradColorMeta');
    if (!el) return;
    if (S.mode !== 'trad' || !S.idx || !S.phys) { el.textContent = ''; return; }
    const actual = S.phys.colors;
    if ($('maxColorsOff').checked) {
      el.textContent = '不限色 · 实际 ' + actual + ' 色（原图自然色数）。';
    } else {
      const cap = +$('maxColors').value;
      el.textContent = '上限 ' + cap + ' 色 · 实际 ' + actual + ' 色'
        + (actual < cap
          ? '。已低于上限：原图自然色数就这么多，再调大上限不会增色；要更多细节请加大豆板格数。'
          : '。调小上限会合并颜色，调大上限会放出更多颜色。');
    }
  }
  function afterGenerate() {
    syncBoardUI(false);
    if (S.idx && S.cursor >= S.idx.length) S.cursor = -1;
    if (S.cursor < 0) $('stHover').textContent = '';
    S.phys = S.idx ? computePhys() : null;
    syncTradColorMeta();   // phys 算完再刷实际色数，避免显示上一张的
    renderStage();
    if (S._fit && S.idx) { S._fit = false; fitZoom(); }
    renderBom();
    renderPhys();
    renderSwatches();
    updateStatus();
    updateUndoButtons();
    syncBrushOptions();
    $('btnCompare').disabled = !S.src;
    scheduleAutosave();
  }

  function isolatedCount(idx, cols, rows) {
    let n = 0;
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const i = y * cols + x;
      if (idx[i] < 0) continue;
      const nb = (x > 0 && idx[i - 1] >= 0) || (x < cols - 1 && idx[i + 1] >= 0)
        || (y > 0 && idx[i - cols] >= 0) || (y < rows - 1 && idx[i + cols] >= 0);
      if (!nb) n++;
    }
    return n;
  }

  function computePhys() {
    const counts = S.idx ? C.countColors(S.idx) : new Map();
    return C.physical({
      cols: S.cols, rows: S.rows,
      beadKey: $('beadKey').value,
      boardId: derivedBoard().board.id,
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
    const doneIdx = new Set();
    S.palette.forEach((pp, i) => { if (S.done.has(pp.c)) doneIdx.add(i); });
    const st = {
      cols: S.cols, rows: S.rows, idx: S.idx, palette: S.palette,
      phys: S.phys, done: doneIdx, highlight: null,
    };
    const bgOpt = canvasBgOpt();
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
        bg: bgOpt.bg, empty: bgOpt.empty, coordInk: bgOpt.coordInk,
      };
      geo = R.patternGeo(st, opt);
      draw = (ctx) => R.drawPattern(ctx, st, opt);
    } else {
      const opt = { cell: S.zoom, mode: S.view, margin: 4, bg: bgOpt.previewBg };
      geo = R.previewGeo(st, opt);
      draw = (ctx) => R.drawPreview(ctx, st, opt);
    }
    // 尺寸解析计算、只画一遍（旧版为量尺寸先整图空画一次）
    if (cv.width !== Math.round(geo.w)) cv.width = Math.round(geo.w);
    if (cv.height !== Math.round(geo.h)) cv.height = Math.round(geo.h);
    draw(cv.getContext('2d'));
    S.geo = geo;
  }
  /* 高频重绘（缩放滑杆/连续落笔）合并到下一帧 */
  let renderQueued = false;
  function scheduleRenderStage() {
    if (renderQueued) return;
    renderQueued = true;
    requestAnimationFrame(() => { renderQueued = false; renderStage(); });
  }

  function canvasBgOpt() {
    const v = $('canvasBg') ? $('canvasBg').value : 'checker';
    if (v === 'black') return { bg: '#151515', empty: '#151515', previewBg: '#151515', coordInk: '#bbb', exportBg: '#151515', titleInk: '#fff' };
    if (v === 'gray') return { bg: '#6b7280', empty: '#6b7280', previewBg: '#6b7280', coordInk: '#eee', exportBg: '#6b7280', titleInk: '#fff' };
    if (v === 'white') return { bg: '#ffffff', empty: '#ffffff', previewBg: '#ffffff', coordInk: '#666', exportBg: '#ffffff', titleInk: '#111' };
    return { bg: '#ffffff', empty: 'checker', previewBg: '#ffffff', coordInk: '#666', exportBg: '#ffffff', titleInk: '#111' };
  }

  function updateStatus() {
    if (!S.idx || !S.phys) {
      ['stSize', 'stBeads', 'stColors', 'stDelta', 'stIso'].forEach((i) => { $(i).textContent = '—'; });
      return;
    }
    $('stSize').textContent = S.cols + ' × ' + S.rows + ' 格';
    $('stBeads').textContent = S.phys.beads + ' 颗';
    $('stColors').textContent = S.phys.colors + ' 色';
    let sum = 0, n = 0, worst = 0;
    for (let i = 0; i < S.idx.length; i++) {
      if (S.idx[i] < 0 || !S.delta || !isFinite(S.delta[i])) continue;
      sum += S.delta[i]; n++;
      if (S.delta[i] > worst) worst = S.delta[i];
    }
    $('stDelta').textContent = n
      ? '平均 ΔE ' + (sum / n).toFixed(2) + ' · 最大 ' + worst.toFixed(1)
      : '—';
    $('stIso').textContent = '孤立豆 ' + isolatedCount(S.idx, S.cols, S.rows) + ' 颗';
  }

  function renderPhys() {
    const p = S.phys;
    if (!p) { $('physBox').innerHTML = ''; $('ironBox').innerHTML = ''; return; }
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
      ['豆板（拼板）', S.boardGrid + '×' + S.boardGrid + ' 格 · ' + p.boardName],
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
    $('bomMode').textContent = '· ' + MODE_LABEL[S.mode] + '模式';
    if (!S.idx) { $('bomMeta').textContent = ''; return; }
    const items = R.legendItems({ idx: S.idx, palette: S.palette });
    $('bomMode').textContent = '· ' + MODE_LABEL[S.mode] + '模式';
    $('bomMeta').textContent = items.length + ' 色 / ' + S.phys.beads + ' 颗';
    const frag = document.createDocumentFragment();
    items.forEach((it) => {
      const row = document.createElement('div');
      row.className = 'bomrow' + (S.highlight === it.code ? ' hi' : '') + (S.done.has(it.code) ? ' done' : '');
      const sw = document.createElement('div');
      sw.className = 'sw2'; sw.style.background = it.hex;
      const nm = document.createElement('div');
      nm.className = 'nm';
      const codeEl = document.createElement('b');
      codeEl.textContent = it.code;   // 色号/色名可能来自导入工程文件，必须按文本渲染
      const nameEl = document.createElement('i');
      nameEl.textContent = it.name || '';
      nm.append(codeEl, nameEl);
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
          syncBrushOptions();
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
      if (v >= 0) { S.brushCode = S.palette[v].c; syncBrushOptions(); toast('吸取 ' + S.palette[v].c); }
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

  // ============================================================ 双模式图纸状态
  function emptyDoc(mode) {
    return {
      cols: mode === 'ai' ? (+$('aiSize').value || 52) : 52,
      rows: mode === 'ai' ? (+$('aiSize').value || 52) : 52,
      idx: null, delta: null, cells: null,
      edits: new Map(), undo: [], redo: [], done: new Set(),
      highlight: null, brushCode: null, cursor: -1, phys: null,
      palette: mode === 'ai' ? S.aiPalette : S.palette,
      basePalette: mode === 'ai' ? S.aiPalette : S.basePalette,
      stale: false,
    };
  }
  function saveDoc() {
    S.docs[S.mode] = {
      cols: S.cols, rows: S.rows, idx: S.idx, delta: S.delta, cells: S.cells,
      edits: S.edits, undo: S.undo, redo: S.redo, done: S.done,
      highlight: S.highlight, brushCode: S.brushCode, cursor: S.cursor,
      phys: S.phys, palette: S.palette, basePalette: S.basePalette,
      stale: !!(S.docs[S.mode] && S.docs[S.mode].stale),
    };
  }
  function loadDoc(mode) {
    const d = S.docs[mode] || emptyDoc(mode);
    S.docs[mode] = d;
    S.cols = d.cols; S.rows = d.rows; S.idx = d.idx; S.delta = d.delta; S.cells = d.cells;
    S.edits = d.edits; S.undo = d.undo; S.redo = d.redo; S.done = d.done;
    S.highlight = d.highlight; S.brushCode = d.brushCode; S.cursor = d.cursor;
    S.palette = d.palette; S.basePalette = d.basePalette;
    S.kbd = false;
    S.phys = S.idx ? computePhys() : null;
    if (mode === 'trad') { $('cols').value = S.cols; $('rows').value = S.rows; }
  }
  function refreshModeUI() {
    document.body.dataset.mode = S.mode;
    $('modeTrad').classList.toggle('on', S.mode === 'trad');
    $('modeAi').classList.toggle('on', S.mode === 'ai');
    $('modeTrad').setAttribute('aria-selected', S.mode === 'trad');
    $('modeAi').setAttribute('aria-selected', S.mode === 'ai');
    const badge = $('aiBadge');
    if (S.mode === 'ai') {
      badge.className = 'sub ok';
      badge.textContent = 'AI 权重模式 · BeadFormer v3.3.0-face · 384 输入';
      $('modeDesc').innerHTML = '当前：<b>AI 权重模式</b>。格数 / budget / MARD 档位 / 缺色（avail）/ FG / 边框都在左侧，改了自动重生成；画笔、清单、导出与传统模式一致。';
    } else {
      badge.className = 'sub';
      badge.textContent = '传统算法模式 · 取色/抖动/限色';
      $('modeDesc').innerHTML = '当前：<b>传统算法模式</b>。上传图片即时生成；切到「AI 权重」用你的 v3.3 权重生成同一张图，两边图纸互不覆盖。';
    }
    $('emptyHintSub').textContent = S.mode === 'ai'
      ? '左侧上传图片，自动用 AI 权重生成；或点「用示例图」'
      : '左侧上传图片，或点「用示例图」；顶部可切换传统 / AI 权重模式';
    $('canvasWrap').dataset.bg = $('canvasBg').value;
    $('bomMode').textContent = '· ' + MODE_LABEL[S.mode] + '模式';
  }
  /** 整页切换模式：保存当前图纸、载入另一模式图纸；没生成过/已过期则自动生成 */
  function setMode(mode, opts) {
    opts = opts || {};
    if (mode === S.mode && !opts.force) { refreshModeUI(); return; }
    saveDoc();
    S.mode = mode;
    loadDoc(mode);
    refreshModeUI();
    if (mode === 'ai') { renderAiSwatches(); preloadAi(); }
    const d = S.docs[mode];
    if (S.src && (!S.idx || d.stale) && !opts.noGenerate) {
      d.stale = false;
      S._fit = true;
      if (mode === 'ai') aiPixelArt();
      else regenerate();
    } else {
      afterGenerate();
    }
    toast('已切换到' + MODE_LABEL[mode] + '模式' + (S.idx ? '（图纸已保留）' : ''));
  }

  function syncBrushOptions() {
    const sel = $('brushColor');
    if (!sel) return;
    const pal = S.mode === 'ai' ? S.aiPalette : S.palette;
    const codes = S.mode === 'ai' ? aiAvailCodes() : S.palette.map((pp) => pp.c);
    const sig = S.mode + '|' + codes.join(',');
    if (sel._sig !== sig) {
      sel._sig = sig;
      const byCode = new Map(pal.map((pp) => [pp.c, pp]));
      sel.innerHTML = '';
      const o0 = document.createElement('option');
      o0.value = ''; o0.textContent = '画笔色…';
      sel.appendChild(o0);
      const frag = document.createDocumentFragment();
      codes.forEach((c) => {
        const pp = byCode.get(c);
        if (!pp) return;
        const o = document.createElement('option');
        o.value = c; o.textContent = c + (pp.n ? ' ' + pp.n : '');
        frag.appendChild(o);
      });
      sel.appendChild(frag);
    }
    const cur = S.brushCode;
    sel.value = cur && codes.includes(cur) ? cur : '';
    const pp = cur ? pal.find((q) => q.c === cur) : null;
    $('brushDot').style.background = pp ? pp.h : 'transparent';
    $('brushDot').title = pp ? '画笔：' + pp.c + ' ' + (pp.n || '') : '未选画笔色';
  }

  // ============================================================ 输入
  function setSource(img, name, keepCrop) {
    invalidateTrad();
    S.src = { img, w: img.naturalWidth || img.width, h: img.naturalHeight || img.height, name };
    if (!keepCrop) S.crop = null;
    S.srcId++;
    // 新图：两模式旧图纸都作废（参数保留），当前模式立即生成，另一模式切换时生成
    const tradPalette = S.mode === 'trad' ? S.palette : (S.docs.trad && S.docs.trad.palette);
    const tradBase = S.mode === 'trad' ? S.basePalette : (S.docs.trad && S.docs.trad.basePalette);
    const tradCols = S.mode === 'trad' ? S.cols : (S.docs.trad ? S.docs.trad.cols : 52);
    const tradRows = S.mode === 'trad' ? S.rows : (S.docs.trad ? S.docs.trad.rows : 52);
    S.docs = { trad: null, ai: null };
    S.docs.trad = emptyDoc('trad');
    S.docs.trad.palette = tradPalette || S.palette;
    S.docs.trad.basePalette = tradBase || S.basePalette;
    S.docs.trad.cols = tradCols; S.docs.trad.rows = tradRows;
    S.docs.ai = emptyDoc('ai');
    loadDoc(S.mode);
    if (S.mode === 'trad') { S.cols = tradCols; S.rows = tradRows; $('cols').value = S.cols; $('rows').value = S.rows; }
    S._fit = true;
    drawSrcPreview();
    $('btnCrop').disabled = false;
    $('btnCrop').textContent = S.crop ? '裁剪（已裁）' : '裁剪';
    $('btnClear').disabled = false;
    $('btnAiArt').disabled = false;
    $('btnCompare').disabled = false;
    $('srcMeta').textContent = name + ' · ' + S.src.w + '×' + S.src.h + ' px'
      + (S.crop ? ' · 已裁剪 ' + S.crop.w + '×' + S.crop.h : '');
    scheduleIdleAiPreload();
  }

  /* 上传图片后空闲预加载 AI（用户大概率会切 AI/对比）：等传统生成先跑完，
     省流模式或 2G/3G 慢网不预加载，避免白耗流量；下载走本地缓存，之后零下载。 */
  let idlePreloadScheduled = false;
  function scheduleIdleAiPreload() {
    if (idlePreloadScheduled || aiPreloadStarted || S.mode === 'ai') return;
    const conn = navigator.connection;
    if (conn && (conn.saveData || /^(slow-)?2g$|^3g$/.test(conn.effectiveType || ''))) return;
    idlePreloadScheduled = true;
    const kick = () => { idlePreloadScheduled = false; if (S.src) preloadAi(); };
    if (window.requestIdleCallback) requestIdleCallback(kick, { timeout: 6000 });
    else setTimeout(kick, 3000);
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
        setSource(img, file.name);
        if (S.mode === 'trad' && $('lockRatio').checked) {
          S.rows = Math.max(1, Math.min(MAX_CELLS, Math.round(S.cols / ratio)));
          $('rows').value = S.rows;
        }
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
      setSource(img, name);
      if (cols && S.mode === 'trad') { S.cols = cols; S.rows = rows; $('cols').value = cols; $('rows').value = rows; }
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
  function aiStatus() { refreshModeUI(); }

  const scheduleAiDebounced = debounce(() => { if (S.src) aiPixelArt(); }, 550);
  function scheduleAi() {
    if (S.docs.ai) S.docs.ai.stale = true;   // 参数已变，旧 AI 图纸过期
    scheduleAiDebounced();
  }

  /* AI 脚本/引擎/权重全部懒加载：首屏与传统模式零下载。
     切到 AI 模式时 preloadAi() 预加载并显示进度；u2netp 由 bead-ai 在用到分割 FG 时才下载。 */
  let beadAiLoading = null;
  function ensureBeadAI() {
    if (window.BeadAI) return Promise.resolve(window.BeadAI);
    if (beadAiLoading) return beadAiLoading;
    beadAiLoading = new Promise((resolve, reject) => {
      const sc = document.createElement('script');
      sc.src = 'assets/bead-ai.js?v=20261215-3';
      sc.onload = () => {
        if (window.BeadAI) resolve(window.BeadAI);
        else { beadAiLoading = null; reject(new Error('AI 模块加载后不可用')); }
      };
      sc.onerror = () => { beadAiLoading = null; reject(new Error('assets/bead-ai.js 下载失败，传统模式仍可用')); };
      document.head.appendChild(sc);
    });
    return beadAiLoading;
  }
  function showAiProgress(text, frac) {
    const bar = $('aiLoadBar');
    if (text) $('aiHint').textContent = text;
    if (!bar) return;
    bar.hidden = false;
    if (frac == null || !isFinite(frac)) {
      bar.classList.add('indet');
    } else {
      bar.classList.remove('indet');
      bar.firstElementChild.style.width = Math.round(Math.max(0, Math.min(1, frac)) * 100) + '%';
    }
  }
  function hideAiProgress() {
    const bar = $('aiLoadBar');
    if (bar) { bar.hidden = true; bar.classList.remove('indet'); }
  }
  let aiPreloadStarted = false;
  function preloadAi() {
    if (aiPreloadStarted) return;
    aiPreloadStarted = true;
    showAiProgress('加载 AI 模块…', null);
    ensureBeadAI()
      .then((AI) => AI.preload(showAiProgress))
      .then(() => {
        hideAiProgress();
        if (!S.aiRunning && S.mode === 'ai') {
          $('aiHint').textContent = S.src
            ? 'AI 权重已就绪，点「用 AI 权重生成」或改参数自动生成。'
            : 'AI 权重已就绪，上传图片后自动生成。';
        }
      })
      .catch((e) => {
        aiPreloadStarted = false;
        hideAiProgress();
        $('aiHint').textContent = 'AI 加载失败：' + e.message + '（传统模式不受影响）';
      });
  }

  /** 用当前 AI 参数生成。结果直接落格（色号图），不经过图片、不改传统参数。
      若当前不在 AI 模式（对比时），在 AI 图纸上生成后恢复当前模式。 */
  async function aiPixelArt() {
    if (!S.src) return null;
    if (S.aiRunning) { S.aiQueued = true; return null; }
    const restoreMode = S.mode !== 'ai' ? S.mode : null;
    if (restoreMode) { saveDoc(); S.mode = 'ai'; loadDoc('ai'); }
    const grid = +$('aiSize').value;
    const btn = $('btnAiArt');
    const hint = $('aiHint');
    const availCodes = aiAvailCodes();
    if (!availCodes.length) {
      toast('可用色为空：先恢复档位/缺色', true);
      if (restoreMode) { saveDoc(); S.mode = restoreMode; loadDoc(restoreMode); refreshModeUI(); afterGenerate(); }
      return null;
    }
    const budget = $('aiBudgetOff').checked ? 0 : Math.max(2, +$('aiBudget').value || 24);
    const strip = $('aiBgMode').value === 'strip';
    S.aiRunning = true;
    btn.disabled = true; btn.textContent = 'AI 生成中…';
    $('btnCompare').disabled = true;
    let result = null;
    try {
      const AI = await ensureBeadAI();
      const r = await AI.run({
        img: S.src.img, crop: S.crop, grid, budget,
        borderMode: $('borderMode').value, strip,
        fgMode: $('aiFgMode').value,
        fillHoles: $('aiFillHoles').checked,
        removeIso: $('aiRemoveIso').checked,
        availCodes, srcId: S.srcId,
        onStatus: showAiProgress,
      });
      const codeToIdx = new Map(S.aiPalette.map((pp, i) => [pp.c, i]));
      const idx = new Int16Array(r.codes.length);
      r.codes.forEach((c, i) => { idx[i] = c == null ? -1 : codeToIdx.get(c); });
      if (grid !== S.aiGrid || !S.idx) { S.edits.clear(); S.undo.length = 0; S.redo.length = 0; }
      S.aiGrid = grid;
      S.cols = grid; S.rows = grid;
      S.idx = idx;
      S.delta = r.delta;
      S.cells = null;
      S.palette = S.aiPalette; S.basePalette = S.aiPalette;
      applyEdits();
      if (S.docs.ai) S.docs.ai.stale = false;
      hint.textContent = '边框路由：' + (r.border ? '有边框（' + r.borderCode + '）' : '无边框')
        + ' — ' + r.routeReason + '｜' + r.fgReason;
      $('aiMeta').textContent = (r.modelVersion || 'v3.3.0-face') + (r.engine ? ' · ' + r.engine : '')
        + ' · ' + (r.inputSize || 384) + ' 输入 · '
        + grid + '×' + grid + ' · budget ' + (r.budget || '不限')
        + ' · 实际 ' + r.colors + ' 色'
        + (r.budget && r.colors < r.budget
          ? '（已低于上限，原图自然色数就这么多，调大 budget 不会再增色；要更多细节加大豆板格数）' : '')
        + ' · avail ' + r.availCount + ' 色 · ' + (strip ? '去背景' : '满格')
        + ' · 前景 ' + (r.fgRatio * 100).toFixed(0) + '% · '
        + (r.cached ? '复用缓存/只重选豆 ' : '重新推理 ') + (r.ms / 1000).toFixed(1) + 's'
        + (!r.cached && r.inferMs ? '（模型推理 ' + (r.inferMs / 1000).toFixed(1) + 's）' : '')
        + (!r.cached && r.inferMs > 10000
          ? '。本机推理偏慢：建议降到 52 格或更小，或切传统算法模式；78 格每次改参数都会重新推理。' : '');
      result = r;
      if (!restoreMode) {
        afterGenerate();
        toast('AI 生成完成 · ' + r.beads + ' 颗 · ' + r.colors + ' 色');
      }
    } catch (e) {
      hint.textContent = 'AI 生成失败：' + e.message;
      toast('AI 生成失败：' + e.message, true);
    } finally {
      hideAiProgress();
      S.aiRunning = false;
      btn.disabled = !S.src; btn.textContent = '用 AI 权重生成';
      $('btnCompare').disabled = !S.src;
      if (restoreMode) {
        saveDoc(); S.mode = restoreMode; loadDoc(restoreMode); refreshModeUI(); afterGenerate();
      }
      if (S.aiQueued) { S.aiQueued = false; scheduleAi(); }
    }
    return result;
  }

  // ============================================================ 同图对比
  function docMetrics(cols, rows, idx, palette, delta) {
    let beads = 0, sum = 0, worst = 0, n = 0;
    const colors = new Set();
    for (let i = 0; i < idx.length; i++) {
      if (idx[i] < 0) continue;
      beads++; colors.add(idx[i]);
      if (delta && isFinite(delta[i])) { sum += delta[i]; n++; if (delta[i] > worst) worst = delta[i]; }
    }
    return {
      cols, rows, beads, colors: colors.size, empty: idx.length - beads,
      avgDelta: n ? sum / n : 0, maxDelta: worst,
      isolated: isolatedCount(idx, cols, rows),
    };
  }
  function drawCompareCanvas(cv, cols, rows, idx, palette) {
    const cell = Math.max(3, Math.floor(520 / Math.max(cols, rows)));
    const st = { cols, rows, idx, palette, phys: null, done: new Set(), highlight: null };
    const geo = R.previewGeo(st, { cell, margin: 0 });
    cv.width = geo.w; cv.height = geo.h;
    R.drawPreview(cv.getContext('2d'), st, { cell, mode: 'flat', margin: 0, bg: 'rgba(0,0,0,0)' });
  }
  function metricsHtml(m, other) {
    const win = (a, b, lower) => (lower ? a < b : a > b) ? ' class="win"' : '';
    return [
      ['格数', m.cols + ' × ' + m.rows],
      ['豆数', '<span' + win(m.beads, other.beads, true) + '>' + m.beads + ' 颗</span>'],
      ['色数', '<span' + win(m.colors, other.colors, true) + '>' + m.colors + ' 色</span>'],
      ['平均 ΔE', '<span' + win(m.avgDelta, other.avgDelta, true) + '>' + m.avgDelta.toFixed(2) + '</span>'],
      ['最大 ΔE', m.maxDelta.toFixed(1)],
      ['孤立豆', '<span' + win(m.isolated, other.isolated, true) + '>' + m.isolated + ' 颗</span>'],
      ['空格', m.empty + ' 格'],
    ].map(([k, v]) => '<dt>' + k + '</dt><dd>' + v + '</dd>').join('');
  }
  async function openCompare() {
    if (!S.src) { toast('先上传图片再对比', true); return; }
    const btn = $('btnCompare');
    btn.disabled = true; btn.textContent = '对比生成中…';
    try {
      // AI：没生成/过期就先生成（不切换当前模式）
      saveDoc();
      const aiDoc = S.docs.ai;
      if (!aiDoc || !aiDoc.idx || aiDoc.stale) await aiPixelArt();
      saveDoc();
      const ai = S.docs.ai;
      if (!ai || !ai.idx) { toast('AI 生成未完成，无法对比', true); return; }
      // 传统：按 AI 同格数临时生成（用当前传统参数，不改传统图纸）
      const tradPalette = S.docs.trad && S.docs.trad.palette ? S.docs.trad.palette : S.palette;
      const grid = ai.cols;
      const tr = await computeTradAsync(grid, grid, tradPalette, 'compare');
      if (!tr) { toast('传统对比生成失败', true); return; }
      const mT = docMetrics(grid, grid, tr.idx, tradPalette, tr.delta);
      const mA = docMetrics(ai.cols, ai.rows, ai.idx, ai.palette, ai.delta);
      $('cmpTradTitle').textContent = grid + '×' + grid + '（同格数临时生成）';
      $('cmpAiTitle').textContent = ai.cols + '×' + ai.rows + ' · budget '
        + ($('aiBudgetOff').checked ? '不限' : $('aiBudget').value) + ' · avail ' + aiAvailCodes().length + ' 色';
      drawCompareCanvas($('cmpTradCanvas'), grid, grid, tr.idx, tradPalette);
      drawCompareCanvas($('cmpAiCanvas'), ai.cols, ai.rows, ai.idx, ai.palette);
      $('cmpTradMetrics').innerHTML = metricsHtml(mT, mA);
      $('cmpAiMetrics').innerHTML = metricsHtml(mA, mT);
      $('compareNote').textContent = '同一张原图、同格数 ' + grid + '×' + grid
        + '。ΔE 口径：传统=选豆 vs 每格取样色，AI=选豆 vs 模型预测 Lab，均为 CIEDE2000，越小越接近；'
        + '豆数/色数/孤立豆越少越好拼（绿色=该项占优）。传统对比图按当前传统参数临时生成，不会覆盖传统模式图纸；'
        + 'AI 图含当前 FG/边框/填内孔设置与手工修改。';
      $('compareModal').hidden = false;
    } finally {
      btn.disabled = !S.src; btn.textContent = '同图对比两模式';
    }
  }

  // ============================================================ 裁剪
  /* 四角+四边大手柄（命中半径触摸 30px/鼠标 24px）、框内拖动移动、框外拖动平移、
     双指捏合/滚轮/滑杆缩放图片、比例锁定（自由/1:1/跟豆板格数比）、实时预览。
     裁剪结果存 S.crop，传统/AI 两模式共用；确认后两模式图纸都作废重生成。 */
  let cropState = null;
  let cropRatioMode = 'free';   // 跨次打开记住（仅内存）

  function cropBoardGrid() {
    if (S.mode === 'ai') {
      const g = +$('aiSize').value || 52;
      return { cols: g, rows: g };
    }
    const d = S.docs.trad;
    return { cols: S.cols || (d && d.cols) || 52, rows: S.rows || (d && d.rows) || 52 };
  }
  function cropRatioValue() {
    if (cropRatioMode === 'square') return 1;
    if (cropRatioMode === 'board') {
      const g = cropBoardGrid();
      return g.cols / g.rows;
    }
    return null;
  }
  function cropMinSize() {
    return {
      w: Math.max(4, Math.min(24, S.src.w / 4)),
      h: Math.max(4, Math.min(24, S.src.h / 4)),
    };
  }
  function clampNum(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function openCrop() {
    if (!S.src) return;
    const rect = S.crop ? { ...S.crop } : { x: 0, y: 0, w: S.src.w, h: S.src.h };
    cropState = {
      rect, zoom: 1, panX: 0, panY: 0,
      viewW: 0, viewH: 0, dpr: 1,
      pointers: new Map(), drag: null, pinch: null,
      prevOverflow: document.body.style.overflow,
    };
    /* 锁了比例且还没裁过：直接给最大居中比例框，省得先拖一遍 */
    const ratio = cropRatioValue();
    if (ratio && !S.crop) cropState.rect = largestRatioRect(ratio);
    $('cropModal').hidden = false;
    document.body.style.overflow = 'hidden';
    const g = cropBoardGrid();
    $('cropBoardRatio').textContent = g.cols + '×' + g.rows + ' 格';
    $('cropMeta').textContent = S.src.name + ' · ' + S.src.w + '×' + S.src.h + ' px · '
      + (S.mode === 'ai' ? 'AI' : '传统') + '模式打开，两模式共用';
    syncCropRatioSeg();
    resizeCropCanvas();
    drawCrop();
    $('cropCanvas').focus();
  }
  function closeCrop() {
    if (!cropState) { $('cropModal').hidden = true; return; }
    document.body.style.overflow = cropState.prevOverflow || '';
    cropState = null;
    $('cropModal').hidden = true;
  }
  function largestRatioRect(ratio) {
    let w = S.src.w, h = w / ratio;
    if (h > S.src.h) { h = S.src.h; w = h * ratio; }
    return { x: (S.src.w - w) / 2, y: (S.src.h - h) / 2, w, h };
  }
  function resizeCropCanvas() {
    if (!cropState) return;
    const cv = $('cropCanvas');
    const w = cv.clientWidth || 520, h = cv.clientHeight || 420;
    cropState.viewW = w; cropState.viewH = h;
    cropState.dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.round(w * cropState.dpr);
    cv.height = Math.round(h * cropState.dpr);
    clampCropPan();
  }
  function cropTransform() {
    const cs = cropState;
    const pad = cs.viewW < 520 ? 26 : 32;
    const fit = Math.min((cs.viewW - pad * 2) / S.src.w, (cs.viewH - pad * 2) / S.src.h);
    const scale = fit * cs.zoom;
    const dw = S.src.w * scale, dh = S.src.h * scale;
    return {
      fit, scale, dw, dh,
      ox: (cs.viewW - dw) / 2 + cs.panX,
      oy: (cs.viewH - dh) / 2 + cs.panY,
    };
  }
  function clampCropPan() {
    if (!cropState || !cropState.viewW) return;
    const cs = cropState;
    const pad = cs.viewW < 520 ? 26 : 32;
    const fit = Math.min((cs.viewW - pad * 2) / S.src.w, (cs.viewH - pad * 2) / S.src.h);
    const dw = S.src.w * fit * cs.zoom, dh = S.src.h * fit * cs.zoom;
    const cx = (cs.viewW - dw) / 2, cy = (cs.viewH - dh) / 2;
    const loX = dw >= cs.viewW ? 70 - dw : cx - 60;
    const hiX = dw >= cs.viewW ? cs.viewW - 70 : cx + 60;
    const loY = dh >= cs.viewH ? 70 - dh : cy - 60;
    const hiY = dh >= cs.viewH ? cs.viewH - 70 : cy + 60;
    cs.panX = clampNum(cx + cs.panX, loX, hiX) - cx;
    cs.panY = clampNum(cy + cs.panY, loY, hiY) - cy;
  }
  function cropSetZoom(z, viewPt) {
    const cs = cropState;
    const before = cropTransform();
    const srcPt = viewPt ? {
      x: (viewPt.x - before.ox) / before.scale,
      y: (viewPt.y - before.oy) / before.scale,
    } : null;
    cs.zoom = clampNum(z, 1, 5);
    if (srcPt) {
      const scale = before.fit * cs.zoom;
      cs.panX = viewPt.x - srcPt.x * scale - (cs.viewW - S.src.w * scale) / 2;
      cs.panY = viewPt.y - srcPt.y * scale - (cs.viewH - S.src.h * scale) / 2;
    }
    clampCropPan();
    drawCrop();
  }
  function syncCropRatioSeg() {
    document.querySelectorAll('#cropRatioSeg button').forEach((b) => {
      const on = b.dataset.ratio === cropRatioMode;
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  function cropRatioText(w, h) {
    const r = w / h;
    if (Math.abs(r - 1) < 0.01) return '1:1';
    let best = null;
    for (let d = 1; d <= 16; d++) {
      const n = Math.round(r * d);
      if (n < 1) continue;
      const err = Math.abs(n / d - r);
      if (!best || err < best.err) best = { n, d, err };
    }
    return best && best.err < 0.02 ? best.n + ':' + best.d : r.toFixed(2) + ':1';
  }
  function syncCropUI() {
    const cs = cropState, r = cs.rect;
    $('cropZoom').value = Math.round(cs.zoom * 100);
    $('cropZoomV').textContent = Math.round(cs.zoom * 100) + '%';
    if (document.activeElement !== $('cropW')) $('cropW').value = Math.round(r.w);
    if (document.activeElement !== $('cropH')) $('cropH').value = Math.round(r.h);
    const g = cropBoardGrid();
    const pct = Math.round(r.w * r.h / (S.src.w * S.src.h) * 100);
    $('cropPrevMeta').textContent = Math.round(r.w) + '×' + Math.round(r.h) + ' px · ' + cropRatioText(r.w, r.h);
    $('cropInfo').innerHTML = '位置 <b>' + Math.round(r.x) + ', ' + Math.round(r.y) + '</b> · 占原图 <b>' + pct + '%</b><br>'
      + '目标图纸 <b>' + g.cols + '×' + g.rows + ' 格</b>，预览含格线<br>'
      + (cropRatioMode === 'board' ? '已锁跟豆板比例，裁完不会再被二次裁切'
        : cropRatioMode === 'square' ? '已锁 1:1 比例' : '自由比例，拖角拖边任意调整');
  }
  function drawCrop() {
    if (!cropState || !S.src) return;
    const cs = cropState, r = cs.rect;
    const cv = $('cropCanvas'), ctx = cv.getContext('2d');
    const t = cropTransform();
    ctx.setTransform(cs.dpr, 0, 0, cs.dpr, 0, 0);
    ctx.fillStyle = '#111';
    ctx.fillRect(0, 0, cs.viewW, cs.viewH);
    /* 透明底棋盘格 */
    ctx.save();
    ctx.beginPath(); ctx.rect(t.ox, t.oy, t.dw, t.dh); ctx.clip();
    ctx.fillStyle = '#e8e8e8'; ctx.fillRect(t.ox, t.oy, t.dw, t.dh);
    ctx.fillStyle = '#c9c9c9';
    const sq = 12;
    for (let y = Math.floor(t.oy / sq) * sq; y < t.oy + t.dh; y += sq)
      for (let x = Math.floor(t.ox / sq) * sq; x < t.ox + t.dw; x += sq)
        if (((x / sq) + (y / sq)) % 2 === 0) ctx.fillRect(x, y, sq, sq);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(S.src.img, t.ox, t.oy, t.dw, t.dh);
    ctx.restore();

    const rx = t.ox + r.x * t.scale, ry = t.oy + r.y * t.scale;
    const rw = r.w * t.scale, rh = r.h * t.scale;
    /* 框外压暗 */
    ctx.fillStyle = 'rgba(0,0,0,.58)';
    ctx.fillRect(0, 0, cs.viewW, Math.max(0, ry));
    ctx.fillRect(0, ry + rh, cs.viewW, Math.max(0, cs.viewH - ry - rh));
    ctx.fillRect(0, Math.max(0, ry), Math.max(0, rx), rh);
    ctx.fillRect(rx + rw, Math.max(0, ry), Math.max(0, cs.viewW - rx - rw), rh);
    /* 三分线 */
    ctx.strokeStyle = 'rgba(255,255,255,.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 1; i <= 2; i++) {
      ctx.moveTo(rx + rw * i / 3, ry); ctx.lineTo(rx + rw * i / 3, ry + rh);
      ctx.moveTo(rx, ry + rh * i / 3); ctx.lineTo(rx + rw, ry + rh * i / 3);
    }
    ctx.stroke();
    /* 边框：白描边 + 强调色，任何底色上都看得清 */
    const accent = getComputedStyle(document.body).getPropertyValue('--accent').trim() || '#2f6fed';
    ctx.strokeStyle = 'rgba(255,255,255,.95)';
    ctx.lineWidth = 4;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.strokeStyle = accent;
    ctx.lineWidth = 2;
    ctx.strokeRect(rx, ry, rw, rh);
    /* 手柄：四角方块 + 四边胶囊（视觉 22px，命中半径更大） */
    const drawHandle = (x, y, w, h) => {
      ctx.beginPath();
      const rad = Math.min(6, w / 2, h / 2);
      ctx.moveTo(x - w / 2 + rad, y - h / 2);
      ctx.arcTo(x + w / 2, y - h / 2, x + w / 2, y + h / 2, rad);
      ctx.arcTo(x + w / 2, y + h / 2, x - w / 2, y + h / 2, rad);
      ctx.arcTo(x - w / 2, y + h / 2, x - w / 2, y - h / 2, rad);
      ctx.arcTo(x - w / 2, y - h / 2, x + w / 2, y - h / 2, rad);
      ctx.closePath();
      ctx.fillStyle = '#fff'; ctx.fill();
      ctx.strokeStyle = accent; ctx.lineWidth = 2.5; ctx.stroke();
      ctx.fillStyle = accent;
      ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
    };
    if (rw >= 64) { drawHandle(rx + rw / 2, ry, 36, 16); drawHandle(rx + rw / 2, ry + rh, 36, 16); }
    if (rh >= 64) { drawHandle(rx, ry + rh / 2, 16, 36); drawHandle(rx + rw, ry + rh / 2, 16, 36); }
    drawHandle(rx, ry, 22, 22);
    drawHandle(rx + rw, ry, 22, 22);
    drawHandle(rx, ry + rh, 22, 22);
    drawHandle(rx + rw, ry + rh, 22, 22);
    /* 尺寸标签 */
    const label = Math.round(r.w) + ' × ' + Math.round(r.h);
    ctx.font = '600 12px "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif';
    const tw = ctx.measureText(label).width + 16;
    const lx = clampNum(rx + rw / 2 - tw / 2, 4, Math.max(4, cs.viewW - tw - 4));
    const ly = ry > 34 ? ry - 30 : Math.min(cs.viewH - 28, ry + 8);
    ctx.fillStyle = 'rgba(17,20,26,.88)';
    ctx.beginPath();
    ctx.moveTo(lx + 6, ly);
    ctx.arcTo(lx + tw, ly, lx + tw, ly + 22, 6);
    ctx.arcTo(lx + tw, ly + 22, lx, ly + 22, 6);
    ctx.arcTo(lx, ly + 22, lx, ly, 6);
    ctx.arcTo(lx, ly, lx + tw, ly, 6);
    ctx.closePath(); ctx.fill();
    ctx.fillStyle = '#fff';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(label, lx + tw / 2, ly + 11.5);

    drawCropPreview();
    syncCropUI();
  }
  function drawCropPreview() {
    const r = cropState.rect;
    const cv = $('cropPreview'), ctx = cv.getContext('2d');
    const N = cv.width;
    ctx.clearRect(0, 0, N, N);
    const sc = Math.min(N / r.w, N / r.h);
    const dw = r.w * sc, dh = r.h * sc;
    const dx = (N - dw) / 2, dy = (N - dh) / 2;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(S.src.img, r.x, r.y, r.w, r.h, dx, dy, dw, dh);
    /* 目标格线：预览裁完落到豆板上的分格 */
    const g = cropBoardGrid();
    ctx.strokeStyle = 'rgba(47,111,237,.38)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 1; i < g.cols; i++) {
      const x = Math.round(dx + dw * i / g.cols) + 0.5;
      ctx.moveTo(x, dy); ctx.lineTo(x, dy + dh);
    }
    for (let i = 1; i < g.rows; i++) {
      const y = Math.round(dy + dh * i / g.rows) + 0.5;
      ctx.moveTo(dx, y); ctx.lineTo(dx + dw, y);
    }
    ctx.stroke();
    ctx.strokeStyle = 'rgba(0,0,0,.35)';
    ctx.strokeRect(dx + 0.5, dy + 0.5, dw - 1, dh - 1);
  }

  function cropHitTest(p, radius) {
    const cs = cropState, r = cs.rect, t = cropTransform();
    const rx = t.ox + r.x * t.scale, ry = t.oy + r.y * t.scale;
    const rw = r.w * t.scale, rh = r.h * t.scale;
    const corners = [
      ['nw', rx, ry], ['ne', rx + rw, ry], ['sw', rx, ry + rh], ['se', rx + rw, ry + rh],
    ];
    for (const [name, x, y] of corners)
      if (Math.hypot(p.x - x, p.y - y) <= radius) return name;
    const mids = [
      ['n', rx + rw / 2, ry], ['s', rx + rw / 2, ry + rh],
      ['w', rx, ry + rh / 2], ['e', rx + rw, ry + rh / 2],
    ];
    for (const [name, x, y] of mids)
      if (Math.hypot(p.x - x, p.y - y) <= radius) return name;
    const edge = 18;
    if (Math.abs(p.x - rx) <= edge && p.y > ry && p.y < ry + rh) return 'w';
    if (Math.abs(p.x - rx - rw) <= edge && p.y > ry && p.y < ry + rh) return 'e';
    if (Math.abs(p.y - ry) <= edge && p.x > rx && p.x < rx + rw) return 'n';
    if (Math.abs(p.y - ry - rh) <= edge && p.x > rx && p.x < rx + rw) return 's';
    if (p.x > rx && p.x < rx + rw && p.y > ry && p.y < ry + rh) return 'move';
    return 'pan';
  }
  function cropCursor(hit) {
    return {
      nw: 'nwse-resize', se: 'nwse-resize', ne: 'nesw-resize', sw: 'nesw-resize',
      n: 'ns-resize', s: 'ns-resize', w: 'ew-resize', e: 'ew-resize',
      move: 'move', pan: 'grab',
    }[hit] || 'grab';
  }
  function cropResizeRect(orig, handle, pt) {
    const ratio = cropRatioValue();
    const min = cropMinSize();
    if (!ratio) {
      let x1 = orig.x, x2 = orig.x + orig.w, y1 = orig.y, y2 = orig.y + orig.h;
      if (handle.includes('w')) x1 = clampNum(pt.x, 0, x2 - min.w);
      if (handle.includes('e')) x2 = clampNum(pt.x, x1 + min.w, S.src.w);
      if (handle.includes('n')) y1 = clampNum(pt.y, 0, y2 - min.h);
      if (handle.includes('s')) y2 = clampNum(pt.y, y1 + min.h, S.src.h);
      return { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
    }
    const minW = Math.max(min.w, min.h * ratio);
    const minH = minW / ratio;
    const isCorner = handle.length === 2;
    if (isCorner) {
      const dirX = handle.includes('e') ? 1 : -1;
      const dirY = handle.includes('s') ? 1 : -1;
      const ax = dirX > 0 ? orig.x : orig.x + orig.w;
      const ay = dirY > 0 ? orig.y : orig.y + orig.h;
      const maxW = dirX > 0 ? S.src.w - ax : ax;
      const maxH = dirY > 0 ? S.src.h - ay : ay;
      const want = Math.max(Math.abs(pt.x - ax), Math.abs(pt.y - ay) * ratio);
      const w = clampNum(want, Math.min(minW, maxW, maxH * ratio), Math.min(maxW, maxH * ratio));
      const h = w / ratio;
      return { x: dirX > 0 ? ax : ax - w, y: dirY > 0 ? ay : ay - h, w, h };
    }
    if (handle === 'e' || handle === 'w') {
      const ax = handle === 'e' ? orig.x : orig.x + orig.w;
      const maxW = handle === 'e' ? S.src.w - ax : ax;
      const w = clampNum(Math.abs(pt.x - ax), Math.min(minW, maxW, S.src.h * ratio),
        Math.min(maxW, S.src.h * ratio));
      const h = w / ratio;
      const cy = orig.y + orig.h / 2;
      return {
        x: handle === 'e' ? ax : ax - w,
        y: clampNum(cy - h / 2, 0, S.src.h - h), w, h,
      };
    }
    const ay = handle === 's' ? orig.y : orig.y + orig.h;
    const maxH = handle === 's' ? S.src.h - ay : ay;
    const h = clampNum(Math.abs(pt.y - ay), Math.min(minH, maxH, S.src.w / ratio),
      Math.min(maxH, S.src.w / ratio));
    const w = h * ratio;
    const cx = orig.x + orig.w / 2;
    return {
      x: clampNum(cx - w / 2, 0, S.src.w - w),
      y: handle === 's' ? ay : ay - h, w, h,
    };
  }
  function cropViewPoint(e) {
    const b = $('cropCanvas').getBoundingClientRect();
    return { x: e.clientX - b.left, y: e.clientY - b.top };
  }
  function cropPointerDown(e) {
    if (!cropState) return;
    e.preventDefault();
    const cv = $('cropCanvas');
    cv.focus();
    try { cv.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
    const p = cropViewPoint(e);
    cropState.pointers.set(e.pointerId, p);
    if (cropState.pointers.size === 2) {
      const pts = Array.from(cropState.pointers.values());
      const mid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
      const t = cropTransform();
      cropState.pinch = {
        dist: Math.max(1, Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y)),
        zoom: cropState.zoom,
        srcMid: { x: (mid.x - t.ox) / t.scale, y: (mid.y - t.oy) / t.scale },
      };
      cropState.drag = null;
      return;
    }
    const hit = cropHitTest(p, e.pointerType === 'touch' ? 30 : 24);
    cropState.drag = {
      type: hit, start: p,
      origRect: { ...cropState.rect },
      origPan: { x: cropState.panX, y: cropState.panY },
    };
    cv.style.cursor = hit === 'pan' ? 'grabbing' : cropCursor(hit);
  }
  function cropPointerMove(e) {
    if (!cropState) return;
    const cv = $('cropCanvas');
    const p = cropViewPoint(e);
    if (cropState.pointers.has(e.pointerId)) cropState.pointers.set(e.pointerId, p);
    if (cropState.pinch && cropState.pointers.size >= 2) {
      e.preventDefault();
      const pts = Array.from(cropState.pointers.values()).slice(0, 2);
      const mid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
      const dist = Math.max(1, Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y));
      const cs = cropState;
      cs.zoom = clampNum(cropState.pinch.zoom * dist / cropState.pinch.dist, 1, 5);
      const t = cropTransform();
      cs.panX = mid.x - cropState.pinch.srcMid.x * t.scale - (cs.viewW - t.dw) / 2;
      cs.panY = mid.y - cropState.pinch.srcMid.y * t.scale - (cs.viewH - t.dh) / 2;
      clampCropPan();
      drawCrop();
      return;
    }
    const drag = cropState.drag;
    if (!drag) {
      if (e.pointerType === 'mouse') cv.style.cursor = cropCursor(cropHitTest(p, 24));
      return;
    }
    e.preventDefault();
    const t = cropTransform();
    const dx = (p.x - drag.start.x) / t.scale;
    const dy = (p.y - drag.start.y) / t.scale;
    if (drag.type === 'move') {
      const o = drag.origRect;
      cropState.rect = {
        x: clampNum(o.x + dx, 0, S.src.w - o.w),
        y: clampNum(o.y + dy, 0, S.src.h - o.h),
        w: o.w, h: o.h,
      };
    } else if (drag.type === 'pan') {
      cropState.panX = drag.origPan.x + (p.x - drag.start.x);
      cropState.panY = drag.origPan.y + (p.y - drag.start.y);
      clampCropPan();
    } else {
      const pt = { x: (p.x - t.ox) / t.scale, y: (p.y - t.oy) / t.scale };
      cropState.rect = cropResizeRect(drag.origRect, drag.type, pt);
    }
    drawCrop();
  }
  function cropPointerUp(e) {
    if (!cropState) return;
    cropState.pointers.delete(e.pointerId);
    if (cropState.pointers.size < 2) cropState.pinch = null;
    if (cropState.pointers.size === 0) cropState.drag = null;
    $('cropCanvas').style.cursor = 'grab';
  }
  function setCropRatioMode(mode) {
    cropRatioMode = mode;
    syncCropRatioSeg();
    const ratio = cropRatioValue();
    if (ratio && cropState) {
      const r = cropState.rect;
      let w = Math.sqrt(r.w * r.h * ratio), h = w / ratio;
      if (w > S.src.w) { w = S.src.w; h = w / ratio; }
      if (h > S.src.h) { h = S.src.h; w = h * ratio; }
      const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
      cropState.rect = {
        x: clampNum(cx - w / 2, 0, S.src.w - w),
        y: clampNum(cy - h / 2, 0, S.src.h - h), w, h,
      };
    }
    drawCrop();
  }
  function resetCrop() {
    if (!cropState) return;
    const ratio = cropRatioValue();
    cropState.rect = ratio ? largestRatioRect(ratio)
      : { x: 0, y: 0, w: S.src.w, h: S.src.h };
    cropState.zoom = 1;
    cropState.panX = 0; cropState.panY = 0;
    drawCrop();
  }
  function setCropSize(which, value) {
    if (!cropState || !isFinite(value) || value < 1) { drawCrop(); return; }
    const r = cropState.rect, ratio = cropRatioValue();
    let w = r.w, h = r.h;
    if (which === 'w') { w = clampNum(value, 1, S.src.w); if (ratio) h = w / ratio; }
    else { h = clampNum(value, 1, S.src.h); if (ratio) w = h * ratio; }
    if (w > S.src.w) { w = S.src.w; if (ratio) h = w / ratio; }
    if (h > S.src.h) { h = S.src.h; if (ratio) w = h * ratio; }
    const cx = r.x + r.w / 2, cy = r.y + r.h / 2;
    cropState.rect = {
      x: clampNum(cx - w / 2, 0, S.src.w - w),
      y: clampNum(cy - h / 2, 0, S.src.h - h), w, h,
    };
    drawCrop();
  }
  function nudgeCrop(key, resize) {
    if (!cropState) return;
    const r = { ...cropState.rect };
    const step = Math.max(1, Math.round(Math.min(S.src.w, S.src.h) / 200));
    if (!resize) {
      if (key === 'ArrowLeft') r.x -= step;
      if (key === 'ArrowRight') r.x += step;
      if (key === 'ArrowUp') r.y -= step;
      if (key === 'ArrowDown') r.y += step;
      r.x = clampNum(r.x, 0, S.src.w - r.w);
      r.y = clampNum(r.y, 0, S.src.h - r.h);
      cropState.rect = r;
    } else {
      const handle = key === 'ArrowLeft' || key === 'ArrowRight' ? 'e' : 's';
      const pt = {
        x: r.x + r.w + (key === 'ArrowRight' ? step : key === 'ArrowLeft' ? -step : 0),
        y: r.y + r.h + (key === 'ArrowDown' ? step : key === 'ArrowUp' ? -step : 0),
      };
      cropState.rect = cropResizeRect(r, handle, pt);
    }
    drawCrop();
  }
  function applyCrop() {
    if (!cropState || !S.src) { closeCrop(); return; }
    const r = cropState.rect;
    const rounded = {
      x: clampNum(Math.round(r.x), 0, S.src.w - 1),
      y: clampNum(Math.round(r.y), 0, S.src.h - 1),
      w: Math.round(r.w), h: Math.round(r.h),
    };
    rounded.w = clampNum(rounded.w, 1, S.src.w - rounded.x);
    rounded.h = clampNum(rounded.h, 1, S.src.h - rounded.y);
    const isFull = rounded.x <= 0 && rounded.y <= 0
      && rounded.w >= S.src.w && rounded.h >= S.src.h;
    const newCrop = isFull ? null : rounded;
    const unchanged = (!S.crop && !newCrop)
      || (S.crop && newCrop && S.crop.x === newCrop.x && S.crop.y === newCrop.y
        && S.crop.w === newCrop.w && S.crop.h === newCrop.h);
    if (unchanged) {
      closeCrop();
      toast('裁剪未改变');
      return;
    }
    S.crop = newCrop;
    S.srcId++;
    invalidateTrad();
    /* 两模式图纸都作废（共用同一裁剪），参数保留；当前模式立即重生成，另一模式切换时生成 */
    const tradPalette = S.mode === 'trad' ? S.palette : (S.docs.trad && S.docs.trad.palette);
    const tradBase = S.mode === 'trad' ? S.basePalette : (S.docs.trad && S.docs.trad.basePalette);
    const tradCols = S.mode === 'trad' ? S.cols : (S.docs.trad ? S.docs.trad.cols : 52);
    let tradRows = S.mode === 'trad' ? S.rows : (S.docs.trad ? S.docs.trad.rows : 52);
    if ($('lockRatio').checked) {
      tradRows = clampNum(Math.round(tradCols * rounded.h / rounded.w), 1, MAX_CELLS);
    }
    S.docs = { trad: emptyDoc('trad'), ai: emptyDoc('ai') };
    S.docs.trad.palette = tradPalette || S.palette;
    S.docs.trad.basePalette = tradBase || S.basePalette;
    S.docs.trad.cols = tradCols;
    S.docs.trad.rows = tradRows;
    loadDoc(S.mode);
    if (S.mode === 'trad') { $('cols').value = S.cols; $('rows').value = S.rows; }
    drawSrcPreview();
    $('srcMeta').textContent = S.src.name + ' · ' + S.src.w + '×' + S.src.h + ' px'
      + (S.crop ? ' · 已裁剪 ' + S.crop.w + '×' + S.crop.h : ' · 全图');
    $('btnCrop').textContent = S.crop ? '裁剪（已裁）' : '裁剪';
    S._fit = true;
    closeCrop();
    regenerate();
    toast(S.crop
      ? '已裁剪 ' + S.crop.w + '×' + S.crop.h + '，传统/AI 两模式共用'
      : '已恢复全图，传统/AI 两模式共用');
  }

  // ============================================================ 导出
  function exportState() {
    const doneIdx = new Set();
    S.palette.forEach((pp, i) => { if (S.done.has(pp.c)) doneIdx.add(i); });
    return { cols: S.cols, rows: S.rows, idx: S.idx, palette: S.palette, phys: S.phys, done: doneIdx };
  }
  function modeFilePrefix() { return S.mode === 'ai' ? 'AI权重_' : '传统算法_'; }
  function modeBrandName() {
    return S.mode === 'ai' ? 'MARD（AI权重 BeadFormer v3.3.0-face）' : brandById(S.brandId).name;
  }

  async function exportPng(dpi) {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const bgOpt = canvasBgOpt();
    const title = '拼豆图纸 · ' + MODE_LABEL[S.mode] + '模式 · ' + S.cols + '×' + S.rows + ' 格 · ' + S.phys.spec.name
      + ' · 成品 ' + S.phys.widthCm.toFixed(1) + '×' + S.phys.heightCm.toFixed(1) + 'cm · ' + modeBrandName();
    const cv = R.exportPatternPNG(exportState(), {
      dpi: dpi || 0, cell: Math.max(18, S.zoom), legend: true, title,
      showCodes: true, showGrid: true, showCoords: true, showBoards: true,
      bg: bgOpt.exportBg, empty: bgOpt.empty, coordInk: bgOpt.coordInk, titleInk: bgOpt.titleInk,
    });
    const blob = await R.canvasToBlob(cv);
    R.download(blob, modeFilePrefix() + '拼豆图纸_' + S.cols + 'x' + S.rows + (dpi ? '_1比1' : '') + '.png');
    const m = cv._meta;
    if (m && m.clamped) {
      toast('图纸过大，已自动降到 ' + Math.round(m.cell / m.wanted * 100) + '% 比例导出（'
        + cv.width + '×' + cv.height + ' px）', true);
    } else {
      toast('已导出 ' + cv.width + '×' + cv.height + ' px');
    }
  }

  /**
   * 打印页：按当前模式图纸现生成一页（标题标注模式 + 图纸 + 用豆清单）。
   * 数据只读 S（当前模式载入的那份图纸），传统/AI 两种模式打印的都是当前模式；
   * 色号/网格/坐标/分板线/画布背景/已拼标记/单色高亮都跟随当前界面。
   * AI 推理中（对比生成时 S 会临时切到 AI）不生成，避免打到另一模式。
   */
  function buildPrintSheet() {
    const sheet = $('printSheet');
    sheet.innerHTML = '';
    if (!S.idx || !S.phys || S.aiRunning) return false;
    const bgOpt = canvasBgOpt();
    const hi = S.highlight ? S.palette.findIndex((p) => p.c === S.highlight) : -1;
    const st = Object.assign(exportState(), { highlight: hi >= 0 ? hi : null });
    const title = '拼豆图纸 · ' + MODE_LABEL[S.mode] + '模式 · ' + S.cols + '×' + S.rows + ' 格 · ' + S.phys.spec.name
      + ' · 成品 ' + S.phys.widthCm.toFixed(1) + '×' + S.phys.heightCm.toFixed(1) + 'cm · ' + modeBrandName();
    const cv = R.exportPatternPNG(st, {
      dpi: 0, cell: Math.min(24, Math.max(18, S.zoom)), legend: true, title,
      showCodes: $('showCodes').checked, showGrid: $('showGrid').checked,
      showCoords: $('showCoords').checked, showBoards: $('showBoards').checked,
      bg: bgOpt.exportBg, empty: bgOpt.empty, coordInk: bgOpt.coordInk, titleInk: bgOpt.titleInk,
    });
    cv.setAttribute('role', 'img');
    cv.setAttribute('aria-label', title);
    sheet.appendChild(cv);
    return true;
  }

  /** 打印按钮：打印当前模式图纸（与 Ctrl+P 共用 buildPrintSheet） */
  function printCurrentPattern() {
    if (S.aiRunning) { toast('AI 生成中，生成完再打印当前模式图纸', true); return; }
    if (!S.idx) { toast('还没有图纸', true); return; }
    renderStage();
    if (buildPrintSheet()) window.print();
  }

  /** 纯像素图：1 格 = 1 像素，透明底，最近邻放大（ya-chang 的 exportRaw 思路） */
  async function exportPixel() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const bgV = $('canvasBg').value;
    const cv = R.exportPixelPNG(exportState(), {
      scale: 16, bg: bgV === 'checker' ? 'transparent' : canvasBgOpt().exportBg,
    });
    const blob = await R.canvasToBlob(cv);
    R.download(blob, modeFilePrefix() + '像素图_' + S.cols + 'x' + S.rows + '.png');
    toast('已导出像素图 ' + cv.width + '×' + cv.height + '（' + cv._meta.scale + '× 最近邻，透明底）');
  }

  function exportCsv() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const txt = R.toCSV(exportState(), modeBrandName() + ' · ' + MODE_LABEL[S.mode] + '模式');
    R.download(txt, modeFilePrefix() + '用豆清单_' + S.cols + 'x' + S.rows + '.csv', 'text/csv;charset=utf-8');
  }

  function exportSvg() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const svg = R.toSVG(exportState(), {
      cell: Math.max(12, S.zoom), showGrid: true, showCodes: $('showCodes').checked,
      bg: canvasBgOpt().exportBg,
    });
    R.download(svg, modeFilePrefix() + '拼豆图纸_' + S.cols + 'x' + S.rows + '.svg', 'image/svg+xml');
    toast('已导出 SVG（矢量，可无限放大）');
  }

  /** 自定义颜色：加进当前色板（不在任何品牌色卡里，买不到对应豆子，仅供设计稿） */
  function addCustomColor() {
    if (S.mode !== 'trad') { toast('自定义色只在传统模式；AI 模式用 MARD 档位/缺色', true); return; }
    const hex = $('customColor').value.toUpperCase();
    const code = '自' + hex.slice(1);
    if (S.palette.some((p) => p.c === code)) { toast('这个颜色已经在色板里了'); return; }
    const [L, a, b] = C.rgbToLab(...C.hexToRgb(hex));
    const entry = Object.assign(C.preparePalette([{ c: code, n: '自定义', h: hex, L, a, b, s: '自', x: '' }])[0]);
    S.basePalette.push(entry);
    S.palette.push(entry);
    $('customMeta').textContent = '已加 ' + code;
    renderSwatches(); syncBrushOptions();
    if (S.idx) { S.phys = computePhys(); renderBom(); }
    toast('已加入自定义色 ' + code + '（注意：这不是真实豆子色号）');
  }

  // ---- 本地自动保存（刷新不丢稿）
  const LS_KEY = 'pindou-autosave-v1';
  let autosaveTimer = null;

  function writeAutosave() { /* 静态版不自动落盘，用「保存工程」导出文件 */ }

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

  function restoreAutosave() { return false; }

  function saveProject() {
    if (!S.idx) { toast('还没有图纸', true); return; }
    const st = exportState();
    st.done = S.done;   // 工程里存色号集合
    const txt = R.toJSON(st, {
      mode: S.mode,
      brand: S.mode === 'ai' ? 'mard' : S.brandId, set: S.setId,
      aiSet: S.aiSetId, aiExcluded: Array.from(S.aiExcluded),
      aiGrid: +$('aiSize').value, aiBudget: +$('aiBudget').value,
      aiBudgetOff: $('aiBudgetOff').checked, aiBgMode: $('aiBgMode').value,
      aiFgMode: $('aiFgMode').value, borderMode: $('borderMode').value,
      bead: $('beadKey').value, board: derivedBoard().board.id, boardGrid: S.boardGrid,
      tradMaxColors: +$('maxColors').value, tradMaxColorsOff: $('maxColorsOff').checked,
      shrink: +$('shrink').value, material: $('materialKey').value,
    });
    R.download(txt, modeFilePrefix() + '拼豆工程_' + S.cols + 'x' + S.rows + '.json', 'application/json');
  }

  function importPindouProject(txt, file) {
    const j = JSON.parse(txt);
    if (j.format !== 'pindou-project') throw new Error('不是拼豆工程文件');
    const meta = j.meta || {};
    const mode = meta.mode === 'ai' ? 'ai' : 'trad';
    S.src = null; S.crop = null; S.srcId++;
    S.docs = { trad: null, ai: null };
    if (mode === 'ai') {
      S.aiSetId = meta.aiSet || '';
      S.aiExcluded = new Set(meta.aiExcluded || []);
      $('aiSet').value = S.aiSetId;
      setBoardGrid(meta.boardGrid || meta.aiGrid || 52, { silent: true, keepTradSize: true });
      if (meta.aiBudget) $('aiBudget').value = meta.aiBudget;
      $('aiBudgetOff').checked = !!meta.aiBudgetOff;
      if (meta.aiBgMode) $('aiBgMode').value = meta.aiBgMode;
      if (meta.aiFgMode) $('aiFgMode').value = meta.aiFgMode;
      if (meta.borderMode) $('borderMode').value = meta.borderMode;
      S.mode = 'ai';
      S.docs.ai = emptyDoc('ai'); S.docs.trad = emptyDoc('trad');
      loadDoc('ai');
      // 按色号映射到 MARD 全色板
      const codeToIdx = new Map(S.aiPalette.map((pp, i) => [pp.c, i]));
      S.cols = j.cols; S.rows = j.rows;
      S.idx = new Int16Array(j.idx.length);
      j.idx.forEach((v, i) => {
        const code = v >= 0 && j.palette[v] ? j.palette[v].c : null;
        S.idx[i] = code != null && codeToIdx.has(code) ? codeToIdx.get(code) : -1;
      });
      S.done = new Set(j.done || []);
    } else {
      S.brandId = meta.brand || S.brandId;
      S.setId = meta.set || '';
      $('brand').value = S.brandId;
      S.mode = 'trad';
      loadBrand();
      $('set').value = S.setId;
      rebuildPalette();
      const st = R.fromJSON(txt, (pp) => {
        const hit = S.basePalette.find((q) => q.c === pp.c);
        if (hit) return hit;
        // 存档里当前色板没有的色：字段全部校验后再用，防恶意工程文件注入
        const clean = {
          c: String(pp && pp.c != null ? pp.c : '?').slice(0, 32),
          n: String(pp && pp.n != null ? pp.n : '').slice(0, 64),
          h: /^#[0-9a-fA-F]{6}$/.test(pp && pp.h) ? pp.h : '#888888',
          L: 50, a: 0, b: 0,
        };
        return C.preparePalette([clean])[0];
      });
      S.docs.trad = emptyDoc('trad'); S.docs.ai = emptyDoc('ai');
      loadDoc('trad');
      S.cols = st.cols; S.rows = st.rows;
      $('cols').value = S.cols; $('rows').value = S.rows;
      S.palette = st.palette;   // 与存档 idx 下标严格对应
      S.idx = st.idx; S.done = st.done;
    }
    S.edits.clear(); S.undo.length = 0; S.redo.length = 0;
    S.delta = new Float32Array(S.idx.length);
    S.cursor = -1; S.kbd = false; S._fit = true;
    if (meta.bead) $('beadKey').value = meta.bead;
    if (mode === 'trad') {
      // 旧工程只有 board（拼板规格）：映射回豆板格数；新工程用 boardGrid
      setBoardGrid(meta.boardGrid || (meta.board ? +meta.board : S.cols) || 52,
        { silent: true, keepTradSize: true });
      if (meta.tradMaxColors) $('maxColors').value = meta.tradMaxColors;
      $('maxColorsOff').checked = !!meta.tradMaxColorsOff;
    }
    syncBoardUI(false);
    if (meta.material) $('materialKey').value = meta.material;
    if (meta.shrink != null) { $('shrink').value = meta.shrink; $('shrinkV').textContent = meta.shrink + '%'; }
    drawSrcPreview();
    $('srcMeta').textContent = '工程载入（' + MODE_LABEL[mode] + '模式）：' + file.name;
    $('btnCrop').disabled = true; $('btnClear').disabled = true; $('btnAiArt').disabled = true;
    $('btnCompare').disabled = true;
    refreshModeUI();
    afterGenerate();
    toast('工程已载入（' + MODE_LABEL[mode] + '模式）');
  }

  /** 导入 Bead Grid Studio 工程：十六进制格子逐色映射到当前色板 */
  function importBeadGridProject(txt, file) {
    if (S.mode !== 'trad') { saveDoc(); S.mode = 'trad'; loadDoc('trad'); refreshModeUI(); }
    const g = C.parseBeadGridProject(txt);
    const r = C.mapBeadGridToPalette(g.cells, S.palette, $('algo').value);
    S.cols = g.size; S.rows = g.size;
    $('cols').value = S.cols; $('rows').value = S.rows;
    S.idx = r.idx;
    S.delta = new Float32Array(S.idx.length);
    S.edits.clear(); S.undo.length = 0; S.redo.length = 0;
    S.done.clear(); S.highlight = null; S.cursor = -1; S.kbd = false;
    S.src = null; S.srcId++;
    if (S.docs.ai) S.docs.ai = emptyDoc('ai');
    drawSrcPreview();
    $('srcMeta').textContent = 'Bead Grid Studio 工程「' + (g.name || file.name) + '」 · ' + g.size + '×' + g.size;
    $('emptyHint').style.display = 'none';
    $('btnCrop').disabled = true;
    $('btnClear').disabled = true;
    $('btnAiArt').disabled = true;
    $('btnCompare').disabled = true;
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
    if (!sel) return;
    sel.innerHTML = '';
    items.forEach(([v, label]) => {
      const o = document.createElement('option');
      o.value = v; o.textContent = label;
      sel.appendChild(o);
    });
    if (cur != null) sel.value = cur;
  }

  function init() {
    if (!C || !R || !P) {
      console.error('[pindou] 核心脚本未加载:', { core: !!C, render: !!R, palettes: !!P });
      try { toast('核心脚本未加载完整，请强制刷新（Ctrl+Shift+R）', true); } catch (_) {}
    }
    step('旧状态兼容', () => { legacyTheme = sanitizeLegacyState().theme; });
    step('主题', initTheme);
    // 品牌 / 算法 / 豆径 / 材质下拉
    step('下拉选项', () => {
      fillSelect($('brand'), P.brands.map((b) => [b.id, b.name + '（' + b.colors.length + ' 色）']), S.brandId);
      fillSelect($('algo'), Object.keys(C.ALGOS).map((k) => [k, C.ALGOS[k].name]), 'ciede2000');
      fillSelect($('beadKey'), Object.keys(C.BEAD_SPECS).map((k) => [k, C.BEAD_SPECS[k].name]), '2.6');
      fillSelect($('materialKey'), Object.keys(C.MATERIALS).map((k) => [k, C.MATERIALS[k].name]), 'blend');
    });
    // 豆板（拼板）格数在上方共用卡选择，见 boardSeg 事件
    step('特殊材质筛选', renderSpecialFilters);
    step('色板', loadBrand);
    step('豆板状态', () => syncBoardUI(true));
    // AI 色板：MARD 全 291；档位选项
    step('AI 色板', () => {
      S.aiPalette = C.preparePalette(mardBrand().colors);
      fillSelect($('aiSet'),
        [['', '全部 291 色']].concat(mardBrand().sets.map((x) => [x.id, x.name + '（' + x.count + ' 色）'])),
        '');
    });
    step('文档状态', () => {
      S.docs.trad = emptyDoc('trad');
      S.docs.ai = emptyDoc('ai');
      loadDoc('trad');
      refreshModeUI();
      syncAiPalMeta();   // AI 色块 DOM 切到 AI 模式时才建，首屏不建 291 个节点
      syncBrushOptions();
    });
    // 色块点击委托（DOM 缓存后不再逐个绑监听）
    on('swatches', 'click', (e) => {
      const d = e.target.closest ? e.target.closest('.sw') : null;
      if (!d || !d.dataset.code) return;
      const code = d.dataset.code;
      if (S.excluded.has(code)) S.excluded.delete(code); else S.excluded.add(code);
      rebuildPalette(); regenerate();
    });
    on('aiSwatches', 'click', (e) => {
      const d = e.target.closest ? e.target.closest('.sw') : null;
      if (!d || !d.dataset.code) return;
      const code = d.dataset.code;
      if (!aiSetCodes().includes(code)) { toast(code + ' 不在当前 MARD 档位里，先换档位', true); return; }
      if (S.aiExcluded.has(code)) S.aiExcluded.delete(code); else S.aiExcluded.add(code);
      renderAiSwatches(); syncAiPalMeta(); scheduleAi();
    });

    // ---- 事件
    on('drop', 'click', () => $('fileImg').click());
    on('fileImg', 'change', (e) => loadFile(e.target.files[0]));
    const dz = $('drop');
    ['dragenter', 'dragover'].forEach((ev) => on(dz, ev, (e) => { e.preventDefault(); dz.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((ev) => on(dz, ev, (e) => { e.preventDefault(); dz.classList.remove('over'); }));
    on(dz, 'drop', (e) => loadFile(e.dataTransfer.files[0]));
    window.addEventListener('paste', (e) => {
      const it = Array.from(e.clipboardData.items).find((x) => x.type.startsWith('image/'));
      if (it) loadFile(it.getAsFile());
    });

    on('btnSample', 'click', () => loadDataUrl(makeSample(), '示例小鸟', 52, 52));
    on('btnClear', 'click', () => {
      invalidateTrad();
      S.src = null; S.crop = null; S.srcId++;
      $('btnCrop').textContent = '裁剪';
      const tradPalette = S.mode === 'trad' ? S.palette : S.docs.trad.palette;
      const tradBase = S.mode === 'trad' ? S.basePalette : S.docs.trad.basePalette;
      const tc = S.mode === 'trad' ? S.cols : S.docs.trad.cols;
      const tr2 = S.mode === 'trad' ? S.rows : S.docs.trad.rows;
      S.docs = { trad: emptyDoc('trad'), ai: emptyDoc('ai') };
      S.docs.trad.palette = tradPalette; S.docs.trad.basePalette = tradBase;
      S.docs.trad.cols = tc; S.docs.trad.rows = tr2;
      loadDoc(S.mode);
      drawSrcPreview(); afterGenerate();
      $('srcMeta').textContent = '未载入图片';
      $('btnCrop').disabled = $('btnClear').disabled = $('btnAiArt').disabled = true;
      $('btnCompare').disabled = true;
    });

    // ---- 双模式切换与对比
    on('modeTrad', 'click', () => setMode('trad'));
    on('modeAi', 'click', () => setMode('ai'));
    // 意图预加载：鼠标悬停/键盘聚焦/触摸 AI 按钮时就开始下载引擎+权重，
    // 点下去时大概率已就绪（preloadAi 自带防重入，失败可重试）
    ['pointerenter', 'focus', 'touchstart'].forEach((ev) =>
      $('modeAi').addEventListener(ev, () => preloadAi(), { passive: true }));
    on('btnCompare', 'click', openCompare);
    on('btnCompareClose', 'click', () => { $('compareModal').hidden = true; });
    on('compareModal', 'click', (e) => {
      if (e.target === $('compareModal')) $('compareModal').hidden = true;
    });
    on('cmpUseTrad', 'click', () => { $('compareModal').hidden = true; setMode('trad'); });
    on('cmpUseAi', 'click', () => { $('compareModal').hidden = true; setMode('ai'); });

    // ---- AI 参数：改了自动重生成（cond/avail/grid 重推理，FG/边框只重选豆）
    on('btnAiArt', 'click', aiPixelArt);
    document.querySelectorAll('#boardSeg button').forEach((b) =>
      b.addEventListener('click', () => setBoardGrid(+b.dataset.g)));
    // budget 拖动即重生成（以前只在 change 松手时触发，拖动中看起来像没反应）
    on('aiBudget', 'input', () => { syncAiPalMeta(); scheduleAi(); });
    on('aiBudget', 'change', scheduleAi);
    on('aiBudgetOff', 'change', () => { syncAiPalMeta(); scheduleAi(); });
    ['aiBgMode', 'aiFgMode', 'borderMode'].forEach((id) =>
      on(id, 'change', scheduleAi));
    ['aiFillHoles', 'aiRemoveIso'].forEach((id) =>
      on(id, 'change', scheduleAi));
    on('aiSet', 'change', () => {
      S.aiSetId = $('aiSet').value;
      renderAiSwatches(); scheduleAi();
    });
    on('btnAiResetEx', 'click', () => {
      S.aiExcluded.clear(); renderAiSwatches(); scheduleAi();
    });
    on('canvasBg', 'change', () => {
      $('canvasWrap').dataset.bg = $('canvasBg').value;
      renderStage();
    });
    on('brushColor', 'change', () => {
      S.brushCode = $('brushColor').value || null;
      syncBrushOptions();
      if (S.brushCode && S.tool === 'none') setTool('brush');
    });

    const regen = debounce(() => { if (S.mode === 'trad') regenerate(); }, 120);
    ['fitMode', 'bgMode', 'pickMode', 'algo', 'dither', 'mergeMode', 'stray']
      .forEach((id) => on(id, 'change', regen));
    on('maxColorsOff', 'change', () => { syncLabels(); regen(); });
    ['adjB', 'adjC', 'adjS', 'bgTol', 'ditherS', 'maxColors', 'despeckle'].forEach((id) => {
      on(id, 'input', () => { syncLabels(); regen(); });
    });

    on('cols', 'change', () => {
      S.cols = Math.max(1, Math.min(MAX_CELLS, +$('cols').value || 1));
      $('cols').value = S.cols;
      if ($('lockRatio').checked && S.src) {
        const c = S.crop || { w: S.src.w, h: S.src.h };
        S.rows = Math.max(1, Math.min(MAX_CELLS, Math.round(S.cols * c.h / c.w)));
        $('rows').value = S.rows;
      }
      S.edits.clear(); S._fit = true; regenerate();
    });
    on('rows', 'change', () => {
      S.rows = Math.max(1, Math.min(MAX_CELLS, +$('rows').value || 1));
      $('rows').value = S.rows;
      S.edits.clear(); S._fit = true; regenerate();
    });

    on('brand', 'change', () => {
      S.brandId = $('brand').value; S.setId = ''; S.excluded.clear();
      loadBrand(); syncBrushOptions(); regenerate();
    });
    on('set', 'change', () => { S.setId = $('set').value; rebuildPalette(); syncBrushOptions(); regenerate(); });
    on('btnResetEx', 'click', () => { S.excluded.clear(); rebuildPalette(); syncBrushOptions(); regenerate(); });

    on('beadKey', 'change', () => { syncBoardUI(true); S.phys = S.idx ? computePhys() : null; syncBoardUI(false); renderStage(); renderPhys(); renderBom(); });
    ['materialKey', 'shrink', 'rate'].forEach((id) => on(id, 'input', () => {
      syncLabels(); S.phys = S.idx ? computePhys() : null; renderPhys(); renderStage();
    }));

    // 视图
    document.querySelectorAll('#viewSeg button').forEach((b) => b.addEventListener('click', () => {
      S.view = b.dataset.v;
      document.querySelectorAll('#viewSeg button').forEach((x) => x.classList.toggle('on', x === b));
      renderStage();
    }));
    document.querySelectorAll('#toolSeg button').forEach((b) => b.addEventListener('click', () => setTool(b.dataset.t)));
    ['showCodes', 'showGrid', 'showCoords', 'showBoards'].forEach((id) => on(id, 'change', renderStage));

    on('zoom', 'input', () => { S.zoom = +$('zoom').value; $('zoomV').textContent = S.zoom + 'px'; scheduleRenderStage(); });
    on('btnZoomIn', 'click', () => setZoom(S.zoom + 4));
    on('btnZoomOut', 'click', () => setZoom(S.zoom - 4));
    on('btnFit', 'click', fitZoom);

    // 画布交互
    const cv = $('stageCanvas');
    on(cv, 'pointerdown', onPointerDown);
    on(cv, 'pointermove', onPointerMove);
    on(cv, 'pointerup', onPointerUp);
    on(cv, 'pointerleave', () => { $('stHover').textContent = ''; });

    on('btnUndo', 'click', undo);
    on('btnRedo', 'click', redo);
    on('btnTheme', 'click', toggleTheme);
    window.addEventListener('keydown', (e) => {
      const tag = (e.target.tagName || '').toUpperCase();
      if (cropState && !$('cropModal').hidden) {
        if (e.key === 'Escape') { e.preventDefault(); closeCrop(); return; }
        if (tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA') {
          if (e.key.startsWith('Arrow')) { e.preventDefault(); nudgeCrop(e.key, e.shiftKey); return; }
          if (e.key === 'Enter' && tag === 'CANVAS') { e.preventDefault(); applyCrop(); return; }
        }
        return;
      }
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

    on('btnMarkAll', 'click', () => {
      if (!S.idx) return;
      S.palette.forEach((p) => S.done.add(p.c));
      renderBom(); renderStage();
    });
    on('btnClearDone', 'click', () => { S.done.clear(); renderBom(); renderStage(); });

    // 导出
    on('btnExportPng', 'click', () => exportPng(0));
    on('btnExportSvg', 'click', exportSvg);
    on('btnExportPixel', 'click', exportPixel);
    on('btnAddCustom', 'click', addCustomColor);
    on('btnExportPrint', 'click', () => exportPng(300));
    on('btnExportCsv', 'click', exportCsv);
    on('btnSave', 'click', saveProject);
    on('btnLoad', 'click', () => $('fileLoad').click());
    on('btnPrint', 'click', printCurrentPattern);
    // Ctrl+P / 浏览器菜单打印也按当前模式现生成打印页，打印后清掉避免残留旧模式图纸
    window.addEventListener('beforeprint', buildPrintSheet);
    window.addEventListener('afterprint', () => { $('printSheet').innerHTML = ''; });
    on('fileLoad', 'change', (e) => loadProject(e.target.files[0]));

    // 裁剪：手柄拖拽/移动/平移/捏合/滚轮/比例/缩放/确认取消重置
    on('btnCrop', 'click', openCrop);
    on('btnCropCancel', 'click', closeCrop);
    on('btnCropClose', 'click', closeCrop);
    on('btnCropApply', 'click', applyCrop);
    on('btnCropReset', 'click', resetCrop);
    on('cropModal', 'click', (e) => {
      if (e.target === $('cropModal')) closeCrop();
    });
    document.querySelectorAll('#cropRatioSeg button').forEach((btn) =>
      btn.addEventListener('click', () => setCropRatioMode(btn.dataset.ratio)));
    on('cropZoom', 'input', () => {
      if (cropState) cropSetZoom(+$('cropZoom').value / 100, null);
    });
    on('btnCropZoomIn', 'click', () => { if (cropState) cropSetZoom(cropState.zoom * 1.25, null); });
    on('btnCropZoomOut', 'click', () => { if (cropState) cropSetZoom(cropState.zoom / 1.25, null); });
    on('btnCropFit', 'click', () => {
      if (!cropState) return;
      cropState.zoom = 1; cropState.panX = 0; cropState.panY = 0; drawCrop();
    });
    on('cropW', 'change', () => setCropSize('w', +$('cropW').value));
    on('cropH', 'change', () => setCropSize('h', +$('cropH').value));
    const cc = $('cropCanvas');
    on(cc, 'pointerdown', cropPointerDown);
    on(cc, 'pointermove', cropPointerMove);
    on(cc, 'pointerup', cropPointerUp);
    on(cc, 'pointercancel', cropPointerUp);
    on(cc, 'wheel', (e) => {
      if (!cropState) return;
      e.preventDefault();
      cropSetZoom(cropState.zoom * Math.exp(-e.deltaY * 0.0015), cropViewPoint(e));
    }, { passive: false });
    on(cc, 'dblclick', (e) => {
      if (!cropState) return;
      cropSetZoom(cropState.zoom > 1.05 ? 1 : 2.5, cropViewPoint(e));
    });
    let cropResizeQueued = false;
    window.addEventListener('resize', () => {
      if (!cropState || cropResizeQueued) return;
      cropResizeQueued = true;
      requestAnimationFrame(() => {
        cropResizeQueued = false;
        if (cropState) { resizeCropCanvas(); drawCrop(); }
      });
    });

    // 页面隐藏 / 关闭前把草稿立刻落盘，避免 700ms 防抖窗口里丢改动
    window.addEventListener('pagehide', flushAutosave);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') flushAutosave();
    });

    step('标签同步', syncLabels);
    step('AI 状态', aiStatus);
    step('首帧渲染', renderStage);
    step('恢复草稿', restoreAutosave);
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

  function syncLabels() {
    $('adjBv').textContent = $('adjB').value;
    $('adjCv').textContent = $('adjC').value;
    $('adjSv').textContent = $('adjS').value;
    $('bgTolv').textContent = $('bgTol').value;
    $('ditherSv').textContent = $('ditherS').value + '%';
    $('maxColors').disabled = $('maxColorsOff').checked;
    $('maxColorsV').textContent = $('maxColorsOff').checked ? '不限' : $('maxColors').value + ' 色';
    const ds = +$('despeckle').value;
    $('despeckleV').textContent = ds <= 1 ? '关闭' : '<' + ds + ' 格';
    $('shrinkV').textContent = $('shrink').value + '%';
    $('rateV').textContent = $('rate').value + ' 颗/分';
    $('ditherWrap').style.display = $('dither').value === 'none' ? 'none' : '';
    if ($('aiBudgetV') && S.aiPalette) syncAiPalMeta();
  }

  const boot = () => { try { init(); } catch (e) {
    console.error('[pindou] init 失败:', e);
    try { toast('页面初始化失败：' + e.message + '，请强制刷新（Ctrl+Shift+R）', true); } catch (_) {}
  } };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();

  window.__pindou = { S, sanitizeLegacyState, regenerate, setMode, setBoardGrid, aiPixelArt, openCompare, buildPrintSheet, printCurrentPattern, openCrop, applyCrop, closeCrop, cropState: () => cropState, computeTradAsync };
})();
