/* 拼豆核心引擎：色彩空间、色差、网格量化、色板匹配、后期处理、物理属性。
 * 纯函数、无 DOM 依赖，浏览器与 Node 均可直接跑（便于单测）。
 */
(function (root) {
  'use strict';

  // ============================================================ 色彩空间
  function srgbToLinear(c) {
    c /= 255;
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  /** sRGB(0-255) -> CIELab (D65, 2°) */
  function rgbToLab(r, g, b) {
    const R = srgbToLinear(r), G = srgbToLinear(g), B = srgbToLinear(b);
    const X = R * 0.4124564 + G * 0.3575761 + B * 0.1804375;
    const Y = R * 0.2126729 + G * 0.7151522 + B * 0.0721750;
    const Z = R * 0.0193339 + G * 0.1191920 + B * 0.9503041;
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const fx = f(X / 0.95047), fy = f(Y / 1.0), fz = f(Z / 1.08883);
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
  }

  function hexToRgb(hex) {
    const h = hex.replace('#', '');
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }

  function rgbToHex(r, g, b) {
    return '#' + [r, g, b].map((v) => Math.max(0, Math.min(255, Math.round(v)))
      .toString(16).padStart(2, '0')).join('').toUpperCase();
  }

  /** 相对亮度（用于决定色号文字用黑还是白） */
  function luminance(r, g, b) {
    return 0.2126 * srgbToLinear(r) + 0.7152 * srgbToLinear(g) + 0.0722 * srgbToLinear(b);
  }

  // ============================================================ 色差
  /** CIEDE2000 色差（Sharma 2005 标准实现） */
  function ciede2000(L1, a1, b1, L2, a2, b2) {
    const rad = Math.PI / 180, deg = 180 / Math.PI;
    const C1 = Math.hypot(a1, b1), C2 = Math.hypot(a2, b2);
    const Cb = (C1 + C2) / 2;
    const G = 0.5 * (1 - Math.sqrt(Math.pow(Cb, 7) / (Math.pow(Cb, 7) + Math.pow(25, 7))));
    const a1p = (1 + G) * a1, a2p = (1 + G) * a2;
    const C1p = Math.hypot(a1p, b1), C2p = Math.hypot(a2p, b2);
    const h1p = a1p === 0 && b1 === 0 ? 0 : ((Math.atan2(b1, a1p) * deg) + 360) % 360;
    const h2p = a2p === 0 && b2 === 0 ? 0 : ((Math.atan2(b2, a2p) * deg) + 360) % 360;

    const dLp = L2 - L1;
    const dCp = C2p - C1p;
    let dhp = 0;
    if (C1p * C2p !== 0) {
      if (Math.abs(h2p - h1p) <= 180) dhp = h2p - h1p;
      else if (h2p - h1p > 180) dhp = h2p - h1p - 360;
      else dhp = h2p - h1p + 360;
    }
    const dHp = 2 * Math.sqrt(C1p * C2p) * Math.sin((dhp / 2) * rad);

    const Lbp = (L1 + L2) / 2;
    const Cbp = (C1p + C2p) / 2;
    let hbp;
    if (C1p * C2p === 0) hbp = h1p + h2p;
    else if (Math.abs(h1p - h2p) <= 180) hbp = (h1p + h2p) / 2;
    else if (h1p + h2p < 360) hbp = (h1p + h2p + 360) / 2;
    else hbp = (h1p + h2p - 360) / 2;

    const T = 1 - 0.17 * Math.cos((hbp - 30) * rad) + 0.24 * Math.cos(2 * hbp * rad)
      + 0.32 * Math.cos((3 * hbp + 6) * rad) - 0.20 * Math.cos((4 * hbp - 63) * rad);
    const dTheta = 30 * Math.exp(-Math.pow((hbp - 275) / 25, 2));
    const Rc = 2 * Math.sqrt(Math.pow(Cbp, 7) / (Math.pow(Cbp, 7) + Math.pow(25, 7)));
    const Sl = 1 + (0.015 * Math.pow(Lbp - 50, 2)) / Math.sqrt(20 + Math.pow(Lbp - 50, 2));
    const Sc = 1 + 0.045 * Cbp;
    const Sh = 1 + 0.015 * Cbp * T;
    const Rt = -Math.sin(2 * dTheta * rad) * Rc;

    return Math.sqrt(
      Math.pow(dLp / Sl, 2) + Math.pow(dCp / Sc, 2) + Math.pow(dHp / Sh, 2)
      + Rt * (dCp / Sc) * (dHp / Sh)
    );
  }

  /** CIE76（Lab 欧氏距离） */
  function ciede76(L1, a1, b1, L2, a2, b2) {
    return Math.sqrt((L1 - L2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2);
  }

  /** 加权 RGB（红均法则，对肤色/暖色更稳） */
  function rgbDist(r1, g1, b1, r2, g2, b2) {
    const rmean = (r1 + r2) / 2;
    const dr = r1 - r2, dg = g1 - g2, db = b1 - b2;
    return Math.sqrt((2 + rmean / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rmean) / 256) * db * db);
  }

  const ALGOS = {
    ciede2000: { name: 'CIEDE2000（最接近人眼）', lab: true, fn: ciede2000 },
    ciede76: { name: 'CIE76（Lab 欧氏）', lab: true, fn: ciede76 },
    rgb: { name: '加权 RGB（偏暖色稳）', lab: false, fn: rgbDist },
  };

  // ============================================================ 网格量化
  /**
   * Sobel 梯度图（0-255），用于「边缘保主色」降采样与抠底时的边缘保护。
   * 思路来自 ya-chang/bead-pattern-generator (MIT)。
   */
  function sobelGradient(px, w, h) {
    const lum = new Float32Array(w * h);
    for (let i = 0, p = 0; i < px.length; i += 4, p++) {
      lum[p] = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    }
    const g = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const i = y * w + x;
        const tl = lum[i - w - 1], tc = lum[i - w], tr = lum[i - w + 1];
        const ml = lum[i - 1], mr = lum[i + 1];
        const bl = lum[i + w - 1], bc = lum[i + w], br = lum[i + w + 1];
        const gx = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
        const gy = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
        const v = Math.sqrt(gx * gx + gy * gy) / 4;
        g[i] = v > 255 ? 255 : v;
      }
    }
    return g;
  }

  /**
   * 把一张已缩放到 (gw*cs × gh*cs) 的 RGBA 像素数据压成 gw×gh 格。
   * mode: 'dominant' 主导色（色块分明，适合卡通/Logo）
   *       'mean'     平均色（过渡柔和，适合照片）
   *       'median'   中位色（抗噪点）
   *       'smart'    智能：格子内边缘强就用主导色，否则用平均色（默认推荐）
   * alphaMin: 低于该透明度的像素视为空
   * grad: sobelGradient() 的结果，mode='smart' 时需要
   * 返回 { cells: [{r,g,b,a}] 长度 gw*gh, a=0 表示空格 }
   */
  function quantize(px, gw, gh, cs, mode, alphaMin, grad) {
    const cells = new Array(gw * gh);
    const am = alphaMin == null ? 96 : alphaMin;
    const W = gw * cs;
    for (let gy = 0; gy < gh; gy++) {
      for (let gx = 0; gx < gw; gx++) {
        const acc = [];
        let opaque = 0, total = 0;
        let sr = 0, sg = 0, sb = 0, gs = 0;
        for (let y = 0; y < cs; y++) {
          const row = (gy * cs + y) * W;
          for (let x = 0; x < cs; x++) {
            const i = (row + gx * cs + x) * 4;
            const a = px[i + 3];
            total++;
            if (a < am) continue;
            opaque++;
            sr += px[i]; sg += px[i + 1]; sb += px[i + 2];
            if (grad) gs += grad[row + gx * cs + x];
            acc.push([px[i], px[i + 1], px[i + 2]]);
          }
        }
        const idx = gy * gw + gx;
        if (!opaque || opaque / total < 0.5) { cells[idx] = { r: 0, g: 0, b: 0, a: 0 }; continue; }

        const dominant = () => {
          const bucket = new Map();
          for (const c of acc) {
            const k = ((c[0] >> 4) << 8) | ((c[1] >> 4) << 4) | (c[2] >> 4);
            let e = bucket.get(k);
            if (!e) { e = { n: 0, r: 0, g: 0, b: 0 }; bucket.set(k, e); }
            e.n++; e.r += c[0]; e.g += c[1]; e.b += c[2];
          }
          let best = null;
          for (const e of bucket.values()) if (!best || e.n > best.n) best = e;
          return { r: best.r / best.n, g: best.g / best.n, b: best.b / best.n, a: 255 };
        };

        if (mode === 'mean') {
          cells[idx] = { r: sr / opaque, g: sg / opaque, b: sb / opaque, a: 255 };
        } else if (mode === 'median') {
          const rs = acc.map((c) => c[0]).sort((p, q) => p - q);
          const gs2 = acc.map((c) => c[1]).sort((p, q) => p - q);
          const bs = acc.map((c) => c[2]).sort((p, q) => p - q);
          const m = opaque >> 1;
          cells[idx] = { r: rs[m], g: gs2[m], b: bs[m], a: 255 };
        } else if (mode === 'smart') {
          // 边缘强的格子取主导色（保住轮廓），平坦的格子取平均色（保住渐变）
          cells[idx] = (grad && gs / opaque > 26) ? dominant()
            : { r: sr / opaque, g: sg / opaque, b: sb / opaque, a: 255 };
        } else {
          cells[idx] = dominant();
        }
      }
    }
    return cells;
  }

  // ============================================================ 色板匹配
  /**
   * 预计算色板的匹配用色彩表示。
   * palette: [{c,n,h,L,a,b,s,x}]，返回带 rgb 字段的副本。
   */
  function preparePalette(palette) {
    return palette.map((p, i) => {
      const rgb = hexToRgb(p.h);
      return Object.assign({}, p, { _i: i, _r: rgb[0], _g: rgb[1], _b: rgb[2] });
    });
  }

  /** 在色板里找最接近的色。返回 {i, d} */
  function nearest(r, g, b, pal, algo) {
    const A = ALGOS[algo] || ALGOS.ciede2000;
    let lab = null;
    if (A.lab) lab = rgbToLab(r, g, b);
    let bi = -1, bd = Infinity;
    for (let i = 0; i < pal.length; i++) {
      const p = pal[i];
      const d = A.lab ? A.fn(lab[0], lab[1], lab[2], p.L, p.a, p.b)
        : A.fn(r, g, b, p._r, p._g, p._b);
      if (d < bd) { bd = d; bi = i; }
    }
    return { i: bi, d: bd };
  }

  /**
   * 把 gw×gh 的格子匹配到色板。
   * opts: { algo, dither: 'none'|'floyd'|'bayer', ditherStrength(0-1), alphaMin }
   * 返回 { idx: Int16Array(gw*gh)  -1=空格, delta: Float32Array 每格色差 }
   */
  function match(cells, gw, gh, palette, opts) {
    const o = Object.assign({ algo: 'ciede2000', dither: 'none', ditherStrength: 0.6 }, opts);
    const pal = preparePalette(palette);
    const idx = new Int16Array(gw * gh).fill(-1);
    const delta = new Float32Array(gw * gh);

    // 缓存：相同 RGB 直接复用结果（无抖动时极快）
    const cache = new Map();
    const A = ALGOS[o.algo] || ALGOS.ciede2000;

    function pick(r, g, b) {
      const key = o.dither === 'none'
        ? ((r & 255) << 16 | (g & 255) << 8 | (b & 255))
        : -1;
      if (key >= 0 && cache.has(key)) return cache.get(key);
      let lab = null;
      if (A.lab) lab = rgbToLab(r, g, b);
      let bi = -1, bd = Infinity;
      for (let i = 0; i < pal.length; i++) {
        const p = pal[i];
        const d = A.lab ? A.fn(lab[0], lab[1], lab[2], p.L, p.a, p.b)
          : A.fn(r, g, b, p._r, p._g, p._b);
        if (d < bd) { bd = d; bi = i; }
      }
      const res = { i: bi, d: bd };
      if (key >= 0) cache.set(key, res);
      return res;
    }

    if (o.dither === 'none') {
      for (let i = 0; i < cells.length; i++) {
        const c = cells[i];
        if (!c || !c.a) continue;
        const res = pick(Math.round(c.r), Math.round(c.g), Math.round(c.b));
        idx[i] = res.i; delta[i] = res.d;
      }
      return { idx, delta };
    }

    // 抖动需要一份可写的浮点缓冲
    const buf = new Float32Array(gw * gh * 3);
    for (let i = 0; i < cells.length; i++) {
      const c = cells[i];
      if (!c || !c.a) continue;
      buf[i * 3] = c.r; buf[i * 3 + 1] = c.g; buf[i * 3 + 2] = c.b;
    }
    const s = o.ditherStrength;

    if (o.dither === 'floyd') {
      for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
          const i = y * gw + x;
          if (idx[i] === -1 && !(cells[i] && cells[i].a)) continue;
          const r = Math.max(0, Math.min(255, buf[i * 3]));
          const g = Math.max(0, Math.min(255, buf[i * 3 + 1]));
          const b = Math.max(0, Math.min(255, buf[i * 3 + 2]));
          const res = pick(r, g, b);
          idx[i] = res.i; delta[i] = res.d;
          const p = pal[res.i];
          const er = (r - p._r) * s, eg = (g - p._g) * s, eb = (b - p._b) * s;
          const put = (nx, ny, w) => {
            if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) return;
            const j = ny * gw + nx;
            if (!(cells[j] && cells[j].a)) return;
            buf[j * 3] += er * w; buf[j * 3 + 1] += eg * w; buf[j * 3 + 2] += eb * w;
          };
          put(x + 1, y, 7 / 16); put(x - 1, y + 1, 3 / 16);
          put(x, y + 1, 5 / 16); put(x + 1, y + 1, 1 / 16);
        }
      }
    } else { // bayer 4×4 有序抖动
      const M = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
      const amp = 32 * s;
      for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
          const i = y * gw + x;
          const c = cells[i];
          if (!c || !c.a) continue;
          const t = (M[(y & 3) * 4 + (x & 3)] / 16 - 0.5) * amp;
          const res = pick(
            Math.max(0, Math.min(255, c.r + t)),
            Math.max(0, Math.min(255, c.g + t)),
            Math.max(0, Math.min(255, c.b + t)));
          idx[i] = res.i; delta[i] = res.d;
        }
      }
    }
    return { idx, delta };
  }

  // ============================================================ 后期处理
  /** 统计每色用量。返回 Map(paletteIndex -> count) */
  function countColors(idx) {
    const m = new Map();
    for (let i = 0; i < idx.length; i++) {
      const v = idx[i];
      if (v < 0) continue;
      m.set(v, (m.get(v) || 0) + 1);
    }
    return m;
  }

  /**
   * 限色：把用量最少的颜色并入「已保留颜色中最接近」的一色。
   * 返回新的 idx（原地修改并返回）。
   */
  function limitColors(idx, palette, maxColors, algo) {
    const A = ALGOS[algo] || ALGOS.ciede2000;
    let counts = countColors(idx);
    if (counts.size <= maxColors) return idx;

    // 迭代：每次合并掉「用量最少」的那个
    while (counts.size > maxColors) {
      let victim = -1, vc = Infinity;
      for (const [k, v] of counts) if (v < vc) { vc = v; victim = k; }
      const vp = palette[victim];
      let target = -1, td = Infinity;
      for (const k of counts.keys()) {
        if (k === victim) continue;
        const p = palette[k];
        const d = A.lab ? A.fn(vp.L, vp.a, vp.b, p.L, p.a, p.b)
          : A.fn(...hexToRgb(vp.h), ...hexToRgb(p.h));
        if (d < td) { td = d; target = k; }
      }
      if (target < 0) break;
      for (let i = 0; i < idx.length; i++) if (idx[i] === victim) idx[i] = target;
      counts.delete(victim);
      counts.set(target, counts.get(target) + vc);
    }
    return idx;
  }

  /**
   * 去杂色：把小于 minSize 的连通色块并入周围出现最多的相邻色。
   * 连通按 4 邻域。
   */
  function despeckle(idx, gw, gh, minSize) {
    if (minSize <= 1) return idx;
    const out = Int16Array.from(idx);
    const seen = new Uint8Array(gw * gh);
    const stack = [];
    for (let s = 0; s < idx.length; s++) {
      if (seen[s] || idx[s] < 0) continue;
      const color = idx[s];
      const comp = [];
      const border = new Map();
      stack.push(s); seen[s] = 1;
      while (stack.length) {
        const i = stack.pop();
        comp.push(i);
        const x = i % gw, y = (i / gw) | 0;
        const nb = [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]];
        for (const [nx, ny] of nb) {
          if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
          const j = ny * gw + nx;
          if (idx[j] === color) {
            if (!seen[j]) { seen[j] = 1; stack.push(j); }
          } else if (idx[j] >= 0) {
            border.set(idx[j], (border.get(idx[j]) || 0) + 1);
          }
        }
      }
      if (comp.length >= minSize || !border.size) continue;
      let best = -1, bc = -1;
      for (const [k, v] of border) if (v > bc) { bc = v; best = k; }
      for (const i of comp) out[i] = best;
    }
    return out;
  }

  /** 全局替换：把 from 色全部换成 to 色 */
  function replaceColor(idx, from, to) {
    for (let i = 0; i < idx.length; i++) if (idx[i] === from) idx[i] = to;
    return idx;
  }

  /**
   * K-Means 限色：在 Lab 空间对「已用到的颜色」做加权聚类，
   * 再把每个簇心吸附回色板里最接近的真实色号。
   * 比贪心「先并用量最少的」更全局最优 —— 贪心会连锁反应把颜色越并越偏。
   * 思路来自 ya-chang/bead-pattern-generator (MIT)。
   */
  function mergeKMeans(idx, palette, k) {
    const counts = countColors(idx);
    if (counts.size <= k) return idx;
    const used = Array.from(counts.entries()).map(([i, n]) => ({ i, n, L: palette[i].L, a: palette[i].a, b: palette[i].b, c: 0 }));
    const K = Math.max(1, k);

    // 用「按用量排序后等距取样」做初始中心，比随机稳定
    const sorted = used.slice().sort((p, q) => q.n - p.n);
    const cents = [];
    for (let j = 0; j < K; j++) {
      const p = sorted[Math.min(sorted.length - 1, Math.floor((j + 0.5) * sorted.length / K))];
      cents.push({ L: p.L, a: p.a, b: p.b });
    }

    for (let iter = 0; iter < 24; iter++) {
      for (const p of used) {
        let bi = 0, bd = Infinity;
        for (let j = 0; j < K; j++) {
          const c = cents[j];
          const d = (p.L - c.L) ** 2 + (p.a - c.a) ** 2 + (p.b - c.b) ** 2;
          if (d < bd) { bd = d; bi = j; }
        }
        p.c = bi;
      }
      const s = Array.from({ length: K }, () => ({ L: 0, a: 0, b: 0, n: 0 }));
      for (const p of used) { const t = s[p.c]; t.L += p.L * p.n; t.a += p.a * p.n; t.b += p.b * p.n; t.n += p.n; }
      let moved = false;
      for (let j = 0; j < K; j++) {
        if (!s[j].n) {           // 空簇：拿用量最大的点顶上
          const p = sorted[j % sorted.length];
          cents[j] = { L: p.L, a: p.a, b: p.b }; moved = true; continue;
        }
        const nc = { L: s[j].L / s[j].n, a: s[j].a / s[j].n, b: s[j].b / s[j].n };
        if (Math.abs(nc.L - cents[j].L) + Math.abs(nc.a - cents[j].a) + Math.abs(nc.b - cents[j].b) > 0.01) moved = true;
        cents[j] = nc;
      }
      if (!moved && iter > 0) break;
    }

    // 簇心 → 色板里最接近的真实色号；按簇用量从大到小吸附且不重复，
    // 避免多个簇心塌到同一色号、实际色数无故低于上限（调大上限却不见增色）
    const clusterWeight = new Array(K).fill(0);
    for (const p of used) clusterWeight[p.c] += p.n;
    const clusterOrder = cents.map((_, j) => j)
      .sort((a, b) => clusterWeight[b] - clusterWeight[a]);
    const taken = new Set();
    const clusterColor = new Array(K).fill(-1);
    for (const j of clusterOrder) {
      if (!clusterWeight[j]) continue;
      const c = cents[j];
      let bi = -1, bd = Infinity;
      for (let i = 0; i < palette.length; i++) {
        if (taken.has(i)) continue;
        const q = palette[i];
        const d = (c.L - q.L) ** 2 + (c.a - q.a) ** 2 + (c.b - q.b) ** 2;
        if (d < bd) { bd = d; bi = i; }
      }
      if (bi >= 0) { clusterColor[j] = bi; taken.add(bi); }
    }
    const map = new Map();
    for (const p of used) {
      if (clusterColor[p.c] >= 0) map.set(p.i, clusterColor[p.c]);
    }
    for (let i = 0; i < idx.length; i++) {
      const v = idx[i];
      if (v < 0) continue;
      const t = map.get(v);
      if (t !== undefined) idx[i] = t;
    }
    return idx;
  }

  /**
   * 去杂点：某格与四邻域全都不同时，并入「邻居里出现最多、且色差最小」的那一色。
   * 与 despeckle（按连通面积）互补 —— 这个抓的是单像素噪点，不管它连成多大块。
   * 思路来自 ya-chang/bead-pattern-generator (MIT)。
   */
  function removeStray(idx, gw, gh, palette, algo) {
    const A = ALGOS[algo] || ALGOS.ciede2000;
    const out = Int16Array.from(idx);
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const i = y * gw + x, v = idx[i];
        if (v < 0) continue;
        const nb = [];
        if (x > 0 && idx[i - 1] >= 0) nb.push(idx[i - 1]);
        if (x < gw - 1 && idx[i + 1] >= 0) nb.push(idx[i + 1]);
        if (y > 0 && idx[i - gw] >= 0) nb.push(idx[i - gw]);
        if (y < gh - 1 && idx[i + gw] >= 0) nb.push(idx[i + gw]);
        if (nb.length < 2) continue;
        if (nb.includes(v)) continue;               // 有同色邻居就不算杂点
        const freq = new Map();
        for (const n of nb) freq.set(n, (freq.get(n) || 0) + 1);
        let best = -1, bd = Infinity;
        const pv = palette[v];
        for (const n of freq.keys()) {
          const p = palette[n];
          const d = A.lab ? A.fn(pv.L, pv.a, pv.b, p.L, p.a, p.b)
            : A.fn(...hexToRgb(pv.h), ...hexToRgb(p.h));
          if (d < bd) { bd = d; best = n; }
        }
        if (best >= 0) out[i] = best;
      }
    }
    return out;
  }

  /**
   * Sobel 边缘保护的洪水填充抠底。
   * 与朴素泛洪的区别：
   *   1) 背景参考色取边框 8 个采样点的平均，而不是每个种子各算一份；
   *   2) 用 RGB 欧氏距离判定，而不是 L1；
   *   3) 梯度超过 gradMax 的像素不继续向外扩散 —— 这是防止渗进主体的关键。
   * 返回 { data: 新的 RGBA, removed: 抠掉的像素数, bg: [r,g,b] }
   * 思路来自 ya-chang/bead-pattern-generator (MIT)。
   */
  function removeBackground(px, w, h, tol, gradMax) {
    const pts = [[1, 1], [w - 2, 1], [1, h - 2], [w - 2, h - 2],
      [w >> 1, 1], [w >> 1, h - 2], [1, h >> 1], [w - 2, h >> 1]];
    let br = 0, bg = 0, bb = 0;
    for (const [x, y] of pts) {
      const i = (y * w + x) * 4;
      br += px[i]; bg += px[i + 1]; bb += px[i + 2];
    }
    br /= pts.length; bg /= pts.length; bb /= pts.length;

    const t2 = tol * tol;
    const grad = sobelGradient(px, w, h);
    const seen = new Uint8Array(w * h);
    const q = new Int32Array(w * h);
    let head = 0, tail = 0;
    const push = (x, y) => {
      const i = y * w + x;
      if (seen[i]) return;
      const j = i * 4;
      const dr = px[j] - br, dg = px[j + 1] - bg, db = px[j + 2] - bb;
      if (dr * dr + dg * dg + db * db > t2) return;
      seen[i] = 1; q[tail++] = i;
    };
    for (let x = 0; x < w; x++) { push(x, 0); push(x, h - 1); }
    for (let y = 0; y < h; y++) { push(0, y); push(w - 1, y); }
    const edge = gradMax == null ? 110 : gradMax;
    while (head < tail) {
      const i = q[head++];
      const x = i % w, y = (i / w) | 0;
      if (grad[i] > edge) continue;      // 强边缘处停止扩散
      if (x > 0) push(x - 1, y);
      if (x < w - 1) push(x + 1, y);
      if (y > 0) push(x, y - 1);
      if (y < h - 1) push(x, y + 1);
    }
    const out = new Uint8ClampedArray(px);
    let removed = 0;
    for (let i = 0, j = 0; i < w * h; i++, j += 4) {
      if (seen[i]) { out[j + 3] = 0; removed++; }
    }
    return { data: out, removed, bg: [Math.round(br), Math.round(bg), Math.round(bb)] };
  }

  /** Bresenham 直线上的所有格子 —— 快速拖动时补上中间跳过的格子，避免断点 */
  function lineCells(x0, y0, x1, y1) {
    const out = [];
    let dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    let err = dx + dy;
    for (;;) {
      out.push([x0, y0]);
      if (x0 === x1 && y0 === y1) break;
      const e2 = 2 * err;
      if (e2 >= dy) { err += dy; x0 += sx; }
      if (e2 <= dx) { err += dx; y0 += sy; }
    }
    return out;
  }

  /** 洪水填充（编辑用）。返回被改动的格子数 */
  function floodFill(idx, gw, gh, start, to) {
    const from = idx[start];
    if (from === to) return 0;
    const stack = [start];
    const seen = new Uint8Array(gw * gh);
    seen[start] = 1;
    let n = 0;
    while (stack.length) {
      const i = stack.pop();
      idx[i] = to; n++;
      const x = i % gw, y = (i / gw) | 0;
      for (const [nx, ny] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
        if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
        const j = ny * gw + nx;
        if (!seen[j] && idx[j] === from) { seen[j] = 1; stack.push(j); }
      }
    }
    return n;
  }

  // ============================================================ 外部工程互操作
  /**
   * 解析 Bead Grid Studio 工程 JSON（version 1）。
   * 文件格式来自 BeadGridStudio 的 grid.ts：{version,name,size,cells,updatedAt}，
   * cells 是 size×size 的 "#rrggbb" 或 null 二维数组。这里只复用它的公开数据契约，
   * 校验按本项目需要放宽 —— 不限于 16/24/32，任意 1–300 的方形板都能导入。
   * 返回 { version, name, size, updatedAt, cells }，cells 是一维数组。
   */
  function parseBeadGridProject(input) {
    let data = input;
    if (typeof input === 'string') {
      try { data = JSON.parse(input); } catch (e) { throw new Error('JSON 解析失败'); }
    }
    if (!data || typeof data !== 'object') throw new Error('不是有效的 Bead Grid Studio 工程');
    const { version, name, size, cells, updatedAt } = data;
    if (version !== 1) throw new Error('不支持的工程版本（需要 version: 1）');
    if (typeof name !== 'string') throw new Error('缺少工程名称');
    if (typeof updatedAt !== 'string' || Number.isNaN(Date.parse(updatedAt))) throw new Error('更新时间无效');
    if (!Number.isInteger(size) || size < 1 || size > 300) throw new Error('画布尺寸无效（1–300）');
    if (!Array.isArray(cells) || cells.length !== size) throw new Error('cells 行数与 size 不符');
    const HEX = /^#[0-9a-f]{6}$/i;
    const grid = new Array(size * size);
    for (let y = 0; y < size; y++) {
      const row = cells[y];
      if (!Array.isArray(row) || row.length !== size) throw new Error('第 ' + (y + 1) + ' 行列数与 size 不符');
      for (let x = 0; x < size; x++) {
        const c = row[x];
        if (c === null) { grid[y * size + x] = null; continue; }
        if (typeof c !== 'string' || !HEX.test(c)) {
          throw new Error('第 ' + (y + 1) + ' 行第 ' + (x + 1) + ' 列颜色无效');
        }
        grid[y * size + x] = c.toUpperCase();
      }
    }
    return { version: 1, name: name.trim() || 'Untitled pattern', size, updatedAt, cells: grid };
  }

  /**
   * 把 Bead Grid Studio 的十六进制格子映射到当前色板。
   * 返回 { idx: Int16Array(-1=空), colors: 源色数, map: Map(hex -> 色板索引) }
   */
  function mapBeadGridToPalette(cells, palette, algo) {
    const pal = preparePalette(palette);
    const idx = new Int16Array(cells.length).fill(-1);
    const cache = new Map();
    const colors = new Set();
    for (let i = 0; i < cells.length; i++) {
      const hex = cells[i];
      if (!hex) continue;
      const key = hex.toUpperCase();
      colors.add(key);
      let v = cache.get(key);
      if (v === undefined) {
        const rgb = hexToRgb(key);
        v = nearest(rgb[0], rgb[1], rgb[2], pal, algo).i;
        cache.set(key, v);
      }
      idx[i] = v;
    }
    return { idx, colors: colors.size, map: cache };
  }

  /**
   * 键盘光标移动。参考 BeadGridStudio 的 gridNavigationTarget，
   * 但这里按矩形板处理，并补上 PageUp/PageDown 的十格跳。
   */
  function navTarget(pos, key, cols, rows) {
    if (!pos || cols < 1 || rows < 1) return null;
    const x = Math.max(0, Math.min(cols - 1, pos.x | 0));
    const y = Math.max(0, Math.min(rows - 1, pos.y | 0));
    switch (key) {
      case 'ArrowUp': return { x, y: Math.max(0, y - 1) };
      case 'ArrowDown': return { x, y: Math.min(rows - 1, y + 1) };
      case 'ArrowLeft': return { x: Math.max(0, x - 1), y };
      case 'ArrowRight': return { x: Math.min(cols - 1, x + 1), y };
      case 'PageUp': return { x, y: Math.max(0, y - 10) };
      case 'PageDown': return { x, y: Math.min(rows - 1, y + 10) };
      case 'Home': return { x: 0, y };
      case 'End': return { x: cols - 1, y };
      default: return null;
    }
  }

  // ============================================================ 物理属性
  /**
   * 豆子规格。重量按「圆柱环体积 × 密度」算，比网上流传的经验值可靠：
   *   2.6mm: 外径2.6 / 孔1.2 / 高2.6 -> 10.9mm³ × 0.93g/cm³ ≈ 0.0101g  (吻合市面 10g/1000粒)
   *   5mm  : 外径5.0 / 孔2.5 / 高5.0 -> 73.6mm³ × 0.93g/cm³ ≈ 0.0685g  (吻合 500g≈8000粒)
   *   10mm : 外径10  / 孔5.0 / 高10  -> 589mm³  × 0.93g/cm³ ≈ 0.548g
   * 融合豆(EVA+PE 共混)密度取 0.93 g/cm³；纯 LDPE 约 0.92。
   */
  const BEAD_SPECS = {
    '2.6': {
      mm: 2.6, hole: 1.2, height: 2.6, density: 0.93,
      name: '2.6mm 迷你豆',
      pitch: 2.6,            // 钉距（50 钉板 2.6mm；52 钉板 2.7mm）
      pitchAlt: 2.7,
      boards: [
        { id: '25', name: '25×25 小方板（7.5cm）', cols: 25, rows: 25, pitch: 2.6 },
        { id: '50', name: '50×50 大方板（14cm）', cols: 50, rows: 50, pitch: 2.6 },
        { id: '52', name: '52×52 加宽板（14cm，钉距2.7）', cols: 52, rows: 52, pitch: 2.7 },
      ],
      ratePerMin: 25,        // 熟手摆放速度估计（颗/分钟）
      iron: { temp: '120–150℃（中温档）', time: '每处 3–5 秒，单面即可', note: '小豆受热快，建议单面熨烫；冷却期务必压重物防翘' },
      packCount: 1000, packGram: 10, packPrice: 0.74,
    },
    '5': {
      mm: 5.0, hole: 2.5, height: 5.0, density: 0.93,
      name: '5mm 标准豆',
      pitch: 5.0,
      pitchAlt: 5.0,
      boards: [
        { id: '29', name: '29×29 标准方板（约14.5cm）', cols: 29, rows: 29, pitch: 5.0 },
      ],
      ratePerMin: 60,
      iron: { temp: '120–150℃（中温档）', time: '每处垂直按压 5–7 秒', note: '大图分区块熨烫；边角多走两圈' },
      packCount: 1000, packGram: 68, packPrice: 1.5,
    },
    '10': {
      mm: 10.0, hole: 5.0, height: 10.0, density: 0.93,
      name: '10mm 大豆（幼儿向）',
      pitch: 10.0,
      pitchAlt: 10.0,
      boards: [
        { id: '14', name: '14×14 大豆板', cols: 14, rows: 14, pitch: 10.0 },
      ],
      ratePerMin: 90,
      iron: { temp: '110–140℃', time: '每处 8–12 秒', note: '大豆熔接慢，需更长按压时间' },
      packCount: 200, packGram: 110, packPrice: 3.0,
    },
  };

  /** 单颗重量（克）= π/4·(D²−d²)·h × 密度 */
  function beadWeight(spec) {
    const volMm3 = Math.PI / 4 * (spec.mm ** 2 - spec.hole ** 2) * spec.height;
    return volMm3 / 1000 * spec.density;
  }

  /**
   * 材质与熨烫参数。
   * 熔点区间来自材料学常识：EVA 70–110℃；EVA+PE 融合豆 130–170℃；LDPE 120–160℃。
   */
  const MATERIALS = {
    eva: { name: 'EVA 普通豆', melt: '70–110℃', temp: '100–130℃', note: '熔点低，容易烫糊，建议低温多次' },
    blend: { name: '融合豆（EVA+PE）', melt: '130–170℃', temp: '120–150℃', note: '国内主流，韧性好、成品挺括' },
    ldpe: { name: 'LDPE 聚乙烯', melt: '120–160℃', temp: '130–150℃', note: '国际品牌常见，硬度高' },
  };

  /**
   * 汇总一张图纸的物理属性。
   * p: { cols, rows, beadKey, boardId, shrinkPct, counts:Map, ratePerMin, materialKey }
   */
  function physical(p) {
    const spec = BEAD_SPECS[p.beadKey] || BEAD_SPECS['2.6'];
    const board = spec.boards.find((b) => b.id === p.boardId) || spec.boards[0];
    const pitch = p.customPitch || board.pitch || spec.pitch;
    const shrink = Math.max(0, Math.min(20, p.shrinkPct || 0)) / 100;

    let beads = 0;
    for (const v of p.counts.values()) beads += v;

    const rawW = p.cols * pitch, rawH = p.rows * pitch;
    const w = rawW * (1 - shrink), h = rawH * (1 - shrink);
    const unitG = beadWeight(spec);
    const grams = beads * unitG;
    const rate = p.ratePerMin || spec.ratePerMin;
    const minutes = beads / rate;

    const bx = Math.ceil(p.cols / board.cols), by = Math.ceil(p.rows / board.rows);
    const mat = MATERIALS[p.materialKey] || MATERIALS.blend;

    return {
      spec, board, pitch, shrinkPct: p.shrinkPct || 0,
      cols: p.cols, rows: p.rows, beads, colors: p.counts.size,
      rawWmm: rawW, rawHmm: rawH,
      widthMm: w, heightMm: h,
      widthCm: w / 10, heightCm: h / 10,
      unitGram: unitG, grams,
      packs: Math.ceil(beads / spec.packCount),
      minutes, hours: minutes / 60,
      boardsX: bx, boardsY: by, boardsTotal: bx * by,
      boardName: board.name,
      material: mat,
      iron: spec.iron,
      density: spec.density,
    };
  }

  // ============================================================ 传统算法流水线（主线程与 Worker 共用）
  /**
   * 亮度/对比度/饱和度 + 背景去除。纯数据版：输入 RGBA，返回新 RGBA。
   * opts: { adjB, adjC, adjS, bgMode:'auto'|'alpha'|'white'|'none', bgTol }
   */
  function processPixelsData(src, w, h, opts) {
    const o = opts || {};
    const d = new Uint8ClampedArray(src);
    const br = +o.adjB || 0, ct = +o.adjC || 0, sa = +o.adjS || 0;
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
    const tol = +o.bgTol || 0;
    if (o.bgMode === 'white') {
      for (let i = 0; i < d.length; i += 4) {
        if (d[i + 3] < 8) continue;
        if (d[i] > 255 - tol && d[i + 1] > 255 - tol && d[i + 2] > 255 - tol) d[i + 3] = 0;
      }
      return d;
    }
    if (o.bgMode === 'auto' && tol > 0) {
      // Sobel 边缘保护的洪水填充，见 removeBackground
      return removeBackground(d, w, h, tol, 110).data;
    }
    return d;
  }

  /** 传统 ΔE：最终选豆 vs 每格取样色，CIEDE2000（限色/去杂后重算，与 AI 口径可比） */
  function deltaForCells(cells, idx, palette) {
    const delta = new Float32Array(idx.length);
    for (let i = 0; i < idx.length; i++) {
      const v = idx[i], c = cells[i];
      if (v < 0 || !c || !c.a || !palette[v]) continue;
      const lab = rgbToLab(Math.round(c.r), Math.round(c.g), Math.round(c.b));
      const pp = palette[v];
      delta[i] = ciede2000(lab[0], lab[1], lab[2], pp.L, pp.a, pp.b);
    }
    return delta;
  }

  /**
   * 传统算法全流水线：已缩放的 RGBA（cols*cs × rows*cs）→ 图纸。
   * opts: { pickMode, algo, dither, ditherStrength, mergeMode, maxColors,
   *         despeckle, stray, adjB, adjC, adjS, bgMode, bgTol }
   * 返回 { idx, cells, delta }
   */
  function computeTradFromPixels(px, w, h, cols, rows, cs, palette, opts) {
    const o = opts || {};
    const data = processPixelsData(px, w, h, o);
    const grad = o.pickMode === 'smart' ? sobelGradient(data, w, h) : null;
    const cells = quantize(data, cols, rows, cs, o.pickMode || 'smart', 96, grad);
    const m = match(cells, cols, rows, palette, {
      algo: o.algo, dither: o.dither, ditherStrength: o.ditherStrength,
    });
    let idx = m.idx;
    const ds = +o.despeckle || 0;
    if (ds > 1) idx = despeckle(idx, cols, rows, ds);
    if (o.stray) idx = removeStray(idx, cols, rows, palette, o.algo);
    // 限色放最后：以前先限色再去杂，去杂会把色数压到上限以下，
    // 看起来像「上限调大也不增色」。现在实际色数 = min(上限, 自然色数)，0=不限。
    const maxC = +o.maxColors || 0;
    if (maxC > 0) {
      idx = o.mergeMode === 'kmeans'
        ? mergeKMeans(idx, palette, maxC)
        : limitColors(idx, palette, maxC, o.algo);
    }
    return { idx, cells, delta: deltaForCells(cells, idx, palette) };
  }

  // ============================================================ 导出
  const API = {
    ALGOS, BEAD_SPECS, MATERIALS,
    rgbToLab, hexToRgb, rgbToHex, luminance,
    ciede2000, ciede76, rgbDist,
    sobelGradient, quantize, preparePalette, nearest, match,
    countColors, limitColors, mergeKMeans, despeckle, removeStray,
    removeBackground, lineCells,
    processPixelsData, deltaForCells, computeTradFromPixels,
    replaceColor, floodFill,
    parseBeadGridProject, mapBeadGridToPalette, navTarget,
    beadWeight, physical,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  else root.PindouCore = API;
})(typeof window !== 'undefined' ? window : globalThis);
