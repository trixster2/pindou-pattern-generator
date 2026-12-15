/* 渲染与导出：图纸视图 / 实物预览 / PNG / CSV / JSON。
 * 所有绘制函数只依赖传入的 state，不读全局，方便导出时离屏渲染。
 */
(function (root) {
  'use strict';
  const C = root.PindouCore;

  const EMPTY_A = '#f2f2f2', EMPTY_B = '#e2e2e2';   // 空格棋盘格
  const GRID_THIN = 'rgba(0,0,0,.13)';
  const GRID_5 = 'rgba(0,0,0,.30)';
  const GRID_10 = 'rgba(0,0,0,.55)';
  const BOARD_LINE = '#e5484d';

  function fontFor(cell) {
    const px = Math.max(7, Math.min(15, Math.floor(cell * 0.36)));
    return px + 'px "Segoe UI","PingFang SC","Microsoft YaHei",sans-serif';
  }

  /** 色号文字颜色：按底色亮度自动取黑/白 */
  function inkFor(p) {
    return C.luminance(p._r, p._g, p._b) > 0.36 ? '#111' : '#fff';
  }

  /** 画空格棋盘格（避免与白色豆混淆） */
  function drawEmpty(ctx, x, y, s) {
    const h = s / 2;
    ctx.fillStyle = EMPTY_A; ctx.fillRect(x, y, s, s);
    ctx.fillStyle = EMPTY_B;
    ctx.fillRect(x, y, h, h); ctx.fillRect(x + h, y + h, h, h);
  }

  /** 图纸视图尺寸（不绘制）：调用方先定 canvas 尺寸再只画一遍，避免量尺寸时整图空画一次 */
  function patternGeo(st, opt) {
    const o = Object.assign({ cell: 20, showCoords: true, margin: 0 }, opt);
    const m = o.showCoords ? Math.max(22, Math.min(40, o.cell * 1.6)) : o.margin;
    return { w: st.cols * o.cell + m * 2, h: st.rows * o.cell + m * 2, ox: m, oy: m, cell: o.cell };
  }
  /** 实物预览尺寸（不绘制） */
  function previewGeo(st, opt) {
    const o = Object.assign({ cell: 20, margin: 0 }, opt);
    return { w: st.cols * o.cell + o.margin * 2, h: st.rows * o.cell + o.margin * 2, cell: o.cell };
  }

  /**
   * 图纸视图。
   * st: { cols, rows, idx, palette, phys, done:Set(paletteIdx), highlight }
   * opt: { cell, showCodes, showGrid, showCoords, showBoards, margin, bg, hiDim }
   * 返回 { w, h, ox, oy } —— 画布总尺寸与网格原点
   */
  function drawPattern(ctx, st, opt) {
    const o = Object.assign({
      cell: 20, showCodes: true, showGrid: true, showCoords: true,
      showBoards: true, margin: 0, bg: '#ffffff', hiDim: 0.12, cursor: -1, empty: 'checker',
    }, opt);
    const cell = o.cell;
    const m = o.showCoords ? Math.max(22, Math.min(40, cell * 1.6)) : o.margin;
    const ox = m, oy = m;
    const w = ox + st.cols * cell + m, h = oy + st.rows * cell + m;

    ctx.fillStyle = o.bg;
    ctx.fillRect(0, 0, w, h);

    const pal = st.palette;
    const hi = st.highlight;

    // ---- 格子
    for (let y = 0; y < st.rows; y++) {
      for (let x = 0; x < st.cols; x++) {
        const i = y * st.cols + x;
        const v = st.idx[i];
        const px = ox + x * cell, py = oy + y * cell;
        if (v < 0 || v >= pal.length) {
          if (o.empty === 'checker') drawEmpty(ctx, px, py, cell);
          else { ctx.fillStyle = o.empty; ctx.fillRect(px, py, cell, cell); }
          continue;
        }
        const p = pal[v];
        ctx.fillStyle = p.h;
        ctx.fillRect(px, py, cell, cell);
        if (hi != null && hi >= 0 && v !== hi) {
          ctx.fillStyle = 'rgba(255,255,255,' + (1 - o.hiDim) + ')';
          ctx.fillRect(px, py, cell, cell);
        }
        if (st.done && st.done.has(v)) {
          ctx.fillStyle = 'rgba(0,0,0,.28)';
          ctx.fillRect(px, py, cell, cell);
        }
      }
    }

    // ---- 网格线
    if (o.showGrid && cell >= 4) {
      ctx.lineWidth = 1;
      for (let x = 0; x <= st.cols; x++) {
        const major = x % 10 === 0, mid = x % 5 === 0;
        if (!major && !mid && cell < 8) continue;
        ctx.strokeStyle = major ? GRID_10 : mid ? GRID_5 : GRID_THIN;
        const gx = Math.round(ox + x * cell) + 0.5;
        ctx.beginPath(); ctx.moveTo(gx, oy); ctx.lineTo(gx, oy + st.rows * cell); ctx.stroke();
      }
      for (let y = 0; y <= st.rows; y++) {
        const major = y % 10 === 0, mid = y % 5 === 0;
        if (!major && !mid && cell < 8) continue;
        ctx.strokeStyle = major ? GRID_10 : mid ? GRID_5 : GRID_THIN;
        const gy = Math.round(oy + y * cell) + 0.5;
        ctx.beginPath(); ctx.moveTo(ox, gy); ctx.lineTo(ox + st.cols * cell, gy); ctx.stroke();
      }
    }

    // ---- 色号文字
    if (o.showCodes && cell >= 13) {
      ctx.font = fontFor(cell);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let y = 0; y < st.rows; y++) {
        for (let x = 0; x < st.cols; x++) {
          const v = st.idx[y * st.cols + x];
          if (v < 0 || v >= pal.length) continue;
          if (hi != null && hi >= 0 && v !== hi) continue;
          const p = pal[v];
          ctx.fillStyle = inkFor(p);
          ctx.fillText(p.c, ox + x * cell + cell / 2, oy + y * cell + cell / 2 + 0.5);
        }
      }
    }

    // ---- 拼板分界线
    if (o.showBoards && st.phys) {
      const bc = st.phys.board.cols, br = st.phys.board.rows;
      ctx.save();
      ctx.strokeStyle = BOARD_LINE;
      ctx.lineWidth = Math.max(2, cell * 0.12);
      ctx.setLineDash([cell * 0.5, cell * 0.3]);
      for (let x = bc; x < st.cols; x += bc) {
        const gx = ox + x * cell;
        ctx.beginPath(); ctx.moveTo(gx, oy - 6); ctx.lineTo(gx, oy + st.rows * cell + 6); ctx.stroke();
      }
      for (let y = br; y < st.rows; y += br) {
        const gy = oy + y * cell;
        ctx.beginPath(); ctx.moveTo(ox - 6, gy); ctx.lineTo(ox + st.cols * cell + 6, gy); ctx.stroke();
      }
      ctx.restore();
      // 拼板编号
      if (cell >= 10) {
        ctx.save();
        ctx.font = 'bold ' + Math.max(10, Math.min(18, cell * 0.7)) + 'px "Segoe UI",sans-serif';
        ctx.textAlign = 'left'; ctx.textBaseline = 'top';
        let n = 1;
        for (let by = 0; by * br < st.rows; by++) {
          for (let bx = 0; bx * bc < st.cols; bx++) {
            const tx = ox + bx * bc * cell + 4, ty = oy + by * br * cell + 3;
            ctx.fillStyle = 'rgba(255,255,255,.85)';
            const label = '板' + n++;
            const tw = ctx.measureText(label).width;
            ctx.fillRect(tx - 2, ty - 1, tw + 4, cell * 0.7 + 2);
            ctx.fillStyle = BOARD_LINE;
            ctx.fillText(label, tx, ty);
          }
        }
        ctx.restore();
      }
    }

    // ---- 行列坐标
    if (o.showCoords) {
      const step = cell >= 14 ? 1 : cell >= 7 ? 5 : cell >= 3 ? 10 : 50;
      ctx.fillStyle = o.coordInk || '#666';
      ctx.font = Math.max(8, Math.min(12, cell * 0.5)) + 'px "Segoe UI",sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let x = 0; x < st.cols; x++) {
        if ((x + 1) % step !== 0 && x !== 0) continue;
        ctx.fillText(String(x + 1), ox + x * cell + cell / 2, oy - m / 2);
        ctx.fillText(String(x + 1), ox + x * cell + cell / 2, oy + st.rows * cell + m / 2);
      }
      ctx.textAlign = 'right';
      for (let y = 0; y < st.rows; y++) {
        if ((y + 1) % step !== 0 && y !== 0) continue;
        ctx.fillText(String(y + 1), ox - 5, oy + y * cell + cell / 2);
      }
      ctx.textAlign = 'left';
      for (let y = 0; y < st.rows; y++) {
        if ((y + 1) % step !== 0 && y !== 0) continue;
        ctx.fillText(String(y + 1), ox + st.cols * cell + 5, oy + y * cell + cell / 2);
      }
    }

    // ---- 键盘光标（BeadGridStudio 的键盘编辑思路）
    if (o.cursor != null && o.cursor >= 0 && o.cursor < st.cols * st.rows) {
      const cx = o.cursor % st.cols, cy = (o.cursor / st.cols) | 0;
      const lw = Math.max(2, cell * 0.16);
      const pad = lw / 2;
      ctx.save();
      ctx.strokeStyle = '#2f6fed';
      ctx.lineWidth = lw;
      ctx.strokeRect(ox + cx * cell + pad, oy + cy * cell + pad, cell - lw, cell - lw);
      ctx.restore();
    }

    return { w, h, ox, oy, cell };
  }

  /**
   * 实物预览。
   * mode: 'bead' 圆环带孔 | 'ironed' 熨烫后融合（无孔、圆角方）| 'flat' 纯色块
   */
  function drawPreview(ctx, st, opt) {
    const o = Object.assign({ cell: 20, mode: 'bead', bg: '#ffffff', margin: 0 }, opt);
    const cell = o.cell, m = o.margin;
    const w = st.cols * cell + m * 2, h = st.rows * cell + m * 2;
    ctx.fillStyle = o.bg;
    ctx.fillRect(0, 0, w, h);

    const pal = st.palette;
    const r = cell / 2;
    for (let y = 0; y < st.rows; y++) {
      for (let x = 0; x < st.cols; x++) {
        const v = st.idx[y * st.cols + x];
        const cx = m + x * cell + r, cy = m + y * cell + r;
        if (v < 0 || v >= pal.length) continue;
        const p = pal[v];
        if (o.mode === 'flat') {
          ctx.fillStyle = p.h;
          ctx.fillRect(m + x * cell, m + y * cell, cell, cell);
        } else if (o.mode === 'ironed') {
          ctx.fillStyle = p.h;
          const pad = cell * 0.02, rad = cell * 0.28;
          roundRect(ctx, m + x * cell + pad, m + y * cell + pad,
            cell - pad * 2, cell - pad * 2, rad);
          ctx.fill();
          ctx.fillStyle = 'rgba(255,255,255,.10)';
          roundRect(ctx, m + x * cell + pad, m + y * cell + pad,
            cell - pad * 2, (cell - pad * 2) * 0.35, rad);
          ctx.fill();
        } else { // bead
          ctx.fillStyle = p.h;
          ctx.beginPath(); ctx.arc(cx, cy, r * 0.96, 0, Math.PI * 2); ctx.fill();
          // 顶部高光
          const g = ctx.createRadialGradient(cx - r * 0.3, cy - r * 0.35, r * 0.05, cx, cy, r);
          g.addColorStop(0, 'rgba(255,255,255,.35)');
          g.addColorStop(1, 'rgba(255,255,255,0)');
          ctx.fillStyle = g;
          ctx.beginPath(); ctx.arc(cx, cy, r * 0.96, 0, Math.PI * 2); ctx.fill();
          // 中心孔
          ctx.fillStyle = 'rgba(0,0,0,.30)';
          ctx.beginPath(); ctx.arc(cx, cy, r * 0.34, 0, Math.PI * 2); ctx.fill();
          ctx.fillStyle = o.bg;
          ctx.beginPath(); ctx.arc(cx, cy, r * 0.26, 0, Math.PI * 2); ctx.fill();
        }
      }
    }
    return { w, h, cell };
  }

  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  // ============================================================ 导出
  function newCanvas(w, h) {
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(w));
    c.height = Math.max(1, Math.round(h));
    return c;
  }

  // 浏览器 canvas 有尺寸上限（Chrome 边长约 16384、面积约 2.68 亿像素）。
  // 高列数 / 1:1 打印时按上限回退，宁可略缩小也不能导出空白图。
  // 尺寸护栏思路来自 ya-chang/bead-pattern-generator (MIT)。
  const EXPORT_MAX_SIDE = 16000, EXPORT_MAX_AREA = 2.4e8;

  function clampExportCell(cell, cols, rows) {
    const bySide = EXPORT_MAX_SIDE / Math.max(1, cols, rows);
    const byArea = Math.sqrt(EXPORT_MAX_AREA / Math.max(1, cols * rows));
    return Math.max(2, Math.min(cell, bySide, byArea));
  }

  /**
   * 导出图纸 PNG（可按物理尺寸 1:1 打印）。
   * opt.dpi: 给出时按 钉距(mm)/25.4*dpi 计算格子像素，实现 1:1 打印
   * opt.legend: 是否在下方附用豆清单
   * 返回的 canvas 带 _meta = { cell, wanted, clamped }，便于界面提示是否降采样。
   */
  function exportPatternPNG(st, opt) {
    const o = Object.assign({ dpi: 0, legend: true, showCodes: true, title: '' }, opt);
    const wanted = o.dpi ? Math.max(6, st.phys.pitch / 25.4 * o.dpi) : (o.cell || 24);
    const cell = clampExportCell(wanted, st.cols, st.rows);

    const geo = patternGeo(st, Object.assign({}, o, { cell, margin: 0 }));

    const headH = o.title ? 34 : 0;
    // 清单宽度跟随图纸宽度，避免画布比图纸宽时右侧被截断
    const legend = o.legend ? buildLegend(st, geo.w) : null;
    const legendH = legend ? legend.h : 0;

    const cv = newCanvas(Math.max(geo.w, legend ? legend.w : 0), geo.h + headH + legendH);
    const ctx = cv.getContext('2d');
    ctx.fillStyle = o.bg || '#fff'; ctx.fillRect(0, 0, cv.width, cv.height);

    if (o.title) {
      ctx.fillStyle = o.titleInk || '#111';
      ctx.font = 'bold 18px "Segoe UI","Microsoft YaHei",sans-serif';
      ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
      ctx.fillText(o.title, 12, headH / 2 + 2);
    }
    ctx.save();
    ctx.translate(0, headH);
    drawPattern(ctx, st, Object.assign({}, o, { cell, margin: 0 }));
    ctx.restore();

    if (legend) {
      ctx.save();
      ctx.translate(0, geo.h + headH);
      drawLegend(ctx, st, legend);
      ctx.restore();
    }
    cv._meta = { cell, wanted, clamped: cell < wanted - 1e-6, dpi: o.dpi || 0 };
    return cv;
  }

  const PIXEL_MAX_SIDE = 4096, PIXEL_MAX_AREA = 16e6;

  /** 像素图的放大倍率：1 格 = 1 像素，再加整数倍最近邻放大 */
  function pixelScale(cols, rows, wanted) {
    let s = Math.max(1, Math.floor(Math.min(wanted || 16, PIXEL_MAX_SIDE / Math.max(1, cols, rows))));
    while (s > 1 && cols * s * rows * s > PIXEL_MAX_AREA) s--;
    return Math.max(1, s);
  }

  /**
   * 导出纯像素图 PNG（1 格 = 1 像素，透明底，最近邻放大）。
   * 与「图纸 PNG」的区别：没有网格、色号、坐标、清单，适合做头像、贴图、
   * 继续导入像素软件。对应 ya-chang 的 exportRaw。
   */
  function exportPixelPNG(st, opt) {
    const o = Object.assign({ scale: 16, bg: 'transparent' }, opt);
    const s = pixelScale(st.cols, st.rows, o.scale);
    const base = newCanvas(st.cols, st.rows);
    const bctx = base.getContext('2d');
    const im = bctx.createImageData(st.cols, st.rows);
    const d = im.data;
    for (let i = 0; i < st.idx.length; i++) {
      const v = st.idx[i];
      if (v < 0 || v >= st.palette.length) continue;   // 空格 -> 透明
      const p = st.palette[v];
      const rgb = p._r === undefined ? C.hexToRgb(p.h) : [p._r, p._g, p._b];
      const j = i * 4;
      d[j] = rgb[0]; d[j + 1] = rgb[1]; d[j + 2] = rgb[2]; d[j + 3] = 255;
    }
    bctx.putImageData(im, 0, 0);

    const out = newCanvas(st.cols * s, st.rows * s);
    const octx = out.getContext('2d');
    octx.imageSmoothingEnabled = false;
    if (o.bg && o.bg !== 'transparent') {
      octx.fillStyle = o.bg === 'white' ? '#fff' : o.bg;
      octx.fillRect(0, 0, out.width, out.height);
    }
    octx.drawImage(base, 0, 0, out.width, out.height);
    out._meta = { scale: s };
    return out;
  }

  /** 用豆清单排版（返回尺寸，绘制用 drawLegend）。maxW 为可用宽度 */
  function buildLegend(st, maxW) {
    const items = legendItems(st);
    const rowH = 22, padX = 12, padY = 10;
    const W = Math.max(380, maxW || 1100);
    const cols = Math.max(1, Math.min(6, Math.floor((W - padX * 2) / 190)));
    const colW = Math.floor((W - padX * 2) / cols);
    const rows = Math.ceil(items.length / cols);
    return {
      items, cols, colW, rowH, padX, padY,
      w: padX * 2 + colW * cols,
      h: padY * 2 + rowH * rows + 26,
    };
  }

  function legendItems(st) {
    const counts = C.countColors(st.idx);
    const items = [];
    for (const [pi, n] of counts) {
      const p = st.palette[pi];
      if (!p) continue;               // 索引图与色板不同步时跳过，而不是抛错
      items.push({ code: p.c, name: p.n, hex: p.h, count: n, pi });
    }
    items.sort((a, b) => b.count - a.count);
    return items;
  }

  function drawLegend(ctx, st, L) {
    ctx.fillStyle = '#111';
    ctx.font = 'bold 14px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.textBaseline = 'top'; ctx.textAlign = 'left';
    const total = L.items.reduce((s, it) => s + it.count, 0);
    ctx.fillText('用豆清单 · 共 ' + L.items.length + ' 色 / ' + total + ' 颗', L.padX, L.padY);

    ctx.font = '12px "Segoe UI","Microsoft YaHei",sans-serif';
    ctx.textBaseline = 'middle';
    L.items.forEach((it, i) => {
      const cx = L.padX + (i % L.cols) * L.colW;
      const cy = L.padY + 26 + Math.floor(i / L.cols) * L.rowH + L.rowH / 2;
      ctx.fillStyle = it.hex;
      ctx.fillRect(cx, cy - 8, 16, 16);
      ctx.strokeStyle = 'rgba(0,0,0,.35)'; ctx.lineWidth = 1;
      ctx.strokeRect(cx + 0.5, cy - 7.5, 15, 15);
      ctx.fillStyle = '#222';
      const label = it.code + (it.name ? ' ' + it.name : '') + '  ×' + it.count;
      // 超宽就截断，避免压到右边一列
      const avail = L.colW - 26;
      ctx.save();
      ctx.beginPath(); ctx.rect(cx + 20, cy - 10, avail, 20); ctx.clip();
      ctx.fillText(label, cx + 22, cy);
      ctx.restore();
    });
  }

  /** 导出 SVG（矢量，可无限放大；同色格子合并成一条 path，文件小） */
  function toSVG(st, opt) {
    const o = Object.assign({ cell: 10, showGrid: true, showCodes: false, margin: 0, bg: '#ffffff' }, opt);
    const cell = o.cell, m = o.margin;
    const W = st.cols * cell + m * 2, H = st.rows * cell + m * 2;
    const byColor = new Map();
    for (let y = 0; y < st.rows; y++) {
      for (let x = 0; x < st.cols; x++) {
        const v = st.idx[y * st.cols + x];
        if (v < 0 || v >= st.palette.length) continue;
        const h = st.palette[v].h;
        if (!byColor.has(h)) byColor.set(h, []);
        byColor.get(h).push('M' + (m + x * cell) + ' ' + (m + y * cell) + 'h' + cell + 'v' + cell + 'h-' + cell + 'z');
      }
    }
    const parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + W + ' ' + H
      + '" width="' + W + '" height="' + H + '" shape-rendering="crispEdges">'];
    parts.push('<rect width="100%" height="100%" fill="' + o.bg + '"/>');
    for (const [h, ds] of byColor) {
      parts.push('<path fill="' + h + '" d="' + ds.join('') + '"/>');
    }
    if (o.showGrid && cell >= 4) {
      const g = [];
      for (let x = 0; x <= st.cols; x++) g.push('M' + (m + x * cell) + ' ' + m + 'V' + (m + st.rows * cell));
      for (let y = 0; y <= st.rows; y++) g.push('M' + m + ' ' + (m + y * cell) + 'H' + (m + st.cols * cell));
      parts.push('<path stroke="rgba(0,0,0,.18)" stroke-width="0.5" fill="none" d="' + g.join('') + '"/>');
    }
    if (o.showCodes && cell >= 12) {
      const fs = Math.max(5, cell * 0.36);
      parts.push('<g font-family="Segoe UI,Microsoft YaHei,sans-serif" font-size="' + fs
        + '" text-anchor="middle" dominant-baseline="central">');
      for (let y = 0; y < st.rows; y++) {
        for (let x = 0; x < st.cols; x++) {
          const v = st.idx[y * st.cols + x];
          if (v < 0 || v >= st.palette.length) continue;
          const p = st.palette[v];
          parts.push('<text x="' + (m + x * cell + cell / 2) + '" y="' + (m + y * cell + cell / 2)
            + '" fill="' + inkFor(p) + '">' + esc(p.c) + '</text>');
        }
      }
      parts.push('</g>');
    }
    parts.push('</svg>');
    return parts.join('\n');
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  }

  /** 导出 CSV（Excel 友好，带 BOM） */
  function toCSV(st, brandName) {
    const items = legendItems(st);
    const rows = [['色号', '色名', 'HEX', '颗数', '占比', '单颗重量(g)', '小计重量(g)', '需购袋数']];
    const total = items.reduce((s, it) => s + it.count, 0) || 1;
    const unit = st.phys ? st.phys.unitGram : 0;
    const pack = st.phys ? st.phys.spec.packCount : 1000;
    for (const it of items) {
      rows.push([
        it.code, it.name, it.hex, it.count,
        (it.count / total * 100).toFixed(2) + '%',
        unit.toFixed(4), (it.count * unit).toFixed(2),
        Math.ceil(it.count / pack),
      ]);
    }
    rows.push([]);
    rows.push(['品牌', brandName || '']);
    if (st.phys) {
      rows.push(['豆径', st.phys.spec.name]);
      rows.push(['格数', st.phys.cols + ' × ' + st.phys.rows]);
      rows.push(['成品尺寸(cm)', st.phys.widthCm.toFixed(2) + ' × ' + st.phys.heightCm.toFixed(2)]);
      rows.push(['总颗数', st.phys.beads]);
      rows.push(['总重量(g)', st.phys.grams.toFixed(1)]);
      rows.push(['拼板', st.phys.boardsTotal + ' 块（' + st.phys.boardName + '）']);
      rows.push(['熨烫', st.phys.iron.temp + '，' + st.phys.iron.time]);
    }
    const esc = (v) => {
      const s = String(v == null ? '' : v);
      return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    return '\uFEFF' + rows.map((r) => r.map(esc).join(',')).join('\r\n');
  }

  /** 工程存档 */
  function toJSON(st, meta) {
    return JSON.stringify({
      format: 'pindou-project', version: 1,
      created: new Date().toISOString(),
      meta: meta || {},
      cols: st.cols, rows: st.rows,
      palette: st.palette.map((p) => ({ c: p.c, n: p.n, h: p.h, s: p.s, x: p.x })),
      idx: Array.from(st.idx),
      done: st.done ? Array.from(st.done) : [],
    });
  }

  function fromJSON(txt, paletteLookup) {
    const j = JSON.parse(txt);
    if (j.format !== 'pindou-project') throw new Error('不是拼豆工程文件');
    // 存档里的色号可能与当前色板不同，按色号重建索引
    const pal = j.palette.map((p) => paletteLookup(p));
    const idx = Int16Array.from(j.idx);
    return { cols: j.cols, rows: j.rows, idx, palette: pal, done: new Set(j.done || []), meta: j.meta || {} };
  }

  function download(blobOrText, filename, mime) {
    const blob = blobOrText instanceof Blob
      ? blobOrText : new Blob([blobOrText], { type: mime || 'text/plain;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 200);
  }

  function canvasToBlob(cv) {
    return new Promise((res) => cv.toBlob(res, 'image/png'));
  }

  root.PindouRender = {
    drawPattern, drawPreview, patternGeo, previewGeo, exportPatternPNG, exportPixelPNG, toSVG,
    buildLegend, legendItems, drawLegend,
    toCSV, toJSON, fromJSON, download, canvasToBlob, newCanvas, inkFor,
  };
})(window);
