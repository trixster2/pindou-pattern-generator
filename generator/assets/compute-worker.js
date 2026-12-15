/* 计算 Worker：传统算法流水线 + AI 选豆，避免主线程卡 UI。
 * 与主线程共用同一份代码：pindou-core.js（传统）/ bead-ai.js（选豆，含距离矩阵缓存）。
 * 协议：{ id, type:'trad'|'ai-select', ... } -> { id, ok, ... }（大数组 transfer 回主线程）
 */
'use strict';
importScripts('pindou-core.js?v=20261215-3', 'bead-ai.js?v=20261215-3');

var C = self.PindouCore;
var AI = self.BeadAI;

/* 色板缓存：主线程只在色板变化时传 palette，平时只传 paletteKey */
var paletteCache = new Map();
function paletteFor(msg) {
  if (msg.palette) {
    paletteCache.set(msg.paletteKey, msg.palette);
    if (paletteCache.size > 4) paletteCache.delete(paletteCache.keys().next().value);
  }
  return paletteCache.get(msg.paletteKey);
}

self.onmessage = function (e) {
  var msg = e.data || {};
  var id = msg.id;
  try {
    if (msg.type === 'trad') {
      var palette = paletteFor(msg);
      if (!palette) throw new Error('worker 色板缓存未命中');
      var r = C.computeTradFromPixels(
        new Uint8ClampedArray(msg.px), msg.w, msg.h,
        msg.cols, msg.rows, msg.cs, palette, msg.opts);
      self.postMessage(
        { id: id, ok: true, idx: r.idx, delta: r.delta },
        [r.idx.buffer, r.delta.buffer]);
    } else if (msg.type === 'ai-select') {
      var sel = AI._selectBeads(msg.lab, msg.mask, msg.budget, msg.grid, msg.availIdx, msg.distKey);
      self.postMessage(
        { id: id, ok: true, idx: sel.idx, delta: sel.delta },
        [sel.idx.buffer, sel.delta.buffer]);
    } else if (msg.type === 'ping') {
      self.postMessage({ id: id, ok: true, pong: true });
    } else {
      throw new Error('未知 worker 任务: ' + msg.type);
    }
  } catch (err) {
    self.postMessage({ id: id, ok: false, error: String((err && err.message) || err) });
  }
};
