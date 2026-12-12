# -*- coding: utf-8 -*-
"""beadcore —— 拼豆物理约束引擎 + 可追溯标签生成（LabelGen v2）

这一版把"物理限制"当第一性，不再用同色邻域冒充约束。

物理事实（决定算法，不是拍脑袋）：
  P1 每颗豆插在一个钉子上，熨烫前不会掉；但从板子上取下来之后，
     **四邻域无任何豆的孤立豆会脱落** —— 约束是"支撑"，与颜色无关。
  P2 相邻豆只靠熨化边缘熔接；**对角只在一个点接触，熔接面≈0** ——
     纯对角连接视为不连接（所以连通性用 4 邻域，不用 8 邻域）。
  P3 一颗豆若同时是两个部分的唯一通路（割点/articulation），
     它是整块的受力薄弱点，成品一碰就断 —— 要"加豆加固"。
  P4 色数、豆数是两个独立的成本预算（钱和工时），必须分开卡。
  P5 成品形状不强制单连通：多个分开的小件是合法的（常见做法），
     但要能报告"这块会分成 N 件"。

API：
  LabelGenV2(palette_lab, avail_mask, budget) -> .run(lab32, fg32, image_id=...) -> record
  record = dict(idx, fg, constraints_before/after, audit, deltaE_front, added_beads)
"""
import json, hashlib
import numpy as np

CELLS = ((0, 1), (1, 0), (0, -1), (-1, 0))   # 只用 4 邻域（P2）
GEN_VERSION = "labelgen-2.2"


# ---------------------------------------------------------------- CIEDE2000
def ciede2000(lab1, lab2):
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1); C2 = np.hypot(a2, b2)
    Cb = (C1 + C2) / 2.0
    G = 0.5 * (1 - np.sqrt(Cb**7 / (Cb**7 + 25.0**7)))
    a1p = (1 + G) * a1; a2p = (1 + G) * a2
    C1p = np.hypot(a1p, b1); C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1; dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, np.where(dhp < -180, dhp + 360, dhp))
    dhp = np.where(C1p * C2p == 0, 0.0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lbp = (L1 + L2) / 2; Cbp = (C1p + C2p) / 2
    hsum = h1p + h2p
    hbp = np.where(C1p * C2p == 0, hsum,
                   np.where(np.abs(h1p - h2p) <= 180, hsum / 2,
                            np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp**7 / (Cbp**7 + 25.0**7))
    Sl = 1 + (0.015 * (Lbp - 50)**2) / np.sqrt(20 + (Lbp - 50)**2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dLp / Sl)**2 + (dCp / Sc)**2 + (dHp / Sh)**2
                   + Rt * (dCp / Sc) * (dHp / Sh))


# ------------------------------------------------------- 物理拓扑（P1~P3）
def _nb(y, x, h, w):
    for dy, dx in CELLS:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            yield ny, nx


def components(fg):
    """4 邻域连通块（P2）。返回 (块数, 每格标签)"""
    h, w = fg.shape
    lab = -np.ones((h, w), np.int32)
    n = 0
    for y in range(h):
        for x in range(w):
            if not fg[y, x] or lab[y, x] >= 0:
                continue
            st = [(y, x)]; lab[y, x] = n
            while st:
                cy, cx = st.pop()
                for ny, nx in _nb(cy, cx, h, w):
                    if fg[ny, nx] and lab[ny, nx] < 0:
                        lab[ny, nx] = n; st.append((ny, nx))
            n += 1
    return n, lab


def unsupported(fg):
    """P1：四邻域一颗豆都没有的格子"""
    h, w = fg.shape
    out = np.zeros_like(fg)
    for y in range(h):
        for x in range(w):
            if fg[y, x] and not any(fg[ny, nx] for ny, nx in _nb(y, x, h, w)):
                out[y, x] = True
    return out


def articulation(fg):
    """P3：割点（去之后该格所在连通块分裂）。迭代 Tarjan，避免递归深度问题"""
    h, w = fg.shape
    idx = -np.ones((h, w), np.int32)
    pts = [(y, x) for y in range(h) for x in range(w) if fg[y, x]]
    for i, p in enumerate(pts):
        idx[p] = i
    n = len(pts)
    disc = [-1] * n; low = [0] * n; par = [-1] * n
    art = set(); timer = [0]

    adj = [[] for _ in range(n)]
    for i, (y, x) in enumerate(pts):
        for ny, nx in _nb(y, x, h, w):
            j = idx[ny, nx]
            if j >= 0:
                adj[i].append(j)

    for root in range(n):
        if disc[root] != -1:
            continue
        stack = [(root, iter(adj[root]))]
        disc[root] = low[root] = timer[0]; timer[0] += 1
        child = 0
        while stack:
            v, it = stack[-1]
            advanced = False
            for u in it:
                if disc[u] == -1:
                    par[u] = v
                    disc[u] = low[u] = timer[0]; timer[0] += 1
                    if v == root:
                        child += 1
                    stack.append((u, iter(adj[u])))
                    advanced = True
                    break
                elif u != par[v]:
                    low[v] = min(low[v], disc[u])
            if not advanced:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[v])
                    if p != root and low[v] >= disc[p]:
                        art.add(p)
        if child > 1:
            art.add(root)
    out = np.zeros_like(fg)
    for i in art:
        out[pts[i]] = True
    return out


def topology(fg):
    """一次算全物理指标"""
    ncomp, _ = components(fg) if fg.any() else (0, None)
    sup = unsupported(fg)
    art = articulation(fg) if fg.any() else np.zeros_like(fg)
    # 对角孤岛：两个不同连通块只在对角接触（P2）
    h, w = fg.shape
    diag = 0
    if ncomp > 1:
        _, lab = components(fg)
        for y in range(h - 1):
            for x in range(w - 1):
                a, b = fg[y, x], fg[y, x + 1]
                c, d = fg[y + 1, x], fg[y + 1, x + 1]
                if a and d and not b and not c and lab[y, x] != lab[y + 1, x + 1]:
                    diag += 1
                if b and c and not a and not d and lab[y, x + 1] != lab[y + 1, x]:
                    diag += 1
    return dict(beads=int(fg.sum()), components=int(ncomp),
                unsupported=int(sup.sum()), articulation=int(art.sum()),
                diag_touch=int(diag),
                unsupported_mask=sup, articulation_mask=art)


# --------------------------------------------------- 全局选色（带预算）
def select_palette(cell_lab, fg, lab_pal, budget, iters=30, avail=None):
    """P4：在真实色卡的可用颗里挑 budget 颗，最小化前景格 CIEDE2000 总和。
    豆色不能是"平均色"，必须是货架上有的那颗 —— 所以是 k-medoids 不是 k-means。
    avail=None 视为 291 全可用；给掩码时不可用色直接置 inf，永远选不中。"""
    pts = cell_lab[fg]
    if len(pts) == 0:
        return np.array([0]), -1
    d = ciede2000(pts[:, None, :], lab_pal[None, :, :])   # (n,291)
    valid = np.ones(291, bool)
    if avail is not None:
        valid = np.asarray(avail, bool)
        assert valid.shape == (291,), f"avail shape {valid.shape}"
        if not valid.any():
            raise ValueError("avail 掩码为空，没有可用豆")
        d[:, ~valid] = np.inf
    n_avail = int(valid.sum())
    k = max(1, min(budget, n_avail, len(pts)))
    cur = np.full(len(pts), np.inf); sel = []
    for _ in range(k):
        gain = np.minimum(cur[:, None], d).sum(0)
        # 关键（审核 P0-1）：只在"可用色"里选。仅把 d 置 inf 不够 ——
        # 一旦某格误差压到 0，min(cur,inf)=0 会让不可用色的 gain 也是 0，
        # argmin 直接选到 0 号色，色卡约束被静默突破（扁平 emoji 极易触发）。
        gain[~valid] = np.inf
        gain[sel] = np.inf
        j = int(gain.argmin())
        if not np.isfinite(gain[j]):
            break                                   # 没有可用候选了
        # 无增益提前停：再加一颗也降不动总误差
        if sel and gain[j] >= cur.sum() - 1e-9:
            break
        sel.append(j)
        cur = np.minimum(cur, d[:, j])
    if not sel:
        sel = [int(np.where(valid)[0][0])]
    sel = np.array(sel)
    for _ in range(iters):
        moved = False
        for i in range(len(sel)):
            base = d[:, sel].copy(); base[:, i] = np.inf
            base_min = base.min(1)                     # 去掉第 i 颗后每格仍有的最小误差
            # 目标 = 用候选 t 替换 sel[i] 后的总误差 = Σ_cells min(d[c,t], base_min[c])
            # 初版写成 (d + base_min).sum(0) 是错误公式：把"新误差"变成了"相加"，
            # 越优化越差（实测 20 组全部劣于贪心 919→1648）。
            tot = np.minimum(d, base_min[:, None]).sum(0)
            tot[~valid] = np.inf                       # 交换也只能换成可用色
            tot[sel] = np.inf
            # 保持 sel[i] 不变时的总误差 = 所有已选色的最小值之和（不是 base_min.sum：
            # base_min 已排除 i，二者只在"别的色更近"时才相等，这是第二处坑）
            cur = float(d[:, sel].min(1).sum())
            b = int(tot.argmin())
            if np.isfinite(tot[b]) and tot[b] < cur - 1e-9:
                sel[i] = b; moved = True
        if not moved:
            break
    return np.unique(sel), d


def match(cell_lab, fg, lab_pal, subset):
    """前景格 -> 最近豆；返回 (idx 全图, 每格 dE)"""
    h, w = fg.shape
    idx = np.full((h, w), -1, np.int32)
    dE = np.full((h, w), np.nan, np.float32)
    if not fg.any():
        return idx, dE
    d = ciede2000(cell_lab[fg][:, None, :], lab_pal[subset][None, :, :])
    j = d.argmin(1)
    idx[fg] = subset[j]
    dE[fg] = d.min(1)
    return idx, dE


# --------------------------------------------------------- 约束修复
def repair(idx, fg, cell_lab, lab_pal, avail=None, subset=None,
           dE_budget=0.35, max_iter=400, allow_component_merge=False,
           drop_penalty=20.0):
    """P1/P3 修复。优先级：加豆加固 > 删孤豆 > 改色（改色会伤 ΔE，放最后）。

    约束（审核 P0-3/P0-4）：
      * subset 给定时，加豆只能从已选定的色号里挑 —— 否则修复会突破色数预算
        （budget=1 能修出 2 色）。
      * 成本按"总量"算，不按"留存格均值"算：加的豆计它的误差，删的豆计
        drop_penalty。初版只对留存格求均值，加豆永远拉低均值、删豆缩小分母，
        于是 dE_budget=0 也照加照删，预算门形同虚设。
    回滚是真的回滚：每步先存快照，超预算就恢复快照并停。
    """
    h, w = fg.shape
    fg = fg.copy(); idx = idx.copy()
    ref = cell_lab
    base_fg = fg.copy()
    if subset is not None:
        allowed = np.asarray(subset, np.int64)
    elif avail is not None:
        allowed = np.where(np.asarray(avail, bool))[0]
    else:
        allowed = np.arange(291)
    if len(allowed) == 0:
        raise ValueError("repair: 没有可用色号")
    allowed_lab = lab_pal[allowed]

    def total_err():
        """总误差（求和，非均值）：留存格用自身误差，删掉的格记 drop_penalty，
        新加的豆也计入自己的误差 —— 这样增删豆都有成本，预算门才有效。"""
        kept = base_fg & fg & (idx >= 0)
        dropped = base_fg & ~fg
        added = (~base_fg) & fg & (idx >= 0)
        tot = 0.0
        if kept.any():
            tot += float(ciede2000(ref[kept], lab_pal[idx[kept]]).sum())
        if dropped.any():
            tot += drop_penalty * float(dropped.sum())
        if added.any():
            tot += float(ciede2000(ref[added], lab_pal[idx[added]]).sum())
        return tot

    def nearest_allowed(lab):
        if len(allowed) == 0:
            return -1
        d = ciede2000(lab[None, :], allowed_lab)
        return int(allowed[int(d.argmin())])

    n_base = max(1, int(base_fg.sum()))
    err0 = total_err()
    log = []
    for it in range(max_iter):
        t = topology(fg)
        acted = False
        snap_fg, snap_idx = fg.copy(), idx.copy()
        # --- P1 支撑 ---
        if t["unsupported"] > 0:
            ys, xs = np.where(t["unsupported_mask"])
            y, x = int(ys[0]), int(xs[0])
            best = None
            for ny, nx in _nb(y, x, h, w):
                if fg[ny, nx]:
                    continue
                cand = nearest_allowed(ref[ny, nx])
                if cand < 0:
                    continue
                add_err = float(ciede2000(ref[ny, nx][None], lab_pal[cand][None])[0])
                if best is None or add_err < best[0]:
                    best = (add_err, ny, nx, cand)
            if best is not None:
                _, ny, nx, cand = best
                fg[ny, nx] = True; idx[ny, nx] = cand
                log.append(dict(action="add_bead", at=[ny, nx], why="unsupported"))
                acted = True
            else:
                fg[y, x] = False; idx[y, x] = -1
                log.append(dict(action="drop_bead", at=[y, x], why="unsupported_no_room"))
                acted = True
        # --- P3 割点加固 ---
        elif t["articulation"] > 0:
            ys, xs = np.where(t["articulation_mask"])
            y, x = int(ys[0]), int(xs[0])
            put = None
            for ny, nx in _nb(y, x, h, w):
                if fg[ny, nx]:
                    continue
                k = sum(1 for a, b in _nb(ny, nx, h, w) if fg[a, b])
                if k >= 2:
                    put = (ny, nx); break
            if put is None:
                for ny, nx in _nb(y, x, h, w):
                    if not fg[ny, nx]:
                        put = (ny, nx); break
            if put is not None:
                ny, nx = put
                cand = nearest_allowed(ref[ny, nx])
                if cand >= 0:
                    fg[ny, nx] = True; idx[ny, nx] = cand
                    log.append(dict(action="add_bead", at=[ny, nx], why="articulation"))
                    acted = True
        # --- P2 对角补桥（默认关）---
        elif t["diag_touch"] > 0 and allow_component_merge:
            done = False
            for y in range(h - 1):
                for x in range(w - 1):
                    if fg[y, x] and not fg[y, x + 1] and not fg[y + 1, x] and fg[y + 1, x + 1]:
                        for cy, cx in ((y, x + 1), (y + 1, x)):
                            cand = nearest_allowed(ref[cy, cx])
                            if cand < 0:
                                continue
                            fg[cy, cx] = True; idx[cy, cx] = cand
                            break
                        log.append(dict(action="add_bead", at=[y, x + 1], why="diag_bridge"))
                        acted = True; done = True; break
                if done:
                    break

        if not acted:
            break
        # 语义分层：P1 支撑是硬约束（上不了板就必须修），不吃 ΔE 预算；
        # P3 加固 / P2 补桥 是可选的观感优化，超预算就回滚。
        hard = log[-1].get("why", "").startswith("unsupported") if log else False
        if not hard and (total_err() - err0) / n_base > dE_budget:
            fg, idx = snap_fg, snap_idx
            log.append(dict(action="rollback", why="deltaE_budget",
                            at=log[-1].get("at") if log else None))
            break

    t = topology(fg)
    kept = base_fg & fg & (idx >= 0)
    dE_after = float(ciede2000(ref[kept], lab_pal[idx[kept]]).mean()) if kept.any() else 0.0
    return fg, idx, dict(dE_before=round(float(ciede2000(
        ref[base_fg], lab_pal[idx[base_fg]]).mean()) if base_fg.any() else 0.0, 2),
        dE_after=round(dE_after, 2), dE_budget=dE_budget, actions=log,
        iters=len(log), dropped=int((base_fg & ~fg).sum()),
        added=int(((~base_fg) & fg).sum())), t


# ------------------------------------------------------------ LabelGen v2
class LabelGenV2:
    """可追溯标签生成：来源/色卡版本/约束结果/修复前后全部入 audit"""

    def __init__(self, lab_pal, avail_291, budget_colors=24, **repair_kw):
        self.lab_pal = np.asarray(lab_pal, np.float64)
        self.avail = np.asarray(avail_291, bool)
        self.budget = budget_colors
        self.kw = repair_kw
        self.pal_hash = hashlib.md5(self.lab_pal.tobytes()).hexdigest()[:12]

    def run(self, cell_lab, fg, image_id=""):
        fg = np.asarray(fg, bool)
        cell_lab = np.asarray(cell_lab, np.float64)
        subset, _ = select_palette(cell_lab, fg, self.lab_pal, self.budget, avail=self.avail)
        idx, _ = match(cell_lab, fg, self.lab_pal, subset)

        t_before = topology(fg)
        dE_front, _ = match(cell_lab, fg, self.lab_pal, subset)
        dE_before = float(ciede2000(cell_lab[fg], self.lab_pal[dE_front[fg]]).mean()) if fg.any() else 0.0

        fg_r, idx_r, audit, t_after = repair(idx, fg, cell_lab, self.lab_pal,
                                             avail=self.avail, subset=subset, **self.kw)

        # 修复后的保真：只在“原始前景”上测，保证与不修的方法可比
        if fg.any():
            dE_after = float(ciede2000(cell_lab[fg], self.lab_pal[idx_r[fg]]).mean())
        else:
            dE_after = 0.0
        added = int((fg_r & ~fg).sum())

        rec = dict(
            image_id=image_id, gen=GEN_VERSION, palette=dict(md5=self.pal_hash, size=291,
                                                            budget=int(self.budget)),
            grid=[int(cell_lab.shape[0]), int(cell_lab.shape[1])],
            colors_used=int(len(np.unique(idx_r[fg_r]))) if fg_r.any() else 0,
            beads=int(fg_r.sum()), added_beads=added,
            dE_before=round(dE_before, 2), dE_after=round(dE_after, 2),
            constraints_before={k: t_before[k] for k in
                                ("beads", "components", "unsupported", "articulation", "diag_touch")},
            constraints_after={k: t_after[k] for k in
                               ("beads", "components", "unsupported", "articulation", "diag_touch")},
            audit=audit,
        )
        return dict(idx=idx_r, fg=fg_r, record=rec)


# ------------------------------------------------------------ 渲染
def render(idx, fg, rgb_pal):
    out = np.zeros(idx.shape + (3,), np.uint8)
    if fg.any():
        out[fg] = rgb_pal[idx[fg]].astype(np.uint8)
    return out
