# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Ripley's F, G, K and L functions per cluster, with simulation envelopes under complete spatial randomness, as
parallel items in a fixed order (lane spatial-2, 2026-11-29).

References: Squidpy `gr.ripley` (squidpy/gr/_ripley.py: `_f_g_function`, `_l_function`, `_ppp`, the p-values),
spatstat `Kest` / `Lest` (the edge corrections 'none', 'border', 'isotropic' and 'translation' of the K
function, Ripley 1977, Ohser 1983, Baddeley, Rubak and Turner 2015 ch. 7).

The stages are items of launches in the form of x_neighbors/spatial_par.mojo (graph_par's `GA`, `Lay`, `GExec`;
`gp_sort` reused), run by the same executors on both columns (x_neighbors/spatial_dev.mojo,
x_neighbors/spatial_host.mojo) from ONE driver (`rp_drive`). Every fold is an ascending loop in one item, every
count an integer atomic (order-free), every float operation the project's own form (x_prep/prims.mojo): the two
columns agree bit for bit by construction.

  the window     Squidpy's convex hull of all points (default): the points sorted by (x, y) with two unique-key
                 sorts (`gp_sort`, the y rank breaking x ties), then ONE item runs Andrew's monotone chain over
                 them and the shoelace area (RP_HULL: the chain is serial by nature, one O(n) pass over sorted
                 points). Or the bounding box of the points, or a given rectangle. The area of the intensity is
                 the window's unless `area` is given; `max_dist` defaults to sqrt(area / 2) (Squidpy).
  the clusters   unique (code, point) keys sorted: the points in cluster order with each cluster's start.
  random points  point j of replicate r: uniform in the window's bounding box from its own Philox stream
                 (`resample_key(seed, RP_KIND)`, subsequence (r, j), core/philox.mojo), redrawn until it lies in
                 the window (Squidpy's `_ppp` rejection); replicate 0 is mode F's observed sample, 1 .. n_sims the
                 simulations. A replicate is a pure function of (seed, r), so batches, workers and devices do not
                 change it.
  F, G           each query point's n_neigh (observed) or 1 (simulated) nearest points by
                 x_neighbors/items.mojo `knn_sq_item` (the image's exact k-NN body), every distance counted into
                 np.histogram's bins over the support (integer atomics); the statistic is the cumulative fraction
                 [0, cumsum(counts) / counts.sum()] (Squidpy's `_f_g_function`).
  K, L           Squidpy's estimator without a correction (`edge_correction=None`): the pairs i < j of the cluster
                 at distance below each radius, K = (2 pairs / N) / (N / area) with N every cell, L = sqrt(K / pi).
                 With a correction (spatstat): one item per point folds its row of pair weights e_ij into the
                 radii bins (d_ij <= r), then K(r) = area / (n (n - 1)) sum_ij e_ij ('none': 1; 'isotropic':
                 the inverse of the fraction of the circle through j about i inside the rectangle; 'translation':
                 area / ((W - |dx|) (H - |dy|))), or, 'border', the reduced sample sum over the points at least r
                 from the window's edge divided by their count and by n / area.
  p-values       per (cluster, radius): (1 + the simulations at least the observed value) / (n_sims + 1), then
                 min(p, 1 - p) (Squidpy).
"""
from std.atomic import Atomic
from std.math import sqrt
from std.memory import bitcast
from x_neighbors.items import FP, IP, knn_sq_item
from x_neighbors.graph_par import GA, GExec, Lay, LP, IPU, FPU, gp_sort
from x_neighbors.spatial_par import _f, _i, _l, _lower_bound
from core.row_cells import sqdist_diff_cell
from core.philox import PhiloxState
from checks.numerics import identical_sqrt
from x_prep.common import key
from x_prep.prims import add, sub, mul, div, sqrtf
from x_prep.markers import _f32
from resample.checks.index_map import resample_key, key_join, key_lo, key_hi, position_subsequence
from x_neighbors.spatial_autocorr import SA_END

# ------------------------------------------------------------------ words
comptime RP_MODE_F = 0
comptime RP_MODE_G = 1
comptime RP_MODE_L = 2
comptime RP_MODE_K = 3

comptime RP_CORR_SQUIDPY = -1
comptime RP_CORR_NONE = 0
comptime RP_CORR_BORDER = 1
comptime RP_CORR_ISOTROPIC = 2
comptime RP_CORR_TRANSLATION = 3

comptime RP_WINDOW_HULL = 0
comptime RP_WINDOW_BBOX = 1
comptime RP_WINDOW_GIVEN = 2

#: info words: [0] the refusal code, [1] its value
comptime RP_INFO_WORDS = 2
comptime RP_REFUSE_NONE = 0
comptime RP_REFUSE_AREA = 1        # the window has no area (fewer than three points off one line)
comptime RP_REFUSE_NEIGH = 2       # a cluster holds fewer points than n_neigh (value: the cluster)
comptime RP_REFUSE_ISO = 3         # isotropic radii beyond half the window's shorter side
comptime RP_REFUSE_SUPPORT = 4     # a given support value negative, not finite or below the one before

#: META words (float32): the window's area, the intensity's area, max_dist, the window rectangle
comptime M_AREA_W = 0
comptime M_AREA = 1
comptime M_MAXD = 2
comptime M_X0 = 3
comptime M_X1 = 4
comptime M_Y0 = 5
comptime M_Y1 = 6
comptime M_WORDS = 8

comptime RP_BOX_BLOCK = 1024
comptime RP_BATCH_WORDS = 1 << 24
"""Arena words a batch of simulations may take: a memory bound, not a size rule."""
comptime RP_KIND = UInt64(0x52495045594B4C46)
"""The `resample_key` kind of these points ("RIPEYKLF")."""
comptime RP_MAX_DRAWS = 1 << 24
"""Draws a random point may take before it is accepted: the window holds at least this fraction 2^-24 of its
bounding box whenever it has an area, so the bound is never met in practice; reaching it keeps the last draw."""
comptime _PI = Float32(3.14159265358979)

# ------------------------------------------------------------------ slots
comptime R_XY = 0        # f: the coordinates (2 n)
comptime R_BOXP = 1      # f: per block min x, max x, min y, max y
comptime R_HV = 2        # f: the hull's vertices, counterclockwise (2 (n + 1))
comptime R_META = 3      # f: META words
comptime R_SUP = 4       # f: the support (S)
comptime R_CXY = 5       # f: the coordinates in cluster order (2 n)
comptime R_RXY0 = 6      # f: mode F's observed random sample (2 n_obs)
comptime R_RXY = 7       # f: a batch of simulations (2 B n_obs)
comptime R_KD = 8        # f: k-NN distance scratch
comptime R_ROW = 9       # f: observed row weights (n S, corrections)
comptime R_SROW = 10     # f: simulated row weights (B n_obs S, corrections)
comptime R_BD = 11       # f: border distances (max(n, B n_obs))
comptime R_OBS = 12      # f: the observed statistic (K S)
comptime R_SIMS = 13     # f: the simulated statistic (n_sims S)
comptime R_PV = 14       # f: the p-values (K S)
comptime R_PAR = 15      # i: parameter words
comptime R_INFO = 16     # i: info words
comptime R_CODES = 17    # i: the cluster codes (n)
comptime R_CST = 18      # i: the clusters' starts (K + 1)
comptime R_CC = 19       # i: the code of each cluster-ordered point (n)
comptime R_KI = 20       # i: k-NN index scratch
comptime R_HIST = 21     # i: observed counts (K S)
comptime R_SHIST = 22    # i: simulated counts (B S)
comptime R_HIDX = 23     # i: hull chain (2 n + 2), then [last] its vertex count
comptime R_YR = 24       # i: y rank of each point (n)
comptime R_YP = 25       # i: the point of each y rank (n)
comptime R_KEY = 26      # l: sort keys (n)
comptime R_KEY2 = 27
comptime R_NSLOT = 28

# R_PAR words
comptime W_N = 0
comptime W_K = 1
comptime W_MODE = 2
comptime W_NN = 3
comptime W_NSIM = 4
comptime W_NOBS = 5
comptime W_S = 6
comptime W_CORR = 7
comptime W_WINDOW = 8
comptime W_KLO = 9
comptime W_KHI = 10
comptime W_NB = 11
comptime W_HULLN = 12
comptime W_WORDS = 13

# ------------------------------------------------------------------ stage ids (spatial_stats chain)
comptime RP_BASE = SA_END
"""Right after spatial_autocorr's range: the executors' second chain is one contiguous range."""
comptime RP_BOX_PART = RP_BASE + 0
comptime RP_BOX_FIN = RP_BASE + 1
comptime RP_YKEYS = RP_BASE + 2
comptime RP_YRANK = RP_BASE + 3
comptime RP_XKEYS = RP_BASE + 4
comptime RP_HULL = RP_BASE + 5
comptime RP_CKEYS = RP_BASE + 6
comptime RP_CGATHER = RP_BASE + 7
comptime RP_CSTART = RP_BASE + 8
comptime RP_RAND = RP_BASE + 9
comptime RP_FG = RP_BASE + 10
comptime RP_FG_SIM = RP_BASE + 11
comptime RP_LPAIR = RP_BASE + 12
comptime RP_LPAIR_SIM = RP_BASE + 13
comptime RP_KROW = RP_BASE + 14
comptime RP_KROW_SIM = RP_BASE + 15
comptime RP_STAT = RP_BASE + 16
comptime RP_STAT_SIM = RP_BASE + 17
comptime RP_PVAL = RP_BASE + 18
comptime RP_ZERO = RP_BASE + 19
comptime RP_END = RP_BASE + 20


@always_inline
def _w(g: GA, word: Int) -> Int:
    return Int(_i(g, R_PAR).unsafe_load(word))


@always_inline
def _m(g: GA, word: Int) -> Float32:
    return _f(g, R_META).unsafe_load(word)


@always_inline
def _cross(ox: Float32, oy: Float32, ax: Float32, ay: Float32, bx: Float32, by: Float32) -> Float32:
    """(a - o) x (b - o)."""
    return sub(mul(sub(ax, ox), sub(by, oy)), mul(sub(ay, oy), sub(bx, ox)))


@always_inline
def _nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


# ------------------------------------------------------------------ acos (Cephes acosf / asinf, in prims form)
@always_inline
def _asin01(x: Float32) -> Float32:
    """asin of x in [0, 1] (Cephes `asinf`: its polynomial on [0, 1/2], the half-angle form above)."""
    var flag = x > Float32(0.5)
    var z: Float32
    var r: Float32
    if flag:
        z = mul(Float32(0.5), sub(Float32(1), x))
        r = sqrtf(z)
    else:
        z = mul(x, x)
        r = x
    var p = add(mul(Float32(4.2163199048e-2), z), Float32(2.4181311049e-2))
    p = add(mul(p, z), Float32(4.5470025998e-2))
    p = add(mul(p, z), Float32(7.4953002686e-2))
    p = add(mul(p, z), Float32(1.6666752422e-1))
    p = add(mul(mul(p, z), r), r)
    if flag:
        p = sub(Float32(1.5707963267948966), add(p, p))
    return p


@always_inline
def _acos01(x: Float32) -> Float32:
    """acos of x in [0, 1] (Cephes `acosf`)."""
    if x > Float32(0.5):
        return mul(Float32(2), _asin01(sqrtf(mul(Float32(0.5), sub(Float32(1), x)))))
    return sub(Float32(1.5707963267948966), _asin01(x))


# ------------------------------------------------------------------ the window
@always_inline
def _rp_box_part(t: Int, g: GA):
    """Block t (RP_BOX_BLOCK points): min / max of x and y (comparisons only)."""
    var n = _w(g, W_N)
    var xy = _f(g, R_XY)
    var lo = t * RP_BOX_BLOCK
    var hi = min(lo + RP_BOX_BLOCK, n)
    var x0 = xy.unsafe_load(2 * lo)
    var x1 = x0
    var y0 = xy.unsafe_load(2 * lo + 1)
    var y1 = y0
    for p in range(lo, hi):
        var x = xy.unsafe_load(2 * p)
        var y = xy.unsafe_load(2 * p + 1)
        if x < x0:
            x0 = x
        if x > x1:
            x1 = x
        if y < y0:
            y0 = y
        if y > y1:
            y1 = y
    var bp = _f(g, R_BOXP)
    bp.unsafe_store(4 * t, x0)
    bp.unsafe_store(4 * t + 1, x1)
    bp.unsafe_store(4 * t + 2, y0)
    bp.unsafe_store(4 * t + 3, y1)


@always_inline
def _rp_box_fin(t: Int, g: GA):
    """ONE item: the blocks folded into the META rectangle (W_WINDOW bbox or hull: the points' box; given: kept)
    and, for a rectangle window, its area."""
    var bp = _f(g, R_BOXP)
    var x0 = bp.unsafe_load(0)
    var x1 = bp.unsafe_load(1)
    var y0 = bp.unsafe_load(2)
    var y1 = bp.unsafe_load(3)
    for b in range(1, _w(g, W_NB)):
        x0 = min(x0, bp.unsafe_load(4 * b))
        x1 = max(x1, bp.unsafe_load(4 * b + 1))
        y0 = min(y0, bp.unsafe_load(4 * b + 2))
        y1 = max(y1, bp.unsafe_load(4 * b + 3))
    var meta = _f(g, R_META)
    if _w(g, W_WINDOW) != RP_WINDOW_GIVEN:
        meta.unsafe_store(M_X0, x0)
        meta.unsafe_store(M_X1, x1)
        meta.unsafe_store(M_Y0, y0)
        meta.unsafe_store(M_Y1, y1)
    if _w(g, W_WINDOW) != RP_WINDOW_HULL:
        meta.unsafe_store(M_AREA_W, mul(sub(meta.unsafe_load(M_X1), meta.unsafe_load(M_X0)),
                                        sub(meta.unsafe_load(M_Y1), meta.unsafe_load(M_Y0))))


@always_inline
def _rp_ykeys(t: Int, g: GA):
    _l(g, R_KEY).unsafe_store(t, (Int64(Int(key(_f(g, R_XY).unsafe_load(2 * t + 1)))) << Int64(31)) | Int64(t))


@always_inline
def _rp_yrank(t: Int, g: GA):
    """Sorted place t (n4 the sorted y keys): its point's y rank, and the point of rank t."""
    var p = Int(_l(g, g.n4).unsafe_load(t) & Int64(0x7FFFFFFF))
    _i(g, R_YR).unsafe_store(p, Int32(t))
    _i(g, R_YP).unsafe_store(t, Int32(p))


@always_inline
def _rp_xkeys(t: Int, g: GA):
    """Point t's (x, y) key: x's total-order word above its y rank (unique: the order is lexicographic)."""
    var x = _f(g, R_XY).unsafe_load(2 * t)
    _l(g, R_KEY).unsafe_store(t, (Int64(Int(key(x))) << Int64(31)) | Int64(Int(_i(g, R_YR).unsafe_load(t))))


@always_inline
def _rp_pt(g: GA, sorted_slot: Int, pos: Int) -> Int:
    var r = Int(_l(g, sorted_slot).unsafe_load(pos) & Int64(0x7FFFFFFF))
    return Int(_i(g, R_YP).unsafe_load(r))


@always_inline
def _rp_hull(t: Int, g: GA):
    """ONE item (serial by nature: Andrew's monotone chain, one pass over the n points in (x, y) order, n4 the
    sorted keys): the hull's vertices counterclockwise into R_HV, their count into W_HULLN's word of R_HIDX
    (R_HIDX[2 n + 1]), the shoelace area about the first vertex into M_AREA_W (hull window)."""
    var n = _w(g, W_N)
    var xy = _f(g, R_XY)
    var h = _i(g, R_HIDX)
    var k = 0
    for pos in range(n):
        var p = _rp_pt(g, g.n4, pos)
        while k >= 2:
            var a = Int(h.unsafe_load(k - 2))
            var b = Int(h.unsafe_load(k - 1))
            if _cross(xy.unsafe_load(2 * a), xy.unsafe_load(2 * a + 1), xy.unsafe_load(2 * b),
                      xy.unsafe_load(2 * b + 1), xy.unsafe_load(2 * p), xy.unsafe_load(2 * p + 1)) > Float32(0):
                break
            k -= 1
        h.unsafe_store(k, Int32(p))
        k += 1
    var lower = k + 1
    var pos = n - 2
    while pos >= 0:
        var p = _rp_pt(g, g.n4, pos)
        while k >= lower:
            var a = Int(h.unsafe_load(k - 2))
            var b = Int(h.unsafe_load(k - 1))
            if _cross(xy.unsafe_load(2 * a), xy.unsafe_load(2 * a + 1), xy.unsafe_load(2 * b),
                      xy.unsafe_load(2 * b + 1), xy.unsafe_load(2 * p), xy.unsafe_load(2 * p + 1)) > Float32(0):
                break
            k -= 1
        h.unsafe_store(k, Int32(p))
        k += 1
        pos -= 1
    var count = k - 1 if k > 1 else k
    var hv = _f(g, R_HV)
    for v in range(count):
        var p = Int(h.unsafe_load(v))
        hv.unsafe_store(2 * v, xy.unsafe_load(2 * p))
        hv.unsafe_store(2 * v + 1, xy.unsafe_load(2 * p + 1))
    h.unsafe_store(2 * n + 1, Int32(count))
    if _w(g, W_WINDOW) == RP_WINDOW_HULL:
        var area = Float32(0)
        if count >= 3:
            var ox = hv.unsafe_load(0)
            var oy = hv.unsafe_load(1)
            for v in range(1, count - 1):
                area = add(area, _cross(ox, oy, hv.unsafe_load(2 * v), hv.unsafe_load(2 * v + 1),
                                        hv.unsafe_load(2 * v + 2), hv.unsafe_load(2 * v + 3)))
        _f(g, R_META).unsafe_store(M_AREA_W, mul(Float32(0.5), area))


@always_inline
def _rp_hull_n(g: GA) -> Int:
    return Int(_i(g, R_HIDX).unsafe_load(2 * _w(g, W_N) + 1))


@always_inline
def _rp_inside(g: GA, x: Float32, y: Float32) -> Bool:
    """(x, y) in the window, its boundary included (Squidpy's `find_simplex >= 0`)."""
    if _w(g, W_WINDOW) != RP_WINDOW_HULL:
        return x >= _m(g, M_X0) and x <= _m(g, M_X1) and y >= _m(g, M_Y0) and y <= _m(g, M_Y1)
    var hv = _f(g, R_HV)
    var h = _rp_hull_n(g)
    for v in range(h):
        var w = v + 1 if v + 1 < h else 0
        if _cross(hv.unsafe_load(2 * v), hv.unsafe_load(2 * v + 1), hv.unsafe_load(2 * w), hv.unsafe_load(2 * w + 1),
                  x, y) < Float32(0):
            return False
    return True


@always_inline
def _rp_border(g: GA, x: Float32, y: Float32) -> Float32:
    """The distance from (x, y) to the window's boundary: the nearest side of the rectangle, or the nearest
    point of the hull's edges."""
    if _w(g, W_WINDOW) != RP_WINDOW_HULL:
        return min(min(sub(x, _m(g, M_X0)), sub(_m(g, M_X1), x)), min(sub(y, _m(g, M_Y0)), sub(_m(g, M_Y1), y)))
    var hv = _f(g, R_HV)
    var h = _rp_hull_n(g)
    var best = bitcast[DType.float32](UInt32(0x7F800000))
    for v in range(h):
        var w = v + 1 if v + 1 < h else 0
        var ax = hv.unsafe_load(2 * v)
        var ay = hv.unsafe_load(2 * v + 1)
        var ex = sub(hv.unsafe_load(2 * w), ax)
        var ey = sub(hv.unsafe_load(2 * w + 1), ay)
        var px = sub(x, ax)
        var py = sub(y, ay)
        var len2 = add(mul(ex, ex), mul(ey, ey))
        var s = Float32(0)
        if len2 > Float32(0):
            s = div(add(mul(px, ex), mul(py, ey)), len2)
            if s < Float32(0):
                s = Float32(0)
            if s > Float32(1):
                s = Float32(1)
        var dx = sub(px, mul(s, ex))
        var dy = sub(py, mul(s, ey))
        var d = sqrtf(add(mul(dx, dx), mul(dy, dy)))
        if d < best:
            best = d
    return best


# ------------------------------------------------------------------ the clusters and the random points
@always_inline
def _rp_ckeys(t: Int, g: GA):
    var n = Int64(_w(g, W_N))
    _l(g, R_KEY).unsafe_store(t, Int64(Int(_i(g, R_CODES).unsafe_load(t))) * n + Int64(t))


@always_inline
def _rp_cgather(t: Int, g: GA):
    """Cluster-ordered place t (n4 the sorted keys): its coordinates and its code."""
    var n = Int64(_w(g, W_N))
    var kv = _l(g, g.n4).unsafe_load(t)
    var p = Int(kv % n)
    _f(g, R_CXY).unsafe_store(2 * t, _f(g, R_XY).unsafe_load(2 * p))
    _f(g, R_CXY).unsafe_store(2 * t + 1, _f(g, R_XY).unsafe_load(2 * p + 1))
    _i(g, R_CC).unsafe_store(t, Int32(Int(kv // n)))


@always_inline
def _rp_cstart(t: Int, g: GA):
    var n = _w(g, W_N)
    _i(g, R_CST).unsafe_store(t, Int32(_lower_bound(_l(g, g.n4), n, Int64(t) * Int64(n))))


@always_inline
def _rp_unit(u: UInt32) -> Float32:
    """A uniform float32 in [0, 1): the draw's top 24 bits times 2^-24 (exact)."""
    return Float32(Int32(Int(u >> UInt32(8)))) * Float32(5.9604644775390625e-08)


@always_inline
def _rp_rand(t: Int, g: GA):
    """Random point t = rl n_obs + j of replicate n4 + rl into R_RXY0 (n5 = 0) or the batch R_RXY (n5 = 1)."""
    var nobs = _w(g, W_NOBS)
    var rl = t // nobs
    var j = t - rl * nobs
    var k = key_join(Int32(_w(g, W_KLO)), Int32(_w(g, W_KHI)))
    var gen = PhiloxState.init(k, position_subsequence(UInt64(g.n4 + rl), UInt64(j)), UInt64(0))
    var x0 = _m(g, M_X0)
    var y0 = _m(g, M_Y0)
    var wx = sub(_m(g, M_X1), x0)
    var wy = sub(_m(g, M_Y1), y0)
    var x = x0
    var y = y0
    for _ in range(RP_MAX_DRAWS):
        x = add(x0, mul(_rp_unit(gen.next_u32()), wx))
        y = add(y0, mul(_rp_unit(gen.next_u32()), wy))
        if _rp_inside(g, x, y):
            break
    var dst = _f(g, R_RXY0) if g.n5 == 0 else _f(g, R_RXY)
    dst.unsafe_store(2 * t, x)
    dst.unsafe_store(2 * t + 1, y)


# ------------------------------------------------------------------ binning
@always_inline
def _rp_hist_bin(g: GA, d: Float32) -> Int:
    """np.histogram's bin of d over the support edges (S edges, S - 1 bins, the last one closed): -1 outside."""
    var s = _w(g, W_S)
    var sup = _f(g, R_SUP)
    if not (d >= sup.unsafe_load(0)) or d > sup.unsafe_load(s - 1):
        return -1
    if d == sup.unsafe_load(s - 1):
        return s - 2
    var a = 0
    var b = s
    while a < b:  # the edges at most d
        var mid = (a + b) // 2
        if sup.unsafe_load(mid) <= d:
            a = mid + 1
        else:
            b = mid
    return a - 1


@always_inline
def _rp_first_above(g: GA, d: Float32, strict: Bool) -> Int:
    """The first radius r_k with d < r_k (strict, Squidpy's L) or d <= r_k (spatstat), S when none."""
    var s = _w(g, W_S)
    var sup = _f(g, R_SUP)
    var a = 0
    var b = s
    while a < b:
        var mid = (a + b) // 2
        var below = sup.unsafe_load(mid) <= d if strict else sup.unsafe_load(mid) < d
        if below:
            a = mid + 1
        else:
            b = mid
    return a


@always_inline
def _rp_count(cnt: IP, at: Int):
    _ = Atomic[Int32].fetch_add(cnt + at, Int32(1))


# ------------------------------------------------------------------ F and G
@always_inline
def _rp_fg(t: Int, g: GA):
    """Observed (cluster c, query q) t = c Q + q: F's random point q, or G's q-th point outside c, against the
    cluster's points: its n_neigh nearest (`knn_sq_item`), every distance into the cluster's histogram."""
    var n = _w(g, W_N)
    var kk = _w(g, W_NN)
    var qn = _w(g, W_NOBS) if _w(g, W_MODE) == RP_MODE_F else n
    var c = t // qn
    var q = t - c * qn
    var cst = _i(g, R_CST)
    var lo = Int(cst.unsafe_load(c))
    var hi = Int(cst.unsafe_load(c + 1))
    var cxy = _f(g, R_CXY)
    var xq: FP
    var row: Int
    if _w(g, W_MODE) == RP_MODE_F:
        xq = _f(g, R_RXY0)
        row = q
    else:
        if q >= n - (hi - lo):
            return  # G: the cluster's own points are not queries (Q = n - n_c of the cluster)
        xq = cxy
        row = q if q < lo else q + (hi - lo)
    var ref = cxy.unsafe_offset(2 * lo).unsafe_origin_cast[MutAnyOrigin]()
    # the item's own scratch words (t k .. t k + k - 1) through the body's `row * k` indexing
    var kd = _f(g, R_KD).unsafe_offset(t * kk - row * kk).unsafe_origin_cast[MutAnyOrigin]()
    var ki = _i(g, R_KI).unsafe_offset(t * kk - row * kk).unsafe_origin_cast[MutAnyOrigin]()
    knn_sq_item(row, xq, ref, kd, ki, n, hi - lo, 2, kk, 0)
    var hist = _i(g, R_HIST)
    var s = _w(g, W_S)
    for j in range(kk):
        var b = _rp_hist_bin(g, identical_sqrt(kd.unsafe_load(row * kk + j)))
        if b >= 0:
            _rp_count(hist, c * s + b)


@always_inline
def _rp_fg_sim(t: Int, g: GA):
    """Simulation (rl, query q) t = rl Q + q: F's observed random point q, or G's q-th cell, against the
    simulation's points: the nearest one, its distance into the simulation's histogram."""
    var n = _w(g, W_N)
    var nobs = _w(g, W_NOBS)
    var qn = nobs if _w(g, W_MODE) == RP_MODE_F else n
    var rl = t // qn
    var q = t - rl * qn
    var xq = _f(g, R_RXY0) if _w(g, W_MODE) == RP_MODE_F else _f(g, R_XY)
    var ref = _f(g, R_RXY).unsafe_offset(2 * rl * nobs).unsafe_origin_cast[MutAnyOrigin]()
    var kd = _f(g, R_KD).unsafe_offset(t - q).unsafe_origin_cast[MutAnyOrigin]()
    var ki = _i(g, R_KI).unsafe_offset(t - q).unsafe_origin_cast[MutAnyOrigin]()
    knn_sq_item(q, xq, ref, kd, ki, qn, nobs, 2, 1, 0)
    var b = _rp_hist_bin(g, identical_sqrt(kd.unsafe_load(q)))
    if b >= 0:
        _rp_count(_i(g, R_SHIST), rl * _w(g, W_S) + b)


# ------------------------------------------------------------------ K and L
@always_inline
def _rp_lpair(t: Int, g: GA):
    """Squidpy's pairs: cluster-ordered point t against the later points of its cluster, each pair's first
    radius above its distance (strict) counted for the cluster."""
    var c = Int(_i(g, R_CC).unsafe_load(t))
    var hi = Int(_i(g, R_CST).unsafe_load(c + 1))
    var cxy = _f(g, R_CXY)
    var s = _w(g, W_S)
    var hist = _i(g, R_HIST)
    for j in range(t + 1, hi):
        var b = _rp_first_above(g, identical_sqrt(sqdist_diff_cell(cxy, cxy, t, j, 2)), True)
        if b < s:
            _rp_count(hist, c * s + b)


@always_inline
def _rp_lpair_sim(t: Int, g: GA):
    """Squidpy's pairs of simulation rl's point i (t = rl n_obs + i) against its later points."""
    var nobs = _w(g, W_NOBS)
    var rl = t // nobs
    var i = t - rl * nobs
    var xy = _f(g, R_RXY).unsafe_offset(2 * rl * nobs).unsafe_origin_cast[MutAnyOrigin]()
    var s = _w(g, W_S)
    var hist = _i(g, R_SHIST)
    for j in range(i + 1, nobs):
        var b = _rp_first_above(g, identical_sqrt(sqdist_diff_cell(xy, xy, i, j, 2)), True)
        if b < s:
            _rp_count(hist, rl * s + b)


@always_inline
def _rp_weight(g: GA, ax: Float32, ay: Float32, bx: Float32, by: Float32, d: Float32) -> Float32:
    """The pair weight e_ij of the correction (module note); the rectangle is META's."""
    var corr = _w(g, W_CORR)
    if corr == RP_CORR_TRANSLATION:
        var w = sub(sub(_m(g, M_X1), _m(g, M_X0)), abs(sub(bx, ax)))
        var h = sub(sub(_m(g, M_Y1), _m(g, M_Y0)), abs(sub(by, ay)))
        return div(_m(g, M_AREA_W), mul(w, h))
    if corr == RP_CORR_ISOTROPIC:
        if not (d > Float32(0)):
            return Float32(1)
        var dl = sub(ax, _m(g, M_X0))
        var dr = sub(_m(g, M_X1), ax)
        var dd = sub(ay, _m(g, M_Y0))
        var du = sub(_m(g, M_Y1), ay)
        var al = _acos01(div(dl, d)) if dl < d else Float32(0)
        var ar = _acos01(div(dr, d)) if dr < d else Float32(0)
        var ad = _acos01(div(dd, d)) if dd < d else Float32(0)
        var au = _acos01(div(du, d)) if du < d else Float32(0)
        var d2 = mul(d, d)
        # the arcs outside the four sides, less the overlap of two arcs at a corner within d
        var outside = mul(Float32(2), add(add(al, ar), add(ad, au)))
        var half = Float32(1.5707963267948966)
        if add(mul(dl, dl), mul(dd, dd)) < d2:
            outside = sub(outside, sub(add(al, ad), half))
        if add(mul(dl, dl), mul(du, du)) < d2:
            outside = sub(outside, sub(add(al, au), half))
        if add(mul(dr, dr), mul(dd, dd)) < d2:
            outside = sub(outside, sub(add(ar, ad), half))
        if add(mul(dr, dr), mul(du, du)) < d2:
            outside = sub(outside, sub(add(ar, au), half))
        var inside = sub(Float32(1), div(outside, mul(Float32(2), _PI)))
        return div(Float32(1), inside)
    return Float32(1)


@always_inline
def _rp_krow_of(g: GA, xy: FP, lo: Int, hi: Int, i: Int, row: FP, bd: FP, at: Int):
    """Point i of the set [lo, hi) of `xy`: its pair weights folded into the radii bins (d <= r, ascending j) at
    row[at S ..], and its border distance at bd[at]."""
    var s = _w(g, W_S)
    for b in range(s):
        row.unsafe_store(at * s + b, Float32(0))
    var ax = xy.unsafe_load(2 * i)
    var ay = xy.unsafe_load(2 * i + 1)
    for j in range(lo, hi):
        if j == i:
            continue
        var d = identical_sqrt(sqdist_diff_cell(xy, xy, i, j, 2))
        var b = _rp_first_above(g, d, False)
        if b < s:
            var w = _rp_weight(g, ax, ay, xy.unsafe_load(2 * j), xy.unsafe_load(2 * j + 1), d)
            row.unsafe_store(at * s + b, add(row.unsafe_load(at * s + b), w))
    bd.unsafe_store(at, _rp_border(g, ax, ay) if _w(g, W_CORR) == RP_CORR_BORDER else Float32(0))


@always_inline
def _rp_krow(t: Int, g: GA):
    """Observed corrected rows: cluster-ordered point t within its cluster."""
    var c = Int(_i(g, R_CC).unsafe_load(t))
    var cst = _i(g, R_CST)
    _rp_krow_of(g, _f(g, R_CXY), Int(cst.unsafe_load(c)), Int(cst.unsafe_load(c + 1)), t, _f(g, R_ROW),
                _f(g, R_BD), t)


@always_inline
def _rp_krow_sim(t: Int, g: GA):
    """Simulated corrected rows: point i of simulation rl (t = rl n_obs + i)."""
    var nobs = _w(g, W_NOBS)
    var rl = t // nobs
    _rp_krow_of(g, _f(g, R_RXY), rl * nobs, (rl + 1) * nobs, t, _f(g, R_SROW), _f(g, R_BD), t)


# ------------------------------------------------------------------ the statistic
@always_inline
def _rp_stat_of(g: GA, k: Int, hist: IP, hrow: Int, row: FP, lo: Int, hi: Int, npts: Int) -> Float32:
    """Radius k's statistic of one set: its counts (hist[hrow S ..]) for F, G and Squidpy's K / L, or its rows
    [lo, hi) of row weights for a correction; npts the set's point count."""
    var s = _w(g, W_S)
    var mode = _w(g, W_MODE)
    var corr = _w(g, W_CORR)
    var area = _m(g, M_AREA)
    if mode == RP_MODE_F or mode == RP_MODE_G:
        if k == 0:
            return Float32(0)
        var total = 0
        var cum = 0
        for b in range(s - 1):
            var v = Int(hist.unsafe_load(hrow * s + b))
            total += v
            if b < k:
                cum += v
        return div(_f32(cum), _f32(total))
    var kval: Float32
    if corr == RP_CORR_SQUIDPY:
        var pairs = 0
        for b in range(k + 1):
            pairs += Int(hist.unsafe_load(hrow * s + b))
        var nall = _f32(_w(g, W_N))
        kval = div(div(mul(Float32(2), _f32(pairs)), nall), div(nall, area))
    elif corr == RP_CORR_BORDER:
        var r = _f(g, R_SUP).unsafe_load(k)
        var num = Float32(0)
        var den = 0
        for i in range(lo, hi):
            if _f(g, R_BD).unsafe_load(i) >= r:
                den += 1
                for b in range(k + 1):
                    num = add(num, row.unsafe_load(i * s + b))
        kval = div(num, mul(_f32(den), div(_f32(npts), area)))
    else:
        var tot = Float32(0)
        for i in range(lo, hi):
            for b in range(k + 1):
                tot = add(tot, row.unsafe_load(i * s + b))
        kval = div(mul(area, tot), mul(_f32(npts), _f32(npts - 1)))
    if mode == RP_MODE_L:
        return sqrtf(div(kval, _PI))
    return kval


@always_inline
def _rp_stat(t: Int, g: GA):
    """Observed (cluster c, radius k) t = c S + k."""
    var s = _w(g, W_S)
    var c = t // s
    var k = t - c * s
    var cst = _i(g, R_CST)
    var lo = Int(cst.unsafe_load(c))
    var hi = Int(cst.unsafe_load(c + 1))
    _f(g, R_OBS).unsafe_store(t, _rp_stat_of(g, k, _i(g, R_HIST), c, _f(g, R_ROW), lo, hi, hi - lo))


@always_inline
def _rp_stat_sim(t: Int, g: GA):
    """Simulation (rl, radius k) t = rl S + k of the batch starting at simulation n4 (0-based)."""
    var s = _w(g, W_S)
    var nobs = _w(g, W_NOBS)
    var rl = t // s
    var k = t - rl * s
    var v = _rp_stat_of(g, k, _i(g, R_SHIST), rl, _f(g, R_SROW), rl * nobs, (rl + 1) * nobs, nobs)
    _f(g, R_SIMS).unsafe_store((g.n4 + rl) * s + k, v)


@always_inline
def _rp_pval(t: Int, g: GA):
    """(cluster, radius) t: (1 + the simulations at least the observed value) / (n_sims + 1), then
    min(p, 1 - p) (Squidpy), simulations ascending."""
    var s = _w(g, W_S)
    var k = t % s
    var nsim = _w(g, W_NSIM)
    var obs = _f(g, R_OBS).unsafe_load(t)
    var cnt = 1
    for r in range(nsim):
        if _f(g, R_SIMS).unsafe_load(r * s + k) >= obs:
            cnt += 1
    var p = div(_f32(cnt), _f32(nsim + 1))
    var q = sub(Float32(1), p)
    _f(g, R_PV).unsafe_store(t, q if q < p else p)


@always_inline
def rp_item[S: Int](t: Int, g: GA):
    """Stage S's item t (stages RP_BASE .. RP_END - 1)."""
    comptime if S == RP_BOX_PART:
        _rp_box_part(t, g)
    elif S == RP_BOX_FIN:
        _rp_box_fin(t, g)
    elif S == RP_YKEYS:
        _rp_ykeys(t, g)
    elif S == RP_YRANK:
        _rp_yrank(t, g)
    elif S == RP_XKEYS:
        _rp_xkeys(t, g)
    elif S == RP_HULL:
        _rp_hull(t, g)
    elif S == RP_CKEYS:
        _rp_ckeys(t, g)
    elif S == RP_CGATHER:
        _rp_cgather(t, g)
    elif S == RP_CSTART:
        _rp_cstart(t, g)
    elif S == RP_RAND:
        _rp_rand(t, g)
    elif S == RP_FG:
        _rp_fg(t, g)
    elif S == RP_FG_SIM:
        _rp_fg_sim(t, g)
    elif S == RP_LPAIR:
        _rp_lpair(t, g)
    elif S == RP_LPAIR_SIM:
        _rp_lpair_sim(t, g)
    elif S == RP_KROW:
        _rp_krow(t, g)
    elif S == RP_KROW_SIM:
        _rp_krow_sim(t, g)
    elif S == RP_STAT:
        _rp_stat(t, g)
    elif S == RP_STAT_SIM:
        _rp_stat_sim(t, g)
    elif S == RP_PVAL:
        _rp_pval(t, g)
    elif S == RP_ZERO:
        _i(g, g.n4).unsafe_store(t, Int32(0))


# ------------------------------------------------------------------ the driver (both columns)
@fieldwise_init
struct RipleyRequest(Copyable, Movable):
    """One `ripley` call (the descriptor words of `rp_request_of`): the points (n x 2 float32), their cluster
    codes (n int32 in [0, K)), the mode, n_neigh, the simulations and their points, the support (S radii,
    given or `n_steps` from 0 to max_dist), the correction, the window, the seed, and the caller's outputs
    (observed K x S, simulated n_sims x S, p-values K x S, the support S, float32; meta M_WORDS float32; info
    RP_INFO_WORDS int32)."""
    var coords: Int
    var codes: Int
    var support_in: Int
    var out_obs: Int
    var out_sims: Int
    var out_pv: Int
    var out_support: Int
    var out_meta: Int
    var info: Int
    var n: Int
    var k: Int
    var mode: Int
    var n_neigh: Int
    var n_sims: Int
    var n_obs: Int
    var steps: Int
    var has_support: Bool
    var seed: Int
    var corr: Int
    var window: Int
    var max_dist: Float64
    var area: Float64
    var wx0: Float64
    var wx1: Float64
    var wy0: Float64
    var wy1: Float64


def rp_batch(request: RipleyRequest) -> Int:
    """Simulations per batch: as many as RP_BATCH_WORDS hold (points, k-NN scratch, rows, counts), at least
    one, at most n_sims (a memory bound)."""
    var s = request.steps
    var per = 2 * request.n_obs + 2 * max(request.n_obs, request.n) + s
    if request.corr != RP_CORR_SQUIDPY:
        per += request.n_obs * (s + 1)
    var b = RP_BATCH_WORDS // max(per, 1)
    return max(1, min(b, max(request.n_sims, 1)))


def _rp_layout(mut lb: Lay, request: RipleyRequest, batch: Int):
    var n = request.n
    var s = request.steps
    var nobs = request.n_obs
    var kk = request.n_neigh
    var corr = request.corr != RP_CORR_SQUIDPY
    var fg = request.mode == RP_MODE_F or request.mode == RP_MODE_G
    var nb = (n + RP_BOX_BLOCK - 1) // RP_BOX_BLOCK
    var obs_q = request.k * (nobs if request.mode == RP_MODE_F else n) * kk
    var sim_q = batch * (nobs if request.mode == RP_MODE_F else n)
    lb.f(R_XY, 2 * n)
    lb.f(R_BOXP, 4 * nb)
    lb.f(R_HV, 2 * (n + 1))
    lb.f(R_META, M_WORDS)
    lb.f(R_SUP, s)
    lb.f(R_CXY, 2 * n)
    lb.f(R_RXY0, 2 * nobs if request.mode == RP_MODE_F else 1)
    lb.f(R_RXY, 2 * batch * nobs)
    lb.f(R_KD, max(obs_q, sim_q) if fg else 1)
    lb.f(R_ROW, n * s if corr else 1)
    lb.f(R_SROW, batch * nobs * s if corr else 1)
    lb.f(R_BD, max(n, batch * nobs) if corr else 1)
    lb.f(R_OBS, request.k * s)
    lb.f(R_SIMS, max(request.n_sims, 1) * s)
    lb.f(R_PV, request.k * s)
    lb.i(R_PAR, W_WORDS)
    lb.i(R_INFO, RP_INFO_WORDS)
    lb.i(R_CODES, n)
    lb.i(R_CST, request.k + 1)
    lb.i(R_CC, n)
    lb.i(R_KI, max(obs_q, sim_q) if fg else 1)
    lb.i(R_HIST, request.k * s)
    lb.i(R_SHIST, batch * s)
    lb.i(R_HIDX, 2 * n + 2)
    lb.i(R_YR, n)
    lb.i(R_YP, n)
    lb.l(R_KEY, n)
    lb.l(R_KEY2, n)


def _rp_info(request: RipleyRequest, word: Int, value: Int):
    IPU(unsafe_from_address=request.info).unsafe_store(word, Int32(value))


def rp_drive[E: GExec](mut ex: E, request: RipleyRequest) raises:
    """The whole statistic on one column (module note). The info words name a refusal, else 0."""
    var n = request.n
    var kc = request.k
    var s = request.steps
    var nobs = request.n_obs
    var fg = request.mode == RP_MODE_F or request.mode == RP_MODE_G
    var batch = rp_batch(request)
    var lb = Lay(R_NSLOT)
    _rp_layout(lb, request, batch)
    var g = ex.alloc(lb)
    _rp_info(request, 0, RP_REFUSE_NONE)
    _rp_info(request, 1, 0)
    var key = resample_key(UInt64(request.seed), RP_KIND)
    var nb = (n + RP_BOX_BLOCK - 1) // RP_BOX_BLOCK
    var par = List[Int32](length=W_WORDS, fill=Int32(0))
    par[W_N] = Int32(n)
    par[W_K] = Int32(kc)
    par[W_MODE] = Int32(request.mode)
    par[W_NN] = Int32(request.n_neigh)
    par[W_NSIM] = Int32(request.n_sims)
    par[W_NOBS] = Int32(nobs)
    par[W_S] = Int32(s)
    par[W_CORR] = Int32(request.corr)
    par[W_WINDOW] = Int32(request.window)
    par[W_KLO] = key_lo(key)
    par[W_KHI] = key_hi(key)
    par[W_NB] = Int32(nb)
    ex.up_i(R_PAR, Int(par.unsafe_ptr()), W_WORDS)
    var meta = List[Float32](length=M_WORDS, fill=Float32(0))
    meta[M_X0] = Float32(request.wx0)
    meta[M_X1] = Float32(request.wx1)
    meta[M_Y0] = Float32(request.wy0)
    meta[M_Y1] = Float32(request.wy1)
    ex.up_f(R_META, Int(meta.unsafe_ptr()), M_WORDS)
    ex.up_f(R_XY, request.coords, 2 * n)
    ex.up_i(R_CODES, request.codes, n)
    var q = g
    # the window: the points' box, then the hull (Squidpy's window; also the border correction's edges)
    var bq = q
    ex.run(RP_BOX_PART, nb, bq)
    ex.run(RP_BOX_FIN, 1, bq)
    if request.window == RP_WINDOW_HULL:
        ex.run(RP_YKEYS, n, q)
        var yk = gp_sort(ex, g, R_KEY, R_KEY2, n)
        var yq = q
        yq.n4 = yk
        ex.run(RP_YRANK, n, yq)
        ex.run(RP_XKEYS, n, q)
        var xk = gp_sort(ex, g, R_KEY, R_KEY2, n)
        var hq = q
        hq.n4 = xk
        ex.run(RP_HULL, 1, hq)
    var got = ex.get_fs(R_META, M_WORDS)
    var area_w = Float64(got[M_AREA_W])
    if not (area_w > 0.0):
        _rp_info(request, 0, RP_REFUSE_AREA)
        return
    var area = request.area if request.area > 0.0 else area_w
    var max_dist = request.max_dist if request.max_dist >= 0.0 else sqrt(area / 2.0)
    # the support: given, or numpy's linspace(0, max_dist, n_steps) in float64, rounded once to float32
    var sup = List[Float32](length=max(s, 1), fill=Float32(0))
    if request.has_support:
        ex.up_f(R_SUP, request.support_in, s)
        sup = ex.get_fs(R_SUP, s)
        for k in range(s):  # driver-loop: over the support grid (a parameter): finite, >= 0, non-decreasing
            if not (sup[k] >= Float32(0)) or sup[k] > Float32(3.0e38) or (k > 0 and sup[k] < sup[k - 1]):
                _rp_info(request, 0, RP_REFUSE_SUPPORT)
                _rp_info(request, 1, k)
                return
    else:
        var step = max_dist / Float64(s - 1) if s > 1 else 0.0
        for k in range(s):  # driver-loop: over the support grid (n_steps, a parameter)
            sup[k] = Float32(Float64(k) * step)
        if s > 1:
            sup[s - 1] = Float32(max_dist)
        ex.up_f(R_SUP, Int(sup.unsafe_ptr()), s)
    if request.corr == RP_CORR_ISOTROPIC:
        var short = min(Float64(got[M_X1]) - Float64(got[M_X0]), Float64(got[M_Y1]) - Float64(got[M_Y0]))
        if Float64(sup[s - 1]) > short / 2.0:
            _rp_info(request, 0, RP_REFUSE_ISO)
            return
    meta = got.copy()
    meta[M_AREA] = Float32(area)
    meta[M_MAXD] = Float32(max_dist)
    ex.up_f(R_META, Int(meta.unsafe_ptr()), M_WORDS)
    # the clusters in order
    ex.run(RP_CKEYS, n, q)
    var ck = gp_sort(ex, g, R_KEY, R_KEY2, n)
    var cq = q
    cq.n4 = ck
    ex.run(RP_CGATHER, n, cq)
    ex.run(RP_CSTART, kc + 1, cq)
    if fg:
        var cst = ex.get_is(R_CST, kc + 1)
        for c in range(kc):  # driver-loop: over the clusters' sizes (a refusal before any search)
            if Int(cst[c + 1]) - Int(cst[c]) < request.n_neigh:
                _rp_info(request, 0, RP_REFUSE_NEIGH)
                _rp_info(request, 1, c)
                return
    # the observed statistic
    var zq = q
    zq.n4 = R_HIST
    ex.run(RP_ZERO, kc * s, zq)
    if request.mode == RP_MODE_F:
        var rq = q
        rq.n4 = 0
        rq.n5 = 0
        ex.run(RP_RAND, nobs, rq)
        ex.run(RP_FG, kc * nobs, q)
    elif request.mode == RP_MODE_G:
        ex.run(RP_FG, kc * n, q)
    elif request.corr == RP_CORR_SQUIDPY:
        ex.run(RP_LPAIR, n, q)
    else:
        ex.run(RP_KROW, n, q)
    ex.run(RP_STAT, kc * s, q)
    # the simulations, in batches (a memory bound); every batch's items are independent
    var r0 = 0
    while r0 < request.n_sims:  # driver-loop: over batches of simulations (rp_batch, a memory bound)
        var bsz = min(batch, request.n_sims - r0)
        var rq = q
        rq.n4 = 1 + r0
        rq.n5 = 1
        ex.run(RP_RAND, bsz * nobs, rq)
        var hz = q
        hz.n4 = R_SHIST
        ex.run(RP_ZERO, bsz * s, hz)
        if fg:
            ex.run(RP_FG_SIM, bsz * (nobs if request.mode == RP_MODE_F else n), q)
        elif request.corr == RP_CORR_SQUIDPY:
            ex.run(RP_LPAIR_SIM, bsz * nobs, q)
        else:
            ex.run(RP_KROW_SIM, bsz * nobs, q)
        var sq = q
        sq.n4 = r0
        ex.run(RP_STAT_SIM, bsz * s, sq)
        r0 += bsz
    ex.run(RP_PVAL, kc * s, q)
    ex.down_f(R_OBS, request.out_obs, kc * s)
    ex.down_f(R_SIMS, request.out_sims, request.n_sims * s)
    ex.down_f(R_PV, request.out_pv, kc * s)
    ex.down_f(R_SUP, request.out_support, s)
    ex.down_f(R_META, request.out_meta, M_WORDS)


def rp_request_of(a: List[Int], p: List[Int], f: List[Float64]) raises -> RipleyRequest:
    """The descriptor operation `spatial_ripley`'s words (x_neighbors/native_descriptor_aux_*.mojo, aux 26):
    addresses (coords, codes, support in, out observed, out simulated, out p-values, out support, out meta,
    info), ints (n, K, mode, n_neigh, n_sims, n_obs, n_steps, has_support, seed, correction, window), floats
    (max_dist (< 0: Squidpy's default), area (<= 0: the window's), the window rectangle x0, x1, y0, y1). Without
    a given support its address is any valid address (never read)."""
    for w in range(9):  # driver-loop: over the operation's fixed address words
        if a[w] == 0:
            raise Error("x_neighbors: null buffer address")
    for w in range(9):  # driver-loop: over the operation's size words (the correction word may be -1)
        if p[w] < 0:
            raise Error("x_neighbors: a negative size was passed")
    if p[0] < 1 or p[1] < 1 or p[2] > RP_MODE_K or p[5] < 1 or p[6] < 2 or p[9] < RP_CORR_SQUIDPY or \
            p[9] > RP_CORR_TRANSLATION or p[10] > RP_WINDOW_GIVEN:
        raise Error("x_neighbors: spatial_ripley: an invalid word was passed")
    return RipleyRequest(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], p[0], p[1], p[2], p[3], p[4], p[5],
                         p[6], p[7] != 0, p[8], p[9], p[10], f[0], f[1], f[2], f[3], f[4], f[5])
