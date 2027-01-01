# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
                 sorts (`gp_sort`, the y rank breaking x ties), then ONE item runs Andrew's monotone chain and the
                 shoelace area (RP_HULL: the chain is serial by nature, each step pops what the next point shows
                 is not convex). Lane spatial-4: above one block of 1024 sorted points, every block runs the
                 chain as its own item (RF_HBLK) and flags its chain's points (a vertex of the whole hull is a
                 vertex of its block's hull), a scan keeps them in order, and the one chain walks only those
                 (RF_HULL: about 2 % of the points). Or the bounding box of the points, or a given rectangle.
                 The area of the intensity is the window's unless `area` is given; `max_dist` defaults to
                 sqrt(area / 2) (Squidpy).
  the clusters   unique (code, point) keys sorted: the points in cluster order with each cluster's start.
  random points  point j of replicate r: uniform in the window's bounding box from its own Philox stream
                 (`resample_key(seed, RP_KIND)`, subsequence (r, j), core/philox.mojo), redrawn until it lies in
                 the window (Squidpy's `_ppp` rejection); replicate 0 is mode F's observed sample, 1 .. n_sims the
                 simulations. Every cluster and every simulation is measured from that one sample; Squidpy draws
                 another for each cluster and measures the simulations from the last cluster's, so there a
                 cluster's F depends on the clusters before it.
                 A replicate is a pure function of (seed, r), so batches, workers and devices do not change it.
  F, G           each query point's n_neigh (observed) or 1 (simulated) nearest points by
                 x_neighbors/items.mojo `knn_sq_item` (the image's exact k-NN body), every distance counted into
                 np.histogram's bins over the support (integer atomics); the statistic is the cumulative fraction
                 [0, cumsum(counts) / counts.sum()] (Squidpy's `_f_g_function`).
  K, L           Squidpy's estimator without a correction (`edge_correction=None`): the pairs i < j of the cluster
                 at distance at most each radius, K = (2 pairs / N) / (N / area) with N every cell, L = sqrt(K / pi).
                 With a correction (spatstat): one item per point folds its row of pair weights e_ij into the
                 radii bins (d_ij <= r), then K(r) = area / (n (n - 1)) sum_ij e_ij ('none': 1; 'isotropic':
                 the inverse of the fraction of the circle through j about i inside the rectangle; 'translation':
                 area / ((W - |dx|) (H - |dy|))), or, 'border', the reduced sample sum over the points at least r
                 from the window's edge divided by their count and by n / area. Every correction weight is
                 trimmed to 100 (spatstat's `maxedgewt`; lane spatial-3): a translation pair spanning the
                 whole window weighs 100, not inf.
  the K / L grid lane spatial-3: with a given support or max_dist, when the last radius's rings hold fewer
                 cells than half a set's points (`rp_grid_pays`), the pairs come from spatial_par's cell grid
                 (one per set: the observed points, each simulation) instead of every pair; the same counts.
  F, G grid      lane spatial-4: a nearest distance beyond the last radius falls in no bin, so the queries
                 take spatial_par's grid k-NN (`grid_knn_of`, the graph's search and its `sqeuclidean_rows`
                 values) stopped at the k-th distance or at the last radius, whichever comes first: every point
                 within that radius is visited, so the counts are the brute force's. Each cluster has its own
                 grid over the window's box (its cell side from its own count) and the simulations the batch
                 grids of K / L; a set whose grid does not pay (`rp_fg_grid_pays`, about 120 points for one
                 neighbour) keeps the brute force (`knn_sq_item`) in the same stage.
  p-values       per (cluster, radius): (1 + the simulations at least the observed value) / (n_sims + 1), then
                 min(p, 1 - p) (Squidpy).
"""
from std.atomic import Atomic
from std.math import sqrt
from std.memory import bitcast
from x_neighbors.items import FP, IP, knn_sq_item
from x_neighbors.graph_par import GA, GExec, Lay, LP, IPU, FPU, gp_sort
from x_neighbors.graph_par import gp_scan, gp_scan_blocks
from x_neighbors.spatial_par import _f, _i, _l, _lower_bound
from x_neighbors.spatial_par import (
    SG_END, SP_RING_MARGIN, _cell_axis, _ring_cells, _ring_cell_of, _ring_last_of, _stop_of, _sp_grid, _sp_cells_max,
    first_radius_within,
)
from x_neighbors.spatial_par import SD_END, grid_knn_of
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows  # lane w530-t3: the one distance body
from neighbors.impl.distance.detail.distance_cells import (  # another metric's (THE METRIC'S STAGES)
    PD_CHEBYSHEV, PD_CORRELATION, PD_EUCLIDEAN, PD_SQEUCLIDEAN, pair_distance,
)
from core.nan_canon import nan_f32 as _nan
from core.philox import PhiloxState
from checks.numerics import identical_sqrt
from x_prep.common import key
from x_prep.prims import add, sub, mul, div, sqrtf
from x_prep.markers import _f32
from core.resample_index_map import resample_key, key_join, key_lo, key_hi, position_subsequence
from x_neighbors.spatial_autocorr import SA_END
from x_neighbors.spatial_stats_words import (
    RP_MODE_F, RP_MODE_G, RP_MODE_L, RP_MODE_K, RP_CORR_SQUIDPY, RP_CORR_NONE, RP_CORR_BORDER, RP_CORR_ISOTROPIC,
    RP_CORR_TRANSLATION, RP_WINDOW_HULL, RP_WINDOW_BBOX, RP_WINDOW_GIVEN, RP_INFO_WORDS, RP_REFUSE_NONE,
    RP_REFUSE_AREA, RP_REFUSE_NEIGH, RP_REFUSE_ISO, RP_REFUSE_SUPPORT, M_AREA_W, M_AREA, M_MAXD, M_X0, M_X1, M_Y0,
    M_Y1, M_WORDS, RP_NORM_FIRST, RP_NORM_LAST, ripley_correction_serves,
)

# ------------------------------------------------------------------ words (the public ones: spatial_stats_words.mojo)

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
# lane spatial-3 (2026-11-29): the cell grids of the K / L pairs (module note "grid")
comptime R_GKEY = 28     # l: the observed points' (cell, point) keys (n)
comptime R_GKEY2 = 29
comptime R_GPERM = 30    # i: the cluster-ordered points in (cell, point) order (n)
comptime R_GCS = 31      # i: the observed grid's cell starts (cells + 1)
comptime R_SKEY = 32     # l: a batch's (simulation, cell, point) keys (B n_obs)
comptime R_SKEY2 = 33
comptime R_SPERM = 34    # i: a batch's points (their R_RXY index) in that order (B n_obs)
comptime R_SCS = 35      # i: a batch's cell starts (B cells + 1)
comptime R_GPAR = 36     # f: the observed and the simulated grids' cell sides
# lane spatial-4 (2026-11-29): F and G on the cell grid (module note "F, G"), the hull in blocks ("the window")
comptime R_FGI = 37      # i: per cluster its F / G grid's columns, rows, first cell, whether it pays (4 K + 1)
comptime R_FGF = 38      # f: per cluster its F / G grid's cell side (K)
comptime R_HSTK = 39     # i: the hull blocks' chains (2 n + 2 blocks + 2)
comptime R_HFLAG = 40    # i: per sorted place 1 when on its block's chain, scanned in place (n + 1)
comptime R_HFLAGP = 41   # i: the scan's parts
comptime R_HSUB = 42     # i: the kept sorted places in order (n)
comptime R_NSLOT = 43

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
comptime W_GX = 13       # lane spatial-3: the observed grid's columns, rows
comptime W_GY = 14
comptime W_SGX = 15      # the simulated grids' columns, rows
comptime W_SGY = 16
comptime W_COUNTED = 17   # 1: edge_correction 'none' under another metric, from the pairs' counts (`_rm_pairs`)
comptime W_WORDS = 18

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

# lane spatial-3 (2026-11-29): the K / L pairs' grid stages, a range after spatial_par's third chain (the
# executors' fourth chain, x_neighbors/spatial_stats.mojo SS_GRID_FIRST), so no older stage pays their compares
comptime RG_BASE = SG_END
comptime RG_KEYS = RG_BASE + 0
comptime RG_PERM = RG_BASE + 1
comptime RG_CSTART = RG_BASE + 2
comptime RG_LPAIR = RG_BASE + 3
comptime RG_KROW = RG_BASE + 4
comptime RG_SKEYS = RG_BASE + 5
comptime RG_SPERM = RG_BASE + 6
comptime RG_SCSTART = RG_BASE + 7
comptime RG_LPAIR_SIM = RG_BASE + 8
comptime RG_KROW_SIM = RG_BASE + 9
comptime RG_END = RG_BASE + 10

# lane spatial-4 (2026-11-29): F and G on the grids and the hull's blocks, a range after spatial_par's 3-D
# Delaunay stages (the executors' sixth chain, x_neighbors/spatial_stats.mojo SS_LATE_FIRST), so no older stage
# pays their compares
comptime RF_BASE = SD_END
comptime RF_KEYS = RF_BASE + 0
comptime RF_FG = RF_BASE + 1
comptime RF_FG_SIM = RF_BASE + 2
comptime RF_HBLK = RF_BASE + 3
comptime RF_HKEEP = RF_BASE + 4
comptime RF_HULL = RF_BASE + 5
# lane w1012: another metric's distances, two stages a metric (RM_BASE + 2 slot: the nearest points of F and G; + 1: the
# pairs of L and K), RM_METRICS of them, then the corrected rows of L and K (RM_ROWS + slot) for the first RM_NORMS of them,
# at the end of the same range
comptime RM_BASE = RF_BASE + 6
comptime RM_METRICS = 15
comptime RM_ROWS = RM_BASE + 2 * RM_METRICS
comptime RM_NORMS = 3
"""The metrics that are a function of the pair's difference and whose balls are bounded: sqeuclidean, cityblock, chebyshev
(`_rm_code` of the slots 0 .. 2), which the 'border' and 'translation' corrections take."""
comptime RF_END = RM_ROWS + RM_NORMS

comptime RF_HULL_BLOCK = 1024
"""Sorted points per hull block (module note "the window"): a block's chain is one item."""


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
def _rp_hblk(t: Int, g: GA):
    """Hull block t (lane spatial-4; RF_HULL_BLOCK sorted places, n4 the sorted keys): Andrew's monotone chain
    over the block's points (`_rp_hull`'s statements; its stack holds (point, place) pairs in the block's own
    words of R_HSTK), every place on the block's lower or upper chain flagged 1 in R_HFLAG, the others 0. A
    vertex of the hull of every point is a vertex of the hull of its block, so the flagged places hold the
    whole hull; the blocks are independent items."""
    var n = _w(g, W_N)
    var lo = t * RF_HULL_BLOCK
    var hi = min(lo + RF_HULL_BLOCK, n)
    var xy = _f(g, R_XY)
    var fl = _i(g, R_HFLAG)
    var h = _i(g, R_HSTK).unsafe_offset(4 * (lo + t)).unsafe_origin_cast[MutAnyOrigin]()
    for pos in range(lo, hi):
        fl.unsafe_store(pos, Int32(0))
    var k = 0
    for pos in range(lo, hi):
        var p = _rp_pt(g, g.n4, pos)
        while k >= 2:
            var a = Int(h.unsafe_load(2 * (k - 2)))
            var b = Int(h.unsafe_load(2 * (k - 1)))
            if _cross(xy.unsafe_load(2 * a), xy.unsafe_load(2 * a + 1), xy.unsafe_load(2 * b),
                      xy.unsafe_load(2 * b + 1), xy.unsafe_load(2 * p), xy.unsafe_load(2 * p + 1)) > Float32(0):
                break
            k -= 1
        h.unsafe_store(2 * k, Int32(p))
        h.unsafe_store(2 * k + 1, Int32(pos))
        k += 1
    var lower = k + 1
    var w = hi - 2
    while w >= lo:
        var p = _rp_pt(g, g.n4, w)
        while k >= lower:
            var a = Int(h.unsafe_load(2 * (k - 2)))
            var b = Int(h.unsafe_load(2 * (k - 1)))
            if _cross(xy.unsafe_load(2 * a), xy.unsafe_load(2 * a + 1), xy.unsafe_load(2 * b),
                      xy.unsafe_load(2 * b + 1), xy.unsafe_load(2 * p), xy.unsafe_load(2 * p + 1)) > Float32(0):
                break
            k -= 1
        h.unsafe_store(2 * k, Int32(p))
        h.unsafe_store(2 * k + 1, Int32(w))
        k += 1
        w -= 1
    for e in range(k):
        fl.unsafe_store(Int(h.unsafe_load(2 * e + 1)), Int32(1))


@always_inline
def _rp_hkeep(t: Int, g: GA):
    """Sorted place t (R_HFLAG scanned): a flagged place into its rank of R_HSUB (ascending: the kept places in
    (x, y) order)."""
    var fl = _i(g, R_HFLAG)
    var at = Int(fl.unsafe_load(t))
    if Int(fl.unsafe_load(t + 1)) > at:
        _i(g, R_HSUB).unsafe_store(at, Int32(t))


@always_inline
def _rp_hull[LISTED: Bool = False](t: Int, g: GA):
    """ONE item (n4 the sorted keys): Andrew's monotone chain over the n points in (x, y) order (RP_HULL), or,
    LISTED (lane spatial-4, RF_HULL), over the sorted places the hull blocks kept (R_HSUB, their count
    R_HFLAG[n]): the hull's vertices counterclockwise into R_HV, their count into W_HULLN's word of R_HIDX
    (R_HIDX[2 n + 1]), the shoelace area about the first vertex into M_AREA_W (hull window). The chain is serial
    by nature (each step pops what the next point shows is not convex), so above one block the driver runs it
    over the blocks' chains (`_rp_hblk`, parallel over blocks: a block of 1024 points keeps about the twenty of
    its own hull) instead of over all n points; the hull is the same, every vertex of the whole hull being on
    its block's chain. One block (n <= 1024) runs the chain over the points as before."""
    var n = _w(g, W_N)
    var xy = _f(g, R_XY)
    var h = _i(g, R_HIDX)
    var m = n
    var sub = h
    comptime if LISTED:
        m = Int(_i(g, R_HFLAG).unsafe_load(n))
        sub = _i(g, R_HSUB)
    var k = 0
    for i in range(m):
        var pos = i
        comptime if LISTED:
            pos = Int(sub.unsafe_load(i))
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
    var j = m - 2
    while j >= 0:
        var pos = j
        comptime if LISTED:
            pos = Int(sub.unsafe_load(j))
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
        j -= 1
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
def _rp_first_radius[SQUARED: Bool = True](g: GA, d: Float32) -> Int:
    """The first radius r_k with d <= r_k (spatstat, and Squidpy's L, whose KDTree.two_point_correlation counts the
    pairs with distance at most r; api-gaps-sc 2026-11-29, squidpy gr/_ripley.py:230, sklearn
    neighbors/_binary_tree.pxi.tp:1558-1560 and :2335), S when none; a euclidean pair (SQUARED) is given and decided by
    its squared distance."""
    return first_radius_within[SQUARED](_f(g, R_SUP), 0, _w(g, W_S), d)


@always_inline
def _rp_count(cnt: IP, at: Int):
    _ = Atomic[Int32].fetch_add(cnt.unsafe_offset(at), Int32(1))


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
    var refp = cxy.unsafe_offset(2 * lo).unsafe_origin_cast[MutAnyOrigin]()
    # the item's own scratch words (t k .. t k + k - 1) through the body's `row * k` indexing
    var kd = _f(g, R_KD).unsafe_offset(t * kk - row * kk).unsafe_origin_cast[MutAnyOrigin]()
    var ki = _i(g, R_KI).unsafe_offset(t * kk - row * kk).unsafe_origin_cast[MutAnyOrigin]()
    knn_sq_item(row, xq, refp, kd, ki, n, hi - lo, 2, kk, 0)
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
    var refp = _f(g, R_RXY).unsafe_offset(2 * rl * nobs).unsafe_origin_cast[MutAnyOrigin]()
    var kd = _f(g, R_KD).unsafe_offset(t - q).unsafe_origin_cast[MutAnyOrigin]()
    var ki = _i(g, R_KI).unsafe_offset(t - q).unsafe_origin_cast[MutAnyOrigin]()
    knn_sq_item(q, xq, refp, kd, ki, qn, nobs, 2, 1, 0)
    var b = _rp_hist_bin(g, identical_sqrt(kd.unsafe_load(q)))
    if b >= 0:
        _rp_count(_i(g, R_SHIST), rl * _w(g, W_S) + b)


# ------------------------------------------------------------------ F and G on the grids (lane spatial-4)
# A query's histogram takes only its nearest distances up to the support's last radius, so the search is
# x_neighbors/spatial_par.mojo `grid_knn_of` (the graph's grid k-NN, the same `sqeuclidean_rows` values)
# CAPPED at that radius: every point within it is visited, so the k nearest among them, the only ones that
# reach a bin, are the brute force's. Each cluster has its own grid over the window's box (its cells from its
# own count, `_rp_grid_dims`), the simulations the K / L batch grids; a cluster whose grid does not pay
# (`rp_fg_grid_pays`) keeps the brute force inside the same stage.
@always_inline
def _rp_fkeys(t: Int, g: GA):
    """Cluster-ordered point t's unique (cell, point) key in its cluster's F / G grid (cells after the earlier
    clusters')."""
    var n = _w(g, W_N)
    var c = Int(_i(g, R_CC).unsafe_load(t))
    var fgi = _i(g, R_FGI)
    var cxy = _f(g, R_CXY)
    var gx = Int(fgi.unsafe_load(4 * c))
    var cell = _rp_gcell(cxy.unsafe_load(2 * t), cxy.unsafe_load(2 * t + 1), _m(g, M_X0), _m(g, M_Y0),
                         _f(g, R_FGF).unsafe_load(c), gx, Int(fgi.unsafe_load(4 * c + 1)))
    _l(g, R_GKEY).unsafe_store(t, Int64(Int(fgi.unsafe_load(4 * c + 2)) + cell) * Int64(n) + Int64(t))


@always_inline
def _rp_fg_grid(t: Int, g: GA):
    """`_rp_fg` (the same items, the same counts) from cluster c's grid when it pays, else `_rp_fg` itself."""
    var n = _w(g, W_N)
    var kk = _w(g, W_NN)
    var qn = _w(g, W_NOBS) if _w(g, W_MODE) == RP_MODE_F else n
    var c = t // qn
    var q = t - c * qn
    var fgi = _i(g, R_FGI)
    if Int(fgi.unsafe_load(4 * c + 3)) == 0:
        _rp_fg(t, g)
        return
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
            return  # G: the cluster's own points are not queries
        xq = cxy
        row = q if q < lo else q + (hi - lo)
    var gx = Int(fgi.unsafe_load(4 * c))
    var gy = Int(fgi.unsafe_load(4 * c + 1))
    var h = _f(g, R_FGF).unsafe_load(c)
    var s = _w(g, W_S)
    var kd = _f(g, R_KD)
    grid_knn_of[2, True](xq, row, cxy, -1, kk, kd, _i(g, R_KI), t, _i(g, R_GCS), Int(fgi.unsafe_load(4 * c + 2)),
                         _i(g, R_GPERM), _cell_axis(xq.unsafe_load(2 * row), _m(g, M_X0), h, gx),
                         _cell_axis(xq.unsafe_load(2 * row + 1), _m(g, M_Y0), h, gy), 0, gx, gy, 1, h,
                         _f(g, R_SUP).unsafe_load(s - 1))
    var hist = _i(g, R_HIST)
    for j in range(kk):
        var b = _rp_hist_bin(g, identical_sqrt(kd.unsafe_load(t * kk + j)))
        if b >= 0:
            _rp_count(hist, c * s + b)


@always_inline
def _rp_fg_sim_grid(t: Int, g: GA):
    """`_rp_fg_sim` from simulation rl's grid (the K / L batch grid: R_SCS, R_SPERM, R_GPAR[1])."""
    var n = _w(g, W_N)
    var nobs = _w(g, W_NOBS)
    var qn = nobs if _w(g, W_MODE) == RP_MODE_F else n
    var rl = t // qn
    var q = t - rl * qn
    var xq = _f(g, R_RXY0) if _w(g, W_MODE) == RP_MODE_F else _f(g, R_XY)
    var gx = _w(g, W_SGX)
    var gy = _w(g, W_SGY)
    var h = _f(g, R_GPAR).unsafe_load(1)
    var s = _w(g, W_S)
    var kd = _f(g, R_KD)
    grid_knn_of[2, True](xq, q, _f(g, R_RXY), -1, 1, kd, _i(g, R_KI), t, _i(g, R_SCS), rl * gx * gy,
                         _i(g, R_SPERM), _cell_axis(xq.unsafe_load(2 * q), _m(g, M_X0), h, gx),
                         _cell_axis(xq.unsafe_load(2 * q + 1), _m(g, M_Y0), h, gy), 0, gx, gy, 1, h,
                         _f(g, R_SUP).unsafe_load(s - 1))
    var b = _rp_hist_bin(g, identical_sqrt(kd.unsafe_load(t)))
    if b >= 0:
        _rp_count(_i(g, R_SHIST), rl * s + b)


def rp_fg_grid_pays(rmax: Float64, h: Float64, k: Int, points: Int) -> Bool:
    """A set of `points` points serves its F / G queries from its grid when `rp_grid_pays` holds for the reach
    a query's k-th nearest needs at two points per cell (h sqrt(k / (2 pi))), capped by the last radius: a
    cost rule from k, the cell side, the radius and the count (about 120 points for k = 1)."""
    if not (h > 0.0):
        return False
    var reach = min(rmax, h * sqrt(Float64(k) / 6.283185307179586))
    return rp_grid_pays(reach, h, points)


# ------------------------------------------------------------------ K and L
@always_inline
def _rp_lpair(t: Int, g: GA):
    """Squidpy's pairs: cluster-ordered point t against the later points of its cluster, each pair's first
    radius at or above its distance (d <= r, as two_point_correlation) counted for the cluster."""
    var c = Int(_i(g, R_CC).unsafe_load(t))
    var hi = Int(_i(g, R_CST).unsafe_load(c + 1))
    var cxy = _f(g, R_CXY)
    var s = _w(g, W_S)
    var hist = _i(g, R_HIST)
    for j in range(t + 1, hi):
        var b = _rp_first_radius(g, sqeuclidean_rows(cxy, t * 2, cxy, j * 2, 2))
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
        var b = _rp_first_radius(g, sqeuclidean_rows(xy, i * 2, xy, j * 2, 2))
        if b < s:
            _rp_count(hist, rl * s + b)


comptime RP_MAX_EDGE_WEIGHT = Float32(100)
"""spatstat's `maxedgewt` (spatstat.options, default 100): `edge.Trans` and `edge.Ripley` trim every edge
correction weight to at most this value (lane spatial-3, 2026-11-29)."""


@always_inline
def rp_trans_weight(ax: Float32, ay: Float32, bx: Float32, by: Float32, x0: Float32, x1: Float32, y0: Float32,
                    y1: Float32, area: Float32) -> Float32:
    """The translation weight of the pair (a, b) in the rectangle [x0, x1] x [y0, y1] of area `area` (Ohser
    1983; spatstat `edge.Trans`): area / ((W - |dx|) (H - |dy|)), the inverse of the fraction of the window
    whose translate by b - a stays in the window. A pair spanning the whole width or height (W - |dx| = 0 or
    H - |dy| = 0, points on opposite edges) has an infinite weight in that formula; spatstat trims every
    weight to `maxedgewt`, and so does this (RP_MAX_EDGE_WEIGHT): such a pair weighs 100, never inf. Within
    the radii spatstat uses by default (at most a quarter of the shorter side) no pair reaches the trim."""
    var w = sub(sub(x1, x0), abs(sub(bx, ax)))
    var h = sub(sub(y1, y0), abs(sub(by, ay)))
    var den = mul(w, h)
    if not (den > Float32(0)):
        return RP_MAX_EDGE_WEIGHT
    return min(div(area, den), RP_MAX_EDGE_WEIGHT)


@always_inline
def rp_iso_weight(ax: Float32, ay: Float32, x0: Float32, x1: Float32, y0: Float32, y1: Float32,
                  d: Float32) -> Float32:
    """Ripley's isotropic weight (Ripley 1977; spatstat `edge.Ripley`): the inverse of the fraction of the
    circle of radius d about a that lies inside the rectangle, trimmed to RP_MAX_EDGE_WEIGHT.

    DERIVATION (lane spatial-3, 2026-11-29; checked against a numerical integration over 200000 angles in
    checks/native_tests/x_neighbors_spatial_stats_check.mojo `test_ripley_edge_weights`). Let e be the
    distance from a to one side's line, e < d. The circle crosses that line where cos(phi) = e / d, phi
    measured from the side's outward normal, so the arc beyond the line is the angles within
    alpha = acos(e / d) of the normal: 2 alpha. Summing 2 alpha over the four sides counts twice the arc that
    lies beyond two adjacent sides at once. For the left (normal at pi) and bottom (normal at 3 pi / 2) sides,
    the arcs are [pi - a_l, pi + a_l] and [3 pi / 2 - a_d, 3 pi / 2 + a_d]; they overlap in
    [3 pi / 2 - a_d, pi + a_l], of length a_l + a_d - pi / 2, which is positive exactly when the corner lies
    inside the circle (e_l^2 + e_d^2 < d^2: cos(a_l) = e_l / d, cos(a_d) = e_d / d and a_l + a_d > pi / 2 iff
    e_l^2 + e_d^2 < d^2). The same holds at each corner. Opposite sides' arcs never overlap while
    d <= min(W, H) / 2 (e_l + e_r = W >= 2 d), which the driver requires (RP_REFUSE_ISO). So the outside arc is
    2 (a_l + a_r + a_d + a_u) less, at each corner within d, a + a' - pi / 2, and the inside fraction is
    1 - outside / (2 pi)."""
    if not (d > Float32(0)):
        return Float32(1)
    var dl = sub(ax, x0)
    var dr = sub(x1, ax)
    var dd = sub(ay, y0)
    var du = sub(y1, ay)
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
    if not (inside > Float32(0)):
        return RP_MAX_EDGE_WEIGHT
    return min(div(Float32(1), inside), RP_MAX_EDGE_WEIGHT)


@always_inline
def _rp_weight(g: GA, ax: Float32, ay: Float32, bx: Float32, by: Float32, d: Float32) -> Float32:
    """The pair weight e_ij of the correction (module note); the rectangle is META's."""
    var corr = _w(g, W_CORR)
    if corr == RP_CORR_TRANSLATION:
        return rp_trans_weight(ax, ay, bx, by, _m(g, M_X0), _m(g, M_X1), _m(g, M_Y0), _m(g, M_Y1),
                               _m(g, M_AREA_W))
    if corr == RP_CORR_ISOTROPIC:
        return rp_iso_weight(ax, ay, _m(g, M_X0), _m(g, M_X1), _m(g, M_Y0), _m(g, M_Y1), d)
    return Float32(1)


@always_inline
def _rm_near_edge[M: Int](px: Float32, py: Float32, ex: Float32, ey: Float32, num: Float32, den: Float32,
                          best: Float32) -> Float32:
    """The lesser of `best` and the distance under M (cityblock or chebyshev) from (px, py) to the point of the segment
    (0, 0) .. (ex, ey) at num / den of it, held to the segment; `best` where den is 0."""
    if den == Float32(0):
        return best
    var s = div(num, den)
    if not (s > Float32(0)):
        s = Float32(0)
    if s > Float32(1):
        s = Float32(1)
    var dx = abs(sub(px, mul(s, ex)))
    var dy = abs(sub(py, mul(s, ey)))
    var v = add(dx, dy)
    comptime if M == PD_CHEBYSHEV:
        v = dx if dx > dy else dy
    return v if v < best else best


@always_inline
def _rm_border[M: Int](g: GA, x: Float32, y: Float32) -> Float32:
    """`_rp_border` under M: the largest r whose ball about (x, y), {z : d(z, (x, y)) <= r}, stays in the window. A side of a
    rectangle is as far under every one of the three norms as its perpendicular (squared for sqeuclidean). Along an edge of
    the hull the cityblock and chebyshev distances are convex and linear between the points where a coordinate's difference
    is 0 or (chebyshev) the two are equal in size, so the least is at one of those points or at an end."""
    comptime if M == PD_SQEUCLIDEAN:
        var b = _rp_border(g, x, y)
        return mul(b, b)
    else:
        if _w(g, W_WINDOW) != RP_WINDOW_HULL:
            return _rp_border(g, x, y)
        var hv = _f(g, R_HV)
        var h = _rp_hull_n(g)
        var best = bitcast[DType.float32](UInt32(0x7F800000))
        for v in range(h):  # small-loop(the hull's edges)
            var w = v + 1 if v + 1 < h else 0
            var ax = hv.unsafe_load(2 * v)
            var ay = hv.unsafe_load(2 * v + 1)
            var ex = sub(hv.unsafe_load(2 * w), ax)
            var ey = sub(hv.unsafe_load(2 * w + 1), ay)
            var px = sub(x, ax)
            var py = sub(y, ay)
            best = _rm_near_edge[M](px, py, ex, ey, Float32(0), Float32(1), best)
            best = _rm_near_edge[M](px, py, ex, ey, Float32(1), Float32(1), best)
            best = _rm_near_edge[M](px, py, ex, ey, px, ex, best)
            best = _rm_near_edge[M](px, py, ex, ey, py, ey, best)
            comptime if M == PD_CHEBYSHEV:
                best = _rm_near_edge[M](px, py, ex, ey, sub(px, py), sub(ex, ey), best)
                best = _rm_near_edge[M](px, py, ex, ey, add(px, py), add(ex, ey), best)
        return best


@always_inline
def _rp_krow_of[M: Int = PD_EUCLIDEAN](g: GA, xy: FP, lo: Int, hi: Int, i: Int, row: FP, bd: FP, at: Int):
    """Point i of the set [lo, hi) of `xy`: its pair weights folded into the radii bins (d <= r, ascending j) at
    row[at S ..], and its border distance at bd[at]; the distances under M (compile time)."""
    var s = _w(g, W_S)
    for b in range(s):
        row.unsafe_store(at * s + b, Float32(0))
    var ax = xy.unsafe_load(2 * i)
    var ay = xy.unsafe_load(2 * i + 1)
    for j in range(lo, hi):
        if j == i:
            continue
        var d: Float32  # the euclidean distance's square: its radius test and its weight take what they need of it
        comptime if M == PD_EUCLIDEAN:
            d = sqeuclidean_rows(xy, i * 2, xy, j * 2, 2)
        else:
            d = pair_distance[M, False](xy, i * 2, xy, j * 2, 2, xy, xy, Float32(2), Float32(1), Float32(0), True, True)
        var b = _rp_first_radius[M == PD_EUCLIDEAN](g, d)
        if b < s:
            comptime if M == PD_EUCLIDEAN:
                d = identical_sqrt(d)
            var w = _rp_weight(g, ax, ay, xy.unsafe_load(2 * j), xy.unsafe_load(2 * j + 1), d)
            row.unsafe_store(at * s + b, add(row.unsafe_load(at * s + b), w))
    var edge = Float32(0)
    if _w(g, W_CORR) == RP_CORR_BORDER:
        comptime if M == PD_EUCLIDEAN:
            edge = _rp_border(g, ax, ay)
        else:
            edge = _rm_border[M](g, ax, ay)
    bd.unsafe_store(at, edge)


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


# ------------------------------------------------------------------ the K / L grids (lane spatial-3)
# The pairs of K and L count only distances up to the support's last radius. When that radius's square of
# rings holds fewer cells than half a cluster's points (`rp_grid_pays`, a cost rule from the radius, the cell
# side and the counts), each point visits the cell grid of x_neighbors/spatial_par.mojo (its cell side rule
# `_sp_grid`, its ring order `_ring_cell_of`, its stop rule `_stop_of`) instead of every point of its set:
# a cell's points are listed by index, so the set's (and, for Squidpy's pairs, the later) points of a cell
# are one binary search away. The counts are the same integers; the corrected rows fold their weights in the
# rings' order (one fixed order on every column).
@always_inline
def _rp_gcell(x: Float32, y: Float32, x0: Float32, y0: Float32, h: Float32, gx: Int, gy: Int) -> Int:
    return _cell_axis(y, y0, h, gy) * gx + _cell_axis(x, x0, h, gx)


@always_inline
def _rp_gkeys(t: Int, g: GA):
    """Cluster-ordered point t's unique (cell, point) key in the observed grid (the window's rectangle)."""
    var n = _w(g, W_N)
    var cxy = _f(g, R_CXY)
    var cell = _rp_gcell(cxy.unsafe_load(2 * t), cxy.unsafe_load(2 * t + 1), _m(g, M_X0), _m(g, M_Y0),
                         _f(g, R_GPAR).unsafe_load(0), _w(g, W_GX), _w(g, W_GY))
    _l(g, R_GKEY).unsafe_store(t, Int64(cell) * Int64(n) + Int64(t))


@always_inline
def _rp_gperm(t: Int, g: GA):
    """Sorted place t (n4 the sorted keys): its cluster-ordered point."""
    var n = Int64(_w(g, W_N))
    _i(g, R_GPERM).unsafe_store(t, Int32(Int(_l(g, g.n4).unsafe_load(t) % n)))


@always_inline
def _rp_gcstart(t: Int, g: GA):
    var n = _w(g, W_N)
    _i(g, R_GCS).unsafe_store(t, Int32(_lower_bound(_l(g, g.n4), n, Int64(t) * Int64(n))))


@always_inline
def _rp_skeys(t: Int, g: GA):
    """Batch point t = rl n_obs + i: its unique (simulation, cell, point) key in its simulation's grid."""
    var nobs = _w(g, W_NOBS)
    var rl = t // nobs
    var xy = _f(g, R_RXY)
    var gx = _w(g, W_SGX)
    var gy = _w(g, W_SGY)
    var cell = _rp_gcell(xy.unsafe_load(2 * t), xy.unsafe_load(2 * t + 1), _m(g, M_X0), _m(g, M_Y0),
                         _f(g, R_GPAR).unsafe_load(1), gx, gy)
    _l(g, R_SKEY).unsafe_store(t, Int64(rl * gx * gy + cell) * Int64(nobs) + Int64(t - rl * nobs))


@always_inline
def _rp_sperm(t: Int, g: GA):
    """Sorted place t (n4 the sorted keys): its point's R_RXY index."""
    var nobs = Int64(_w(g, W_NOBS))
    var cells = Int64(_w(g, W_SGX) * _w(g, W_SGY))
    var kv = _l(g, g.n4).unsafe_load(t)
    var rl = (kv // nobs) // cells
    _i(g, R_SPERM).unsafe_store(t, Int32(Int(rl * nobs + kv % nobs)))


@always_inline
def _rp_scstart(t: Int, g: GA):
    """(simulation, cell) t's first sorted place (n4 the sorted keys, n5 their count)."""
    var nobs = _w(g, W_NOBS)
    _i(g, R_SCS).unsafe_store(t, Int32(_lower_bound(_l(g, g.n4), g.n5, Int64(t) * Int64(nobs))))


@always_inline
def _rp_from(perm: IP, a: Int, b: Int, v: Int) -> Int:
    """The first place of perm[a .. b) (ascending) holding at least v."""
    var lo = a
    var hi = b
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(perm.unsafe_load(mid)) < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _rp_lpair_cells(g: GA, xy: FP, t: Int, jhi: Int, cs: IP, cb: Int, perm: IP, h: Float32, gx: Int, gy: Int,
                    hist: IP, hrow: Int):
    """Squidpy's pairs of point t of `xy` with its later points j in (t, jhi), from the grid (cells cb ..):
    each pair's first radius above its distance (d <= r) counted into hist[hrow S ..]."""
    var s = _w(g, W_S)
    var rmax = _f(g, R_SUP).unsafe_load(s - 1)
    var cx = _cell_axis(xy.unsafe_load(2 * t), _m(g, M_X0), h, gx)
    var cy = _cell_axis(xy.unsafe_load(2 * t + 1), _m(g, M_Y0), h, gy)
    var last = _ring_last_of(cx, cy, gx, gy)
    for k in range(last + 1):
        if _stop_of(k, rmax, h):
            break
        for idx in range(_ring_cells(k)):
            var cell = _ring_cell_of(cx, cy, k, idx, gx, gy)
            if cell < 0:
                continue
            var b = Int(cs.unsafe_load(cb + cell + 1))
            var p = _rp_from(perm, Int(cs.unsafe_load(cb + cell)), b, t + 1)
            while p < b:
                var j = Int(perm.unsafe_load(p))
                if j >= jhi:
                    break
                var bb = _rp_first_radius(g, sqeuclidean_rows(xy, t * 2, xy, j * 2, 2))
                if bb < s:
                    _rp_count(hist, hrow * s + bb)
                p += 1


@always_inline
def _rp_lpair_grid(t: Int, g: GA):
    """`_rp_lpair` from the observed grid."""
    var c = Int(_i(g, R_CC).unsafe_load(t))
    _rp_lpair_cells(g, _f(g, R_CXY), t, Int(_i(g, R_CST).unsafe_load(c + 1)), _i(g, R_GCS), 0, _i(g, R_GPERM),
                    _f(g, R_GPAR).unsafe_load(0), _w(g, W_GX), _w(g, W_GY), _i(g, R_HIST), c)


@always_inline
def _rp_lpair_sim_grid(t: Int, g: GA):
    """`_rp_lpair_sim` from simulation rl's grid (t = rl n_obs + i, R_RXY's index)."""
    var nobs = _w(g, W_NOBS)
    var rl = t // nobs
    var gx = _w(g, W_SGX)
    var gy = _w(g, W_SGY)
    _rp_lpair_cells(g, _f(g, R_RXY), t, (rl + 1) * nobs, _i(g, R_SCS), rl * gx * gy, _i(g, R_SPERM),
                    _f(g, R_GPAR).unsafe_load(1), gx, gy, _i(g, R_SHIST), rl)


@always_inline
def _rp_krow_cells(g: GA, xy: FP, lo: Int, hi: Int, i: Int, row: FP, bd: FP, at: Int, cs: IP, cb: Int, perm: IP,
                   h: Float32, gx: Int, gy: Int):
    """`_rp_krow_of` from the grid (cells cb ..): point i's pair weights with the points j != i of [lo, hi)
    within the last radius, folded into the radii bins in the rings' order, and its border distance."""
    var s = _w(g, W_S)
    for b in range(s):
        row.unsafe_store(at * s + b, Float32(0))
    var ax = xy.unsafe_load(2 * i)
    var ay = xy.unsafe_load(2 * i + 1)
    var rmax = _f(g, R_SUP).unsafe_load(s - 1)
    var cx = _cell_axis(ax, _m(g, M_X0), h, gx)
    var cy = _cell_axis(ay, _m(g, M_Y0), h, gy)
    var last = _ring_last_of(cx, cy, gx, gy)
    for k in range(last + 1):
        if _stop_of(k, rmax, h):
            break
        for idx in range(_ring_cells(k)):
            var cell = _ring_cell_of(cx, cy, k, idx, gx, gy)
            if cell < 0:
                continue
            var e = Int(cs.unsafe_load(cb + cell + 1))
            var p = _rp_from(perm, Int(cs.unsafe_load(cb + cell)), e, lo)
            while p < e:
                var j = Int(perm.unsafe_load(p))
                if j >= hi:
                    break
                p += 1
                if j == i:
                    continue
                var d2 = sqeuclidean_rows(xy, i * 2, xy, j * 2, 2)
                var b = _rp_first_radius(g, d2)
                if b < s:
                    var w = _rp_weight(g, ax, ay, xy.unsafe_load(2 * j), xy.unsafe_load(2 * j + 1), identical_sqrt(d2))
                    row.unsafe_store(at * s + b, add(row.unsafe_load(at * s + b), w))
    bd.unsafe_store(at, _rp_border(g, ax, ay) if _w(g, W_CORR) == RP_CORR_BORDER else Float32(0))


@always_inline
def _rp_krow_grid(t: Int, g: GA):
    """`_rp_krow` from the observed grid."""
    var c = Int(_i(g, R_CC).unsafe_load(t))
    var cst = _i(g, R_CST)
    _rp_krow_cells(g, _f(g, R_CXY), Int(cst.unsafe_load(c)), Int(cst.unsafe_load(c + 1)), t, _f(g, R_ROW),
                   _f(g, R_BD), t, _i(g, R_GCS), 0, _i(g, R_GPERM), _f(g, R_GPAR).unsafe_load(0), _w(g, W_GX),
                   _w(g, W_GY))


@always_inline
def _rp_krow_sim_grid(t: Int, g: GA):
    """`_rp_krow_sim` from simulation rl's grid."""
    var nobs = _w(g, W_NOBS)
    var rl = t // nobs
    var gx = _w(g, W_SGX)
    var gy = _w(g, W_SGY)
    _rp_krow_cells(g, _f(g, R_RXY), rl * nobs, (rl + 1) * nobs, t, _f(g, R_SROW), _f(g, R_BD), t, _i(g, R_SCS),
                   rl * gx * gy, _i(g, R_SPERM), _f(g, R_GPAR).unsafe_load(1), gx, gy)


def rp_grid_pays(rmax: Float64, h: Float64, points: Int) -> Bool:
    """The grid serves a set of `points` points when the square of rings a point visits (its last radius,
    widened by SP_RING_MARGIN rings each side) holds fewer cells than half the set's points: each visited cell
    costs about a distance, so the grid then computes fewer than the set's every-pair search. A cost rule
    from the radius, the cell side and the count."""
    if not (h > 0.0) or not (rmax >= 0.0):
        return False
    var side = 2.0 * rmax / h + Float64(2 * SP_RING_MARGIN + 1)
    return side * side * 2.0 < Float64(points)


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
    elif _w(g, W_COUNTED) != 0:
        # 'none' under another metric: each pair weighs 1 from either end, so the sum below is twice the pairs' count
        var pairs = 0
        for b in range(k + 1):
            pairs += Int(hist.unsafe_load(hrow * s + b))
        kval = div(mul(area, mul(Float32(2), _f32(pairs))), mul(_f32(npts), _f32(npts - 1)))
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
def _rp_word(v: Float32) -> Float32:
    """A statistic as it is published: a NaN as the one quiet NaN word. A radius with no point that far from the window's
    edge (or a set of one point) is 0 / 0, whose word is the hardware's: x86-64 0xFFC00000, NVIDIA 0x7FFFFFFF, arm64 and
    Metal 0x7FC00000, so identity.x-neighbors-spatial-ripley.K-border differed on an L40S (2026-12-17). As
    x_neighbors/spatial_autocorr.mojo `_sa_ogather` does."""
    return v if v == v else _nan()


@always_inline
def _rp_stat(t: Int, g: GA):
    """Observed (cluster c, radius k) t = c S + k."""
    var s = _w(g, W_S)
    var c = t // s
    var k = t - c * s
    var cst = _i(g, R_CST)
    var lo = Int(cst.unsafe_load(c))
    var hi = Int(cst.unsafe_load(c + 1))
    _f(g, R_OBS).unsafe_store(t, _rp_word(_rp_stat_of(g, k, _i(g, R_HIST), c, _f(g, R_ROW), lo, hi, hi - lo)))


@always_inline
def _rp_stat_sim(t: Int, g: GA):
    """Simulation (rl, radius k) t = rl S + k of the batch starting at simulation n4 (0-based)."""
    var s = _w(g, W_S)
    var nobs = _w(g, W_NOBS)
    var rl = t // s
    var k = t - rl * s
    var v = _rp_stat_of(g, k, _i(g, R_SHIST), rl, _f(g, R_SROW), rl * nobs, (rl + 1) * nobs, nobs)
    _f(g, R_SIMS).unsafe_store((g.n4 + rl) * s + k, _rp_word(v))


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
    """Stage S's item t (stages RP_BASE .. RP_END - 1, lane spatial-3's RG_BASE .. RG_END - 1 and lane
    spatial-4's RF_BASE .. RF_END - 1)."""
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
    # lane spatial-3: the K / L grids (RG_BASE .. RG_END - 1)
    elif S == RG_KEYS:
        _rp_gkeys(t, g)
    elif S == RG_PERM:
        _rp_gperm(t, g)
    elif S == RG_CSTART:
        _rp_gcstart(t, g)
    elif S == RG_LPAIR:
        _rp_lpair_grid(t, g)
    elif S == RG_KROW:
        _rp_krow_grid(t, g)
    elif S == RG_SKEYS:
        _rp_skeys(t, g)
    elif S == RG_SPERM:
        _rp_sperm(t, g)
    elif S == RG_SCSTART:
        _rp_scstart(t, g)
    elif S == RG_LPAIR_SIM:
        _rp_lpair_sim_grid(t, g)
    elif S == RG_KROW_SIM:
        _rp_krow_sim_grid(t, g)
    # lane spatial-4: F and G on the grids, the hull's blocks (RF_BASE .. RF_END - 1)
    elif S == RF_KEYS:
        _rp_fkeys(t, g)
    elif S == RF_FG:
        _rp_fg_grid(t, g)
    elif S == RF_FG_SIM:
        _rp_fg_sim_grid(t, g)
    elif S == RF_HBLK:
        _rp_hblk(t, g)
    elif S == RF_HKEEP:
        _rp_hkeep(t, g)
    elif S == RF_HULL:
        _rp_hull[True](t, g)
    # lane w1012: another metric's F / G and L / K, and its corrected rows
    elif S >= RM_BASE and S < RM_ROWS:
        comptime if (S - RM_BASE) % 2 == 0:
            _rm_near[_rm_code((S - RM_BASE) // 2)](t, g)
        else:
            _rm_pairs[_rm_code((S - RM_BASE) // 2)](t, g)
    elif S >= RM_ROWS and S < RF_END:
        _rm_krow[_rm_code(S - RM_ROWS)](t, g)


# ------------------------------------------------------------------ THE METRIC'S STAGES (lane w1012)
# THE STATISTICS, from their definitions (Ripley 1976, 1977; Besag 1977; Diggle, Statistical Analysis of Spatial and
# Spatio-Temporal Point Patterns; Baddeley, Rubak and Turner 2015, ch. 7 and 8), d the metric's distance:
#   F(r) = P(d(u, the nearest point of the pattern) <= r), u a uniform point of the window (the empty space function)
#   G(r) = P(d(a query point, its nearest points of the pattern) <= r) (the nearest-neighbour distance function)
#   K(r) = (1 / intensity) E[the further points within r of a point of the pattern]; the estimate is
#          area / (n (n - 1)) sum over i != j of e_ij 1{d_ij <= r}, e_ij the edge correction, 1 without one
#   L(r) = sqrt(K(r) / pi), which is r under complete randomness for the euclidean distance alone: a ball of cityblock has
#          area 2 r^2, of chebyshev 4 r^2; the transform is the same under every metric, and the simulations are the test
# Squidpy's own forms (the counts divided by N, G's queries the points outside the cluster, the support, `metric` handed to
# sklearn's NearestNeighbors for F and G and to sklearn's KDTree for L) are its library's choices. Read in Squidpy 1.8.5.
# Its L refuses a metric a KDTree does not have; here the pairs are counted without a tree, so L and K take the others too.
# The metric is the distance of the nearest-neighbour search of F and G and of the pairs of L and K; the window, the
# random points, the bins and the p-values do not know it. A metric other than
# the euclidean distance runs these two items, one kernel a metric, against every point of the set: the cell grids'
# bounds are euclidean. n4 is the side: 0 the observed clusters, 1 a batch's simulations. The distance is the library's
# one body (neighbors/impl/distance/detail/distance_cells.mojo `pair_distance`); one that is not defined (NaN) falls in
# no bin and is no pair.


@always_inline
def _rm_code(slot: Int) -> Int:
    """The distance body's code of metric `slot`: sqeuclidean, cityblock, chebyshev; cosine, correlation, canberra,
    braycurtis; hamming to yule; haversine."""
    if slot < 3:
        return slot + 1
    if slot < 7:
        return slot + 2
    return slot + 5


def _rm_codes_checked():
    """The words' norm codes (spatial_stats_words.mojo) are the first RM_NORMS slots' distances."""
    comptime assert RP_NORM_FIRST == PD_SQEUCLIDEAN and RP_NORM_LAST == PD_CHEBYSHEV, "ripley: the norms' codes moved"
    comptime assert RM_NORMS == RP_NORM_LAST - RP_NORM_FIRST + 1, "ripley: the corrected rows' stages are not the norms'"


@always_inline
def _rm_slot(code: Int) -> Int:
    """`_rm_code`'s inverse, -1 for a code with no stage here."""
    for slot in range(RM_METRICS):  # small-loop(the metrics)
        if _rm_code(slot) == code:
            return slot
    return -1


@always_inline
def _rm_near[M: Int](t: Int, g: GA):
    """`_rp_fg` (n4 = 0: observed (cluster, query) t) and `_rp_fg_sim` (n4 = 1: (simulation, query) t) under metric M: the
    nearest points' distances, nearest first in the item's own scratch words, into the set's histogram. A query's
    nearest are n_neigh observed and 1 simulated."""
    var n = _w(g, W_N)
    var nobs = _w(g, W_NOBS)
    var random = _w(g, W_MODE) == RP_MODE_F
    var qn = nobs if random else n
    var c = t // qn
    var q = t - c * qn
    var row = q
    var lo = c * nobs
    var hi = lo + nobs
    var kk = 1
    var points = _f(g, R_RXY)
    var xq = _f(g, R_RXY0) if random else _f(g, R_XY)
    var hist = _i(g, R_SHIST)
    if g.n4 == 0:
        lo = Int(_i(g, R_CST).unsafe_load(c))
        hi = Int(_i(g, R_CST).unsafe_load(c + 1))
        kk = _w(g, W_NN)
        points = _f(g, R_CXY)
        hist = _i(g, R_HIST)
        if not random:
            if q >= n - (hi - lo):
                return  # G: the cluster's own points are not queries
            xq = points
            row = q if q < lo else q + (hi - lo)
    var near = _f(g, R_KD)
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    for j in range(kk):  # driver-loop: over the item's scratch words
        near.unsafe_store(t * kk + j, inf)
    for i in range(lo, hi):  # native data loop (the set's points)
        var v = pair_distance[M, False](xq, 2 * row, points, 2 * i, 2, points, points, Float32(2), Float32(1), Float32(0),
                                        True, M == PD_CORRELATION)
        if not (v < near.unsafe_load(t * kk + kk - 1)):
            continue
        var s = kk - 1
        while s > 0 and v < near.unsafe_load(t * kk + s - 1):  # driver-loop: over the kept distances
            near.unsafe_store(t * kk + s, near.unsafe_load(t * kk + s - 1))
            s -= 1
        near.unsafe_store(t * kk + s, v)
    for j in range(kk):  # driver-loop: over the kept distances
        var b = _rp_hist_bin(g, near.unsafe_load(t * kk + j))
        if b >= 0:
            _rp_count(hist, c * _w(g, W_S) + b)


@always_inline
def _rm_pairs[M: Int](t: Int, g: GA):
    """`_rp_lpair` (n4 = 0: cluster-ordered point t) and `_rp_lpair_sim` (n4 = 1: point t of the batch) under metric M:
    the point against the later points of its set, each pair counted at the first radius at or above its distance."""
    var nobs = _w(g, W_NOBS)
    var c = t // nobs
    var hi = (c + 1) * nobs
    var points = _f(g, R_RXY)
    var hist = _i(g, R_SHIST)
    if g.n4 == 0:
        c = Int(_i(g, R_CC).unsafe_load(t))
        hi = Int(_i(g, R_CST).unsafe_load(c + 1))
        points = _f(g, R_CXY)
        hist = _i(g, R_HIST)
    var s = _w(g, W_S)
    for j in range(t + 1, hi):  # native data loop (the set's later points)
        var v = pair_distance[M, False](points, 2 * t, points, 2 * j, 2, points, points, Float32(2), Float32(1), Float32(0),
                                        True, True)
        if v != v:
            continue
        var b = _rp_first_radius[False](g, v)
        if b < s:
            _rp_count(hist, c * s + b)


@always_inline
def _rm_krow[M: Int](t: Int, g: GA):
    """`_rp_krow` (n4 = 0) and `_rp_krow_sim` (n4 = 1) under metric M: point t's corrected row in its set."""
    if g.n4 == 0:
        var c = Int(_i(g, R_CC).unsafe_load(t))
        var cst = _i(g, R_CST)
        _rp_krow_of[M](g, _f(g, R_CXY), Int(cst.unsafe_load(c)), Int(cst.unsafe_load(c + 1)), t, _f(g, R_ROW),
                       _f(g, R_BD), t)
        return
    var nobs = _w(g, W_NOBS)
    var rl = t // nobs
    _rp_krow_of[M](g, _f(g, R_RXY), rl * nobs, (rl + 1) * nobs, t, _f(g, R_SROW), _f(g, R_BD), t)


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
    var metric: Int
    var max_dist: Float64
    var area: Float64
    var wx0: Float64
    var wx1: Float64
    var wy0: Float64
    var wy1: Float64


def rp_batch(request: RipleyRequest, words: Int = RP_BATCH_WORDS) -> Int:
    """Simulations per batch: as many as `words` hold (points, k-NN scratch, rows, counts), at least
    one, at most n_sims (a memory bound). No simulation reads another's words."""
    var s = request.steps
    var per = 2 * request.n_obs + 2 * max(request.n_obs, request.n) + s
    if request.corr != RP_CORR_SQUIDPY:
        per += request.n_obs * (s + 1)
    if rp_grid_slots(request) or _rp_is_fg(request):
        per += 8 * request.n_obs + 2  # lane spatial-3: a simulation's grid (two key words, its order, its cells)
    var b = words // max(per, 1)
    return max(1, min(b, max(request.n_sims, 1)))


def _rp_is_fg(request: RipleyRequest) -> Bool:
    """F or G: their grids are laid out (lane spatial-4; the driver decides per set whether one pays)."""
    return request.mode == RP_MODE_F or request.mode == RP_MODE_G


def rp_grid_slots(request: RipleyRequest) -> Bool:
    """The K / L grids are laid out (lane spatial-3): K or L with a given support or max_dist. Squidpy's
    default support reaches sqrt(area / 2), whose disc covers more than the window, so no grid can pay there
    and those calls lay out and batch exactly as before."""
    return (request.mode == RP_MODE_L or request.mode == RP_MODE_K) and (request.has_support or
                                                                        request.max_dist >= 0.0)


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
    var gs = rp_grid_slots(request) or fg
    lb.l(R_GKEY, n if gs else 1)
    lb.l(R_GKEY2, n if gs else 1)
    lb.i(R_GPERM, n if gs else 1)
    # (F / G: every cluster's own grid, at most 3 n_c + 2 cells each: 3 n + 2 K in all)
    lb.i(R_GCS, _sp_cells_max(n) + 1 + (2 * request.k if fg else 0) if gs else 1)
    lb.l(R_SKEY, batch * nobs if gs else 1)
    lb.l(R_SKEY2, batch * nobs if gs else 1)
    lb.i(R_SPERM, batch * nobs if gs else 1)
    lb.i(R_SCS, batch * _sp_cells_max(nobs) + 1 if gs else 1)
    lb.f(R_GPAR, 2)
    # lane spatial-4: the clusters' F / G grids and the hull's blocks
    lb.i(R_FGI, 4 * request.k + 1 if fg else 1)
    lb.f(R_FGF, request.k if fg else 1)
    var hb = (n + RF_HULL_BLOCK - 1) // RF_HULL_BLOCK
    var hull = request.window == RP_WINDOW_HULL and hb > 1
    lb.i(R_HSTK, 4 * (n + hb) + 4 if hull else 1)
    lb.i(R_HFLAG, n + 1 if hull else 1)
    lb.i(R_HFLAGP, gp_scan_blocks(n) + 1 if hull else 1)
    lb.i(R_HSUB, n if hull else 1)


def _rp_grid_dims(n: Int, w: Float64, h: Float64) -> Tuple[Float32, Int, Int]:
    """The cell side and the columns and rows of spatial_par's grid rule over a w x h rectangle and n points."""
    var side = _sp_grid(n, Float32(w), Float32(h))
    var gx = Int(w / Float64(side)) + 1
    var gy = Int(h / Float64(side)) + 1
    if gx * gy > _sp_cells_max(n):
        gy = max(1, _sp_cells_max(n) // gx)
    return (side, gx, gy)


def _rp_info(request: RipleyRequest, word: Int, value: Int):
    IPU(unsafe_from_address=request.info).unsafe_store(word, Int32(value))


def rp_drive[E: GExec](mut ex: E, request: RipleyRequest, words: Int = RP_BATCH_WORDS) raises:
    """The whole statistic on one column (module note). The info words name a refusal, else 0. `words`: what a batch of
    simulations may hold (the device's: core/device_room.mojo)."""
    var n = request.n
    var kc = request.k
    var s = request.steps
    var nobs = request.n_obs
    var fg = request.mode == RP_MODE_F or request.mode == RP_MODE_G
    # another metric (THE METRIC'S STAGES): its own stage in place of the brute force and the grids; -1 the euclidean
    var other = -1
    if request.metric != PD_EUCLIDEAN:
        var slot = _rm_slot(request.metric)
        other = RM_BASE + 2 * slot + (0 if fg else 1)
        if not fg and (request.corr == RP_CORR_BORDER or request.corr == RP_CORR_TRANSLATION):
            other = RM_ROWS + slot
    var batch = rp_batch(request, words)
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
    par[W_COUNTED] = Int32(1 if other >= 0 and request.corr == RP_CORR_NONE else 0)
    ex.up_i(R_PAR, Int(par.unsafe_ptr()), W_WORDS)
    var meta = List[Float32](length=M_WORDS, fill=Float32(0))
    meta[M_X0] = Float32(request.wx0)
    meta[M_X1] = Float32(request.wx1)
    meta[M_Y0] = Float32(request.wy0)
    meta[M_Y1] = Float32(request.wy1)
    ex.up_f(R_META, Int(meta.unsafe_ptr()), M_WORDS)
    _ = len(meta)  # the value up_f read: `meta = got.copy()` below rebinds the name, it does not use this value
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
        # lane spatial-4: above one block, each block's chain (parallel), the kept places in order, then the one
        # chain over them; one block runs the chain over the points as before
        var hb = (n + RF_HULL_BLOCK - 1) // RF_HULL_BLOCK
        if hb > 1:
            ex.run(RF_HBLK, hb, hq)
            gp_scan(ex, g, R_HFLAG, R_HFLAGP, n)
            ex.run(RF_HKEEP, n, hq)
            ex.run(RF_HULL, 1, hq)
        else:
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
    _ = meta^  # up_f read it through an address (it drains before returning)
    # the clusters in order
    ex.run(RP_CKEYS, n, q)
    var ck = gp_sort(ex, g, R_KEY, R_KEY2, n)
    var cq = q
    cq.n4 = ck
    ex.run(RP_CGATHER, n, cq)
    ex.run(RP_CSTART, kc + 1, cq)
    # lane spatial-4: F and G from each cluster's own grid and from the simulations' grids where they pay
    # (module note "F, G"; decided once per call from the counts)
    var fgrid = False
    var sgrid_fg = False
    if fg:
        var cst = ex.get_is(R_CST, kc + 1)
        var fbw = Float64(got[M_X1]) - Float64(got[M_X0])
        var fbh = Float64(got[M_Y1]) - Float64(got[M_Y0])
        var frmax = Float64(sup[s - 1])
        var fgi = List[Int32](length=4 * kc + 1, fill=Int32(0))
        var fgf = List[Float32](length=max(kc, 1), fill=Float32(1))
        var fcells = 0
        # driver-loop: over the clusters' sizes (a refusal before any search, then each one's grid size)
        for c in range(kc):
            var nc = Int(cst[c + 1]) - Int(cst[c])
            if nc < request.n_neigh:
                _rp_info(request, 0, RP_REFUSE_NEIGH)
                _rp_info(request, 1, c)
                return
            var fd = _rp_grid_dims(nc, fbw, fbh)
            var use = other < 0 and fbw > 0.0 and fbh > 0.0 and rp_fg_grid_pays(frmax, Float64(fd[0]), request.n_neigh, nc)
            fgi[4 * c] = Int32(fd[1])
            fgi[4 * c + 1] = Int32(fd[2])
            fgi[4 * c + 2] = Int32(fcells)
            fgi[4 * c + 3] = Int32(1 if use else 0)
            fgf[c] = fd[0]
            fcells += fd[1] * fd[2]
            fgrid = fgrid or use
        fgi[4 * kc] = Int32(fcells)
        var fsd = _rp_grid_dims(nobs, fbw, fbh)
        sgrid_fg = (other < 0 and request.n_sims > 0 and fbw > 0.0 and fbh > 0.0
                    and rp_fg_grid_pays(frmax, Float64(fsd[0]), 1, nobs))
        if fgrid:
            ex.up_i(R_FGI, Int(fgi.unsafe_ptr()), 4 * kc + 1)
            _ = fgi^
            ex.up_f(R_FGF, Int(fgf.unsafe_ptr()), kc)
            _ = fgf^
            ex.run(RF_KEYS, n, q)
            var fk = gp_sort(ex, g, R_GKEY, R_GKEY2, n)
            var fq = q
            fq.n4 = fk
            ex.run(RG_PERM, n, fq)
            ex.run(RG_CSTART, fcells + 1, fq)
        if sgrid_fg:
            par[W_SGX] = Int32(fsd[1])
            par[W_SGY] = Int32(fsd[2])
            ex.up_i(R_PAR, Int(par.unsafe_ptr()), W_WORDS)
            var fpar: List[Float32] = [Float32(0), fsd[0]]
            ex.up_f(R_GPAR, Int(fpar.unsafe_ptr()), 2)
            _ = fpar^
    # lane spatial-3: the K / L grids where they pay (module note "grid"; decided once per call)
    var ogrid = False
    var sgrid = False
    if rp_grid_slots(request) and other < 0:
        var rmax = Float64(sup[s - 1])
        var bw = Float64(got[M_X1]) - Float64(got[M_X0])
        var bh = Float64(got[M_Y1]) - Float64(got[M_Y0])
        var od = _rp_grid_dims(n, bw, bh)
        var sd = _rp_grid_dims(nobs, bw, bh)
        ogrid = bw > 0.0 and bh > 0.0 and rp_grid_pays(rmax, Float64(od[0]), n // kc)
        sgrid = bw > 0.0 and bh > 0.0 and rp_grid_pays(rmax, Float64(sd[0]), nobs)
        if ogrid or sgrid:
            par[W_GX] = Int32(od[1])
            par[W_GY] = Int32(od[2])
            par[W_SGX] = Int32(sd[1])
            par[W_SGY] = Int32(sd[2])
            ex.up_i(R_PAR, Int(par.unsafe_ptr()), W_WORDS)
            var gpar: List[Float32] = [od[0], sd[0]]
            ex.up_f(R_GPAR, Int(gpar.unsafe_ptr()), 2)
            _ = gpar^
        if ogrid:
            ex.run(RG_KEYS, n, q)
            var gk = gp_sort(ex, g, R_GKEY, R_GKEY2, n)
            var pq = q
            pq.n4 = gk
            ex.run(RG_PERM, n, pq)
            ex.run(RG_CSTART, od[1] * od[2] + 1, pq)
    # the observed statistic
    var zq = q
    zq.n4 = R_HIST
    ex.run(RP_ZERO, kc * s, zq)
    if request.mode == RP_MODE_F:
        var rq = q
        rq.n4 = 0
        rq.n5 = 0
        ex.run(RP_RAND, nobs, rq)
    if other >= 0:
        var mq = q
        mq.n4 = 0
        ex.run(other, (kc * (nobs if request.mode == RP_MODE_F else n)) if fg else n, mq)
    elif fg:
        ex.run(RF_FG if fgrid else RP_FG, kc * (nobs if request.mode == RP_MODE_F else n), q)
    elif request.corr == RP_CORR_SQUIDPY:
        ex.run(RG_LPAIR if ogrid else RP_LPAIR, n, q)
    else:
        ex.run(RG_KROW if ogrid else RP_KROW, n, q)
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
        if sgrid or sgrid_fg:
            # the batch's grids: (simulation, cell, point) keys sorted, the points in that order, the cells
            ex.run(RG_SKEYS, bsz * nobs, q)
            var sk = gp_sort(ex, g, R_SKEY, R_SKEY2, bsz * nobs)
            var sq2 = q
            sq2.n4 = sk
            sq2.n5 = bsz * nobs
            ex.run(RG_SPERM, bsz * nobs, sq2)
            ex.run(RG_SCSTART, bsz * Int(par[W_SGX]) * Int(par[W_SGY]) + 1, sq2)
        if other >= 0:
            var mq = q
            mq.n4 = 1
            ex.run(other, bsz * (n if request.mode == RP_MODE_G else nobs), mq)
        elif fg:
            ex.run(RF_FG_SIM if sgrid_fg else RP_FG_SIM, bsz * (nobs if request.mode == RP_MODE_F else n), q)
        elif request.corr == RP_CORR_SQUIDPY:
            ex.run(RG_LPAIR_SIM if sgrid else RP_LPAIR_SIM, bsz * nobs, q)
        else:
            ex.run(RG_KROW_SIM if sgrid else RP_KROW_SIM, bsz * nobs, q)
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
    """The descriptor operation `spatial_ripley`'s words (x_neighbors/native_descriptor_aux_*.mojo, op 105, aux 28):
    addresses (coords, codes, support in, out observed, out simulated, out p-values, out support, out meta,
    info), ints (n, K, mode, n_neigh, n_sims, n_obs, n_steps, has_support, seed, correction, window, the metric's
    code: distance_cells.mojo PD_*), floats
    (max_dist (< 0: Squidpy's default), area (<= 0: the window's), the window rectangle x0, x1, y0, y1). Without
    a given support its address is any valid address (never read)."""
    _rm_codes_checked()
    for w in range(9):  # driver-loop: over the operation's fixed address words
        if a[w] == 0:
            raise Error("x_neighbors: null buffer address")
    for w in range(9):  # driver-loop: over the operation's size words (the correction word may be -1)
        if p[w] < 0:
            raise Error("x_neighbors: a negative size was passed")
    if p[11] != PD_EUCLIDEAN and (_rm_slot(p[11]) < 0 or not ripley_correction_serves(p[11], p[9])):
        raise Error("x_neighbors: spatial_ripley: an invalid metric word was passed")
    if p[0] < 1 or p[1] < 1 or p[2] > RP_MODE_K or p[5] < 1 or p[6] < 2 or p[9] < RP_CORR_SQUIDPY or \
            p[9] > RP_CORR_TRANSLATION or p[10] > RP_WINDOW_GIVEN:
        raise Error("x_neighbors: spatial_ripley: an invalid word was passed")
    return RipleyRequest(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], p[0], p[1], p[2], p[3], p[4], p[5],
                         p[6], p[7] != 0, p[8], p[9], p[10], p[11], f[0], f[1], f[2], f[3], f[4], f[5])
