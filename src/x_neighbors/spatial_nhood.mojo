# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Neighbourhood enrichment and co-occurrence of cluster labels, as parallel items in a fixed order (lane
spatial-2, 2026-11-29).

References: Squidpy `gr.nhood_enrichment` (squidpy/gr/_nhood.py: `_create_function`'s edge counts,
`_nhood_enrichment_helper`'s label shuffles, the z-score with the permutations' ddof-0 deviation) and
`gr.co_occurrence` (squidpy/gr/_ppatterns.py: `_find_min_max`, `_occur_count`: the score
p(j | i) / p(j) of the pairs within each distance).

The stages are items of launches in the form of x_neighbors/spatial_par.mojo, run by the same executors on both
columns from ONE driver per statistic (`nh_drive`, `co_drive`). Every count is an integer (exact; atomics only
add integers, so their order cannot show), every fold of floats an ascending loop in one item, every float
operation the project's own form (x_prep/prims.mojo): the columns agree bit for bit by construction.

  enrichment     the observed counts: one item per cell adds its edges (cluster of the cell, cluster of the
                 neighbour, every stored entry counting 1, as Squidpy's `indices` walk). A replicate shuffles the
                 labels within each library (one library without `libraries`): the cells are listed by
                 (library, cell) once; replicate r's cells are heap-sorted by (library, its key
                 `draw_permutation_key(key, r, cell)`, cell) under the package's permutation order, and the k-th
                 listed cell takes the label of the k-th sorted one. A replicate is a pure function of (seed, r).
                 Its counts as for the observed labels; then one item per cluster pair folds the batch's counts
                 in ascending replicate order (Welford), and z = (count - mean) / std (ddof 0).
  co-occurrence  the thresholds: Squidpy's `_find_min_max` (the two cells of smallest x + y and the cell of
                 largest x + y by unique-key sorts, a tie to the lower cell) and numpy's linspace, or the given
                 sorted interval; one item per cell counts every other cell (api-gaps-sc: not itself) by its label and the
                 first threshold its distance is within, into its own row (cells in chunks, a memory bound); one
                 item per (label, threshold) folds a chunk's rows; then the cumulative counts, the totals, the
                 label probabilities and the score p(i, j) / p(i) / p(j). Of another number of columns than two the pairs
                 are counted by the first two (a second that is not there is 0) and Squidpy's own thresholds are found
                 over all of them, as Squidpy does.
"""
from std.atomic import Atomic
from std.math import sqrt
from std.memory import bitcast
from x_neighbors.items import FP, IP
from x_neighbors.graph_par import GA, GExec, Lay, LP, IPU, gp_sort
from x_neighbors.spatial_par import _f, _i, _l, _lower_bound
from x_neighbors.spatial_psort import ps_replicates_across, ps_sort_pairs, PS_END, PS_FILL_REPLICATES
from x_neighbors.spatial_ripley import RP_END
from x_neighbors.spatial_ripley import RF_END, RG_END, rp_grid_pays
from x_neighbors.spatial_par import (
    SP_BOX_BLOCK, _cell_axis, _ring_cells, _ring_cell_of, _ring_last_of, _stop_of, _sp_grid, _sp_cells_max,
    first_radius_within,
)
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows  # lane w530-t3: the one distance body
from checks.numerics import identical_sqrt, identical_mul64
from x_prep.common import key
from x_prep.prims import add, sub, mul, div, sqrtf
from x_prep.markers import _f32
from core.resample_index_map import draw_permutation_key, permutation_key_lt, resample_key, key_join, key_lo, key_hi
from x_neighbors.spatial_stats_words import NH_INFO_WORDS

comptime NH_BATCH_WORDS = 1 << 24
"""Arena words a batch of replicates (or a chunk of co-occurrence rows) may take: a memory bound."""
comptime NH_KIND = UInt64(0x4E484F4F44454E52)
"""The `resample_key` kind of these permutations ("NHOODENR")."""

# ------------------------------------------------------------------ slots
comptime H_IP = 0        # i: indptr (n + 1)
comptime H_IX = 1        # i: indices (nnz)
comptime H_LAB = 2       # i: the cluster codes (n)
comptime H_LIB = 3       # i: the library codes (n)
comptime H_SL = 4        # i: the cells listed by (library, cell) (n)
comptime H_PIDX = 5      # i: a batch's sorted cells (B n)
comptime H_PL = 6        # i: a batch's shuffled labels (B n)
comptime H_CNT = 7       # i: the observed counts (K K)
comptime H_PC = 8        # i: a batch's counts (B K K)
comptime H_PAR = 9       # i: parameter words
comptime H_INFO = 10     # i: info words
comptime H_ACC = 11      # f: per pair Welford mean, M2 (2 K K)
comptime H_Z = 12        # f: the z-scores (K K)
comptime H_PKEY = 13     # l: a batch's permutation keys (B n)
comptime H_SKEY = 14     # l: (library, cell) keys (n)
comptime H_SKEY2 = 15
# lane devices-gaps-a: the permutation sort's second slots (x_neighbors/spatial_psort.mojo)
comptime H_PIDX2 = 16    # i: (B n)
comptime H_PKEY2 = 17    # l: (B n)
# lane w1379: of a call with min_cell_count or normalization='conditional' only
comptime H_SIZE = 18     # i: the cells of each cluster (K)
comptime H_RATIO = 19    # f: the part of a cluster's cells with a neighbour of the other (K K), when conditional
comptime H_NSLOT = 20

comptime C_XY = 0        # f: the coordinates (2 n)
comptime C_THR = 1       # f: the interval (L)
comptime C_OCC = 2       # f: the scores (K K (L - 1))
comptime C_TOT = 3       # f: the totals per threshold (L - 1)
comptime C_PROW = 4      # f: the label probabilities per threshold (K (L - 1))
comptime C_MM = 5        # f: thresh_min, thresh_max
comptime C_LAB = 6       # i: the cluster codes (n)
comptime C_ROW = 7       # i: a chunk's rows (C K (L - 1))
comptime C_CO = 8        # i: the counts (K K (L - 1)), then their cumulative sums
comptime C_PICK = 9      # i: the cells of the two smallest and of the largest x + y
comptime C_PAR = 10      # i: parameter words
comptime C_KEY = 11      # l: sort keys (n)
comptime C_KEY2 = 12
# lane spatial-3 (2026-11-29): the cell grid of the co-occurrence pairs (module note)
comptime C_GKEY = 13     # l: (cell, point) keys (n)
comptime C_GKEY2 = 14
comptime C_GPERM = 15    # i: the points in that order (n)
comptime C_GCS = 16      # i: the cell starts (cells + 1)
comptime C_GPAR = 17     # f: the cell side, the extent's lowest x and y
comptime C_GBOX = 18     # f: 4 per extent block (min x, max x, min y, max y)
comptime C_ALL = 19      # f: the coordinates of another number of columns than two (n of them each), else one word
comptime C_NSLOT = 20

# parameter words (both statistics)
comptime W_N = 0
comptime W_NNZ = 1
comptime W_K = 2
comptime W_P = 3
comptime W_KLO = 4
comptime W_KHI = 5
comptime W_L = 6
comptime W_X0 = 7
comptime W_GX = 8        # lane spatial-3: the co-occurrence grid's columns, rows
comptime W_GY = 9
comptime W_DIM = 10      # the co-occurrence coordinates' columns
comptime W_LEAST = 11    # lane w1379: the enrichment's min_cell_count, and bits 1 (a NaN score is 0), 2 (conditional)
comptime W_FORM = 12
comptime W_WORDS = 13

# ------------------------------------------------------------------ stage ids (spatial_stats chain)
comptime NH_BASE = RP_END
"""Right after spatial_ripley's range."""
comptime NH_CHECK = NH_BASE + 0
comptime NH_SKEYS = NH_BASE + 1
comptime NH_SLIST = NH_BASE + 2
comptime NH_COUNT = NH_BASE + 3
comptime NH_ZERO = NH_BASE + 4
comptime NH_PKEYS = NH_BASE + 5
comptime NH_PSORT = NH_BASE + 6
comptime NH_PLAB = NH_BASE + 7
comptime NH_ACC = NH_BASE + 8
comptime NH_Z = NH_BASE + 9
comptime CO_SUMKEYS = NH_BASE + 10
comptime CO_PICK = NH_BASE + 11
comptime CO_MINMAX = NH_BASE + 12
comptime CO_ROWS = NH_BASE + 13
comptime CO_FOLD = NH_BASE + 14
comptime CO_CUM = NH_BASE + 15
comptime CO_TOT = NH_BASE + 16
comptime CO_PROW = NH_BASE + 17
comptime CO_SCORE = NH_BASE + 18
comptime NH_END = NH_BASE + 19

# lane spatial-3 (2026-11-29): the co-occurrence grid's stages, after spatial_ripley's grid range (the
# executors' fourth chain), so no older stage pays their compares
comptime CG_BASE = RG_END
comptime CG_KEYS = CG_BASE + 0
comptime CG_PERM = CG_BASE + 1
comptime CG_CSTART = CG_BASE + 2
comptime CG_ROWS = CG_BASE + 3
comptime CG_BOX_PART = CG_BASE + 4
comptime CG_BOX_FIN = CG_BASE + 5
comptime CG_END = CG_BASE + 6

# co-occurrence of coordinates of another number of columns than two: ids in the gap below the 3-D Delaunay range, run by the
# permutation sort's chain of the executors (x_neighbors/spatial_stats.mojo)
comptime CW_BASE = PS_END
comptime CW_NARROW = CW_BASE + 0
comptime CW_SUMKEYS = CW_BASE + 1
comptime CW_MINMAX = CW_BASE + 2
comptime CW_END = CW_BASE + 3

# lane w1379: normalization='conditional' and min_cell_count, after every older range (the executors' last chain), so no older stage
# pays a compare. Conditional: a pair's statistic is its count over the cells of its first cluster that have a neighbour of the second
# (0 where none has). A cluster of fewer than min_cell_count cells leaves: its cells stand in a library of their own, after every other
# (code n), so no shuffle mixes them with the cells that stay, whose pairs count only the edges between them, as of the graph without the
# others; the last stage gives the pairs of a cluster that left the count 0 and the score NaN
comptime NC_BASE = RF_END
comptime NC_CELLS = NC_BASE + 0
comptime NC_ACC = NC_BASE + 1
comptime NC_Z = NC_BASE + 2
comptime NC_SIZES = NC_BASE + 3
comptime NC_APART = NC_BASE + 4
comptime NC_LAST = NC_BASE + 5
comptime NC_END = NC_BASE + 6


@always_inline
def _hw(g: GA, word: Int) -> Int:
    return Int(_i(g, H_PAR).unsafe_load(word))


@always_inline
def _cw(g: GA, word: Int) -> Int:
    return Int(_i(g, C_PAR).unsafe_load(word))


# ------------------------------------------------------------------ neighbourhood enrichment
@always_inline
def _nh_check(t: Int, g: GA):
    """Row t's span within [0, nnz] and its columns within [0, n) (info words)."""
    var n = _hw(g, W_N)
    var ip = _i(g, H_IP)
    var lo = Int(ip.unsafe_load(t))
    var hi = Int(ip.unsafe_load(t + 1))
    if lo < 0 or hi < lo or hi > _hw(g, W_NNZ):
        _ = Atomic[Int32].min(_i(g, H_INFO), Int32(t))
        return
    for e in range(lo, hi):
        var c = Int(_i(g, H_IX).unsafe_load(e))
        if c < 0 or c >= n:
            _ = Atomic[Int32].min(_i(g, H_INFO).unsafe_offset(1), Int32(t))
            return


@always_inline
def _nh_skeys(t: Int, g: GA):
    var n = Int64(_hw(g, W_N))
    _l(g, H_SKEY).unsafe_store(t, Int64(Int(_i(g, H_LIB).unsafe_load(t))) * n + Int64(t))


@always_inline
def _nh_slist(t: Int, g: GA):
    """Listed place t (n4 the sorted (library, cell) keys): its cell."""
    var n = Int64(_hw(g, W_N))
    _i(g, H_SL).unsafe_store(t, Int32(Int(_l(g, g.n4).unsafe_load(t) % n)))


@always_inline
def _nh_count(t: Int, g: GA):
    """Cell i's edges counted by (its label, the neighbour's label): t = rl n + i with the batch's shuffled
    labels (n4 >= 0) into H_PC[rl], or the observed labels (n4 < 0, rl = 0) into H_CNT."""
    var n = _hw(g, W_N)
    var k = _hw(g, W_K)
    var rl = t // n
    var i = t - rl * n
    var labs = _i(g, H_LAB)
    var cnt = _i(g, H_CNT)
    if g.n4 >= 0:
        labs = _i(g, H_PL).unsafe_offset(rl * n).unsafe_origin_cast[MutAnyOrigin]()
        cnt = _i(g, H_PC).unsafe_offset(rl * k * k).unsafe_origin_cast[MutAnyOrigin]()
    var a = Int(labs.unsafe_load(i))
    var ip = _i(g, H_IP)
    var ix = _i(g, H_IX)
    for e in range(Int(ip.unsafe_load(i)), Int(ip.unsafe_load(i + 1))):
        var b = Int(labs.unsafe_load(Int(ix.unsafe_load(e))))
        _ = Atomic[Int32].fetch_add(cnt.unsafe_offset(a * k + b), Int32(1))


@always_inline
def _nh_pkeys(t: Int, g: GA):
    """(replicate, cell) t = rl n + j of the batch starting at replicate n4: the cell's permutation key."""
    var n = _hw(g, W_N)
    var rl = t // n
    var j = t - rl * n
    var kk = key_join(Int32(_hw(g, W_KLO)), Int32(_hw(g, W_KHI)))
    _l(g, H_PKEY).unsafe_store(t, bitcast[DType.int64](draw_permutation_key(kk, g.n4 + rl, j)))
    _i(g, H_PIDX).unsafe_store(t, Int32(j))


@always_inline
def _nh_lt(g: GA, keys: LP, idx: IP, a: Int, b: Int) -> Bool:
    """(library, key, cell) ascending: the permutation order within each library."""
    var ja = Int(idx.unsafe_load(a))
    var jb = Int(idx.unsafe_load(b))
    var la = Int(_i(g, H_LIB).unsafe_load(ja))
    var lb = Int(_i(g, H_LIB).unsafe_load(jb))
    if la != lb:
        return la < lb
    return permutation_key_lt(bitcast[DType.uint64](keys.unsafe_load(a)), ja,
                              bitcast[DType.uint64](keys.unsafe_load(b)), jb)


@always_inline
def _nh_swap(keys: LP, idx: IP, a: Int, b: Int):
    var kv = keys.unsafe_load(a)
    keys.unsafe_store(a, keys.unsafe_load(b))
    keys.unsafe_store(b, kv)
    var j = idx.unsafe_load(a)
    idx.unsafe_store(a, idx.unsafe_load(b))
    idx.unsafe_store(b, j)


@always_inline
def _nh_sift(g: GA, keys: LP, idx: IP, start: Int, count: Int):
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= count:
            return
        if child + 1 < count and _nh_lt(g, keys, idx, child, child + 1):
            child += 1
        if _nh_lt(g, keys, idx, root, child):
            _nh_swap(keys, idx, root, child)
            root = child
        else:
            return


@always_inline
def _nh_psort(t: Int, g: GA):
    """Replicate t of the batch: its cells heap-sorted by (library, key, cell)."""
    var n = _hw(g, W_N)
    var keys = _l(g, H_PKEY).unsafe_offset(t * n).unsafe_origin_cast[MutAnyOrigin]()
    var idx = _i(g, H_PIDX).unsafe_offset(t * n).unsafe_origin_cast[MutAnyOrigin]()
    var start = n // 2 - 1
    while start >= 0:
        _nh_sift(g, keys, idx, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        _nh_swap(keys, idx, 0, end)
        _nh_sift(g, keys, idx, 0, end)
        end -= 1


@always_inline
def _nh_plab(t: Int, g: GA):
    """(replicate, place) t = rl n + k: the k-th listed cell takes the label of the k-th sorted cell (both
    orders list the libraries ascending, each library's block the same size)."""
    var n = _hw(g, W_N)
    var rl = t // n
    var k = t - rl * n
    var cell = Int(_i(g, H_SL).unsafe_load(k))
    var src = Int(_i(g, H_PIDX).unsafe_load(t))
    _i(g, H_PL).unsafe_store(rl * n + cell, _i(g, H_LAB).unsafe_load(src))


@always_inline
def _nh_acc(t: Int, g: GA):
    """Cluster pair t: the batch's n5 counts folded in ascending replicate order (Welford), replicates n4 .."""
    var kk = _hw(g, W_K) * _hw(g, W_K)
    var acc = _f(g, H_ACC)
    var mean = acc.unsafe_load(2 * t)
    var m2 = acc.unsafe_load(2 * t + 1)
    for rl in range(g.n5):
        var v = _f32(Int(_i(g, H_PC).unsafe_load(rl * kk + t)))
        var d = sub(v, mean)
        mean = add(mean, div(d, _f32(g.n4 + rl + 1)))
        m2 = add(m2, mul(d, sub(v, mean)))
    acc.unsafe_store(2 * t, mean)
    acc.unsafe_store(2 * t + 1, m2)


@always_inline
def _nh_z(t: Int, g: GA):
    """Cluster pair t: (count - mean) / std, the std of the replicates with ddof 0 (Squidpy). api-gaps-sc
    (2026-11-29): a zero std gives NaN, as Squidpy's `std[std == 0] = np.nan` (squidpy gr/_nhood.py:516; was
    the signed infinity or NaN of the division)."""
    var mean = _f(g, H_ACC).unsafe_load(2 * t)
    var sd = sqrtf(div(_f(g, H_ACC).unsafe_load(2 * t + 1), _f32(_hw(g, W_P))))
    var z = bitcast[DType.float32](UInt32(0x7FC00000))
    if sd != Float32(0):
        z = div(sub(_f32(Int(_i(g, H_CNT).unsafe_load(t))), mean), sd)
    _f(g, H_Z).unsafe_store(t, z)


# ---- normalization='conditional' (lane w1379): the cells stand behind the counts, in H_PC (from n5 K K on) and H_CNT (from K K)
@always_inline
def _nc_cells(t: Int, g: GA):
    """(replicate, cell, cluster b) t = (rl n + i) K + b: one more cell of i's cluster with a neighbour in b, if i has one. The labels
    as `_nh_count`'s: the batch's shuffled ones (n4 >= 0), or the observed."""
    var n = _hw(g, W_N)
    var k = _hw(g, W_K)
    var place = t // k
    var b = t - place * k
    var rl = place // n
    var i = place - rl * n
    var labs = _i(g, H_LAB)
    var cells = _i(g, H_CNT).unsafe_offset(k * k).unsafe_origin_cast[MutAnyOrigin]()
    if g.n4 >= 0:
        labs = _i(g, H_PL).unsafe_offset(rl * n).unsafe_origin_cast[MutAnyOrigin]()
        cells = _i(g, H_PC).unsafe_offset((g.n5 + rl) * k * k).unsafe_origin_cast[MutAnyOrigin]()
    var ip = _i(g, H_IP)
    var ix = _i(g, H_IX)
    for e in range(Int(ip.unsafe_load(i)), Int(ip.unsafe_load(i + 1))):
        if Int(labs.unsafe_load(Int(ix.unsafe_load(e)))) == b:
            _ = Atomic[Int32].fetch_add(cells.unsafe_offset(Int(labs.unsafe_load(i)) * k + b), Int32(1))
            return


@always_inline
def _nc_ratio(count: Int, cells: Int) -> Float32:
    """A pair's count over its cells; without a cell there is no edge: 0."""
    var nothing = Float32(0)
    return div(_f32(count), _f32(cells)) if cells > 0 else nothing


@always_inline
def _nc_acc(t: Int, g: GA):
    """`_nh_acc` of the counts over their cells."""
    var kk = _hw(g, W_K) * _hw(g, W_K)
    var acc = _f(g, H_ACC)
    var pc = _i(g, H_PC)
    var mean = acc.unsafe_load(2 * t)
    var m2 = acc.unsafe_load(2 * t + 1)
    for rl in range(g.n5):
        var v = _nc_ratio(Int(pc.unsafe_load(rl * kk + t)), Int(pc.unsafe_load((g.n5 + rl) * kk + t)))
        var d = sub(v, mean)
        mean = add(mean, div(d, _f32(g.n4 + rl + 1)))
        m2 = add(m2, mul(d, sub(v, mean)))
    acc.unsafe_store(2 * t, mean)
    acc.unsafe_store(2 * t + 1, m2)


@always_inline
def _nc_z(t: Int, g: GA):
    """`_nh_z` of the observed count over its cells."""
    var kk = _hw(g, W_K) * _hw(g, W_K)
    var mean = _f(g, H_ACC).unsafe_load(2 * t)
    var sd = sqrtf(div(_f(g, H_ACC).unsafe_load(2 * t + 1), _f32(_hw(g, W_P))))
    var z = bitcast[DType.float32](UInt32(0x7FC00000))
    if sd != Float32(0):
        z = div(sub(_nc_ratio(Int(_i(g, H_CNT).unsafe_load(t)), Int(_i(g, H_CNT).unsafe_load(kk + t))), mean), sd)
    _f(g, H_Z).unsafe_store(t, z)


@always_inline
def _nc_sizes(t: Int, g: GA):
    """Cell t counted in its cluster."""
    _ = Atomic[Int32].fetch_add(_i(g, H_SIZE).unsafe_offset(Int(_i(g, H_LAB).unsafe_load(t))), Int32(1))


@always_inline
def _nc_apart(t: Int, g: GA):
    """Cell t into the library of the cells that left, if its cluster is too small."""
    if Int(_i(g, H_SIZE).unsafe_load(Int(_i(g, H_LAB).unsafe_load(t)))) < _hw(g, W_LEAST):
        _i(g, H_LIB).unsafe_store(t, Int32(_hw(g, W_N)))


@always_inline
def _nc_last(t: Int, g: GA):
    """Cluster pair t as it is answered: a pair with a cluster that left, a NaN score as 0 where the call asks it, and the part of the
    first cluster's cells that have a neighbour of the second."""
    var k = _hw(g, W_K)
    var form = _hw(g, W_FORM)
    var a = t // k
    var cells = Int(_i(g, H_SIZE).unsafe_load(a))
    var left = min(cells, Int(_i(g, H_SIZE).unsafe_load(t - a * k))) < _hw(g, W_LEAST)
    var unknown = bitcast[DType.float32](UInt32(0x7FC00000))
    if left:
        _f(g, H_Z).unsafe_store(t, unknown)
        _i(g, H_CNT).unsafe_store(t, Int32(0))
    elif (form & 1) != 0 and (bitcast[DType.uint32](_f(g, H_Z).unsafe_load(t)) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
        _f(g, H_Z).unsafe_store(t, Float32(0))
    if (form & 2) != 0:
        _f(g, H_RATIO).unsafe_store(t, unknown if left else div(_f32(Int(_i(g, H_CNT).unsafe_load(k * k + t))), _f32(cells)))


# ------------------------------------------------------------------ co-occurrence
@always_inline
def _co_narrow(t: Int, g: GA):
    """Cell t's first two columns, by which the pairs are counted (one column: and 0)."""
    var w = _cw(g, W_DIM)
    var all = _f(g, C_ALL)
    var xy = _f(g, C_XY)
    xy.unsafe_store(2 * t, all.unsafe_load(w * t))
    xy.unsafe_store(2 * t + 1, all.unsafe_load(w * t + 1) if w > 1 else Float32(0))


@always_inline
def _co_sumkeys[ALL: Bool = False](t: Int, g: GA):
    """Cell t's x + y (ALL: the sum of all its columns, the first one first) as a unique key: ascending (n5 = 0) or
    descending (n5 = 1), a tie to the lower cell."""
    var s = Float32(0)
    comptime if ALL:
        var w = _cw(g, W_DIM)
        var all = _f(g, C_ALL)
        s = all.unsafe_load(w * t)
        for c in range(1, w):
            s = add(s, all.unsafe_load(w * t + c))
    else:
        s = add(_f(g, C_XY).unsafe_load(2 * t), _f(g, C_XY).unsafe_load(2 * t + 1))
    var kv = key(s)
    if g.n5 != 0:
        kv = ~kv
    _l(g, C_KEY).unsafe_store(t, (Int64(Int(kv)) << Int64(31)) | Int64(t))


@always_inline
def _co_pick(t: Int, g: GA):
    """ONE item (n4 the sorted keys): n5 = 0 the two smallest cells into C_PICK[0], [1]; n5 = 1 the largest into
    C_PICK[2]."""
    var keys = _l(g, g.n4)
    var mask = Int64(0x7FFFFFFF)
    if g.n5 == 0:
        _i(g, C_PICK).unsafe_store(0, Int32(Int(keys.unsafe_load(0) & mask)))
        _i(g, C_PICK).unsafe_store(1, Int32(Int(keys.unsafe_load(1) & mask)))
    else:
        _i(g, C_PICK).unsafe_store(2, Int32(Int(keys.unsafe_load(0) & mask)))


@always_inline
def _co_dist2(g: GA, a: Int, b: Int) -> Float32:
    var xy = _f(g, C_XY)
    return sqeuclidean_rows(xy, a * 2, xy, b * 2, 2)


@always_inline
def _co_apart[ALL: Bool](g: GA, a: Int, b: Int) -> Float32:
    """`_co_dist2`, or over all the columns."""
    comptime if ALL:
        var w = _cw(g, W_DIM)
        var all = _f(g, C_ALL)
        return sqeuclidean_rows(all, a * w, all, b * w, w)
    else:
        return _co_dist2(g, a, b)


@always_inline
def _co_minmax[ALL: Bool = False](t: Int, g: GA):
    """ONE item: Squidpy's thresh_min (the distance of the two smallest cells) and thresh_max (half the distance
    of the smallest and the largest), over all the columns (ALL: another number of them than two)."""
    var p = _i(g, C_PICK)
    var a = Int(p.unsafe_load(0))
    _f(g, C_MM).unsafe_store(0, identical_sqrt(_co_apart[ALL](g, a, Int(p.unsafe_load(1)))))
    _f(g, C_MM).unsafe_store(1, mul(identical_sqrt(_co_apart[ALL](g, a, Int(p.unsafe_load(2)))), Float32(0.5)))


@always_inline
def _co_rows(t: Int, g: GA):
    """Cell x = W_X0 + t of the chunk: every other cell y counted by (y's label, the first threshold
    interval[1 + k] its distance is within) into the cell's own row. api-gaps-sc (2026-11-29): a cell is not
    paired with itself, as Squidpy's `_occur_count` (`if i == j: continue`, squidpy gr/_ppatterns.py:315-316)."""
    var n = _cw(g, W_N)
    var kc = _cw(g, W_K)
    var nl = _cw(g, W_L) - 1
    var x = _cw(g, W_X0) + t
    var row = _i(g, C_ROW).unsafe_offset(t * kc * nl).unsafe_origin_cast[MutAnyOrigin]()
    for w in range(kc * nl):
        row.unsafe_store(w, Int32(0))
    var thr = _f(g, C_THR)
    var labs = _i(g, C_LAB)
    for y in range(n):
        if y == x:
            continue
        var a = first_radius_within(thr, 1, nl, _co_dist2(g, x, y))
        if a < nl:
            var at = Int(labs.unsafe_load(y)) * nl + a
            row.unsafe_store(at, row.unsafe_load(at) + Int32(1))


@always_inline
def _co_fold(t: Int, g: GA):
    """(label b, threshold k) t = b (L - 1) + k: the chunk's rows added, cells ascending, into the counts of
    (the cell's label, b, k) (n5 the chunk's cell count)."""
    var kc = _cw(g, W_K)
    var nl = _cw(g, W_L) - 1
    var x0 = _cw(g, W_X0)
    var co = _i(g, C_CO)
    for c in range(g.n5):
        var a = Int(_i(g, C_LAB).unsafe_load(x0 + c))
        var at = a * kc * nl + t
        co.unsafe_store(at, co.unsafe_load(at) + _i(g, C_ROW).unsafe_load(c * kc * nl + t))


@always_inline
def _co_cum(t: Int, g: GA):
    """Label pair t: its counts made cumulative over the thresholds (pairs within each distance)."""
    var nl = _cw(g, W_L) - 1
    var co = _i(g, C_CO)
    var s = Int32(0)
    for k in range(nl):
        s += co.unsafe_load(t * nl + k)
        co.unsafe_store(t * nl + k, s)


@always_inline
def _co_tot(t: Int, g: GA):
    """Threshold t's total over every label pair (an exact integer), as a float32."""
    var kc = _cw(g, W_K)
    var nl = _cw(g, W_L) - 1
    var s = 0
    for p in range(kc * kc):
        s += Int(_i(g, C_CO).unsafe_load(p * nl + t))
    _f(g, C_TOT).unsafe_store(t, _f32(s))


@always_inline
def _co_prow(t: Int, g: GA):
    """(label a, threshold k) t = a (L - 1) + k: p(a) = sum over b of p(a, b), b ascending."""
    var kc = _cw(g, W_K)
    var nl = _cw(g, W_L) - 1
    var a = t // nl
    var k = t - a * nl
    var tot = _f(g, C_TOT).unsafe_load(k)
    var s = Float32(0)
    for b in range(kc):
        s = add(s, div(_f32(Int(_i(g, C_CO).unsafe_load((a * kc + b) * nl + k))), tot))
    _f(g, C_PROW).unsafe_store(t, s)


@always_inline
def _co_score(t: Int, g: GA):
    """(a, b, k) t = (a K + b) (L - 1) + k: p(a, b) / p(a) / p(b) (Squidpy's `probs_matrix / probs[:, None] /
    probs`)."""
    var kc = _cw(g, W_K)
    var nl = _cw(g, W_L) - 1
    var k = t % nl
    var ab = t // nl
    var a = ab // kc
    var b = ab - a * kc
    var tot = _f(g, C_TOT).unsafe_load(k)
    var prow = _f(g, C_PROW)
    var pa = prow.unsafe_load(a * nl + k)
    var pb = prow.unsafe_load(b * nl + k)
    # api-gaps-sc (2026-11-29): Squidpy leaves the score 0 where a label's count at this threshold is 0
    # (`if probs[i] != 0.0 and row_sums[c, r] != 0.0`, squidpy gr/_ppatterns.py:377; was a NaN of 0 / 0)
    var score = Float32(0)
    if tot > Float32(0) and pa > Float32(0) and pb > Float32(0):
        var pab = div(_f32(Int(_i(g, C_CO).unsafe_load(t))), tot)
        score = div(div(pab, pa), pb)
    _f(g, C_OCC).unsafe_store(t, score)


# ------------------------------------------------------------------ the co-occurrence grid (lane spatial-3)
@always_inline
def _cg_box_part(t: Int, g: GA):
    """Extent block t (SP_BOX_BLOCK cells): min / max of x and y (comparisons only)."""
    var n = _cw(g, W_N)
    var xy = _f(g, C_XY)
    var lo = t * SP_BOX_BLOCK
    var hi = min(lo + SP_BOX_BLOCK, n)
    var bp = _f(g, C_GBOX)
    for a in range(2):
        var v0 = xy.unsafe_load(2 * lo + a)
        var v1 = v0
        for p in range(lo, hi):
            var v = xy.unsafe_load(2 * p + a)
            if v < v0:
                v0 = v
            if v > v1:
                v1 = v
        bp.unsafe_store(4 * t + 2 * a, v0)
        bp.unsafe_store(4 * t + 2 * a + 1, v1)


@always_inline
def _cg_box_fin(t: Int, g: GA):
    """ONE item: the blocks' extents folded into block 0's words (n4 the block count)."""
    var bp = _f(g, C_GBOX)
    for b in range(1, g.n4):
        for w in range(4):
            var v = bp.unsafe_load(4 * b + w)
            var lowest = w % 2 == 0
            if (lowest and v < bp.unsafe_load(w)) or (not lowest and v > bp.unsafe_load(w)):
                bp.unsafe_store(w, v)


@always_inline
def _cg_keys(t: Int, g: GA):
    """Cell t's unique (grid cell, cell) key."""
    var n = _cw(g, W_N)
    var xy = _f(g, C_XY)
    var gp = _f(g, C_GPAR)
    var h = gp.unsafe_load(0)
    var gx = _cw(g, W_GX)
    var cell = _cell_axis(xy.unsafe_load(2 * t + 1), gp.unsafe_load(2), h, _cw(g, W_GY)) * gx + _cell_axis(
        xy.unsafe_load(2 * t), gp.unsafe_load(1), h, gx)
    _l(g, C_GKEY).unsafe_store(t, Int64(cell) * Int64(n) + Int64(t))


@always_inline
def _cg_perm(t: Int, g: GA):
    var n = Int64(_cw(g, W_N))
    _i(g, C_GPERM).unsafe_store(t, Int32(Int(_l(g, g.n4).unsafe_load(t) % n)))


@always_inline
def _cg_cstart(t: Int, g: GA):
    var n = _cw(g, W_N)
    _i(g, C_GCS).unsafe_store(t, Int32(_lower_bound(_l(g, g.n4), n, Int64(t) * Int64(n))))


@always_inline
def _cg_rows(t: Int, g: GA):
    """`_co_rows` from the grid: cell x = W_X0 + t against the other cells within the largest threshold (itself
    skipped, as `_co_rows`), each counted by (its label, the first threshold its distance is within); the same
    integers."""
    var kc = _cw(g, W_K)
    var nl = _cw(g, W_L) - 1
    var x = _cw(g, W_X0) + t
    var row = _i(g, C_ROW).unsafe_offset(t * kc * nl).unsafe_origin_cast[MutAnyOrigin]()
    for w in range(kc * nl):
        row.unsafe_store(w, Int32(0))
    var thr = _f(g, C_THR)
    var labs = _i(g, C_LAB)
    var xy = _f(g, C_XY)
    var gp = _f(g, C_GPAR)
    var h = gp.unsafe_load(0)
    var gx = _cw(g, W_GX)
    var gy = _cw(g, W_GY)
    var cs = _i(g, C_GCS)
    var perm = _i(g, C_GPERM)
    var rmax = thr.unsafe_load(nl)
    var cx = _cell_axis(xy.unsafe_load(2 * x), gp.unsafe_load(1), h, gx)
    var cy = _cell_axis(xy.unsafe_load(2 * x + 1), gp.unsafe_load(2), h, gy)
    var last = _ring_last_of(cx, cy, gx, gy)
    for k in range(last + 1):
        if _stop_of(k, rmax, h):
            break
        for idx in range(_ring_cells(k)):
            var cell = _ring_cell_of(cx, cy, k, idx, gx, gy)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var y = Int(perm.unsafe_load(pos))
                if y == x:
                    continue
                var a = first_radius_within(thr, 1, nl, _co_dist2(g, x, y))
                if a < nl:
                    var at = Int(labs.unsafe_load(y)) * nl + a
                    row.unsafe_store(at, row.unsafe_load(at) + Int32(1))


@always_inline
def nh_item[S: Int](t: Int, g: GA):
    """Stage S's item t (stages NH_BASE .. NH_END - 1, and lane spatial-3's CG_BASE .. CG_END - 1)."""
    comptime if S == NH_CHECK:
        _nh_check(t, g)
    elif S == NH_SKEYS:
        _nh_skeys(t, g)
    elif S == NH_SLIST:
        _nh_slist(t, g)
    elif S == NH_COUNT:
        _nh_count(t, g)
    elif S == NH_ZERO:
        # slot n4 zeroed (the device arenas are not zeroed by their alloc): int words (n5 = 0) or floats (n5 = 1)
        if g.n5 == 0:
            _i(g, g.n4).unsafe_store(t, Int32(0))
        else:
            _f(g, g.n4).unsafe_store(t, Float32(0))
    elif S == NH_PKEYS:
        _nh_pkeys(t, g)
    elif S == NH_PSORT:
        _nh_psort(t, g)
    elif S == NH_PLAB:
        _nh_plab(t, g)
    elif S == NH_ACC:
        _nh_acc(t, g)
    elif S == NH_Z:
        _nh_z(t, g)
    elif S == CO_SUMKEYS:
        _co_sumkeys(t, g)
    elif S == CO_PICK:
        _co_pick(t, g)
    elif S == CO_MINMAX:
        _co_minmax(t, g)
    elif S == CO_ROWS:
        _co_rows(t, g)
    elif S == CO_FOLD:
        _co_fold(t, g)
    elif S == CO_CUM:
        _co_cum(t, g)
    elif S == CO_TOT:
        _co_tot(t, g)
    elif S == CO_PROW:
        _co_prow(t, g)
    elif S == CO_SCORE:
        _co_score(t, g)
    # lane spatial-3: the co-occurrence grid
    elif S == CG_KEYS:
        _cg_keys(t, g)
    elif S == CG_PERM:
        _cg_perm(t, g)
    elif S == CG_CSTART:
        _cg_cstart(t, g)
    elif S == CG_ROWS:
        _cg_rows(t, g)
    elif S == CG_BOX_PART:
        _cg_box_part(t, g)
    elif S == CG_BOX_FIN:
        _cg_box_fin(t, g)
    elif S == CW_NARROW:
        _co_narrow(t, g)
    elif S == CW_SUMKEYS:
        _co_sumkeys[True](t, g)
    elif S == CW_MINMAX:
        _co_minmax[True](t, g)
    # lane w1379: normalization='conditional'
    elif S == NC_CELLS:
        _nc_cells(t, g)
    elif S == NC_ACC:
        _nc_acc(t, g)
    elif S == NC_Z:
        _nc_z(t, g)
    elif S == NC_SIZES:
        _nc_sizes(t, g)
    elif S == NC_APART:
        _nc_apart(t, g)
    elif S == NC_LAST:
        _nc_last(t, g)


# ------------------------------------------------------------------ the drivers (both columns)
@fieldwise_init
struct NhoodRequest(Copyable, Movable):
    """One `nhood_enrichment` call (`nh_request_of`): the graph (indptr n + 1, indices nnz int32), the cluster
    codes (n int32 in [0, K)), the library codes (n int32; 0 everywhere without libraries), the permutations and
    their seed, and the caller's outputs (z-scores K x K float32, counts K x K int32, info NH_INFO_WORDS). Lane w1379: conditional, the
    statistic is the count over the cells with such a neighbour, and out_ratio (K x K float32) the part of a cluster's cells they are;
    least, the cells below which a cluster leaves (0: none does); zero_nan, a kept pair's NaN score is 0."""
    var indptr: Int
    var indices: Int
    var labels: Int
    var libraries: Int
    var out_z: Int
    var out_count: Int
    var info: Int
    var n: Int
    var nnz: Int
    var k: Int
    var n_perms: Int
    var seed: Int
    var has_libraries: Bool
    var conditional: Bool
    var least: Int
    var zero_nan: Bool
    var out_ratio: Int

    def asks(self) -> Bool:
        """Whether the last stage has work."""
        return self.conditional or self.least > 0


@always_inline
def _nh_replicate(n: Int, k: Int, conditional: Bool = False) -> Int:
    """The words of one replicate: keys, sorted cells, labels and counts (and as many cells behind them when conditional)."""
    return 4 * n + (2 * k * k if conditional else k * k)


def nh_most(request: NhoodRequest) -> Int:
    """The words a batch takes at most: every replicate's, or NH_BATCH_WORDS."""
    return min(request.n_perms * _nh_replicate(request.n, request.k, request.conditional), NH_BATCH_WORDS)


def nh_batch(n: Int, k: Int, n_perms: Int, words: Int = NH_BATCH_WORDS, conditional: Bool = False) -> Int:
    """Replicates per batch: as many as `words` hold (`_nh_replicate`), at least one, at most n_perms (a memory bound).
    The counts are folded in the replicates' own order, so the answer is the same for every batch size."""
    return max(1, min(words // max(_nh_replicate(n, k, conditional), 1), max(n_perms, 1)))


def nh_drive[E: GExec](mut ex: E, request: NhoodRequest, words: Int = NH_BATCH_WORDS) raises:
    """The whole statistic on one column (module note). `words`: what a batch of replicates may hold (the device's:
    core/device_room.mojo)."""
    var n = request.n
    var kc = request.k
    var kk = kc * kc
    var nnz = request.nnz
    var conditional = request.conditional
    var counted = 2 * kk if conditional else kk  # the counts, and behind them the cells
    var batch = nh_batch(n, kc, request.n_perms, words, conditional)
    var lb = Lay(H_NSLOT)
    lb.i(H_IP, n + 1)
    lb.i(H_IX, nnz)
    lb.i(H_LAB, n)
    lb.i(H_LIB, n)
    lb.i(H_SL, n)
    lb.i(H_PIDX, batch * n)
    lb.i(H_PL, batch * n)
    lb.i(H_CNT, counted)
    lb.i(H_PC, batch * counted)
    lb.i(H_PAR, W_WORDS)
    lb.i(H_INFO, NH_INFO_WORDS)
    lb.f(H_ACC, 2 * kk)
    lb.f(H_Z, kk)
    var asks = request.asks()
    if asks:
        lb.i(H_SIZE, kc)
        lb.f(H_RATIO, kk if conditional else 1)
    lb.l(H_PKEY, batch * n)
    lb.l(H_SKEY, n)
    lb.l(H_SKEY2, n)
    # the permutation sort's second slots, for the batches that sort across the threads
    var pairs2 = max(ps_replicates_across(batch, request.n_perms) * n, 1)
    lb.i(H_PIDX2, pairs2)
    lb.l(H_PKEY2, pairs2)
    var g = ex.alloc(lb)
    var key = resample_key(UInt64(request.seed), NH_KIND)
    var par = List[Int32](length=W_WORDS, fill=Int32(0))
    par[W_N] = Int32(n)
    par[W_NNZ] = Int32(nnz)
    par[W_K] = Int32(kc)
    par[W_P] = Int32(request.n_perms)
    par[W_KLO] = key_lo(key)
    par[W_KHI] = key_hi(key)
    par[W_LEAST] = Int32(min(request.least, n + 1))
    par[W_FORM] = Int32((1 if request.zero_nan else 0) + (2 if conditional else 0))
    ex.up_i(H_PAR, Int(par.unsafe_ptr()), W_WORDS)
    _ = par^  # up_i read it through an address (it drains before returning)
    var info0: List[Int32] = [Int32(n), Int32(n)]
    ex.up_i(H_INFO, Int(info0.unsafe_ptr()), NH_INFO_WORDS)
    _ = info0^
    ex.up_i(H_IP, request.indptr, n + 1)
    ex.up_i(H_IX, request.indices, nnz)
    ex.up_i(H_LAB, request.labels, n)
    var q = g
    if request.has_libraries:
        ex.up_i(H_LIB, request.libraries, n)
    else:
        var zl = q
        zl.n4 = H_LIB
        ex.run(NH_ZERO, n, zl)
    ex.run(NH_CHECK, n, q)
    var info = ex.get_is(H_INFO, NH_INFO_WORDS)
    IPU(unsafe_from_address=request.info).unsafe_store(0, info[0])
    IPU(unsafe_from_address=request.info).unsafe_store(1, info[1])
    if Int(info[0]) < n or Int(info[1]) < n:
        return
    # the observed counts
    var zc = q
    zc.n4 = H_CNT
    ex.run(NH_ZERO, counted, zc)
    var oc = q
    oc.n4 = -1
    ex.run(NH_COUNT, n, oc)
    if conditional:
        ex.run(NC_CELLS, n * kc, oc)
    if asks:
        var zs = q
        zs.n4 = H_SIZE
        ex.run(NH_ZERO, kc, zs)
        ex.run(NC_SIZES, n, q)
        if request.least > 0:
            ex.run(NC_APART, n, q)
    # the cells listed by (library, cell)
    ex.run(NH_SKEYS, n, q)
    var sk = gp_sort(ex, g, H_SKEY, H_SKEY2, n)
    var sl = q
    sl.n4 = sk
    ex.run(NH_SLIST, n, sl)
    var za = q
    za.n4 = H_ACC
    za.n5 = 1
    ex.run(NH_ZERO, 2 * kk, za)
    # the replicates, in batches (a memory bound)
    var r0 = 0
    while r0 < request.n_perms:  # driver-loop: over batches of replicates (nh_batch, a memory bound)
        var bsz = min(batch, request.n_perms - r0)
        var pb = q
        pb.n4 = r0
        pb.n5 = bsz
        ex.run(NH_PKEYS, bsz * n, pb)
        # lane devices-gaps-a: a batch of fewer than PS_FILL_REPLICATES replicates sorts across the threads by
        # (library, key, cell) (x_neighbors/spatial_psort.mojo, the same order, so the same permutation)
        if bsz < PS_FILL_REPLICATES:
            ps_sort_pairs(ex, pb, bsz, n, H_PKEY, H_PIDX, H_PKEY2, H_PIDX2, H_LIB)
        else:
            ex.run(NH_PSORT, bsz, pb)
        ex.run(NH_PLAB, bsz * n, pb)
        var zp = q
        zp.n4 = H_PC
        ex.run(NH_ZERO, bsz * counted, zp)
        ex.run(NH_COUNT, bsz * n, pb)
        if conditional:
            ex.run(NC_CELLS, bsz * n * kc, pb)
        ex.run(NC_ACC if conditional else NH_ACC, kk, pb)
        r0 += bsz
    ex.run(NC_Z if conditional else NH_Z, kk, q)
    if asks:
        ex.run(NC_LAST, kk, q)
    ex.down_f(H_Z, request.out_z, kk)
    ex.down_i(H_CNT, request.out_count, kk)
    if conditional:
        ex.down_f(H_RATIO, request.out_ratio, kk)


def nh_request_of(a: List[Int], p: List[Int]) raises -> NhoodRequest:
    """The descriptor operation `spatial_nhood`'s words (op 106, aux 29): addresses (indptr, indices, labels, libraries,
    out z, out count, info, out ratio), ints (n, nnz, K, n_perms, seed, flags: 1 has_libraries, 2 conditional, 4 zero_nan, least).
    Without libraries their address is any valid address (never read), and so is the ratio's of a call that is not conditional. A request
    of another layout is refused."""
    if len(a) != 8 or len(p) != 7:
        raise Error("x_neighbors: spatial_nhood: the request layout differs")
    for w in range(8):  # driver-loop: over the operation's fixed address words
        if a[w] == 0:
            raise Error("x_neighbors: null buffer address")
    for w in range(7):  # driver-loop: over the operation's size words
        if p[w] < 0:
            raise Error("x_neighbors: a negative size was passed")
    if p[0] < 1 or p[2] < 1 or p[3] < 1:
        raise Error("x_neighbors: spatial_nhood: an invalid word was passed")
    return NhoodRequest(a[0], a[1], a[2], a[3], a[4], a[5], a[6], p[0], p[1], p[2], p[3], p[4], (p[5] & 1) != 0, (p[5] & 2) != 0,
                        p[6], (p[5] & 4) != 0, a[7])


@fieldwise_init
struct CooccurRequest(Copyable, Movable):
    """One `co_occurrence` call (`co_request_of`): the points (n x dim float32), the cluster codes (n int32 in
    [0, K)), the interval (L float32 given, sorted, or `steps` from Squidpy's thresholds), and the caller's
    outputs (scores K x K x (L - 1) float32, the interval L float32)."""
    var coords: Int
    var labels: Int
    var interval_in: Int
    var out_occ: Int
    var out_interval: Int
    var n: Int
    var k: Int
    var steps: Int
    var has_interval: Bool
    var dim: Int


def co_drive[E: GExec](mut ex: E, request: CooccurRequest) raises:
    """The whole score on one column (module note)."""
    var n = request.n
    var kc = request.k
    var nl = request.steps - 1
    var per = kc * nl
    var chunk = max(1, min(n, NH_BATCH_WORDS // max(per, 1)))
    var lb = Lay(C_NSLOT)
    lb.f(C_XY, 2 * n)
    lb.f(C_THR, request.steps)
    lb.f(C_OCC, kc * kc * nl)
    lb.f(C_TOT, nl)
    lb.f(C_PROW, kc * nl)
    lb.f(C_MM, 2)
    lb.i(C_LAB, n)
    lb.i(C_ROW, chunk * per)
    lb.i(C_CO, kc * kc * nl)
    lb.i(C_PICK, 4)
    lb.i(C_PAR, W_WORDS)
    lb.l(C_KEY, n)
    lb.l(C_KEY2, n)
    # lane spatial-3: the grid's slots only with a given interval (Squidpy's own thresholds reach half the
    # extent's diagonal, whose disc covers the extent: no grid pays there, and those calls lay out as before)
    var gs = request.has_interval
    var nbox = (n + SP_BOX_BLOCK - 1) // SP_BOX_BLOCK
    lb.l(C_GKEY, n if gs else 1)
    lb.l(C_GKEY2, n if gs else 1)
    lb.i(C_GPERM, n if gs else 1)
    lb.i(C_GCS, _sp_cells_max(n) + 1 if gs else 1)
    lb.f(C_GPAR, 3)
    lb.f(C_GBOX, 4 * nbox if gs else 1)
    var other = request.dim != 2
    lb.f(C_ALL, n * request.dim if other else 1)
    var g = ex.alloc(lb)
    var par = List[Int32](length=W_WORDS, fill=Int32(0))
    par[W_N] = Int32(n)
    par[W_K] = Int32(kc)
    par[W_L] = Int32(request.steps)
    par[W_DIM] = Int32(request.dim)
    ex.up_i(C_PAR, Int(par.unsafe_ptr()), W_WORDS)
    ex.up_f(C_ALL if other else C_XY, request.coords, request.dim * n)
    ex.up_i(C_LAB, request.labels, n)
    var q = g
    if other:
        ex.run(CW_NARROW, n, q)
    if request.has_interval:
        # Squidpy sorts a given interval: an insertion sort of its L words (a parameter, read once)
        ex.up_f(C_THR, request.interval_in, request.steps)
        var given = ex.get_fs(C_THR, request.steps)
        for k in range(1, request.steps):  # driver-loop: over the given interval (a parameter)
            var v = given[k]
            var j = k - 1
            while j >= 0 and given[j] > v:
                given[j + 1] = given[j]
                j -= 1
            given[j + 1] = v
        ex.up_f(C_THR, Int(given.unsafe_ptr()), request.steps)
        _ = given^  # up_f read it through an address (it drains before returning)
    else:
        # Squidpy's `_find_min_max`, then numpy's linspace in float64 rounded once to float32
        var a = q
        a.n5 = 0
        var sumkeys = CW_SUMKEYS if other else CO_SUMKEYS
        ex.run(sumkeys, n, a)
        var s0 = gp_sort(ex, g, C_KEY, C_KEY2, n)
        var p0 = q
        p0.n4 = s0
        p0.n5 = 0
        ex.run(CO_PICK, 1, p0)
        var d = q
        d.n5 = 1
        ex.run(sumkeys, n, d)
        var s1 = gp_sort(ex, g, C_KEY, C_KEY2, n)
        var p1 = q
        p1.n4 = s1
        p1.n5 = 1
        ex.run(CO_PICK, 1, p1)
        ex.run(CW_MINMAX if other else CO_MINMAX, 1, q)
        var mm = ex.get_fs(C_MM, 2)
        var lo = Float64(mm[0])
        var hi = Float64(mm[1])
        var thr = List[Float32](length=request.steps, fill=Float32(0))
        var step = (hi - lo) / Float64(request.steps - 1)
        for k in range(request.steps):  # driver-loop: over the interval grid (a parameter)
            # w95-census-c (2026-12-14): the product pinned (two roundings on every column; census site
            # op_spatial_cooccur 1/0, host and device libraries)
            thr[k] = Float32(lo + identical_mul64(Float64(k), step))
        thr[request.steps - 1] = Float32(hi)
        ex.up_f(C_THR, Int(thr.unsafe_ptr()), request.steps)
        _ = thr^
    var zc = q
    zc.n4 = C_CO
    ex.run(NH_ZERO, kc * kc * nl, zc)
    # lane spatial-3: the cell grid where it pays (spatial_ripley.rp_grid_pays over the largest threshold;
    # decided once per call): the same integer counts from the cells within that threshold
    var grid = False
    if gs:
        var bq = q
        bq.n4 = nbox
        ex.run(CG_BOX_PART, nbox, bq)
        ex.run(CG_BOX_FIN, 1, bq)
        var box = ex.get_fs(C_GBOX, 4)
        var thr_all = ex.get_fs(C_THR, request.steps)
        var bw = Float64(box[1]) - Float64(box[0])
        var bh = Float64(box[3]) - Float64(box[2])
        var side = _sp_grid(n, Float32(bw), Float32(bh))
        grid = rp_grid_pays(Float64(thr_all[request.steps - 1]), Float64(side), n)
        if grid:
            var gx = Int(bw / Float64(side)) + 1
            var gy = Int(bh / Float64(side)) + 1
            if gx * gy > _sp_cells_max(n):
                gy = max(1, _sp_cells_max(n) // gx)
            par[W_GX] = Int32(gx)
            par[W_GY] = Int32(gy)
            ex.up_i(C_PAR, Int(par.unsafe_ptr()), W_WORDS)
            var gpar: List[Float32] = [side, box[0], box[2]]
            ex.up_f(C_GPAR, Int(gpar.unsafe_ptr()), 3)
            _ = gpar^
            ex.run(CG_KEYS, n, q)
            var gk = gp_sort(ex, g, C_GKEY, C_GKEY2, n)
            var pq = q
            pq.n4 = gk
            ex.run(CG_PERM, n, pq)
            ex.run(CG_CSTART, gx * gy + 1, pq)
    var x0 = 0
    while x0 < n:  # driver-loop: over chunks of cells (a memory bound)
        var c = min(chunk, n - x0)
        par[W_X0] = Int32(x0)
        ex.up_i(C_PAR, Int(par.unsafe_ptr()), W_WORDS)
        ex.run(CG_ROWS if grid else CO_ROWS, c, q)
        var fq = q
        fq.n5 = c
        ex.run(CO_FOLD, per, fq)
        x0 += c
    ex.run(CO_CUM, kc * kc, q)
    ex.run(CO_TOT, nl, q)
    ex.run(CO_PROW, kc * nl, q)
    ex.run(CO_SCORE, kc * kc * nl, q)
    ex.down_f(C_OCC, request.out_occ, kc * kc * nl)
    ex.down_f(C_THR, request.out_interval, request.steps)


def co_request_of(a: List[Int], p: List[Int]) raises -> CooccurRequest:
    """The descriptor operation `spatial_cooccur`'s words (op 107, aux 30): addresses (coords, labels, interval in, out
    scores, out interval), ints (n, K, L, has_interval, and the coordinates' columns: 2 when it is left out). Without a
    given interval its address is any valid address (never read)."""
    var dim = p[4] if len(p) > 4 else 2
    for w in range(5):  # driver-loop: over the operation's fixed address words
        if a[w] == 0:
            raise Error("x_neighbors: null buffer address")
    if p[0] < 2 or p[1] < 1 or p[2] < 2 or p[3] < 0 or dim < 1:
        raise Error("x_neighbors: spatial_cooccur: an invalid word was passed")
    return CooccurRequest(a[0], a[1], a[2], a[3], a[4], p[0], p[1], p[2], p[3] != 0, dim)
