# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Moran's I and Geary's C of many features on one spatial graph, as parallel items in a fixed order (lane
spatial-2, 2026-11-29).

References: Squidpy `gr.spatial_autocorr` (squidpy/gr/_ppatterns.py: `_morans_i`, `_gearys_c`, `_p_value_calc`,
`_analytic_pval`, `_g_moments`), esda `Moran` / `Geary` (the normality and randomisation moments of Cliff and
Ord), statsmodels `multipletests` (the corrections, through x_prep/markers.mojo's Benjamini-Hochberg and
Bonferroni units, called as they are).

THE STAGES run as items of launches in the form of x_neighbors/spatial_par.mojo (graph_par's `GA` arguments,
`Lay` layout, `GExec` executors; `gp_sort` reused as it is). The device runs an item per thread
(x_neighbors/spatial_dev.mojo), the host column the SAME items across its cores (x_neighbors/spatial_host.mojo),
and ONE driver (`sa_drive`) issues them in the same order with the same control decisions on both. No item reads
what another item of the same launch writes, every fold is an ascending loop inside one item, and every float
operation is the project's own form (x_prep/prims.mojo), so the two columns agree bit for bit by construction.

  the graph     SA_CHECK, one item per row: the row's columns strictly ascending and in range (refused by row
                otherwise), the l1 row normalisation (`transformation`, sklearn's `normalize(norm="l1")`: a row of
                zero norm is kept), the row sum. The column sums: unique (column, entry) keys sorted (`gp_sort`),
                then one item per column folds its entries ascending (SA_CSUM). The moments s0, s1, s2 (esda,
                Squidpy's `_g_moments`): one item per row (SA_MROW: its s1 terms, the transpose found by a binary
                search of the other row, and (r_i + c_i)^2), one per block of SA_BLOCK rows, then one item.
  the features  two passes per feature over blocks of rows (SA_FPART, SA_FFIN): the mean, then the centred
                values Z (feature-major) with their sums of squares and fourth powers (the kurtosis of the
                randomisation moments).
  the statistic one item per (replicate, feature, block of rows) (SA_SPART) and one per (replicate, feature)
                folding the blocks (SA_SFIN): Moran's I = n / s0 * sum_i z_i sum_j w_ij z_j / sum z^2, Geary's
                C = (n - 1) sum_ij w_ij (z_i - z_j)^2 / (2 s0 sum z^2), on the observed order or on a replicate's
                permutation of the cells (the same permutation for every feature, as Squidpy's
                `rng.permutation(vals, axis=1)`).
  permutations  replicate r's keys `draw_permutation_key(key, r, j)` (resample/checks/index_map.mojo, the
                package's permutation draw, keyed by `resample_key(seed, SA_KIND)`), one item per (replicate,
                cell); then one item per replicate heap-sorts its cells under `permutation_key_lt`: the sorted
                cells are the permutation. A replicate's permutation is a pure function of (seed, r), so the
                result does not depend on the batch size, the worker count or the device. Replicates run in
                batches (a memory bound, `sa_batch`); one item per feature folds each batch's statistics in
                ascending replicate order into its running counts and Welford mean and sum of squares (SA_ACC).
  the result    one item per feature (SA_RESULT): the analytic moments and p-values, the permutation p-values;
                the corrections per p-value column (x_prep/markers.mojo `rg_bh_part_unit`, `rg_bh_scan_unit`,
                `rg_adjust_unit` over the column's sorted p-values; a NaN p-value keeps a NaN adjusted value);
                the rows ordered by the statistic (Moran descending, Geary ascending, NaN last, a tie by the
                lower feature index), Squidpy's `sort_values`.
"""
from std.atomic import Atomic
from std.memory import bitcast
from x_neighbors.items import FP, IP
from x_neighbors.graph_par import GA, GExec, Lay, LP, IPU, gp_sort
from x_neighbors.spatial_par import _f, _i, _l, _lower_bound
from x_neighbors.spatial_psort import ps_replicates_across, ps_sort_pairs, PS_FILL_REPLICATES
from x_prep.common import key
from x_prep.prims import add, sub, mul, div, sqrtf
from core.nan_canon import nan_f32 as _nan
from core.tails_d64 import d_gammaincc_f32  # lanes w530-t1 / w530-t2: the one incomplete gamma (x_prep/stats.mojo gammaincc deleted)
from x_prep.markers import _f32, rg_bh_part_unit, rg_bh_scan_unit, rg_adjust_unit, rg_bh_blocks, RG_ADJ_BONFERRONI
from core.resample_index_map import draw_permutation_key, permutation_key_lt, resample_key, key_join, key_lo, key_hi
from resample.resample_intervals import permutation_bounds, permutation_pvalue_of_counts
from x_neighbors.spatial_stats_words import (
    SA_MORAN, SA_GEARY, SA_ALT_SQUIDPY, SA_ALT_TWO_SIDED, SA_ALT_LESS, SA_ALT_GREATER, SA_CORR_NONE, SA_CORR_BH,
    SA_CORR_BONFERRONI, SA_R_STAT, SA_R_PNORM, SA_R_VNORM, SA_R_PRAND, SA_R_VRAND, SA_R_PZSIM, SA_R_PSIM, SA_R_VSIM,
    SA_R_ADJ, SA_R_COLS, SA_INFO_WORDS,
)

# ------------------------------------------------------------------ words (the public ones: spatial_stats_words.mojo)

comptime SA_BLOCK = 256
"""Rows per item of the blocked folds (a fixed constant: the fold order does not depend on the device)."""
comptime SA_BATCH_WORDS = 1 << 24
"""Arena words a batch of replicates may take (keys, permutations, partials): a memory bound, not a size rule."""
comptime SA_KIND = UInt64(0x53415554434F5252)
"""The `resample_key` kind of these permutations ("SAUTCORR")."""

# ------------------------------------------------------------------ slots
comptime A_W = 0         # f: the weights (nnz), normalised in place
comptime A_X = 1         # f: the values as given (n x mf, row-major)
comptime A_Z = 2         # f: the centred values (m x n, feature-major)
comptime A_RS = 3        # f: row sums (n)
comptime A_CS = 4        # f: column sums (n)
comptime A_MROW = 5      # f: per row (s1 term, s2 term) (2 n)
comptime A_MPART = 6     # f: per row block (s0, s1, s2) (3 nb)
comptime A_MOM = 7       # f: s0, s1, s2
comptime A_FEAT = 8      # f: per feature mean, sum z^2, sum z^4 (3 m)
comptime A_FPART = 9     # f: per (feature, block): sum, sum z^2, sum z^4 (3 m nb)
comptime A_SPART = 10    # f: per (replicate, feature, block) partial (B m nb)
comptime A_OBS = 11      # f: the observed statistic (m)
comptime A_SIMB = 12     # f: a batch's statistics (B m)
comptime A_ACC = 13      # f: per feature Welford mean, M2 (2 m)
comptime A_RES = 14      # f: the result columns (SA_R_COLS m)
comptime A_BS = 15       # f: one column's p-values sorted (m)
comptime A_BQ = 16       # f: their cumulative minima (m)
comptime A_BP = 17       # f: the block minima (rg_bh_blocks(m))
comptime A_OUT = 18      # f: the result in the published row order (SA_R_COLS m)
comptime A_IP = 19       # i: indptr (n + 1)
comptime A_IX = 20       # i: indices (nnz)
comptime A_COLS = 21     # i: the feature columns (m)
comptime A_PAR = 22      # i: parameter words
comptime A_INFO = 23     # i: info words
comptime A_PIDX = 24     # i: a batch's permutations (B n)
comptime A_CNT = 25      # i: per feature counts: >= observed, <= upper bound, >= lower bound (3 m)
comptime A_Q = 26        # i: the correction units' words (8)
comptime A_ORDER = 27    # i: the published row order (m)
comptime A_CKEY = 28     # l: (column, entry) keys (nnz)
comptime A_CKEY2 = 29
comptime A_PKEY = 30     # l: a batch's permutation keys (B n)
comptime A_SKEY = 31     # l: sort keys of a result column (m)
comptime A_SKEY2 = 32
# lane devices-gaps-a: the permutation sort's second slots (x_neighbors/spatial_psort.mojo)
comptime A_PIDX2 = 33    # i: (B n)
comptime A_PKEY2 = 34    # l: (B n)
comptime A_NSLOT = 35

# A_PAR words
comptime W_N = 0
comptime W_NNZ = 1
comptime W_MF = 2
comptime W_M = 3
comptime W_MODE = 4
comptime W_NB = 5
comptime W_P = 6
comptime W_KLO = 7
comptime W_KHI = 8
comptime W_TWO = 9
comptime W_ALT = 10
comptime W_TRANSFORM = 11
comptime W_WORDS = 12

# ------------------------------------------------------------------ stage ids (spatial_dev / spatial_host chain 2)
comptime SA_BASE = 32
comptime SA_CHECK = SA_BASE + 0
comptime SA_CKEYS = SA_BASE + 1
comptime SA_CSUM = SA_BASE + 2
comptime SA_MROW = SA_BASE + 3
comptime SA_MPART = SA_BASE + 4
comptime SA_MFIN = SA_BASE + 5
comptime SA_FPART = SA_BASE + 6
comptime SA_FFIN = SA_BASE + 7
comptime SA_PKEYS = SA_BASE + 8
comptime SA_PSORT = SA_BASE + 9
comptime SA_SPART = SA_BASE + 10
comptime SA_SFIN = SA_BASE + 11
comptime SA_ACC = SA_BASE + 12
comptime SA_RESULT = SA_BASE + 13
comptime SA_BKEYS = SA_BASE + 14
comptime SA_BGATHER = SA_BASE + 15
comptime SA_BH_PART = SA_BASE + 16
comptime SA_BH_SCAN = SA_BASE + 17
comptime SA_ADJUST = SA_BASE + 18
comptime SA_ADJ_NAN = SA_BASE + 19
comptime SA_OKEYS = SA_BASE + 20
comptime SA_OGATHER = SA_BASE + 21
comptime SA_ONES = SA_BASE + 22
comptime SA_COLS = SA_BASE + 23
comptime SA_END = SA_BASE + 24


@always_inline
def _w(g: GA, word: Int) -> Int:
    return Int(_i(g, A_PAR).unsafe_load(word))


@always_inline
def _blocks(n: Int) -> Int:
    return (n + SA_BLOCK - 1) // SA_BLOCK


# ------------------------------------------------------------------ the graph
@always_inline
def _sa_check(t: Int, g: GA):
    """Row t: its span and columns checked (info words), the l1 normalisation in place (W_TRANSFORM), the row
    sum (ascending)."""
    var n = _w(g, W_N)
    var nnz = _w(g, W_NNZ)
    var ip = _i(g, A_IP)
    var ix = _i(g, A_IX)
    var w = _f(g, A_W)
    var lo = Int(ip.unsafe_load(t))
    var hi = Int(ip.unsafe_load(t + 1))
    if lo < 0 or hi < lo or hi > nnz:
        _ = Atomic[Int32].min(_i(g, A_INFO).unsafe_offset(1), Int32(t))
        _f(g, A_RS).unsafe_store(t, Float32(0))
        return
    var prev = -1
    for e in range(lo, hi):
        var c = Int(ix.unsafe_load(e))
        if c <= prev or c >= n:
            _ = Atomic[Int32].min(_i(g, A_INFO), Int32(t))
            break
        prev = c
    if _w(g, W_TRANSFORM) != 0:
        var norm = Float32(0)
        for e in range(lo, hi):
            norm = add(norm, abs(w.unsafe_load(e)))
        if norm != Float32(0):
            for e in range(lo, hi):
                w.unsafe_store(e, div(w.unsafe_load(e), norm))
    var s = Float32(0)
    for e in range(lo, hi):
        s = add(s, w.unsafe_load(e))
    _f(g, A_RS).unsafe_store(t, s)


@always_inline
def _sa_ckeys(t: Int, g: GA):
    """Entry t's unique (column, entry) key."""
    var nnz = Int64(_w(g, W_NNZ))
    _l(g, A_CKEY).unsafe_store(t, Int64(Int(_i(g, A_IX).unsafe_load(t))) * nnz + Int64(t))


@always_inline
def _sa_csum(t: Int, g: GA):
    """Column t's sum: its entries ascending (n4 the slot of the sorted keys)."""
    var nnz = _w(g, W_NNZ)
    var keys = _l(g, g.n4)
    var a = _lower_bound(keys, nnz, Int64(t) * Int64(nnz))
    var b = _lower_bound(keys, nnz, Int64(t + 1) * Int64(nnz))
    var w = _f(g, A_W)
    var s = Float32(0)
    for k in range(a, b):
        var e = Int(keys.unsafe_load(k) - Int64(t) * Int64(nnz))
        s = add(s, w.unsafe_load(e))
    _f(g, A_CS).unsafe_store(t, s)


@always_inline
def _sa_find(g: GA, row: Int, col: Int) -> Int:
    """The entry of (row, col), or -1: a binary search of the row's ascending columns."""
    var ip = _i(g, A_IP)
    var ix = _i(g, A_IX)
    var a = Int(ip.unsafe_load(row))
    var b = Int(ip.unsafe_load(row + 1))
    while a < b:
        var mid = (a + b) // 2
        var c = Int(ix.unsafe_load(mid))
        if c == col:
            return mid
        if c < col:
            a = mid + 1
        else:
            b = mid
    return -1


@always_inline
def _sa_mrow(t: Int, g: GA):
    """Row t's moment terms: sum over its entries of (w_ij + w_ji)^2 / 2 when (j, i) is stored, else w_ij^2 (so
    the rows' terms sum to s1 = sum ((W + W')_ij)^2 / 2), and (r_t + c_t)^2 (s2)."""
    var ip = _i(g, A_IP)
    var ix = _i(g, A_IX)
    var w = _f(g, A_W)
    var s1 = Float32(0)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var j = Int(ix.unsafe_load(e))
        var wij = w.unsafe_load(e)
        var back = _sa_find(g, j, t)
        if back >= 0:
            var s = add(wij, w.unsafe_load(back))
            s1 = add(s1, mul(Float32(0.5), mul(s, s)))
        else:
            s1 = add(s1, mul(wij, wij))
    var rc = add(_f(g, A_RS).unsafe_load(t), _f(g, A_CS).unsafe_load(t))
    _f(g, A_MROW).unsafe_store(2 * t, s1)
    _f(g, A_MROW).unsafe_store(2 * t + 1, mul(rc, rc))


@always_inline
def _sa_mpart(t: Int, g: GA):
    """Row block t's partial s0, s1, s2 (rows ascending)."""
    var n = _w(g, W_N)
    var s0 = Float32(0)
    var s1 = Float32(0)
    var s2 = Float32(0)
    for r in range(t * SA_BLOCK, min(n, (t + 1) * SA_BLOCK)):
        s0 = add(s0, _f(g, A_RS).unsafe_load(r))
        s1 = add(s1, _f(g, A_MROW).unsafe_load(2 * r))
        s2 = add(s2, _f(g, A_MROW).unsafe_load(2 * r + 1))
    _f(g, A_MPART).unsafe_store(3 * t, s0)
    _f(g, A_MPART).unsafe_store(3 * t + 1, s1)
    _f(g, A_MPART).unsafe_store(3 * t + 2, s2)


@always_inline
def _sa_mfin(t: Int, g: GA):
    """ONE item: the blocks' partials folded ascending into s0, s1, s2."""
    var nb = _w(g, W_NB)
    for k in range(3):
        var s = Float32(0)
        for b in range(nb):
            s = add(s, _f(g, A_MPART).unsafe_load(3 * b + k))
        _f(g, A_MOM).unsafe_store(k, s)


# ------------------------------------------------------------------ the features
@always_inline
def _sa_x(g: GA, f: Int, i: Int) -> Float32:
    """Feature f's value at cell i: column A_COLS[f] of the given rows."""
    return _f(g, A_X).unsafe_load(i * _w(g, W_MF) + Int(_i(g, A_COLS).unsafe_load(f)))


@always_inline
def _sa_fpart(t: Int, g: GA):
    """(feature, block) t = f nb + b. n5 = 0: the block's sum of the values; n5 = 1: the centred values into Z
    and the block's sums of their squares and fourth powers (rows ascending)."""
    var n = _w(g, W_N)
    var nb = _w(g, W_NB)
    var f = t // nb
    var b = t - f * nb
    var part = _f(g, A_FPART)
    if g.n5 == 0:
        var s = Float32(0)
        for i in range(b * SA_BLOCK, min(n, (b + 1) * SA_BLOCK)):
            s = add(s, _sa_x(g, f, i))
        part.unsafe_store(3 * t, s)
        return
    var mean = _f(g, A_FEAT).unsafe_load(3 * f)
    var z = _f(g, A_Z)
    var s2 = Float32(0)
    var s4 = Float32(0)
    for i in range(b * SA_BLOCK, min(n, (b + 1) * SA_BLOCK)):
        var v = sub(_sa_x(g, f, i), mean)
        z.unsafe_store(f * n + i, v)
        var v2 = mul(v, v)
        s2 = add(s2, v2)
        s4 = add(s4, mul(v2, v2))
    part.unsafe_store(3 * t + 1, s2)
    part.unsafe_store(3 * t + 2, s4)


@always_inline
def _sa_ffin(t: Int, g: GA):
    """Feature t's blocks folded ascending: n5 = 0 the mean, n5 = 1 the sums of squares and fourth powers."""
    var nb = _w(g, W_NB)
    var part = _f(g, A_FPART)
    var feat = _f(g, A_FEAT)
    if g.n5 == 0:
        var s = Float32(0)
        for b in range(nb):
            s = add(s, part.unsafe_load(3 * (t * nb + b)))
        feat.unsafe_store(3 * t, div(s, _f32(_w(g, W_N))))
        return
    var s2 = Float32(0)
    var s4 = Float32(0)
    for b in range(nb):
        s2 = add(s2, part.unsafe_load(3 * (t * nb + b) + 1))
        s4 = add(s4, part.unsafe_load(3 * (t * nb + b) + 2))
    feat.unsafe_store(3 * t + 1, s2)
    feat.unsafe_store(3 * t + 2, s4)


# ------------------------------------------------------------------ permutations
@always_inline
def _sa_pkey_lt(keys: LP, idx: IP, a: Int, b: Int) -> Bool:
    return permutation_key_lt(bitcast[DType.uint64](keys.unsafe_load(a)), Int(idx.unsafe_load(a)),
                              bitcast[DType.uint64](keys.unsafe_load(b)), Int(idx.unsafe_load(b)))


@always_inline
def _sa_pswap(keys: LP, idx: IP, a: Int, b: Int):
    var k = keys.unsafe_load(a)
    keys.unsafe_store(a, keys.unsafe_load(b))
    keys.unsafe_store(b, k)
    var j = idx.unsafe_load(a)
    idx.unsafe_store(a, idx.unsafe_load(b))
    idx.unsafe_store(b, j)


@always_inline
def _sa_sift(keys: LP, idx: IP, start: Int, count: Int):
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= count:
            return
        if child + 1 < count and _sa_pkey_lt(keys, idx, child, child + 1):
            child += 1
        if _sa_pkey_lt(keys, idx, root, child):
            _sa_pswap(keys, idx, root, child)
            root = child
        else:
            return


@always_inline
def _sa_pkeys(t: Int, g: GA):
    """(replicate, cell) t = rl n + j of the batch starting at replicate n4: the cell's permutation key."""
    var n = _w(g, W_N)
    var rl = t // n
    var j = t - rl * n
    var k = key_join(Int32(_w(g, W_KLO)), Int32(_w(g, W_KHI)))
    _l(g, A_PKEY).unsafe_store(t, bitcast[DType.int64](draw_permutation_key(k, g.n4 + rl, j)))
    _i(g, A_PIDX).unsafe_store(t, Int32(j))


@always_inline
def _sa_psort(t: Int, g: GA):
    """Replicate t of the batch: its cells heap-sorted under `permutation_key_lt`; the sorted cells are its
    permutation."""
    var n = _w(g, W_N)
    var keys = _l(g, A_PKEY).unsafe_offset(t * n).unsafe_origin_cast[MutAnyOrigin]()
    var idx = _i(g, A_PIDX).unsafe_offset(t * n).unsafe_origin_cast[MutAnyOrigin]()
    var start = n // 2 - 1
    while start >= 0:
        _sa_sift(keys, idx, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        _sa_pswap(keys, idx, 0, end)
        _sa_sift(keys, idx, 0, end)
        end -= 1


# ------------------------------------------------------------------ the statistic
@always_inline
def _sa_cell(g: GA, rl: Int, i: Int) -> Int:
    """Cell i under the stage's order: itself (n4 < 0, the observed order) or replicate rl's permutation."""
    if g.n4 < 0:
        return i
    return Int(_i(g, A_PIDX).unsafe_load(rl * _w(g, W_N) + i))


@always_inline
def _sa_spart(t: Int, g: GA):
    """(replicate, feature, block) t = (rl m + f) nb + b: the block's rows' sum of z_i * sum_j w_ij z_j (Moran) or
    of sum_j w_ij (z_i - z_j)^2 (Geary), rows and their entries ascending."""
    var n = _w(g, W_N)
    var m = _w(g, W_M)
    var nb = _w(g, W_NB)
    var b = t % nb
    var rf = t // nb
    var f = rf % m
    var rl = rf // m
    var ip = _i(g, A_IP)
    var ix = _i(g, A_IX)
    var w = _f(g, A_W)
    var z = _f(g, A_Z)
    var geary = _w(g, W_MODE) == SA_GEARY
    var acc = Float32(0)
    for i in range(b * SA_BLOCK, min(n, (b + 1) * SA_BLOCK)):
        var zi = z.unsafe_load(f * n + _sa_cell(g, rl, i))
        var row = Float32(0)
        for e in range(Int(ip.unsafe_load(i)), Int(ip.unsafe_load(i + 1))):
            var zj = z.unsafe_load(f * n + _sa_cell(g, rl, Int(ix.unsafe_load(e))))
            if geary:
                var d = sub(zi, zj)
                row = add(row, mul(w.unsafe_load(e), mul(d, d)))
            else:
                row = add(row, mul(w.unsafe_load(e), zj))
        if geary:
            acc = add(acc, row)
        else:
            acc = add(acc, mul(zi, row))
    _f(g, A_SPART).unsafe_store(t, acc)


@always_inline
def _sa_sfin(t: Int, g: GA):
    """(replicate, feature) t = rl m + f: the blocks folded ascending, then the statistic, into A_OBS[f] (n4 < 0)
    or A_SIMB[t]."""
    var n = _w(g, W_N)
    var m = _w(g, W_M)
    var nb = _w(g, W_NB)
    var f = t % m
    var s = Float32(0)
    for b in range(nb):
        s = add(s, _f(g, A_SPART).unsafe_load(t * nb + b))
    var s0 = _f(g, A_MOM).unsafe_load(0)
    var z2 = _f(g, A_FEAT).unsafe_load(3 * f + 1)
    var stat: Float32
    if _w(g, W_MODE) == SA_GEARY:
        stat = div(mul(_f32(n - 1), s), mul(mul(Float32(2), s0), z2))
    else:
        stat = mul(div(_f32(n), s0), div(s, z2))
    if g.n4 < 0:
        _f(g, A_OBS).unsafe_store(f, stat)
    else:
        _f(g, A_SIMB).unsafe_store(t, stat)


@always_inline
def _sa_acc(t: Int, g: GA):
    """Feature t: the batch's n5 statistics (replicates n4 .. n4 + n5 - 1) folded in ascending replicate order:
    Squidpy's count of statistics at least the observed one, resample's two bounded counts
    (`permutation_bounds`), and Welford's running mean and sum of squared deviations."""
    var m = _w(g, W_M)
    var obs = _f(g, A_OBS).unsafe_load(t)
    var bounds = permutation_bounds(obs)
    var acc = _f(g, A_ACC)
    var cnt = _i(g, A_CNT)
    var mean = acc.unsafe_load(2 * t)
    var m2 = acc.unsafe_load(2 * t + 1)
    var ge = Int(cnt.unsafe_load(3 * t))
    var le_b = Int(cnt.unsafe_load(3 * t + 1))
    var ge_b = Int(cnt.unsafe_load(3 * t + 2))
    for rl in range(g.n5):
        var v = _f(g, A_SIMB).unsafe_load(rl * m + t)
        if v >= obs:
            ge += 1
        if v <= bounds[0]:
            le_b += 1
        if v >= bounds[1]:
            ge_b += 1
        var k = g.n4 + rl + 1
        var d = sub(v, mean)
        mean = add(mean, div(d, _f32(k)))
        m2 = add(m2, mul(d, sub(v, mean)))
    acc.unsafe_store(2 * t, mean)
    acc.unsafe_store(2 * t + 1, m2)
    cnt.unsafe_store(3 * t, Int32(ge))
    cnt.unsafe_store(3 * t + 1, Int32(le_b))
    cnt.unsafe_store(3 * t + 2, Int32(ge_b))


# ------------------------------------------------------------------ the result
@always_inline
def _sa_tail(z: Float32, alt: Int, doubled: Bool) -> Float32:
    """The normal p-value of z. Squidpy's rule (alt < 0): the tail on z's side, `1 - Phi(z)` for z > 0 else
    `Phi(z)`, doubled when `two_tailed`; else 'two-sided', 'less' (Phi(z)), 'greater' (1 - Phi(z)). The tail
    beyond |z| is Q(1/2, z^2 / 2) / 2 (core/tails_d64.mojo `d_gammaincc_f32`, the one incomplete gamma, as x_prep/markers.mojo's normal p-value),
    so no tail is formed by a subtraction from 1. NaN in, NaN out."""
    if z != z:
        return _nan()
    var beyond = mul(Float32(0.5), d_gammaincc_f32(Float32(0.5), mul(Float32(0.5), mul(z, z))))
    var p: Float32
    if alt == SA_ALT_TWO_SIDED:
        p = add(beyond, beyond)
    elif alt == SA_ALT_LESS:
        p = beyond if z <= Float32(0) else sub(Float32(1), beyond)
    elif alt == SA_ALT_GREATER:
        p = beyond if z > Float32(0) else sub(Float32(1), beyond)
    else:
        p = add(beyond, beyond) if doubled else beyond
    if p > Float32(1):
        p = Float32(1)
    return p


@always_inline
def _sa_result(t: Int, g: GA):
    """Feature t's result columns (module note): the statistic; the normality and randomisation variances and
    p-values (esda's moments; the expected value -1 / (n - 1) for Moran, 1 for Geary); with permutations (W_P
    > 0) the permutation p-value (Squidpy's folded count, or resample's `permutation_pvalue_of_counts` for an
    explicit alternative), the normal p-value of the permutations' z-score and their variance (ddof 0)."""
    var n = _w(g, W_N)
    var m = _w(g, W_M)
    var np_ = _w(g, W_P)
    var alt = _w(g, W_ALT)
    var two = _w(g, W_TWO) != 0
    var res = _f(g, A_RES)
    var stat = _f(g, A_OBS).unsafe_load(t)
    var s0 = _f(g, A_MOM).unsafe_load(0)
    var s1 = _f(g, A_MOM).unsafe_load(1)
    var s2 = _f(g, A_MOM).unsafe_load(2)
    var z2 = _f(g, A_FEAT).unsafe_load(3 * t + 1)
    var z4 = _f(g, A_FEAT).unsafe_load(3 * t + 2)
    var fn_ = _f32(n)
    var n2 = mul(fn_, fn_)
    var s02 = mul(s0, s0)
    var nm1 = _f32(n - 1)
    # the kurtosis (1/n sum z^4) / (1/n sum z^2)^2
    var m2 = div(z2, fn_)
    var kurt = div(div(z4, fn_), mul(m2, m2))
    var expected: Float32
    var vnorm: Float32
    var vrand: Float32
    if _w(g, W_MODE) == SA_GEARY:
        expected = Float32(1)
        # VC_norm = ((2 s1 + s2)(n - 1) - 4 s0^2) / (2 (n + 1) s0^2)
        vnorm = div(sub(mul(add(mul(Float32(2), s1), s2), nm1), mul(Float32(4), s02)),
                    mul(mul(Float32(2), _f32(n + 1)), s02))
        # VC_rand = [(n-1) s1 (n^2 - 3n + 3 - (n-1) k) - (n-1) s2 (n^2 + 3n - 6 - (n^2 - n + 2) k) / 4
        #            + s0^2 (n^2 - 3 - (n-1)^2 k)] / (n (n-2) (n-3) s0^2)
        var a = mul(mul(nm1, s1), sub(add(sub(n2, mul(Float32(3), fn_)), Float32(3)), mul(nm1, kurt)))
        var b = mul(Float32(0.25), mul(mul(nm1, s2), sub(sub(add(n2, mul(Float32(3), fn_)), Float32(6)),
                                                       mul(add(sub(n2, fn_), Float32(2)), kurt))))
        var c = mul(s02, sub(sub(n2, Float32(3)), mul(mul(nm1, nm1), kurt)))
        vrand = div(add(sub(a, b), c), mul(mul(mul(fn_, _f32(n - 2)), _f32(n - 3)), s02))
    else:
        expected = div(Float32(-1), nm1)
        var e2 = mul(expected, expected)
        # VI_norm = (n^2 s1 - n s2 + 3 s0^2) / ((n - 1)(n + 1) s0^2) - EI^2
        vnorm = sub(div(add(sub(mul(n2, s1), mul(fn_, s2)), mul(Float32(3), s02)),
                        mul(mul(nm1, _f32(n + 1)), s02)), e2)
        # VI_rand = (A - B) / ((n-1)(n-2)(n-3) s0^2) - EI^2, A = n ((n^2 - 3n + 3) s1 - n s2 + 3 s0^2),
        # B = k ((n^2 - n) s1 - 2 n s2 + 6 s0^2)
        var a = mul(fn_, add(sub(mul(add(sub(n2, mul(Float32(3), fn_)), Float32(3)), s1), mul(fn_, s2)),
                             mul(Float32(3), s02)))
        var b = mul(kurt, add(sub(mul(sub(n2, fn_), s1), mul(mul(Float32(2), fn_), s2)), mul(Float32(6), s02)))
        vrand = sub(div(sub(a, b), mul(mul(mul(nm1, _f32(n - 2)), _f32(n - 3)), s02)), e2)
    res.unsafe_store(SA_R_STAT * m + t, stat)
    res.unsafe_store(SA_R_VNORM * m + t, vnorm)
    res.unsafe_store(SA_R_VRAND * m + t, vrand)
    res.unsafe_store(SA_R_PNORM * m + t, _sa_tail(div(sub(stat, expected), sqrtf(vnorm)), alt, two))
    res.unsafe_store(SA_R_PRAND * m + t, _sa_tail(div(sub(stat, expected), sqrtf(vrand)), alt, two))
    var pz = _nan()
    var ps = _nan()
    var vs = _nan()
    if np_ > 0:
        var mean = _f(g, A_ACC).unsafe_load(2 * t)
        var dev = _f(g, A_ACC).unsafe_load(2 * t + 1)
        vs = div(dev, _f32(np_))
        # api-gaps-sc (2026-11-29): the permutations' standard deviation with ddof 0, as Squidpy's
        # `sims.std(axis=0)` (squidpy gr/_ppatterns.py:509) and esda's `np.array(sim).std()` (was ddof 1)
        var se = sqrtf(vs)
        pz = _sa_tail(div(sub(stat, mean), se), alt, False)
        var cnt = _i(g, A_CNT)
        if alt == SA_ALT_SQUIDPY:
            var large = Int(cnt.unsafe_load(3 * t))
            if np_ - large < large:
                large = np_ - large
            ps = div(_f32(large + 1), _f32(np_ + 1))
        else:
            ps = permutation_pvalue_of_counts(Int(cnt.unsafe_load(3 * t + 1)), Int(cnt.unsafe_load(3 * t + 2)),
                                              np_, alt).p
    res.unsafe_store(SA_R_PZSIM * m + t, pz)
    res.unsafe_store(SA_R_PSIM * m + t, ps)
    res.unsafe_store(SA_R_VSIM * m + t, vs)
    # the adjusted columns start NaN (the device arena is not zeroed); the corrections overwrite the asked ones
    for k in range(4):
        res.unsafe_store((SA_R_ADJ + k) * m + t, _nan())


# ------------------------------------------------------------------ the corrections and the row order
@always_inline
def _sa_bkeys(t: Int, g: GA):
    """Feature t's sort key in result column n4: the p-value's total-order word (x_prep/common.mojo `key`, NaN
    last) above the feature index, a unique key whose ascending order is the p-values' (a tie by the lower
    feature)."""
    var v = _f(g, A_RES).unsafe_load(g.n4 * _w(g, W_M) + t)
    _l(g, A_SKEY).unsafe_store(t, (Int64(Int(key(v))) << Int64(31)) | Int64(t))


@always_inline
def _sa_bgather(t: Int, g: GA):
    """Sorted place t of result column n4 (n5 the slot of the sorted keys): its p-value into A_BS[t]."""
    var f = Int(_l(g, g.n5).unsafe_load(t) & Int64(0x7FFFFFFF))
    _f(g, A_BS).unsafe_store(t, _f(g, A_RES).unsafe_load(g.n4 * _w(g, W_M) + f))


@always_inline
def _sa_adj_nan(t: Int, g: GA):
    """A NaN p-value of column n4 keeps a NaN adjusted value in column n5 (statsmodels has no value there)."""
    var m = _w(g, W_M)
    var v = _f(g, A_RES).unsafe_load(g.n4 * m + t)
    if v != v:
        _f(g, A_RES).unsafe_store(g.n5 * m + t, _nan())


@always_inline
def _sa_okeys(t: Int, g: GA):
    """Feature t's key in the published order: the statistic descending (Moran) or ascending (Geary), NaN last,
    a tie by the lower feature."""
    var v = _f(g, A_RES).unsafe_load(SA_R_STAT * _w(g, W_M) + t)
    var k = key(v)
    if v == v and _w(g, W_MODE) == SA_MORAN:
        k = ~k
    _l(g, A_SKEY).unsafe_store(t, (Int64(Int(k)) << Int64(31)) | Int64(t))


@always_inline
def _sa_ogather(t: Int, g: GA):
    """(column, place) t = c m + r: place r's feature (n5 the slot of the sorted keys): its column c value, a NaN as
    the one quiet NaN word, and (c = 0) its column of X.

    lane diverge-survival-1 (2026-12-01): a constant feature's statistic, variances and Welford mean are 0 / 0 (its
    sum of squares is 0). The hardware's NaN of an invalid division is not one word across columns (x86-64
    0xFFC00000, NVIDIA 0x7FFFFFFF, arm64 and Metal 0x7FC00000), so x-neighbors-spatial-autocorr's moran and geary
    parts (the constant column of the fixture) took three values; the `raw` part, without that column, agreed. Every
    published NaN is now `_nan()`, the word the p-value columns already wrote."""
    var m = _w(g, W_M)
    var c = t // m
    var r = t - c * m
    var f = Int(_l(g, g.n5).unsafe_load(r) & Int64(0x7FFFFFFF))
    var v = _f(g, A_RES).unsafe_load(c * m + f)
    _f(g, A_OUT).unsafe_store(t, v if v == v else _nan())
    if c == 0:
        _i(g, A_ORDER).unsafe_store(r, _i(g, A_COLS).unsafe_load(f))


@always_inline
def _sa_cols(t: Int, g: GA):
    """Feature t: its column checked in [0, mf) (n5 = 1, the caller's columns; info word 2 the first outside)
    or set to t (n5 = 0, every column); its running counts and Welford words zeroed (the device arena is not
    zeroed by its alloc)."""
    if g.n5 == 0:
        _i(g, A_COLS).unsafe_store(t, Int32(t))
    else:
        var c = Int(_i(g, A_COLS).unsafe_load(t))
        if c < 0 or c >= _w(g, W_MF):
            _ = Atomic[Int32].min(_i(g, A_INFO).unsafe_offset(2), Int32(t))
    _f(g, A_ACC).unsafe_store(2 * t, Float32(0))
    _f(g, A_ACC).unsafe_store(2 * t + 1, Float32(0))
    for k in range(3):
        _i(g, A_CNT).unsafe_store(3 * t + k, Int32(0))


@always_inline
def sa_item[S: Int](t: Int, g: GA):
    """Stage S's item t (stages SA_BASE .. SA_END - 1)."""
    comptime if S == SA_CHECK:
        _sa_check(t, g)
    elif S == SA_CKEYS:
        _sa_ckeys(t, g)
    elif S == SA_CSUM:
        _sa_csum(t, g)
    elif S == SA_MROW:
        _sa_mrow(t, g)
    elif S == SA_MPART:
        _sa_mpart(t, g)
    elif S == SA_MFIN:
        _sa_mfin(t, g)
    elif S == SA_FPART:
        _sa_fpart(t, g)
    elif S == SA_FFIN:
        _sa_ffin(t, g)
    elif S == SA_PKEYS:
        _sa_pkeys(t, g)
    elif S == SA_PSORT:
        _sa_psort(t, g)
    elif S == SA_SPART:
        _sa_spart(t, g)
    elif S == SA_SFIN:
        _sa_sfin(t, g)
    elif S == SA_ACC:
        _sa_acc(t, g)
    elif S == SA_RESULT:
        _sa_result(t, g)
    elif S == SA_BKEYS:
        _sa_bkeys(t, g)
    elif S == SA_BGATHER:
        _sa_bgather(t, g)
    elif S == SA_BH_PART:
        # x_prep/markers.mojo's units as they are: f the float arena, q the words of A_Q (absolute offsets)
        rg_bh_part_unit(t, g.f.unsafe_origin_cast[MutAnyOrigin](), _i(g, A_Q))
    elif S == SA_BH_SCAN:
        rg_bh_scan_unit(t, g.f.unsafe_origin_cast[MutAnyOrigin](), _i(g, A_Q))
    elif S == SA_ADJUST:
        rg_adjust_unit(t, g.f.unsafe_origin_cast[MutAnyOrigin](), _i(g, A_Q))
    elif S == SA_ADJ_NAN:
        _sa_adj_nan(t, g)
    elif S == SA_OKEYS:
        _sa_okeys(t, g)
    elif S == SA_OGATHER:
        _sa_ogather(t, g)
    elif S == SA_ONES:
        _f(g, A_W).unsafe_store(t, Float32(1))
    elif S == SA_COLS:
        _sa_cols(t, g)


# ------------------------------------------------------------------ the driver (both columns)
@fieldwise_init
struct AutocorrRequest(Copyable, Movable):
    """One `spatial_autocorr` call (the descriptor words of `sa_request_of`): the graph (indptr n + 1, indices
    nnz int32; data nnz float32 when `has_data`, else every weight 1), the values (n x mf float32 rows), the m
    feature columns (int32), the mode, the l1 row normalisation, the permutations and their seed, the p-value
    words, the correction, and the caller's outputs (values SA_R_COLS x m float32 in the published order, the
    order m int32, info SA_INFO_WORDS int32)."""
    var indptr: Int
    var indices: Int
    var data: Int
    var x: Int
    var cols: Int
    var out_values: Int
    var out_order: Int
    var info: Int
    var n: Int
    var nnz: Int
    var mf: Int
    var m: Int
    var mode: Int
    var transform: Bool
    var n_perms: Int
    var seed: Int
    var two_tailed: Bool
    var alternative: Int
    var corr: Int
    var has_data: Bool
    var has_cols: Bool


@always_inline
def _sa_replicate(n: Int, m: Int) -> Int:
    """The words of one replicate: keys, permutation, partials and statistics."""
    return 3 * n + m * _blocks(n) + m


def sa_most(request: AutocorrRequest) -> Int:
    """The words a batch takes at most: every replicate's, or SA_BATCH_WORDS."""
    return min(request.n_perms * _sa_replicate(request.n, request.m), SA_BATCH_WORDS)


def sa_batch(n: Int, m: Int, n_perms: Int, words: Int = SA_BATCH_WORDS) -> Int:
    """Replicates per batch: as many as `words` hold (`_sa_replicate`), at least one, at most n_perms (a memory
    bound). The statistics are folded in the replicates' own order, so the answer is the same for every batch size."""
    var b = words // max(_sa_replicate(n, m), 1)
    return max(1, min(b, max(n_perms, 1)))


def _sa_layout(mut lb: Lay, request: AutocorrRequest, batch: Int):
    var n = request.n
    var m = request.m
    var nb = _blocks(n)
    var bh = rg_bh_blocks(m)
    lb.f(A_W, request.nnz)
    lb.f(A_X, n * request.mf)
    lb.f(A_Z, m * n)
    lb.f(A_RS, n)
    lb.f(A_CS, n)
    lb.f(A_MROW, 2 * n)
    lb.f(A_MPART, 3 * nb)
    lb.f(A_MOM, 3)
    lb.f(A_FEAT, 3 * m)
    lb.f(A_FPART, 3 * m * nb)
    lb.f(A_SPART, batch * m * nb)
    lb.f(A_OBS, m)
    lb.f(A_SIMB, batch * m)
    lb.f(A_ACC, 2 * m)
    lb.f(A_RES, SA_R_COLS * m)
    lb.f(A_BS, m)
    lb.f(A_BQ, m)
    lb.f(A_BP, bh)
    lb.f(A_OUT, SA_R_COLS * m)
    lb.i(A_IP, n + 1)
    lb.i(A_IX, request.nnz)
    lb.i(A_COLS, m)
    lb.i(A_PAR, W_WORDS)
    lb.i(A_INFO, SA_INFO_WORDS)
    lb.i(A_PIDX, batch * n if request.n_perms > 0 else 1)
    lb.i(A_CNT, 3 * m)
    lb.i(A_Q, 8)
    lb.i(A_ORDER, m)
    lb.l(A_CKEY, request.nnz)
    lb.l(A_CKEY2, request.nnz)
    lb.l(A_PKEY, batch * n if request.n_perms > 0 else 1)
    lb.l(A_SKEY, m)
    lb.l(A_SKEY2, m)
    # the permutation sort's second slots, for the batches that sort across the threads
    var pairs2 = max(ps_replicates_across(batch, request.n_perms) * n, 1) if request.n_perms > 0 else 1
    lb.i(A_PIDX2, pairs2)
    lb.l(A_PKEY2, pairs2)


def _sa_info(request: AutocorrRequest, word: Int, value: Int):
    IPU(unsafe_from_address=request.info).unsafe_store(word, Int32(value))


def sa_drive[E: GExec](mut ex: E, request: AutocorrRequest, words: Int = SA_BATCH_WORDS) raises:
    """The whole statistic on one column (module note). The info words name a refused row, else n. `words`: what a batch of
    replicates may hold (the device's: core/device_room.mojo)."""
    var n = request.n
    var m = request.m
    var nnz = request.nnz
    var nb = _blocks(n)
    var batch = sa_batch(n, m, request.n_perms, words) if request.n_perms > 0 else 1
    var lb = Lay(A_NSLOT)
    _sa_layout(lb, request, batch)
    var g = ex.alloc(lb)
    var key = resample_key(UInt64(request.seed), SA_KIND)
    var par = List[Int32](length=W_WORDS, fill=Int32(0))
    par[W_N] = Int32(n)
    par[W_NNZ] = Int32(nnz)
    par[W_MF] = Int32(request.mf)
    par[W_M] = Int32(m)
    par[W_MODE] = Int32(request.mode)
    par[W_NB] = Int32(nb)
    par[W_P] = Int32(request.n_perms)
    par[W_KLO] = key_lo(key)
    par[W_KHI] = key_hi(key)
    par[W_TWO] = Int32(1 if request.two_tailed else 0)
    par[W_ALT] = Int32(request.alternative)
    par[W_TRANSFORM] = Int32(1 if request.transform else 0)
    ex.up_i(A_PAR, Int(par.unsafe_ptr()), W_WORDS)
    _ = par^  # up_i read it through an address (it drains before returning)
    var info0: List[Int32] = [Int32(n), Int32(n), Int32(m)]
    ex.up_i(A_INFO, Int(info0.unsafe_ptr()), SA_INFO_WORDS)
    _ = info0^
    ex.up_i(A_IP, request.indptr, n + 1)
    ex.up_i(A_IX, request.indices, nnz)
    var q = g
    if request.has_data:
        ex.up_f(A_W, request.data, nnz)
    else:
        ex.run(SA_ONES, nnz, q)
    ex.up_f(A_X, request.x, n * request.mf)
    # the feature columns: the caller's (checked in range) or every column in order
    var cq = q
    cq.n5 = 1 if request.has_cols else 0
    if request.has_cols:
        ex.up_i(A_COLS, request.cols, m)
    ex.run(SA_COLS, m, cq)
    # the graph: the rows checked and normalised, the column sums, the moments
    ex.run(SA_CHECK, n, q)
    var info = ex.get_is(A_INFO, SA_INFO_WORDS)
    _sa_info(request, 0, Int(info[0]))
    _sa_info(request, 1, Int(info[1]))
    _sa_info(request, 2, Int(info[2]))
    if Int(info[0]) < n or Int(info[1]) < n or Int(info[2]) < m:
        return
    if nnz > 0:
        ex.run(SA_CKEYS, nnz, q)
    var ck = gp_sort(ex, g, A_CKEY, A_CKEY2, nnz) if nnz > 0 else A_CKEY
    var cs = q
    cs.n4 = ck
    ex.run(SA_CSUM, n, cs)
    ex.run(SA_MROW, n, q)
    ex.run(SA_MPART, nb, q)
    ex.run(SA_MFIN, 1, q)
    # the features: the means, then the centred values and their sums
    var p0 = q
    p0.n5 = 0
    ex.run(SA_FPART, m * nb, p0)
    ex.run(SA_FFIN, m, p0)
    var p1 = q
    p1.n5 = 1
    ex.run(SA_FPART, m * nb, p1)
    ex.run(SA_FFIN, m, p1)
    # the observed statistic
    var ob = q
    ob.n4 = -1
    ex.run(SA_SPART, m * nb, ob)
    ex.run(SA_SFIN, m, ob)
    # the permutations, in batches (a memory bound); every batch's items are independent
    var r0 = 0
    while r0 < request.n_perms:  # driver-loop: over batches of replicates (sa_batch, a memory bound)
        var bsz = min(batch, request.n_perms - r0)
        var pb = q
        pb.n4 = r0
        pb.n5 = bsz
        ex.run(SA_PKEYS, bsz * n, pb)
        # lane devices-gaps-a: a batch of fewer than PS_FILL_REPLICATES replicates sorts across the threads
        # (x_neighbors/spatial_psort.mojo, the same order, so the same permutation); a larger one fills the device
        # with one replicate per thread
        if bsz < PS_FILL_REPLICATES:
            ps_sort_pairs(ex, pb, bsz, n, A_PKEY, A_PIDX, A_PKEY2, A_PIDX2, -1)
        else:
            ex.run(SA_PSORT, bsz, pb)
        ex.run(SA_SPART, bsz * m * nb, pb)
        ex.run(SA_SFIN, bsz * m, pb)
        ex.run(SA_ACC, m, pb)
        r0 += bsz
    ex.run(SA_RESULT, m, q)
    # the corrections: per p-value column, its p-values sorted, then x_prep/markers.mojo's units
    if request.corr != SA_CORR_NONE:
        var cols: List[Int] = [SA_R_PNORM, SA_R_PRAND, SA_R_PZSIM, SA_R_PSIM]
        var bh = rg_bh_blocks(m)
        for k in range(len(cols)):  # driver-loop: over the four p-value columns
            if k >= 2 and request.n_perms == 0:
                continue
            var src = cols[k]
            var dst = SA_R_ADJ + k
            var res0 = Int(lb.off[A_RES])
            var qw = List[Int32](length=8, fill=Int32(0))
            if request.corr == SA_CORR_BH:
                var bk = q
                bk.n4 = src
                ex.run(SA_BKEYS, m, bk)
                var sk = gp_sort(ex, g, A_SKEY, A_SKEY2, m)
                var bg = q
                bg.n4 = src
                bg.n5 = sk
                ex.run(SA_BGATHER, m, bg)
                # rg_bh_part_unit: [S, d, PART]
                qw[0] = Int32(Int(lb.off[A_BS]))
                qw[1] = Int32(m)
                qw[2] = Int32(Int(lb.off[A_BP]))
                ex.up_i(A_Q, Int(qw.unsafe_ptr()), 8)
                ex.run(SA_BH_PART, bh, q)
                # rg_bh_scan_unit: [S, d, Q, PART]
                qw[2] = Int32(Int(lb.off[A_BQ]))
                qw[3] = Int32(Int(lb.off[A_BP]))
                ex.up_i(A_Q, Int(qw.unsafe_ptr()), 8)
                ex.run(SA_BH_SCAN, bh, q)
            # rg_adjust_unit: [PV, S, Q, d, METHOD, ADJ]
            qw[0] = Int32(res0 + src * m)
            qw[1] = Int32(Int(lb.off[A_BS]))
            qw[2] = Int32(Int(lb.off[A_BQ]))
            qw[3] = Int32(m)
            qw[4] = Int32(RG_ADJ_BONFERRONI if request.corr == SA_CORR_BONFERRONI else 0)
            qw[5] = Int32(res0 + dst * m)
            ex.up_i(A_Q, Int(qw.unsafe_ptr()), 8)
            _ = qw^
            ex.run(SA_ADJUST, m, q)
            var an = q
            an.n4 = src
            an.n5 = dst
            ex.run(SA_ADJ_NAN, m, an)
    # the published order
    ex.run(SA_OKEYS, m, q)
    var ok = gp_sort(ex, g, A_SKEY, A_SKEY2, m)
    var og = q
    og.n5 = ok
    ex.run(SA_OGATHER, SA_R_COLS * m, og)
    ex.down_f(A_OUT, request.out_values, SA_R_COLS * m)
    ex.down_i(A_ORDER, request.out_order, m)


def sa_request_of(a: List[Int], p: List[Int]) raises -> AutocorrRequest:
    """The descriptor operation `spatial_autocorr`'s words (x_neighbors/native_descriptor_aux_*.mojo, op 104, aux 27):
    addresses (indptr, indices, data, x, cols, out values, out order, info), ints (n, nnz, mf, m, mode,
    transformation, n_perms, seed, two_tailed, alternative, corr, has_data, has_cols). Without data or cols
    their addresses are any valid address (never read)."""
    for w in range(8):  # driver-loop: over the operation's fixed address words
        if a[w] == 0:
            raise Error("x_neighbors: null buffer address")
    for w in range(9):  # driver-loop: over the operation's size and flag words (the alternative and corr
        # words may be -1)
        if w != 7 and p[w] < 0:
            raise Error("x_neighbors: a negative size was passed")
    if p[0] < 2 or p[3] < 1 or p[4] > SA_GEARY or p[9] < SA_ALT_SQUIDPY or p[9] > SA_ALT_GREATER or \
            p[10] < SA_CORR_NONE or p[10] > SA_CORR_BONFERRONI:
        raise Error("x_neighbors: spatial_autocorr: an invalid word was passed")
    return AutocorrRequest(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], p[0], p[1], p[2], p[3], p[4], p[5] != 0,
                           p[6], p[7], p[8] != 0, p[9], p[10], p[11] != 0, p[12] != 0)
