# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Marker-gene tests (`rank_genes_groups`) as x_prep units (lane sc-stats-1, 2026-11-28).

References: Scanpy 1.10 `scanpy/tools/_rank_genes_groups.py` (`_RankGenes.wilcoxon`, `t_test`,
`compute_statistics`, the log fold change `log2((expm1(mean_g) + 1e-9) / (expm1(mean_rest) + 1e-9))`),
Seurat `FindMarkers` (the same two tests), Welch's unequal-variance t-test with the Welch-Satterthwaite degrees
of freedom, Benjamini and Hochberg 1995 (statsmodels' `fdr_bh` arithmetic).

The units run in the prep lane's program model (x_prep/common.mojo): one source, the device launches one thread
per unit, the host column runs the same function over its pool, so CPU == GPU bit for bit by construction. Each
unit's loops run in ascending order and that order is the fold order on every column.

A chunk program (x_prep/prep_markers_run.mojo) covers the genes [c0, c0 + dc):

  the block     the group starts START (K + 1 int words), the row order PERM and the chunk's values in group
                order, gene-major, G[c * n + pos] = canon(X[PERM[pos], c0 + c]): the count-data lane's block
                (bindings/prep_scprep_run.mojo `gene_blocks_begin`, x_prep/sc_prep.mojo SP_ORDER, SP_GATHER_*
                with SP_PRE_CANON, so equal values have equal sort keys).
  rg_seg_sort   t = g*dc + c each group's segment of gene c sorted (`heap_sort`, the lane's one sort order).
  rg_stats      t = j*dc + c two-pass mean and variance (ddof 1) of the group and of its rest (the other
                groups, or the reference group).
  rg_ranksum    the Wilcoxon rank sums by a merge of the sorted segments: the values are walked once in
                ascending order; a run of t equal values over the pooled cells takes the average rank, so a
                group holding r of them adds r * (2 * below + t + 1) to TWICE its rank sum, an exact integer.
                The tie term sum(t^3 - t), asked only with the tie correction, comes out of the same walk as
                a float fold in that order. With reference "rest" one thread per
                gene merges all K segments (every group's sum in one pass); with a reference group one
                thread per (group, gene) merges the two segments.
  rg_score      t = j*dc + c the score, the two-sided p-value and the log fold change.

then one program over the whole n_out x n_genes result: the transpose (x_prep/py2mojo.mojo, gene-major chunks -> row-major), the
Benjamini-Hochberg adjustment per group (the sort_cols stage, rg_bh_part, rg_bh_scan, rg_adjust), and Scanpy's sorted layout: each
group's genes by score descending, a tie by the lower gene index (rg_rank_keys, rg_rank_sort, rg_rank_gather),
with the gene indices beside the four sorted value rows.

The rank sums are 64-bit integers (two int words each in the arena), so they carry no rounding; the tie sum is a
float32 fold in the walk's fixed order; the statistic is formed from them in float32 through the portable
operations (x_prep/prims.mojo) and the integer-to-float32 seam `_f32`. The p-values and adjusted p-values are
float64 (lane stats-kit-2): the score unit hands the score and the t-test's degrees of freedom to the door, which
evaluates the normal or Student tail and the correction once per (row, gene) on the host (core/tails64.mojo,
core/padjust64.mojo), as Scanpy's float64 p-values; a float32 tail underflowed to 0 below about 1e-45.
"""
# WHICH OUTPUTS ARE THE SAME BITS ON EVERY GPU, AND WHY (lane sc-rank-identity-1, 2026-11-28).
# In `identical` mode every output of rank_genes_groups is bitwise identical on Apple, NVIDIA and AMD GPUs and the
# host column: `names`, `scores`, `pvals`, `pvals_adj` and `logfoldchanges`, for both tests, both references,
# both corrections, dense and CSR input. Why, output by output:
#   ranks and rank sums  exact integers: the tied values of the pooled cells take the average rank, kept as twice
#                        the rank sum in a 64-bit integer, so no rounding exists to differ.
#   means, variances     each (group, gene) is one unit folding its cells in one fixed order (the stable group
#                        order, then ascending value for Wilcoxon), never a device-sized parallel reduce.
#   tie correction       the sum of (t - 1) t (t + 1) over the runs of tied values, a float fold in ascending value
#                        order inside one unit, divided once by (N - 1) N (N + 1).
#   scores, p-values,    every add, multiply, divide, square root, exp and log goes through the project's own
#   fold changes         forms (x_prep/prims.mojo: correctly rounded divide and square root, the portable exp and
#                        log, multiplies pinned so no target fuses them into an FMA, subnormals flushed alike);
#                        the normal and Student tails are float64, the host's (core/tails64.mojo, lane stats-kit-2),
#                        the same host code whatever device ran the score; every
#                        integer count becomes a float32 through `_f32` (round to nearest even by construction).
#   pvals_adj            the float64 p-values sorted on the host under one total order on the words
#                        (core/padjust64.mojo), then an exact running minimum.
#   names (the top-N)    each group's genes ordered by score descending, an exact tie by the lower gene index: a
#                        total order, so there is one answer whatever sort reaches it; nearly tied genes cannot
#                        swap, because their scores are already the same bits on every column.
# The claim that marker-gene ranks are exact but the statistics "change in their last bits with the machine" is
# true of a library that sums with a device's parallel reduce and calls the vendor's math library; it is not true
# here, where both are replaced by fixed forms that are the same function on every column.
from std.memory import bitcast
from std.math import fma
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, key, heap_sort
from x_prep.sc_prep import seg_sum, seg_ss, expm1f, sp_rank_chunks, sp_rank_chunk_len
from x_prep.prims import add, sub, mul, div, logf, expf, sqrtf

#: The op range of these units (after F2_BASE + F2_N = 272, x_prep/fam2.mojo).
comptime SC_BASE = 280
comptime SC_N = 13

comptime SC_SEG_SORT = SC_BASE + 0
comptime SC_STATS = SC_BASE + 1
comptime SC_RANKSUM = SC_BASE + 2
comptime SC_SCORE = SC_BASE + 3
comptime SC_BH_PART = SC_BASE + 4
comptime SC_BH_SCAN = SC_BASE + 5
comptime SC_ADJUST = SC_BASE + 6
comptime SC_RANK_KEYS = SC_BASE + 7
comptime SC_RANK_SORT = SC_BASE + 8
comptime SC_RANK_GATHER = SC_BASE + 9
#: Scanpy's t-test_overestim_var score (lane sc-cyto-1): `rg_score_unit`'s body with the rest's count taken as the
#: group's; the last kind of the range, so every older kind's comptime compare comes first.
comptime SC_SCORE_OV = SC_BASE + 10
#: Lane sc-cyto-2 (2026-11-29), after every older kind: Scanpy's rankby_abs (the rank keys of |score|, the
#: scores unchanged) and pts (the fraction of each group's cells, and of its rest, with a nonzero value).
comptime SC_RANK_KEYS_ABS = SC_BASE + 11
comptime SC_PTS = SC_BASE + 12

#: rg_score FLAGS bits.
comptime RG_WILCOXON = 1
comptime RG_TIE_CORRECT = 2
#: rg_adjust METHOD words.
comptime RG_ADJ_BH = 0
comptime RG_ADJ_BONFERRONI = 1

comptime _LN2 = Float32(0.6931472)
comptime _FC_EPS = Float32(1.0e-9)


@always_inline
def is_sc_op(op: Int) -> Bool:
    return op >= SC_BASE and op < SC_BASE + SC_N


@always_inline
def _st64(f: FP, i: Int, v: Int):
    """A 64-bit integer as two int words (low, high) at f[i], f[i + 1]."""
    var w = f.bitcast[UInt32]()
    w.unsafe_store(i, UInt32(v & 0xFFFFFFFF))
    w.unsafe_store(i + 1, UInt32((v >> 32) & 0xFFFFFFFF))


@always_inline
def _ld64(f: FP, i: Int) -> Int:
    var w = f.bitcast[UInt32]()
    var lo = Int(w.unsafe_load(i))
    var hi = Int(w.unsafe_load(i + 1))
    return (hi << 32) | lo


@always_inline
def _f32(v: Int) -> Float32:
    """An integer count or rank-sum term as the float32 nearest to it, ties to even, by construction (lane
    sc-rank-identity-1; the spelling of checks/numerics_int15.mojo `i64_to_f32_pinned`, DEVIATION 2970, kept
    here so x_prep loads no GEMM file). Below 2^24 one exact Int32 conversion. Above it no 64-bit conversion is
    asked of any backend: two exact 24-bit Int32 conversions, one exact scaling by 2^24 and ONE float32 add, so
    the only rounding is that add's (a fused form rounds the same exact product); at and above 2^48 the low
    sixteen bits become a sticky bit first and the result is scaled back by 2^16, exactly."""
    if v >= 0 and v < (1 << 24):
        return Float32(Int32(v))
    var neg = v < 0
    var mag = bitcast[DType.uint64](Int64(v))
    if neg:
        mag = UInt64(0) - mag
    var reduced = False
    if mag >= (UInt64(1) << UInt64(48)):
        var lost = mag & UInt64(0xFFFF)
        mag = mag >> UInt64(16)
        if lost != UInt64(0):
            mag = mag | UInt64(1)
        reduced = True
    var hi = Float32(Int32(mag >> UInt64(24)))
    var lo = Float32(Int32(mag & UInt64(0xFFFFFF)))
    # CONTRACTION CENSUS (lane w95-census-d, 2026-12-14; box job cpc1-0018): `hi * 2^24 + lo` written bare was a
    # site in every unit that inlines this (rg_stats 4/0, rg_pts 4/0, rg_bh_* 2/0, rg_adjust 1/0, the stats_tests
    # and scorecard units, x_neighbors' spatial units): fused or not was the compiler's choice. hi < 2^24 is an
    # integer, so hi * 2^24 is exact and both forms round the same exact sum once: the explicit fma is the same
    # word on every column (bits unchanged) and leaves the choice to no compiler.
    var r = fma(hi, Float32(16777216.0), lo)
    if reduced:
        r = r * Float32(65536.0)
    if neg:
        return -r
    return r


@always_inline
def _group_of(j: Int, ref_group: Int) -> Int:
    """Output row j's group: every group with reference "rest" (ref < 0), else every group but the reference."""
    if ref_group < 0 or j < ref_group:
        return j
    return j + 1


@always_inline
def _rows_out(k: Int, ref_group: Int) -> Int:
    return k if ref_group < 0 else k - 1


def rg_seg_sort_unit(t: Int, f: FP, q: IP):
    """q = [G, n, dc, START]; t = g*dc + c. Group g's segment of gene c sorted ascending (`heap_sort`):
    `_rg_seg_sort[False]` (its words are the body's)."""
    _rg_seg_sort[False](t, f, q)


@always_inline
def _rg_seg_sort[PER_COL: Bool](t: Int, f: FP, q: IP):
    """The one body of the segment sort (lane stats-kit-1 made `rg_seg_sort_unit`'s body this function, unchanged
    for PER_COL False). PER_COL True (the statistics functions, x_prep/stats_tests.mojo): q = [G, n, dc, START, K]
    and START holds K + 1 group starts PER GENE (gene c's at START + c*(K + 1)), so a gene whose NaNs were left
    out has its own segment ends."""
    var n = p(q, 1)
    var dc = p(q, 2)
    var start = p(q, 3)
    var g = t // dc
    var c = t - g * dc
    comptime if PER_COL:
        start += c * (p(q, 4) + 1)
    var lo = ldi(f, start + g)
    var hi = ldi(f, start + g + 1)
    heap_sort(f, p(q, 0) + c * n + lo, hi - lo)


# ---------------------------------------------------------------- group and rest statistics


def rg_stats_unit(t: Int, f: FP, q: IP):
    """q = [G, n, K, dc, START, REF, STATS]; t = j*dc + c. STATS holds four blocks of KO*dc words (KO the output
    rows): MEAN, VAR of group g = row j's group, RMEAN, RVAR of its rest. Two passes (the mean, then the squares
    about it), positions ascending; the rest of "rest" is the gene's column without g's segment (positions
    [0, START[g]) then [START[g+1], n)), of a reference group its segment. Variances are ddof 1 (Scanpy's
    `_get_mean_var`); a part of one value has variance 0 (the door refuses groups below two cells).
    `_rg_stats[False]` (its words are the body's)."""
    _rg_stats[False](t, f, q)


@always_inline
def _rg_stats[PER_COL: Bool](t: Int, f: FP, q: IP):
    """The one body of the group statistics (lane stats-kit-1 made `rg_stats_unit`'s body this function, unchanged
    for PER_COL False). PER_COL True: START holds K + 1 group starts per gene (gene c's at START + c*(K + 1)); the
    statistics functions call it with a reference group only (REF >= 0), so no rest is formed from n."""
    var base = p(q, 0)
    var n = p(q, 1)
    var k = p(q, 2)
    var dc = p(q, 3)
    var start = p(q, 4)
    var ref_group = p(q, 5)
    var stats = p(q, 6)
    var ko = _rows_out(k, ref_group)
    var j = t // dc
    var c = t - j * dc
    comptime if PER_COL:
        start += c * (k + 1)
    var g = _group_of(j, ref_group)
    var col = base + c * n
    var lo = ldi(f, start + g)
    var hi = ldi(f, start + g + 1)
    var m = hi - lo
    var mean = Float32(0)
    var var_ = Float32(0)
    if m > 0:
        mean = div(seg_sum(f, col, lo, hi, Float32(0)), _f32(m))
    if m > 1:
        var_ = div(seg_ss(f, col, lo, hi, mean, Float32(0)), _f32(m - 1))
    var rmean = Float32(0)
    var rvar = Float32(0)
    var rm: Int
    if ref_group >= 0:
        var rlo = ldi(f, start + ref_group)
        var rhi = ldi(f, start + ref_group + 1)
        rm = rhi - rlo
        if rm > 0:
            rmean = div(seg_sum(f, col, rlo, rhi, Float32(0)), _f32(rm))
        if rm > 1:
            rvar = div(seg_ss(f, col, rlo, rhi, rmean, Float32(0)), _f32(rm - 1))
    else:
        rm = n - m
        if rm > 0:
            var s = seg_sum(f, col, 0, lo, Float32(0))
            s = seg_sum(f, col, hi, n, s)
            rmean = div(s, _f32(rm))
        if rm > 1:
            var ss = seg_ss(f, col, 0, lo, rmean, Float32(0))
            ss = seg_ss(f, col, hi, n, rmean, ss)
            rvar = div(ss, _f32(rm - 1))
    var block = ko * dc
    st(f, stats + t, mean)
    st(f, stats + block + t, var_)
    st(f, stats + 2 * block + t, rmean)
    st(f, stats + 3 * block + t, rvar)


# ---------------------------------------------------------------- Wilcoxon rank sums


@always_inline
def _member(a: Int, rest: Bool, g: Int, ref_group: Int) -> Int:
    """The a-th segment of a merge: every group (rest), else (g, the reference)."""
    if rest:
        return a
    return g if a == 0 else ref_group


def rg_ranksum_unit(t: Int, f: FP, q: IP):
    """q = [G, n, K, dc, START, REF, CUR, R2T, TIES]. Reference "rest" (REF < 0): t = c, one merge of all K
    segments of gene c; else t = j*dc + c, the merge of group g's and the reference's segments. CUR: 2 int words
    per merged segment per unit (its position and its count of the current value), at CUR + 2*K*c (rest) or
    CUR + 4*t. R2T: four words per (j, c) at R2T + 4*(j*dc + c): twice the rank sum of row j's group as a 64-bit
    integer (`_st64`, two int words), then, only when TIES != 0 (the tie correction asked), the tie sum
    T = sum (t - 1) t (t + 1) over the runs of t tied pooled values as one float word (the fourth word unused).

    The walk: the smallest head value v over the segments (sort keys compared; after `canon` a key is the
    value), the r_a cells of v in each segment counted and passed, t = sum r_a; a segment's group adds
    r_a * (2 * below + t + 1), `below` the pooled cells passed before v. Every segment is sorted by the one
    order, so the walk visits each pooled value once in ascending order on every column, and T is folded in
    that order (lane sc-rank-identity-1: before, T = sum(t^3 - t) and N^3 - N were 64-bit integers, which wrap
    once a run or the pool passes 2,097,151 cells, an all-zero gene of a large atlas; a float32 term per run
    holds them to 2^31 cells, and one division in rg_score forms the fraction).
    `_rg_ranksum[False]` (its words are the body's)."""
    _rg_ranksum[False](t, f, q)


@always_inline
def _rg_ranksum[PER_COL: Bool](t: Int, f: FP, q: IP):
    """The one body of the rank sums (lane stats-kit-1 made `rg_ranksum_unit`'s body this function, unchanged for
    PER_COL False). PER_COL True: START holds K + 1 group starts per gene (gene c's at START + c*(K + 1)), so the
    walk of each gene ends at that gene's own segment ends (the statistics functions' omitted NaNs)."""
    var base = p(q, 0)
    var n = p(q, 1)
    var k = p(q, 2)
    var dc = p(q, 3)
    var start = p(q, 4)
    var ref_group = p(q, 5)
    var cur = p(q, 6)
    var r2t = p(q, 7)
    var tie = p(q, 8) != 0
    var rest = ref_group < 0
    var c: Int
    var j = 0
    var g = 0
    var members: Int
    var cb: Int
    if rest:
        c = t
        members = k
        cb = cur + 2 * k * c
    else:
        j = t // dc
        c = t - j * dc
        g = _group_of(j, ref_group)
        members = 2
        cb = cur + 4 * t
    comptime if PER_COL:
        start += c * (k + 1)
    var col = base + c * n
    for a in range(members):
        sti(f, cb + 2 * a, ldi(f, start + _member(a, rest, g, ref_group)))
        sti(f, cb + 2 * a + 1, 0)
    # the rank-sum accumulators of the rows this unit owns
    if rest:
        for a in range(members):
            _st64(f, r2t + 4 * (a * dc + c), 0)
    var own = 0
    var below = 0
    var ties = Float32(0)
    while True:
        var found = False
        var best = UInt32(0)
        for a in range(members):
            var pos = ldi(f, cb + 2 * a)
            var end = ldi(f, start + _member(a, rest, g, ref_group) + 1)
            if pos < end:
                var kv = key(raw(f, col + pos))
                if not found or kv < best:
                    best = kv
                    found = True
        if not found:
            break
        var run = 0
        for a in range(members):
            var pos = ldi(f, cb + 2 * a)
            var end = ldi(f, start + _member(a, rest, g, ref_group) + 1)
            var r = 0
            while pos < end and key(raw(f, col + pos)) == best:
                pos += 1
                r += 1
            sti(f, cb + 2 * a, pos)
            sti(f, cb + 2 * a + 1, r)
            run += r
        var step = 2 * below + run + 1
        if rest:
            for a in range(members):
                var r = ldi(f, cb + 2 * a + 1)
                if r > 0:
                    var at = r2t + 4 * (a * dc + c)
                    _st64(f, at, _ld64(f, at) + r * step)
        else:
            own += ldi(f, cb + 1) * step
        if tie and run > 1:
            var ft = _f32(run)
            ties = add(ties, mul(mul(sub(ft, Float32(1)), ft), add(ft, Float32(1))))
        below += run
    if rest:
        if tie:
            for a in range(members):
                st(f, r2t + 4 * (a * dc + c) + 2, ties)
    else:
        _st64(f, r2t + 4 * t, own)
        if tie:
            st(f, r2t + 4 * t + 2, ties)


# ---------------------------------------------------------------- scores, p-values, fold changes


# THE SHARED STATISTIC BODIES (lane stats-kit-1, 2026-11-29). rank_genes_groups' score unit and the statistics
# functions (x_prep/stats_tests.mojo: mannwhitneyu, ranksums, ttest_ind) form the Wilcoxon variance, Welch's
# degrees of freedom through these bodies, so each statistic has one spelling (the two float32 tails left for the
# float64 tail home, core/tails64.mojo, lane stats-kit-2). Each
# is `_rg_score`'s former inline text, operation for operation, so rank_genes_groups' words do not move.


@always_inline
def rg_wilcoxon_var(f: FP, ties_at: Int, ng: Int, nr: Int, tie_correct: Bool) -> Float32:
    """The rank-sum variance n_g n_r (N + 1) / 12, with the tie correction times 1 - T / ((N - 1) N (N + 1)),
    T the float tie sum at f[ties_at] (`rg_ranksum_unit`), read only when the correction is asked."""
    var big_n = ng + nr
    var var_ = div(mul(mul(_f32(ng), _f32(nr)), _f32(big_n + 1)), Float32(12))
    if tie_correct and big_n > 1:
        # 1 - T / ((N - 1) N (N + 1)), T the unit's float tie sum (rg_ranksum_unit)
        var fn_ = _f32(big_n)
        var span = mul(mul(sub(fn_, Float32(1)), fn_), add(fn_, Float32(1)))
        var_ = mul(var_, sub(Float32(1), div(ld(f, ties_at), span)))
    return var_



@always_inline
def rg_welch_dof(eg: Float32, er: Float32, ng: Int, nr: Int) -> Float32:
    """The Welch-Satterthwaite degrees of freedom (e_g + e_r)^2 / (e_g^2 / (n_g - 1) + e_r^2 / (n_r - 1)), e = v / n,
    formed on r = e / max(e_g, e_r) (the ratio is scale-free), so neither the squared sum nor the denominator leaves
    float32: the old form squared e itself, and a sample of scale 1e9 (e near 1e28) overflowed both to inf (inf / inf
    = NaN, published as 1 degree of freedom), a sample of scale 1e-12 underflowed both to 0. NaN where both e are 0
    (0 / 0: SciPy's NaN, which the callers map as before) or either is NaN."""
    var m = eg if eg > er else er
    var rg = div(eg, m)
    var rr = div(er, m)
    var s = add(rg, rr)
    return div(mul(s, s), add(div(mul(rg, rg), _f32(ng - 1)), div(mul(rr, rr), _f32(nr - 1))))



@always_inline
def _log2_fold(mg: Float32, mr: Float32) -> Float32:
    """Scanpy's log2((expm1(mean_g) + 1e-9) / (expm1(mean_rest) + 1e-9)); expm1 is the count-data lane's `expm1f`."""
    var a = add(expm1f(mg), _FC_EPS)
    var b = add(expm1f(mr), _FC_EPS)
    return div(logf(div(a, b)), _LN2)


def rg_score_unit(t: Int, f: FP, q: IP):
    """The score unit of 'wilcoxon' and 't-test': `_rg_score[False]` (its words are the body's)."""
    _rg_score[False](t, f, q)


def rg_score_ov_unit(t: Int, f: FP, q: IP):
    """The score unit of 't-test_overestim_var' (lane sc-cyto-1; kind SC_SCORE_OV): `_rg_score[True]`."""
    _rg_score[True](t, f, q)


@always_inline
def _rg_score[OVERESTIM: Bool](t: Int, f: FP, q: IP):
    """The one body of the score units (lane sc-cyto-1 made `rg_score_unit`'s body this function, unchanged for
    OVERESTIM False). OVERESTIM True is Scanpy's 't-test_overestim_var': Welch's t with the rest's count taken as
    the group's (`ns_rest = ns_group`, Scanpy's hack for overestimating the variance of small groups), in the
    standard error and the degrees of freedom alike; the means and variances are the same words.

    q = [STATS, START, K, dc, REF, FLAGS, R2T, n, OUT, c0, d]; t = j*dc + c. OUT is the WHOLE result, gene-major
    (three blocks of d x KO words, written by every gene block of one program in place): the score at
    OUT[(c0 + c)*KO + j], the degrees of freedom word KO*d words on (the host's p-value), the log fold change 2*KO*d on.

    Wilcoxon (FLAGS & RG_WILCOXON): z = (R - n_g (N + 1) / 2) / sqrt(n_g n_r (N + 1) / 12 [* (1 - T / (N^3 - N))
    with RG_TIE_CORRECT]), from the exact 2R (the host: p = Q(1/2, z^2 / 2)). Welch's t: (m_g - m_r) / sqrt(v_g / n_g +
    v_r / n_r) with the Welch-Satterthwaite degrees of freedom (the host: p = I_{dof / (dof + t^2)}(dof / 2, 1/2)). A zero
    standard error gives score 0 and degrees of freedom word 0, p-value 1 (Scanpy sets the NaN of 0/0 so)."""
    var stats = p(q, 0)
    var start = p(q, 1)
    var k = p(q, 2)
    var dc = p(q, 3)
    var ref_group = p(q, 4)
    var flags = p(q, 5)
    var r2t = p(q, 6)
    var n = p(q, 7)
    var out = p(q, 8)
    var ko = _rows_out(k, ref_group)
    var block = ko * dc
    var j = t // dc
    var c = t - j * dc
    var g = _group_of(j, ref_group)
    var ng = ldi(f, start + g + 1) - ldi(f, start + g)
    var nr: Int
    if ref_group >= 0:
        nr = ldi(f, start + ref_group + 1) - ldi(f, start + ref_group)
    else:
        nr = n - ng
    var mg = ld(f, stats + t)
    var vg = ld(f, stats + block + t)
    var mr = ld(f, stats + 2 * block + t)
    var vr = ld(f, stats + 3 * block + t)
    var score = Float32(0)
    # lane stats-kit-2: the p-value is the host's float64 tail of (score, dof) (bindings/prep_markers_native_door.mojo
    # `_marker_pvalues`, core/tails64.mojo); this word carries the t-test's degrees of freedom, 0 where the old
    # code set p = 1 (a zero standard error or a zero Welch denominator), and 0 for Wilcoxon (its tail is the
    # normal tail of the score alone, and a zero variance leaves score 0, whose tail is 1).
    var dof_word = Float32(0)
    if (flags & RG_WILCOXON) != 0:
        var big_n = ng + nr
        var num2 = _ld64(f, r2t + 4 * t) - ng * (big_n + 1)
        var var_ = rg_wilcoxon_var(f, r2t + 4 * t + 2, ng, nr, (flags & RG_TIE_CORRECT) != 0)
        if var_ > Float32(0):
            var sd2 = mul(Float32(2), sqrtf(var_))
            score = div(_f32(num2), sd2)
    else:
        comptime if OVERESTIM:
            nr = ng
        var eg = div(vg, _f32(ng))
        var er = div(vr, _f32(nr))
        var s = add(eg, er)
        if s > Float32(0):
            score = div(sub(mg, mr), sqrtf(s))
            var dof = rg_welch_dof(eg, er, ng, nr)
            if dof > Float32(0):  # a NaN (a NaN variance) leaves 0, as a denominator that was not positive did
                dof_word = dof
    var whole = ko * p(q, 10)  # one whole gene-major block: d genes x KO rows
    var at = out + (p(q, 9) + c) * ko + j
    st(f, at, score)
    st(f, at + whole, dof_word)
    st(f, at + 2 * whole, _log2_fold(mg, mr))


# ---------------------------------------------------------------- the whole result


# THE BENJAMINI-HOCHBERG ROWS (lane sc-kernels-fix-1, 2026-11-28). Before, one thread per output row heap-sorted
# its d p-values (rg_bh_sort_unit) and one more walked the d sorted values for the cumulative minimum
# (recoverable at this lane's parent sha). Now:
#   the sort     the lane's `sort_cols` stage over the gene-major p-values (d rows x KO columns: its column j
#                is output row j), which the device runs as its bitonic sort over every thread and the host
#                one column per task (x_prep/dsort.mojo, x_prep/host/sort.mojo): S[j*d ..] = row j sorted by
#                `word_order`, the order `heap_sort` used, so the same words;
#   rg_bh_part   one unit per (row, block of RG_BH_BLOCK sorted positions): the block's own cumulative
#                minimum from 1;
#   rg_bh_scan   one unit per (row, block): the minimum carried in from the blocks above (their PART words,
#                highest block first), then the block's positions from its top down.
# The running minimum only ever takes a value strictly below it, in the one order (positions descending), so a
# block's PART is what the serial walk holds on leaving that block had it entered with 1, and folding the later
# blocks' PART words highest first is what it held on entering: Q is the serial walk's, word for word.
comptime RG_BH_BLOCK = 1024


@always_inline
def rg_bh_blocks(d: Int) -> Int:
    """Blocks of sorted positions of one row (at least one)."""
    var b = (d + RG_BH_BLOCK - 1) // RG_BH_BLOCK
    return b if b > 1 else 1


@always_inline
def _bh_term(f: FP, s: Int, l: Int, fd: Float32) -> Float32:
    """statsmodels' fdr_bh term of sorted position l: p * d / (l + 1); `fd` is d as a float32 (`_f32`, formed
    once per unit by the caller)."""
    return div(mul(ld(f, s + l), fd), _f32(l + 1))


def rg_bh_part_unit(t: Int, f: FP, q: IP):
    """q = [S, d, PART]; t = j*NB + b (NB = `rg_bh_blocks(d)`). PART[t] = the cumulative minimum of block b of
    row j's terms, from 1, positions descending (the word as it is, not flushed: it is a carried value)."""
    var d = p(q, 1)
    var nb = rg_bh_blocks(d)
    var j = t // nb
    var b = t - j * nb
    var s = p(q, 0) + j * d
    var lo = b * RG_BH_BLOCK
    var hi = min(d, lo + RG_BH_BLOCK)
    var fd = _f32(d)
    var running = Float32(1)
    var l = hi - 1
    while l >= lo:
        var v = _bh_term(f, s, l, fd)
        if v < running:
            running = v
        l -= 1
    f.unsafe_store(p(q, 2) + t, running)


def rg_bh_scan_unit(t: Int, f: FP, q: IP):
    """q = [S, d, Q, PART]; t = j*NB + b. Q[j, l] = min(1, min over l' >= l of S[j, l'] * d / (l' + 1)) for the
    positions l of block b: statsmodels' fdr_bh cumulative minimum from the largest p-value down, entered with
    the minimum of the blocks above (THE BENJAMINI-HOCHBERG ROWS)."""
    var d = p(q, 1)
    var nb = rg_bh_blocks(d)
    var j = t // nb
    var b = t - j * nb
    var s = p(q, 0) + j * d
    var o = p(q, 2) + j * d
    var part = p(q, 3) + j * nb
    var running = Float32(1)
    var above = nb - 1
    while above > b:  # small-loop(the row's blocks above this one: d / RG_BH_BLOCK words)
        var m = raw(f, part + above)
        if m < running:
            running = m
        above -= 1
    var lo = b * RG_BH_BLOCK
    var hi = min(d, lo + RG_BH_BLOCK)
    var fd = _f32(d)
    var l = hi - 1
    while l >= lo:
        var v = _bh_term(f, s, l, fd)
        if v < running:
            running = v
        st(f, o + l, running)
        l -= 1


def rg_adjust_unit(t: Int, f: FP, q: IP):
    """q = [PV, S, Q, d, METHOD, ADJ]; t = j*d + c. Benjamini-Hochberg: Q at the LAST sorted position holding
    PV[j, c] (tied p-values share the adjusted value there, as statsmodels' cumulative minimum gives them);
    Bonferroni: min(1, PV * d)."""
    var d = p(q, 3)
    var j = t // d
    var v = ld(f, p(q, 0) + t)
    var adj: Float32
    if p(q, 4) == RG_ADJ_BONFERRONI:
        adj = mul(v, _f32(d))
        if adj > Float32(1):
            adj = Float32(1)
    else:
        var s = p(q, 1) + j * d
        var kv = key(v)
        var lo = 0
        var hi = d
        while lo < hi:
            var mid = (lo + hi) // 2
            if key(raw(f, s + mid)) <= kv:
                lo = mid + 1
            else:
                hi = mid
        adj = ld(f, p(q, 2) + j * d + lo - 1)
    st(f, p(q, 5) + t, adj)


# ---------------------------------------------------------------- the per-group order (Scanpy's sorted result)


@always_inline
def _k64(f: FP, i: Int) -> UInt64:
    var w = f.bitcast[UInt32]()
    return (UInt64(w.unsafe_load(i)) << 32) | UInt64(w.unsafe_load(i + 1))


@always_inline
def _swap64(f: FP, i: Int, j: Int):
    var w = f.bitcast[UInt32]()
    var a0 = w.unsafe_load(i)
    var a1 = w.unsafe_load(i + 1)
    w.unsafe_store(i, w.unsafe_load(j))
    w.unsafe_store(i + 1, w.unsafe_load(j + 1))
    w.unsafe_store(j, a0)
    w.unsafe_store(j + 1, a1)


@always_inline
def _sift64(f: FP, base: Int, start: Int, n: Int):
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= n:
            return
        if child + 1 < n and _k64(f, base + 2 * child) < _k64(f, base + 2 * child + 2):
            child += 1
        if _k64(f, base + 2 * root) < _k64(f, base + 2 * child):
            _swap64(f, base + 2 * root, base + 2 * child)
            root = child
        else:
            return


def rg_rank_keys_unit(t: Int, f: FP, q: IP):
    """q = [SC, KEYS, d]; t = j*d + c. KEYS[2t], KEYS[2t + 1] = (~key(score), c): ascending keys are the scores
    descending, a tie by the lower gene index (a stable descending sort, as Scanpy's)."""
    _rg_rank_keys[False](t, f, q)


def rg_rank_keys_abs_unit(t: Int, f: FP, q: IP):
    """`rg_rank_keys_unit` on |score| (Scanpy's rankby_abs, lane sc-cyto-2): the genes by |score| descending, a
    tie by the lower gene index; the gathered scores keep their sign."""
    _rg_rank_keys[True](t, f, q)


def rg_pts_unit(t: Int, f: FP, q: IP):
    """q = [G, n, K, dc, START, PTS, c0, d]; t = c, every one of the K groups (lane sc-cyto-2, Scanpy's
    `pts`). PTS[g*d + c0 + c] = the fraction of group g's cells whose value of gene c0 + c is not 0 (Scanpy's
    `count_nonzero`: a NaN counts), PTS[K*d + g*d + c0 + c] = the same fraction over the rest of the cells (its
    `pts_rest`); integer counts, one float32 quotient each. Run only when the caller asks for pts.
    Lane devices-gaps-a: one unit per gene walks its n cells once, group by group (the block is in group order, its
    segments START[g] .. START[g + 1]), where one unit per (group, gene) walked all n cells for every group (K times
    the work); the counts are the same integers, so the same words."""
    var base = p(q, 0)
    var n = p(q, 1)
    var k = p(q, 2)
    var start = p(q, 4)
    var dst = p(q, 5)
    var c0 = p(q, 6)
    var d = p(q, 7)
    var c = t
    var col = base + c * n
    var nz = 0
    # each group's nonzero count into its own pts word (an int word), then every count is known for the rest
    for g in range(k):  # small-loop(groups: the gene's segments in order)
        var inside = 0
        for i in range(ldi(f, start + g), ldi(f, start + g + 1)):
            if ld(f, col + i) != Float32(0):
                inside += 1
        sti(f, dst + g * d + c0 + c, inside)
        nz += inside
    # cells outside every group (none when the segments cover the block) count toward every group's rest
    for i in range(0, ldi(f, start)):
        if ld(f, col + i) != Float32(0):
            nz += 1
    for i in range(ldi(f, start + k), n):
        if ld(f, col + i) != Float32(0):
            nz += 1
    for g in range(k):  # small-loop(groups)
        var inside = ldi(f, dst + g * d + c0 + c)
        var m = ldi(f, start + g + 1) - ldi(f, start + g)
        var rm = n - m
        st(f, dst + g * d + c0 + c, div(_f32(inside), _f32(m)) if m > 0 else Float32(0))
        st(f, dst + k * d + g * d + c0 + c, div(_f32(nz - inside), _f32(rm)) if rm > 0 else Float32(0))


@always_inline
def _rg_rank_keys[ABS: Bool](t: Int, f: FP, q: IP):
    """The rank-key body (lane sc-cyto-2: one body, the |score| form a compile-time variant; the [False] form is
    the same instructions as before)."""
    var w = f.bitcast[UInt32]()
    var d = p(q, 2)
    var c = t % d
    var s = ld(f, p(q, 0) + t)
    comptime if ABS:
        s = abs(s)
    w.unsafe_store(p(q, 1) + 2 * t, ~key(s))
    w.unsafe_store(p(q, 1) + 2 * t + 1, UInt32(c))


# THE SORTED LAYOUT (lane sc-kernels-fix-1, 2026-11-28). Before, one thread per output row heap-sorted its d
# (key, gene) pairs (recoverable at this lane's parent sha). Now the count-data lane's sort-based rank
# (x_prep/sc_prep.mojo THE RANK), on these 64-bit pairs:
#   rg_rank_sort    one unit per chunk of a row (`sp_rank_chunks(d)` chunks of `sp_rank_chunk_len(d)` pairs):
#                   the chunk heap-sorted ascending;
#   rg_rank_gather  one unit per pair: its rank in the row = the pairs before it, summed over the row's sorted
#                   chunks (a binary search each), and its gene and values written at that rank.
# The pairs of a row are distinct (each holds its gene), so the order is total: the rank is the pair's place in
# the row's one sorted order and every rank is written once. The same words as the whole-row sort.


def rg_rank_sort_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, d]; t = j*C + c (C = `sp_rank_chunks(d)`). Chunk c of row j's (key, gene) pairs heap-sorted
    ascending as 64-bit words (THE SORTED LAYOUT)."""
    var d = p(q, 1)
    var nc = sp_rank_chunks(d)
    var j = t // nc
    var c = t - j * nc
    var cl = sp_rank_chunk_len(d)
    var lo = c * cl
    var n = min(d - lo, cl)
    if n < 2:
        return
    var base = p(q, 0) + 2 * (j * d + lo)
    var start = n // 2 - 1
    while start >= 0:
        _sift64(f, base, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        _swap64(f, base, base + 2 * end)
        _sift64(f, base, 0, end)
        end -= 1


@always_inline
def _lower64(f: FP, base: Int, n: Int, word: UInt64) -> Int:
    """The pairs of a sorted chunk (n at word `base`) below `word`: a binary search."""
    var lo = 0
    var hi = n
    while lo < hi:
        var mid = (lo + hi) // 2
        if _k64(f, base + 2 * mid) < word:
            lo = mid + 1
        else:
            hi = mid
    return lo


def rg_rank_gather_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, d, SC, PV, ADJ, LFC, NAMES, OUT, TOTAL]; t = j*d + i (TOTAL = rows * d). The pair at place i of
    row j's sorted chunks: its rank r in the row (THE SORTED LAYOUT), then NAMES[j*d + r] = its gene (an int
    word) and OUT's four row-major blocks (scores, p-values, adjusted p-values, log fold changes) its values at
    j*d + r, bit for bit."""
    var d = p(q, 1)
    var j = t // d
    var keys = p(q, 0)
    var word = _k64(f, keys + 2 * t)
    var c = Int(f.bitcast[UInt32]().unsafe_load(keys + 2 * t + 1))
    var nc = sp_rank_chunks(d)
    var cl = sp_rank_chunk_len(d)
    var r = 0
    for ch in range(nc):  # small-loop(the row's sorted chunks, at most SP_RANK_CHUNKS_MAX)
        var lo = ch * cl
        r += _lower64(f, keys + 2 * (j * d + lo), min(d - lo, cl), word)
    var src = j * d + c
    var dst = j * d + r
    var total = p(q, 8)
    sti(f, p(q, 6) + dst, c)
    var o = p(q, 7)
    f.unsafe_store(o + dst, raw(f, p(q, 2) + src))
    f.unsafe_store(o + total + dst, raw(f, p(q, 3) + src))
    f.unsafe_store(o + 2 * total + dst, raw(f, p(q, 4) + src))
    f.unsafe_store(o + 3 * total + dst, raw(f, p(q, 5) + src))


@always_inline
def run_sc_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SC_SEG_SORT:
        rg_seg_sort_unit(t, f, q)
    comptime if OP == SC_STATS:
        rg_stats_unit(t, f, q)
    comptime if OP == SC_RANKSUM:
        rg_ranksum_unit(t, f, q)
    comptime if OP == SC_SCORE:
        rg_score_unit(t, f, q)
    comptime if OP == SC_BH_PART:
        rg_bh_part_unit(t, f, q)
    comptime if OP == SC_BH_SCAN:
        rg_bh_scan_unit(t, f, q)
    comptime if OP == SC_ADJUST:
        rg_adjust_unit(t, f, q)
    comptime if OP == SC_RANK_KEYS:
        rg_rank_keys_unit(t, f, q)
    comptime if OP == SC_RANK_SORT:
        rg_rank_sort_unit(t, f, q)
    comptime if OP == SC_RANK_GATHER:
        rg_rank_gather_unit(t, f, q)
    # lane sc-cyto-1: the last kind, after every older one
    comptime if OP == SC_SCORE_OV:
        rg_score_ov_unit(t, f, q)
    # lane sc-cyto-2: after every older kind
    comptime if OP == SC_RANK_KEYS_ABS:
        rg_rank_keys_abs_unit(t, f, q)
    comptime if OP == SC_PTS:
        rg_pts_unit(t, f, q)
