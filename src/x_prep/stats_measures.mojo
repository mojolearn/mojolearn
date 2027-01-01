# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE PUBLIC STATISTICS MEASURES (lane w530-t14, 2026-12-22; task T14 of the expose list; audit
w530-t14a): scipy.stats `pearsonr`, `spearmanr`, `kendalltau`, `f_oneway`, `chi2_contingency`, `describe`, `sem`, `iqr`
and `zscore`, in the prep lane's program model (x_prep/common.mojo: one function per work item, run by the host over its
cores and by one device thread per item, every loop inside a unit ascending, so the host column and every GPU vendor
hold the same words by construction). x_prep/stats_measures_entry.mojo stages them.

ONE BODY EACH (AGENTS.md "One body per operation"; the bodies these units call, never copy):
  the column statistics (count, mean, population variance, minimum, maximum over the non-NaN values, in blocks of XB
      rows folded ascending)      x_prep/blocked.mojo colb_* (the scalers', imputers' and selectors' own), staged by
                                  the entry; describe, sem, zscore, pearsonr and f_oneway read their rows
  the Pearson cross sums and r     x_prep/stats.mojo pearson_take / pearson_r (r_regression and f_regression's)
  the one-way ANOVA                x_prep/stats.mojo anova_between / anova_f (f_classif's)
  the chi-square cell              x_prep/stats.mojo chi2_cell (chi2's)
  the doubled-rank Spearman product and its exact two-word fold
                                   x_linear/spearman.mojo sp_term / sp_split_add / sp_carry (IsotonicRegression's
                                   increasing='auto' sign)
  the ranks                        x_prep/sc_prep.mojo THE RANK's sorted chunks and `_rank_before` (THE RANKDATA's
                                   counts: `rankdata`'s), staged by the entry
  the standardization              x_prep/prims.mojo _affine_body (StandardScaler.transform's)
  the quantiles                    x_prep/order_quantile.mojo SP_ORDER_QUANTILE (numpy's quantile family, lane w530-t20),
                                   staged by the entry; SM_IQR only subtracts and scales its two answers
  the gather of any axes           x_prep/order_quantile.mojo SP_ORDER_GATHER (the quantile family's: a planned array of
                                   up to 8 axes read through any strides, 0 on a broadcast axis), staged by the entry
  the p-values and float64 finish  core/tails_d64.mojo (lane t2's one tail body), core/special_d64.mojo sd_ndtri, over
                                   core/d64_words.mojo binary64 words (the native double on the host, NVIDIA and AMD,
                                   soft binary64 on Apple: the same words), one unit per test on the device or the host
                                   cores (AGENTS.md "The GPU path": no host loop over a downloaded buffer's elements)
What is new here is only what no unit had: the third and fourth central moment sums (describe's skewness and kurtosis),
the zscore scale, the k-sample ANOVA over k separate samples (and Welch's form), the contingency table's margins and
cells, Kendall's merge-sort count, a fixed-tree float sum, an exact int64 record fold and the float64 finishing units.

KENDALL'S TAU IN O(n log n) (audit w530-t14a; before: one unit per value walking every other value, n^2 pair tests,
capped at 2^20 values). SciPy's `_kendalltau`, the same integers:
  1. SM_KT_MASK      x and y of a pair line NaN where either is NaN (nan_policy='omit' drops the pair; 'propagate'
                     sees the short count);
  2. THE RANK        x's and y's lines in sorted chunks (the entry stages it), SP_GROUP_START the valid count m;
  3. SM_KT_KEYS      per chunk of KT_C values: each value's x and y counts (less, up to, own: `_rank_before`, exact),
                     the pair (x key, y key) = (less x, less y) placed at its y-sorted position (own y), and the x and y
                     tie groups' terms from the group heads (g = up to - less: SciPy's count_rank_tie);
  4. phase A         a stable merge sort of the pairs by x key (SM_KT_BASE2 insertion-sorts blocks of KT_C, then
                     SM_KT_MERGE2 per level of doubled runs, merge path: one unit per output chunk of KT_C, its split
                     found by a binary search, then merged in order): the pairs in SciPy's (x, y) order;
  5. SM_KT_JOINT     the joint tie groups of that order (heads, their length by a binary search) and the y keys;
  6. phase B         the same merge sort of the y keys (SM_KT_BASE1, SM_KT_MERGE1), each chunk counting, as it emits a
                     right-run key, the left-run keys still waiting (all strictly greater: ties take the left first):
                     the discordant pairs, exact; the chunk counts folded by SM_I64_FOLD;
  7. SM_KT_FIN       tau-b or tau-c and the p-value (the exact null or the normal approximation) per test.
Work: THE RANK's searches plus 2 log2(n / KT_C) merge levels of O(n) each, every stage split over the cores and the
device's threads; integers throughout, so no order of work can change a word. There is no quadratic form beside it:
below KT_C values a line is one base block, whose insertion sort is that form at that size by construction. Limit:
n < 2^31 per test (the int32 position words); the tie terms g(g-1)(g-2) and g(g-1)(2g+5) are kept exactly as two words
(hi 2^32 + lo).

THE LAYOUT. The entry plans each operand as the column matrix Z (n rows of d words, feature c in column c: describe,
sem, zscore, pearsonr, f_oneway) or as feature-major lines (d lines of n values: spearmanr, kendalltau, iqr), by
SP_ORDER_GATHER when the input is not already laid out so.

Every operand is flushed (`ld`), every product rounded (`mul`), no fused multiply-add, a NaN answer is the one quiet NaN
word (float32 `canonical_nan`, float64 `dcanon`). Integer words are read with `ldi` / `st_get64`; a float64 answer is
two words (low, high), so the entry copies a region into a float64 field byte for byte.
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, is_nan, canonical_nan, pos_inf
from x_prep.prims import add, acc_add, sub, mul, div, sqrtf, logf, expf, F32_EPS, _affine_body
from x_prep.blocked import XB
from x_prep.stats_search_step import word_get_d, word_put_d
from x_prep.stats import anova_between, anova_f, pearson_take, pearson_r, chi2_cell
from x_prep.sc_prep import _rank_before, _rank_order
from x_linear.spearman import sp_term, sp_split_add, sp_carry
from checks.numerics import ftz
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dsqrt, dlog, dexp, disnan, dlt, dle,
    dgt, dneg, dabs, dfrom_int, dfrom_f32, dcanon, dto_int,
)
from core.tails_d64 import d_student_p, d_normal_p, d_fdtrc, d_chdtrc, d_betainc, D_TAIL_LESS, D_TAIL_GREATER
from core.d64_math import dfactorial, dtau_b
from core.special_d64 import sd_ndtri

#: The op range of these units: right after the statistics tests' (x_prep/stats_tests.mojo ST_BASE 500 .. 530) and before
#: the k-sample tests' (x_prep/stats_ktests.mojo SK_BASE = SM_BASE + SM_N = 568; x_prep/stats_tests.mojo's ST_N covers
#: both; the stage table's bound is x_prep/stage_split.mojo's).
comptime SM_BASE = 530
comptime SM_PEARSON = SM_BASE + 0
comptime SM_PEARSON_FIN = SM_BASE + 1
comptime SM_RANK2 = SM_BASE + 2
comptime SM_SPEAR = SM_BASE + 3
comptime SM_SPEAR_FIN = SM_BASE + 4
comptime SM_M34 = SM_BASE + 5
comptime SM_M34_FIN = SM_BASE + 6
comptime SM_ZSCALE = SM_BASE + 7
comptime SM_ZSCORE = SM_BASE + 8
comptime SM_ANOVA = SM_BASE + 9
#: Welch's ANOVA (f_oneway's equal_var=False), its own kind: a compile-time choice of formula
comptime SM_ANOVA_WELCH = SM_BASE + 10
comptime SM_CT_MARGIN = SM_BASE + 11
#: the contingency cells, one kind per power-divergence family (a compile-time choice of formula: AGENTS.md part 6,
#: no run-time choice among float formulas inside a kernel)
comptime SM_CT_PEARSON = SM_BASE + 12
comptime SM_CT_LOG = SM_BASE + 13
comptime SM_CT_MODLOG = SM_BASE + 14
comptime SM_CT_POW = SM_BASE + 15
comptime SM_FSUM = SM_BASE + 16
comptime SM_I64_FOLD = SM_BASE + 17
comptime SM_IQR = SM_BASE + 18
comptime SM_PAIRMASK = SM_BASE + 19
comptime SM_KT_MASK = SM_BASE + 20
comptime SM_KT_KEYS = SM_BASE + 21
comptime SM_KT_BASE2 = SM_BASE + 22
comptime SM_KT_MERGE2 = SM_BASE + 23
comptime SM_KT_JOINT = SM_BASE + 24
comptime SM_KT_BASE1 = SM_BASE + 25
comptime SM_KT_MERGE1 = SM_BASE + 26
comptime SM_KT_FIN = SM_BASE + 27
comptime SM_FIN_PEARSON = SM_BASE + 28
comptime SM_FIN_SPEAR = SM_BASE + 29
comptime SM_SPEAR_MATRIX = SM_BASE + 30
comptime SM_FIN_F = SM_BASE + 31
comptime SM_FIN_CHI2 = SM_BASE + 32
comptime SM_FIN_DESCRIBE = SM_BASE + 33
comptime SM_FIN_SEM = SM_BASE + 34
comptime SM_WIDEN = SM_BASE + 35
comptime SM_FIN_CI = SM_BASE + 36
comptime SM_FLAG = SM_BASE + 37
comptime SM_N = 38

#: the column statistics' rows (x_prep/blocked.mojo colb_fold / colb_var: count, mean, population variance, minimum,
#: maximum, max |x|), `ld` words each
comptime SM_CS_COUNT = 0
comptime SM_CS_MEAN = 1
comptime SM_CS_VAR = 2
comptime SM_CS_MIN = 3
comptime SM_CS_MAX = 4
comptime SM_CS_ROWS = 6
#: int64 words of one Spearman record: the exact two-word sums (hi, lo) of S_ab, S_aa, S_bb
comptime SM_SP_REC = 6
#: Kendall's merge chunk and base block (a size rule: big enough that a chunk's split search is a small part of its
#: merge, small enough that a line of a few hundred values still spreads over several units)
comptime KT_C = 64
#: int64 words of one Kendall key record (SM_KT_KEYS, per chunk): x ties, y ties, x0 (hi, lo), x1 (hi, lo), y0 (hi,
#: lo), y1 (hi, lo), distinct x, distinct y
comptime SM_KT_KREC = 12
#: SM_FLAG's modes: a float count below NEED, an int count below NEED, a float word equal to zero
comptime SM_FLAG_FLOAT_BELOW = 0
comptime SM_FLAG_INT_BELOW = 1
comptime SM_FLAG_ZERO = 2
#: SM_KT_FIN's flag bits
comptime SM_KT_OMIT = 1
comptime SM_KT_EXACT = 2
comptime SM_KT_ASYMPTOTIC = 4
comptime SM_KT_VARIANT_C = 8
#: `kt_finish`'s with MASKED alone, above the alternative's two bits: no correction for ties
comptime SM_KT_PLAIN = 64
#: float32's machine epsilon as a binary64 word (SciPy's finfo(float32).eps in describe's zero test)
comptime _EPS32_D = UInt64(0x3E80000000000000)


# ---------------------------------------------------------------- shared words


@always_inline
def st_put64(f: FP, i: Int, v: Int):
    """A 64-bit integer (any sign) as two int words (low, high), through its unsigned bits (x_prep/stats_tests.mojo
    imports it back: one helper)."""
    var u = bitcast[DType.uint64](Int64(v))
    var w = f.unsafe_bitcast[UInt32]()
    w.unsafe_store(i, (u & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
    w.unsafe_store(i + 1, (u >> UInt64(32)).cast[DType.uint32]())


@always_inline
def st_get64(f: FP, i: Int) -> Int:
    var w = f.unsafe_bitcast[UInt32]()
    var u = (UInt64(w.unsafe_load(i + 1)) << UInt64(32)) | UInt64(w.unsafe_load(i))
    return Int(bitcast[DType.int64](u))


@always_inline
def _put_d(f: FP, i: Int, v: D64):
    """A float64 answer as two words (low, high): the one quiet NaN word for any NaN (`dcanon`). The body is
    x_prep/stats_search_step.mojo `word_put_d` (lane w815: it stands in that leaf, which the search step needs it in; inlined
    here, the same instructions as before)."""
    word_put_d(f, i, v)


@always_inline
def _dk[x: Float64]() -> D64:
    """The word of a constant, made at compile time: a unit's body holds no double, which an Apple kernel cannot."""
    comptime word = bitcast[DType.uint64](x)
    return word


@always_inline
def _get_d(f: FP, i: Int) -> D64:
    """A float64 word stored as (low, high) (`_put_d`, or a float64 parameter the entry put): x_prep/stats_search_step.mojo
    `word_get_d`, inlined."""
    return word_get_d(f, i)


@always_inline
def _two_word(hi: Int, lo: Int) -> D64:
    """hi 2^32 + lo (lo in [0, 2^32)) as the nearest double: hi 2^32 exact (|hi| < 2^53), one rounding in the sum."""
    return dadd(dmul(dfrom_int(hi), dfrom_int(4294967296)), dfrom_int(lo))


@always_inline
def _put(f: FP, i: Int, v: Float32):
    """A float answer: the one quiet NaN word for any NaN (a computed NaN's payload differs by vendor), else flushed."""
    if is_nan(v):
        f.unsafe_store(i, canonical_nan())
    else:
        st(f, i, v)


@always_inline
def _mul2_add(a: Int, b: Int, mut hi: Int, mut lo: Int):
    """Add the exact product a b (0 <= a < 2^62, 0 <= b < 2^33) to the two-word sum hi 2^32 + lo (lo left unnormalized:
    the caller carries): the 32-bit halves' products in UInt64, so nothing overflows."""
    var ah = a >> 32
    var al = a & 0xFFFFFFFF
    var bh = b >> 32
    var bl = b & 0xFFFFFFFF
    var ll = UInt64(al) * UInt64(bl)
    hi += ah * b + al * bh + Int(ll >> UInt64(32))
    lo += Int(ll & UInt64(0xFFFFFFFF))


@always_inline
def _carry(mut hi: Int, mut lo: Int):
    hi += lo >> 32
    lo = lo & 0xFFFFFFFF


# ---------------------------------------------------------------- Pearson (pearsonr)


def sm_pearson_unit(t: Int, f: FP, q: IP):
    """q = [ZX, ZY, n, d, CSX, CSY, P, nb]; t = b*d + c. Over rows [b XB, min(n, (b+1) XB)) ascending, the centred
    cross sums of column c of ZX and of ZY (about their means in the column statistics CSX, CSY) by x_prep/stats.mojo
    `pearson_take`, from zero, rows with a NaN left out: P rows of nb*d words are S_xy, S_xx, S_yy."""
    var d = p(q, 3)
    var nbd = p(q, 7) * d
    var b = t // d
    var c = t - b * d
    var mx = ld(f, p(q, 4) + SM_CS_MEAN * d + c)
    var my = ld(f, p(q, 5) + SM_CS_MEAN * d + c)
    var lo = b * XB
    var hi = min(p(q, 2), lo + XB)
    var sxy = Float32(0)
    var sxx = Float32(0)
    var syy = Float32(0)
    var zx = p(q, 0)
    var zy = p(q, 1)
    for i in range(lo, hi):
        var x = raw(f, zx + i * d + c)
        var y = raw(f, zy + i * d + c)
        if is_nan(x) or is_nan(y):
            continue
        pearson_take(ftz(x), ftz(y), mx, my, sxy, sxx, syy)
    st(f, p(q, 6) + t, sxy)
    st(f, p(q, 6) + nbd + t, sxx)
    st(f, p(q, 6) + 2 * nbd + t, syy)


@always_inline
def _near_constant(spread: Float32, mean: Float32) -> Bool:
    """SciPy's test of a nearly constant input (NearConstantInputWarning): the norm of its deviations below eps^0.75 times its
    mean, eps the float32 one the sums are taken in; squared, in float64 words, where no float32 square overflows."""
    var m = dfrom_f32(mean)
    return dlt(dfrom_f32(spread), dmul(_dk[4.11590317489e-11](), dmul(m, m)))


def sm_pearson_fin_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, d, CSX, CSY, n, R, CONST]; t = column c. SM_PEARSON's partials folded ascending from zero, then r by
    `pearson_r`, held to [-1, 1] (SciPy's clip). NaN where a column holds a NaN (its count below n: SciPy's pearsonr
    propagates it) or is constant (its minimum equals its maximum: SciPy's ConstantInputWarning case), or a spread is
    not positive. CONST (an int word the entry zeroes): a column without NaN whose x or y is constant writes 1 there
    (lane w656: the entry's one ConstantInputWarning of the call; every writer writes the same 1, so the word is the
    same whatever their order); the word after it likewise for one that is nearly constant (lane w805: `_near_constant`)."""
    var nb = p(q, 1)
    var d = p(q, 2)
    var nbd = nb * d
    var src = p(q, 0)
    var sxy = Float32(0)
    var sxx = Float32(0)
    var syy = Float32(0)
    for b in range(nb):
        var at = src + b * d + t
        sxy = add(sxy, ld(f, at))
        sxx = add(sxx, ld(f, at + nbd))
        syy = add(syy, ld(f, at + 2 * nbd))
    var csx = p(q, 3)
    var csy = p(q, 4)
    var n = Float32(p(q, 5))
    var r = canonical_nan()
    var full = ld(f, csx + t) >= n and ld(f, csy + t) >= n
    var varies = (ld(f, csx + SM_CS_MIN * d + t) != ld(f, csx + SM_CS_MAX * d + t)
                  and ld(f, csy + SM_CS_MIN * d + t) != ld(f, csy + SM_CS_MAX * d + t))
    if full and varies and (_near_constant(sxx, ld(f, csx + SM_CS_MEAN * d + t))
                            or _near_constant(syy, ld(f, csy + SM_CS_MEAN * d + t))):
        sti(f, p(q, 7) + 1, 1)
    if full and varies and sxx > Float32(0) and syy > Float32(0):
        r = pearson_r(sxy, sxx, syy)
        if r > Float32(1):
            r = Float32(1)
        elif r < Float32(-1):
            r = Float32(-1)
    elif not varies:
        # audit w656a: SciPy's test is per input (`const_x | const_y`, _stats_py.py pearsonr: x == x[..., 0:1] for all,
        # which a NaN breaks): x constant and NaN-free warns even when y holds a NaN, and the reverse. Once per slice,
        # outside the fold loop
        var const_x = ld(f, csx + t) >= n and ld(f, csx + SM_CS_MIN * d + t) == ld(f, csx + SM_CS_MAX * d + t)
        var const_y = ld(f, csy + t) >= n and ld(f, csy + SM_CS_MIN * d + t) == ld(f, csy + SM_CS_MAX * d + t)
        if const_x or const_y:
            sti(f, p(q, 7), 1)
    _put(f, p(q, 6) + t, r)


@always_inline
def _pearson_p(r: D64, n: Int, alt: Int) -> D64:
    """SciPy's pearsonr p-value: r's tail under the beta distribution of a = b = n/2 - 1 on (-1, 1) (I_x(a, a) at
    x = (1 + r)/2, its complement (1 - r)/2 formed from r); 'two-sided' twice the survival of |r|. n == 2 answers 1."""
    if disnan(r):
        return D64_NAN
    if n == 2:
        return D64_ONE
    var ab = dsub(dmul(D64_HALF, dfrom_int(n)), D64_ONE)
    # ONE SITE ON EVERY COLUMN (lane w953 round 5, 2026-12-27; core/tails_d64.mojo's note at its imports; one body for all since audit
    # w953d): in an Apple kernel, where the Mojo compiler's Metal path inlines every call, the three alternatives each named the
    # incomplete beta, some 530,000 instructions a site. Its operands are chosen first, once a p-value: one incomplete beta, as before.
    var less = alt == D_TAIL_LESS
    var one_sided = less or alt == D_TAIL_GREATER
    var at = r if one_sided else dabs(r)
    var up = dmul(D64_HALF, dadd(D64_ONE, at))
    var down = dmul(D64_HALF, dsub(D64_ONE, at))
    var tail = d_betainc(ab, ab, up if less else down, down if less else up)
    return tail if one_sided else dmul(D64_TWO, tail)


def sm_fin_pearson_unit(t: Int, f: FP, q: IP):
    """q = [R, n, ALT, STAT, PV, NOUT]; t = test c. r widened exactly (SciPy rounds r to -1 or 1 for two
    observations), its p-value by `_pearson_p` (lane t2's incomplete beta), and n: float64 words."""
    var n = p(q, 1)
    var rw = raw(f, p(q, 0) + t)
    var r = D64_NAN if is_nan(rw) else dfrom_f32(ftz(rw))
    if n == 2 and not disnan(r):
        r = D64_ONE if dgt(r, D64_ZERO) else (dneg(D64_ONE) if dlt(r, D64_ZERO) else r)
    _put_d(f, p(q, 3) + 2 * t, r)
    _put_d(f, p(q, 4) + 2 * t, _pearson_p(r, n, p(q, 2)))
    _put_d(f, p(q, 5) + 2 * t, dfrom_int(n))


@always_inline
def _tanh(z: D64) -> D64:
    """tanh z = sign(z) (1 - e^{-2|z|}) / (1 + e^{-2|z|}): +-1 at an infinite z, no overflow."""
    if disnan(z):
        return D64_NAN
    var e = dexp(dneg(dmul(D64_TWO, dabs(z))))
    var th = ddiv(dsub(D64_ONE, e), dadd(D64_ONE, e))
    return dneg(th) if dlt(z, D64_ZERO) else th


def sm_fin_ci_unit(t: Int, f: FP, q: IP):
    """q = [S, NW, LEVEL, ALT, LO, HI]; t = element. SciPy's `_pearsonr_fisher_ci` of statistic S[t] and n NW[t]
    (float64 words, the caller's arrays): atanh(r) +- h / sqrt(n - 3), h the normal quantile of the level (two-sided:
    1/2 + level/2), back through tanh; (-1, 1) when n <= 3; 'less' (-1, upper], 'greater' [lower, 1)."""
    var r = _get_d(f, p(q, 0) + 2 * t)
    var nn = _get_d(f, p(q, 1) + 2 * t)
    var level = _get_d(f, p(q, 2))
    var alt = p(q, 3)
    var lo = dneg(D64_ONE)
    var hi = D64_ONE
    if dgt(nn, dfrom_int(3)):
        var zr = dmul(D64_HALF, dlog(ddiv(dadd(D64_ONE, r), dsub(D64_ONE, r))))
        var se = dsqrt(ddiv(D64_ONE, dsub(nn, dfrom_int(3))))
        if alt == D_TAIL_LESS:
            hi = _tanh(dadd(zr, dmul(sd_ndtri(level), se)))
        elif alt == D_TAIL_GREATER:
            lo = _tanh(dsub(zr, dmul(sd_ndtri(level), se)))
        else:
            var h = sd_ndtri(dadd(D64_HALF, dmul(D64_HALF, level)))
            lo = _tanh(dsub(zr, dmul(h, se)))
            hi = _tanh(dadd(zr, dmul(h, se)))
    _put_d(f, p(q, 4) + 2 * t, lo)
    _put_d(f, p(q, 5) + 2 * t, hi)


# ---------------------------------------------------------------- Spearman (spearmanr)


def sm_rank2_unit(t: Int, f: FP, q: IP):
    """q = [KEY, n, PAIRS, START, POLICY, OUT]; t = c*n + i. Twice the 0-based average rank of value i of line c, an
    exact int word: LESS + UPTO - 1 (THE RANKDATA's counts by `_rank_before` over THE RANK's sorted chunks PAIRS: the
    1-based average rank is (LESS + 1 + UPTO) / 2), so no float rounds a rank at any n; -1 for a NaN value, and with
    POLICY 0 ('propagate') for every value of a line holding a NaN (its count START[2 c + 1] below n)."""
    var n = p(q, 1)
    var c = t // n
    var i = t - c * n
    var kb = p(q, 0) + c * n
    var v = ld(f, kb + i)
    if is_nan(v) or (p(q, 4) == 0 and ldi(f, p(q, 3) + 2 * c + 1) < n):
        sti(f, p(q, 5) + t, -1)
        return
    var pb = p(q, 2) + 2 * c * n
    var w = UInt64(_rank_order(v, False)) << 32
    var less = _rank_before(f, kb, -1, 0, pb, n, UInt64(0), w)
    var upto = _rank_before(f, kb, -1, 0, pb, n, UInt64(0), w | UInt64(0xFFFFFFFF))
    sti(f, p(q, 5) + t, less + upto - 1)


def sm_spear_unit(t: Int, f: FP, q: IP):
    """q = [R, n, LINES, START, P, nb, np, CROSS]; t = b*np + k. CROSS 1: S_ab alone (of a line with itself its S_aa), for a call whose
    lines' own sums are pairs of their own, each formed once (`sm_fin_spear_unit` SELF). Pair k's lines LINES[2k], LINES[2k + 1] of the doubled ranks
    R (SM_RANK2): over rows [b XB, min(n, (b+1) XB)) with both ranks given, the exact sums of x_linear/spearman.mojo
    `sp_term` (m = the line's ranked count - 1, the doubled ranks' mean), each folded into two words by `sp_split_add`:
    S_ab, S_aa, S_bb as (hi, lo) int64 at P + 2 SM_SP_REC t. A product is at most m^2 < 2^62 (n < 2^31)."""
    var np = p(q, 6)
    var b = t // np
    var k = t - b * np
    var n = p(q, 1)
    var la = ldi(f, p(q, 2) + 2 * k)
    var lb = ldi(f, p(q, 2) + 2 * k + 1)
    var m = Int64(ldi(f, p(q, 3) + 2 * la + 1) - 1)
    var lo = b * XB
    var hi = min(n, lo + XB)
    var h0 = Int64(0)
    var l0 = Int64(0)
    var h1 = Int64(0)
    var l1 = Int64(0)
    var h2 = Int64(0)
    var l2 = Int64(0)
    var ra = p(q, 0) + la * n
    var rb = p(q, 0) + lb * n
    var cross = p(q, 7) != 0
    for i in range(lo, hi):
        var a2 = ldi(f, ra + i)
        var b2 = ldi(f, rb + i)
        if a2 < 0 or b2 < 0:
            continue
        sp_split_add(h0, l0, sp_term(Int64(a2), Int64(b2), m))
        if not cross:
            sp_split_add(h1, l1, sp_term(Int64(a2), Int64(a2), m))
            sp_split_add(h2, l2, sp_term(Int64(b2), Int64(b2), m))
    var at = p(q, 4) + 2 * SM_SP_REC * t
    st_put64(f, at, Int(h0))
    st_put64(f, at + 2, Int(l0))
    st_put64(f, at + 4, Int(h1))
    st_put64(f, at + 6, Int(l1))
    st_put64(f, at + 8, Int(h2))
    st_put64(f, at + 10, Int(l2))


def sm_spear_fin_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, np, OUT]; t = pair k. SM_SPEAR's block records of pair k summed word by word (exact: the high words
    and the low words apart), then the low words' carry (`sp_carry`): OUT + 2 SM_SP_REC k = hi, lo of S_ab, S_aa, S_bb."""
    var np = p(q, 2)
    var src = p(q, 0)
    var h0 = Int64(0)
    var l0 = Int64(0)
    var h1 = Int64(0)
    var l1 = Int64(0)
    var h2 = Int64(0)
    var l2 = Int64(0)
    for b in range(p(q, 1)):
        var at = src + 2 * SM_SP_REC * (b * np + t)
        h0 += Int64(st_get64(f, at))
        l0 += Int64(st_get64(f, at + 2))
        h1 += Int64(st_get64(f, at + 4))
        l1 += Int64(st_get64(f, at + 6))
        h2 += Int64(st_get64(f, at + 8))
        l2 += Int64(st_get64(f, at + 10))
    sp_carry(h0, l0)
    sp_carry(h1, l1)
    sp_carry(h2, l2)
    var dst = p(q, 3) + 2 * SM_SP_REC * t
    st_put64(f, dst, Int(h0))
    st_put64(f, dst + 2, Int(l0))
    st_put64(f, dst + 4, Int(h1))
    st_put64(f, dst + 6, Int(l1))
    st_put64(f, dst + 8, Int(h2))
    st_put64(f, dst + 10, Int(l2))


def sm_fin_spear_unit(t: Int, f: FP, q: IP):
    """q = [SUMS, LINES, START, n, FLAGS, RHO, PV, SHORT, SELF]; t = pair k; FLAGS bit 0 'omit', bits 1.. the alternative. SELF (-1: none):
    the sums of each line with itself, line v's record at SELF + 2 SM_SP_REC v, which stand for the pairs' own S_aa and S_bb.
    rho = S_ab / sqrt(S_aa S_bb) (clipped to [-1, 1]; NaN for a constant line) and Student's tail of
    t = rho sqrt(dof / ((rho + 1)(1 - rho))) (the ratio clipped at 0), dof = m - 2 (m the pair's ranked rows; n under
    'propagate'): float64 words. NaN for a pair holding a NaN under 'propagate' and, under 'omit', for a pair with no
    row left (SciPy's mstats answer); SHORT[k] = 1 for an 'omit' pair of one row (SciPy's refusal, raised by the
    entry before any answer)."""
    var n = p(q, 3)
    var omit = (p(q, 4) & 1) != 0
    var alt = p(q, 4) >> 1
    var la = ldi(f, p(q, 1) + 2 * t)
    var lb = ldi(f, p(q, 1) + 2 * t + 1)
    var ma = ldi(f, p(q, 2) + 2 * la + 1)
    var mb = ldi(f, p(q, 2) + 2 * lb + 1)
    var r = D64_NAN
    var pv = D64_NAN
    var short = omit and ma == 1
    var live = (omit and ma >= 2) or (not omit and ma >= n and mb >= n)
    if live:
        var at = p(q, 0) + 2 * SM_SP_REC * t
        var sab = _two_word(st_get64(f, at), st_get64(f, at + 2))
        var at_a = at + 4
        var at_b = at + 8
        if p(q, 8) != -1:
            at_a = p(q, 8) + 2 * SM_SP_REC * la
            at_b = p(q, 8) + 2 * SM_SP_REC * lb
        var saa = _two_word(st_get64(f, at_a), st_get64(f, at_a + 2))
        var sbb = _two_word(st_get64(f, at_b), st_get64(f, at_b + 2))
        if dgt(saa, D64_ZERO) and dgt(sbb, D64_ZERO):
            r = ddiv(sab, dsqrt(dmul(saa, sbb)))
            if dgt(r, D64_ONE):
                r = D64_ONE
            elif dlt(r, dneg(D64_ONE)):
                r = dneg(D64_ONE)
            var dof = dfrom_int((ma if omit else n) - 2)
            var ratio = ddiv(dof, dmul(dadd(r, D64_ONE), dsub(D64_ONE, r)))
            if dlt(ratio, D64_ZERO):
                ratio = D64_ZERO
            pv = d_student_p(dmul(r, dsqrt(ratio)), dof, alt)
    _put_d(f, p(q, 5) + 2 * t, r)
    _put_d(f, p(q, 6) + 2 * t, pv)
    st(f, p(q, 7) + t, Float32(1) if short else Float32(0))


def sm_spear_matrix_unit(t: Int, f: FP, q: IP):
    """q = [RHO, PV, R, START, k, n, omit, OS, OP, OC]; t = i*k + j. The (k, k) answer of k > 2 variables: cell (i, j)
    is pair (min, max)'s rho and p-value; the diagonal 1 and 0, except, under 'propagate', NaN for a variable holding a
    NaN or constant (numpy's corrcoef of a zero spread; constant: its first value's doubled rank R is m - 1, i.e. every
    value equals it). Float64 words; statistic and correlation are the same words."""
    var k = p(q, 4)
    var n = p(q, 5)
    var i = t // k
    var j = t - i * k
    var r = D64_ONE
    var pv = D64_ZERO
    if i == j:
        if p(q, 6) == 0:
            var m = ldi(f, p(q, 3) + 2 * i + 1)
            if m < n or ldi(f, p(q, 2) + i * n) == m - 1:
                r = D64_NAN
                pv = D64_NAN
    else:
        var lo = min(i, j)
        var hi = max(i, j)
        var idx = lo * k - lo * (lo + 1) // 2 + (hi - lo - 1)
        r = _get_d(f, p(q, 0) + 2 * idx)
        pv = _get_d(f, p(q, 1) + 2 * idx)
    _put_d(f, p(q, 7) + 2 * t, r)
    _put_d(f, p(q, 8) + 2 * t, pv)
    _put_d(f, p(q, 9) + 2 * t, r)


def sm_pairmask_unit(t: Int, f: FP, q: IP):
    """q = [L, n, PAIRS, M, np]; t = k*n + i. Pair k's two lines (PAIRS[2k], PAIRS[2k + 1] of the lines L) as lines 2k,
    2k + 1 of M, each NaN where either is NaN: spearmanr's nan_policy='omit' drops the rows of a PAIR (SciPy's mstats
    `_spearmanr_2cols`, called per pair)."""
    var n = p(q, 1)
    var k = t // n
    var i = t - k * n
    var xa = raw(f, p(q, 0) + ldi(f, p(q, 2) + 2 * k) * n + i)
    var xb = raw(f, p(q, 0) + ldi(f, p(q, 2) + 2 * k + 1) * n + i)
    var at = p(q, 3) + 2 * k * n + i
    if is_nan(xa) or is_nan(xb):
        f.unsafe_store(at, canonical_nan())
        f.unsafe_store(at + n, canonical_nan())
    else:
        f.unsafe_store(at, xa)
        f.unsafe_store(at + n, xb)


# ---------------------------------------------------------------- the third and fourth moments (describe)


def sm_m34_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, CS, P, nb]; t = b*d + c. Over rows [b XB, min(n, (b+1) XB)) ascending, the sums of e^3 and e^4,
    e = x - mean (CS's mean row, the blocked column statistics' own), the non-NaN values only, from zero: P rows of
    nb*d words. A column with no value writes zeros."""
    var d = p(q, 2)
    var nbd = p(q, 5) * d
    var c = t % d
    var b = t // d
    var s3 = Float32(0)
    var s4 = Float32(0)
    var cs = p(q, 3)
    if ld(f, cs + c) > Float32(0):
        var mean = ld(f, cs + SM_CS_MEAN * d + c)
        var lo = b * XB
        var hi = min(p(q, 1), lo + XB)
        var x = p(q, 0)
        for i in range(lo, hi):
            var v = raw(f, x + i * d + c)
            if is_nan(v):
                continue
            var e = sub(ftz(v), mean)
            var e2 = mul(e, e)
            s3 = acc_add(s3, mul(e2, e))
            s4 = acc_add(s4, mul(e2, e2))
    st(f, p(q, 4) + t, s3)
    st(f, p(q, 4) + nbd + t, s4)


def sm_m34_fin_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, d, M]; t = column: SM_M34's partials folded ascending from zero: M[c] the sum of e^3, M[d + c] of
    e^4."""
    var nb = p(q, 1)
    var d = p(q, 2)
    var nbd = nb * d
    var s3 = Float32(0)
    var s4 = Float32(0)
    for b in range(nb):
        s3 = add(s3, ld(f, p(q, 0) + b * d + t))
        s4 = add(s4, ld(f, p(q, 0) + nbd + b * d + t))
    st(f, p(q, 3) + t, s3)
    st(f, p(q, 3) + d + t, s4)


def sm_fin_describe_unit(t: Int, f: FP, q: IP):
    """q = [CS, MOM, d, n, FLAGS, DDOF, NOBS, MM, MEAN, VAR, SKEW, KURT]; t = column c; FLAGS bit 0 'omit', bit 1 bias.
    SciPy's describe ('propagate') and mstats' describe ('omit') over the column statistics and the moment sums, in
    float64 words: nobs (int64), the minimum and maximum (MM rows 0 and 1), the mean, the variance m2 n / (n - ddof)
    (DDOF a float64 word), skewness m3 / m2^1.5 and kurtosis m4 / m2^2 - 3, NaN where m2 <= (eps mean)^2,
    bias-corrected when bias is False and n > 2 (skewness), n > 3 (kurtosis)."""
    var d = p(q, 2)
    var n = p(q, 3)
    var omit = (p(q, 4) & 1) != 0
    var bias = (p(q, 4) & 2) != 0
    var cs = p(q, 0)
    var mom = p(q, 1)
    var cnt = Int(ld(f, cs + t))
    st_put64(f, p(q, 6) + 2 * t, cnt if omit else n)
    var mm = p(q, 7)
    if (not omit and cnt < n) or cnt == 0:
        _put_d(f, mm + 2 * t, D64_NAN)
        _put_d(f, mm + 2 * (d + t), D64_NAN)
        _put_d(f, p(q, 8) + 2 * t, D64_NAN)
        _put_d(f, p(q, 9) + 2 * t, D64_NAN)
        _put_d(f, p(q, 10) + 2 * t, D64_NAN)
        _put_d(f, p(q, 11) + 2 * t, D64_NAN)
        return
    var nn = dfrom_int(cnt)
    var mean = dfrom_f32(ld(f, cs + SM_CS_MEAN * d + t))
    var m2 = dfrom_f32(ld(f, cs + SM_CS_VAR * d + t))
    _put_d(f, mm + 2 * t, dfrom_f32(ld(f, cs + SM_CS_MIN * d + t)))
    _put_d(f, mm + 2 * (d + t), dfrom_f32(ld(f, cs + SM_CS_MAX * d + t)))
    _put_d(f, p(q, 8) + 2 * t, mean)
    _put_d(f, p(q, 9) + 2 * t, dmul(m2, ddiv(nn, dsub(nn, _get_d(f, p(q, 5))))))
    var m3 = ddiv(dfrom_f32(ld(f, mom + t)), nn)
    var m4 = ddiv(dfrom_f32(ld(f, mom + d + t)), nn)
    var em = dmul(_EPS32_D, mean)
    var zero = dle(m2, dmul(em, em))
    var m2_15 = dmul(m2, dsqrt(m2))
    var m2_2 = dmul(m2, m2)
    var skew = D64_NAN if zero else ddiv(m3, m2_15)
    var kurt = D64_NAN if zero else ddiv(m4, m2_2)
    if zero and (p(q, 4) & 4) != 0:  # (bit 2: scipy.stats.mstats, where values that are all equal have both moments 0)
        skew = D64_ZERO
        kurt = D64_ZERO
    if not bias and not zero and cnt > 2:
        var a = ddiv(dsqrt(dmul(dsub(nn, D64_ONE), nn)), dsub(nn, D64_TWO))
        skew = ddiv(dmul(a, m3), m2_15)
    if not bias and not zero and cnt > 3:
        var lead = ddiv(ddiv(D64_ONE, dsub(nn, D64_TWO)), dsub(nn, dfrom_int(3)))
        var n1 = dsub(nn, D64_ONE)
        var body = dsub(ddiv(dmul(dsub(dmul(nn, nn), D64_ONE), m4), m2_2), dmul(dfrom_int(3), dmul(n1, n1)))
        kurt = dadd(dmul(lead, body), dfrom_int(3))
    _put_d(f, p(q, 10) + 2 * t, skew)
    _put_d(f, p(q, 11) + 2 * t, dsub(kurt, dfrom_int(3)))


def sm_fin_sem_unit(t: Int, f: FP, q: IP):
    """q = [CS, d, n, omit, DDOF, OUT]; t = column c. scipy.stats.sem: the standard deviation with ddof (the population
    variance times n / (n - ddof), DDOF a float64 word) over sqrt(n), a float64 word; NaN for a column of at most one
    value (SciPy's too-small rule) or, with 'propagate', holding a NaN."""
    var d = p(q, 1)
    var cs = p(q, 0)
    var cnt = Int(ld(f, cs + t))
    var r = D64_NAN
    if not ((p(q, 3) == 0 and cnt < p(q, 2)) or cnt <= 1):
        var nn = dfrom_int(cnt)
        var v = dmul(dfrom_f32(ld(f, cs + SM_CS_VAR * d + t)), ddiv(nn, dsub(nn, _get_d(f, p(q, 4)))))
        r = ddiv(dsqrt(v), dsqrt(nn))
    _put_d(f, p(q, 5) + 2 * t, r)


# ---------------------------------------------------------------- zscore


def sm_zscale_unit(t: Int, f: FP, q: IP):
    """q = [CS, d, n, DDOF, omit, S, BAD]; t = column. The standard deviation with ddof (the float word DDOF),
    sqrt(var n / (n - ddof)) (SciPy's `_var` spelling: the population variance times n / (n - ddof)), into S[c]; BAD[c]
    = 1 (an int word: every z of the column is NaN) where the column holds a NaN and omit is 0, where n - ddof is not
    positive, or where the deviation is at most |eps mean| (SciPy's zscore `zero` test, eps of float32)."""
    var d = p(q, 1)
    var cs = p(q, 0)
    var cnt = Int(ld(f, cs + t))
    var nf = Float32(cnt)
    var room = sub(nf, ld(f, p(q, 3)))
    var bad = (p(q, 4) == 0 and cnt < p(q, 2)) or not (room > Float32(0))
    var sd = Float32(1)
    if not bad:
        var v = ld(f, cs + SM_CS_VAR * d + t)
        sd = sqrtf(mul(v, div(nf, room)))
        if not (sd > abs(mul(F32_EPS, ld(f, cs + SM_CS_MEAN * d + t)))):
            bad = True
    st(f, p(q, 5) + t, sd)
    sti(f, p(q, 6) + t, 1 if bad else 0)


def sm_zscore_unit(t: Int, f: FP, q: IP):
    """q = [X, count, d, C, S, OUT, BAD]; t = element (row-major, feature t % d). StandardScaler.transform's one affine
    body (x_prep/prims.mojo `_affine_body`: (x - C[c]) / S[c], a NaN input copied bit for bit), or the one quiet NaN
    word for a BAD column."""
    if ldi(f, p(q, 6) + t % p(q, 2)) != 0:
        f.unsafe_store(p(q, 5) + t, canonical_nan())
        return
    _affine_body[False](t, f, q)


# ---------------------------------------------------------------- f_oneway


@always_inline
def _anova[WELCH: Bool](t: Int, f: FP, q: IP):
    """q = [CS, k, d, TAB, ROOM, OMIT, RES]; t = feature c. ROOM: k d words, the samples' weights (Welch's alone, each formed once).
    CS: the k samples' column statistics, SM_CS_ROWS rows of d
    words each, sample j at CS + j SM_CS_ROWS d; TAB (int words, 3 per sample): its sum-of-squares partials' offset
    (x_prep/blocked.mojo colb_ss: nb rows of d), its nb, its rows. The one-way ANOVA F (WELCH False: f_classif's
    `anova_between` / `anova_f`, the within sum the samples' squared deviations about their own means folded blocks
    ascending, samples ascending) or Welch's (WELCH True, SciPy's formula, groups ascending: a compile-time choice of
    formula, the op word), then SciPy's exact rules: +inf where every sample is constant, NaN where every value is the
    same. RES rows of d: F, dfn, dfd. NaN for a feature holding a NaN (omit 0), a sample with no value, or every sample
    of one value (SciPy's too-small rules)."""
    var k = p(q, 1)
    var d = p(q, 2)
    var cs = p(q, 0)
    var tab = p(q, 3)
    var omit = p(q, 5) != 0
    var res = p(q, 6)
    var stride = SM_CS_ROWS * d
    var total = 0
    var nan_feature = False
    var empty = False
    var all_one = True
    var all_const = True
    var all_same = True
    var seen = False
    var first = Float32(0)
    for j in range(k):  # small-loop(the samples)
        var base = cs + j * stride
        var cnt = Int(ld(f, base + t))
        if not omit and cnt < ldi(f, tab + 3 * j + 2):
            nan_feature = True
        if cnt == 0:
            empty = True
            continue
        if cnt != 1:
            all_one = False
        total += cnt
        var lo = ld(f, base + SM_CS_MIN * d + t)
        var hi = ld(f, base + SM_CS_MAX * d + t)
        if lo != hi:
            all_const = False
            all_same = False
        elif not seen:
            first = lo
            seen = True
        elif lo != first:
            all_same = False
    var fv = canonical_nan()
    var dfn = Float32(k - 1)
    var dfd = canonical_nan()
    if not nan_feature and not empty and not all_one:
        comptime if not WELCH:
            var ssb = anova_between(f, cs + t, stride, cs + SM_CS_MEAN * d + t, stride, k, total)
            var ssw = Float32(0)
            for j in range(k):  # small-loop(the samples)
                var part = ldi(f, tab + 3 * j)
                var ss = Float32(0)
                for b in range(ldi(f, tab + 3 * j + 1)):  # small-loop(the sample's row blocks)
                    ss = add(ss, ld(f, part + b * d + t))
                ssw = add(ssw, ss)
            fv = anova_f(ssb, ssw, k, total)
            dfd = Float32(total - k)
        else:
            # Welch: w_j = n_j / s_j^2 (s_j^2 the variance with ddof 1), the weighted grand mean, then the adjusted F and
            # denominator degrees of freedom (SciPy's f_oneway, equal_var=False, its reference [4] p. 334 eqs. 28-30)
            var sw = Float32(0)
            var swy = Float32(0)
            for j in range(k):  # small-loop(the samples)
                var base = cs + j * stride
                var nj = ld(f, base + t)
                var part = ldi(f, tab + 3 * j)
                var ss = Float32(0)
                for b in range(ldi(f, tab + 3 * j + 1)):  # small-loop(the sample's row blocks)
                    ss = add(ss, ld(f, part + b * d + t))
                var w = div(nj, div(ss, sub(nj, Float32(1))))
                f.unsafe_store(p(q, 4) + j * d + t, w)
                sw = add(sw, w)
                swy = add(swy, mul(w, ld(f, base + SM_CS_MEAN * d + t)))
            var yhat = div(swy, sw)
            var num = Float32(0)
            var tmp = Float32(0)
            for j in range(k):  # small-loop(the samples)
                var base = cs + j * stride
                var nj = ld(f, base + t)
                var w = raw(f, p(q, 4) + j * d + t)
                var e = sub(ld(f, base + SM_CS_MEAN * d + t), yhat)
                num = add(num, mul(w, mul(e, e)))
                var u = sub(Float32(1), div(w, sw))
                tmp = add(tmp, mul(div(Float32(1), sub(nj, Float32(1))), mul(u, u)))
            var kf = Float32(k)
            var k2m1 = sub(mul(kf, kf), Float32(1))
            num = div(num, sub(kf, Float32(1)))
            var den = add(Float32(1), mul(div(mul(Float32(2), sub(kf, Float32(2))), k2m1), tmp))
            fv = div(num, den)
            dfd = div(k2m1, mul(Float32(3), tmp))
        if all_const:
            fv = pos_inf()
        if all_same:
            fv = canonical_nan()
    _put(f, res + t, fv)
    _put(f, res + d + t, dfn)
    _put(f, res + 2 * d + t, dfd)


def sm_anova_unit(t: Int, f: FP, q: IP):
    """The classic one-way ANOVA (`_anova[False]`)."""
    _anova[False](t, f, q)


def sm_anova_welch_unit(t: Int, f: FP, q: IP):
    """Welch's ANOVA (`_anova[True]`)."""
    _anova[True](t, f, q)


def sm_fin_f_unit(t: Int, f: FP, q: IP):
    """q = [RES, d, STAT, PV]; t = feature c. F widened exactly and its F tail (lane t2's `d_fdtrc` with the dfn, dfd
    rows), float64 words."""
    var d = p(q, 1)
    var fw = raw(f, p(q, 0) + t)
    var fv = D64_NAN if is_nan(fw) else dfrom_f32(ftz(fw))
    var dfn = dfrom_f32(ld(f, p(q, 0) + d + t))
    var dfd = dfrom_f32(ld(f, p(q, 0) + 2 * d + t))
    _put_d(f, p(q, 2) + 2 * t, fv)
    _put_d(f, p(q, 3) + 2 * t, D64_NAN if disnan(fv) else d_fdtrc(dfn, dfd, fv))


# ---------------------------------------------------------------- chi2_contingency


def sm_ct_margin_unit(t: Int, f: FP, q: IP):
    """q = [O, r, DESC, MARG, NEG]; t = the (axis k, index i) units, axis 0's first. DESC (int words): the r extents,
    then the r margins' offsets into MARG. MARG[off_k + i] = the sum of the table's cells whose index on axis k is i, C
    order ascending (SciPy's `margins`); NEG[i] (axis 0 only, a float 0 / 1 the entry folds) = 1 when one of those
    cells is negative."""
    var r = p(q, 1)
    var desc = p(q, 2)
    var k = 0
    var i = t
    for a in range(r):  # small-loop(the table's axes: at most 8)
        var e = ldi(f, desc + a)
        if i < e:
            k = a
            break
        i -= e
    var outer = 1
    var inner = 1
    for a in range(r):  # small-loop(the table's axes)
        if a < k:
            outer *= ldi(f, desc + a)
        elif a > k:
            inner *= ldi(f, desc + a)
    var dk = ldi(f, desc + k)
    var s = Float32(0)
    var neg = False
    var o0 = p(q, 0)
    for o in range(outer):
        for ii in range(inner):
            var v = raw(f, o0 + (o * dk + i) * inner + ii)
            if v < Float32(0):
                neg = True
            s = add(s, ftz(v))
    _put(f, p(q, 3) + ldi(f, desc + r + k) + i, s)
    if k == 0:
        st(f, p(q, 4) + i, Float32(1) if neg else Float32(0))


@always_inline
def _xlogy(x: Float32, y: Float32) -> Float32:
    """scipy.special.xlogy: 0 where x is 0, else x log y."""
    if x == Float32(0):
        return Float32(0)
    return mul(x, logf(y))


@always_inline
def _ct_cell[MODE: Int](t: Int, f: FP, q: IP):
    """q = [O, r, DESC, MARG, TOT, E, TERM, YATES, LAM]; t = cell (C order). The expected count, the product of the
    cell's margins in axis order over the total to the power r - 1 (SciPy's `expected_freq`), into E; Yates' correction
    of the observed count when YATES != 0 (SciPy: |shift| <= 0.5, never past the expected); the power-divergence term
    of the family MODE (SM_CT_PEARSON: x_prep/stats.mojo `chi2_cell`; SM_CT_LOG: 2 xlogy(o, o / e); SM_CT_MODLOG:
    2 xlogy(e, e / o); SM_CT_POW: o ((o / e)^lambda - 1) / (lambda (lambda + 1) / 2), lambda the float word LAM) into
    TERM."""
    var r = p(q, 1)
    var desc = p(q, 2)
    var marg = p(q, 3)
    var prod = Float32(1)
    for k in range(r):  # small-loop(the table's axes: at most 8)
        var stride = 1
        for a in range(k + 1, r):  # small-loop(the axes after k)
            stride *= ldi(f, desc + a)
        var ik = (t // stride) % ldi(f, desc + k)
        var m = ld(f, marg + ldi(f, desc + r + k) + ik)
        prod = m if k == 0 else mul(prod, m)
    var tot = ld(f, p(q, 4))
    var pw = Float32(1)
    for k in range(1, r):  # small-loop(the axes after the first)
        pw = tot if k == 1 else mul(pw, tot)
    var e = div(prod, pw)
    var o = ld(f, p(q, 0) + t)
    if p(q, 7) != 0:
        var diff = sub(e, o)
        var mag = abs(diff)
        if mag > Float32(0.5):
            mag = Float32(0.5)
        if diff > Float32(0):
            o = add(o, mag)
        elif diff < Float32(0):
            o = sub(o, mag)
    var term = Float32(0)
    comptime if MODE == SM_CT_PEARSON:
        term = chi2_cell(o, e)
    elif MODE == SM_CT_LOG:
        term = mul(Float32(2), _xlogy(o, div(o, e)))
    elif MODE == SM_CT_MODLOG:
        term = mul(Float32(2), _xlogy(e, div(e, o)))
    else:
        var lam = ld(f, p(q, 8))
        # (o / e)^lambda: 0 for an empty cell with lambda > 0, +inf with lambda < 0 (numpy's 0.0 ** lambda)
        var ratio = Float32(0) if lam > Float32(0) else pos_inf()
        if o != Float32(0):
            ratio = expf(mul(lam, logf(div(o, e))))
        term = div(mul(o, sub(ratio, Float32(1))), mul(mul(Float32(0.5), lam), add(lam, Float32(1))))
    _put(f, p(q, 5) + t, e)
    _put(f, p(q, 6) + t, term)


def sm_fin_chi2_unit(t: Int, f: FP, q: IP):
    """q = [STATW, dof, STAT, PV]; t = 0. The statistic widened exactly and its chi-square tail (lane t2's `d_chdtrc`),
    float64 words; dof 0 answers 0 and 1 (SciPy's rule)."""
    var dof = p(q, 1)
    var s = D64_ZERO
    var pv = D64_ONE
    if dof != 0:
        var sw = raw(f, p(q, 0))
        s = D64_NAN if is_nan(sw) else dfrom_f32(ftz(sw))
        pv = d_chdtrc(dfrom_int(dof), s)
    _put_d(f, p(q, 2), s)
    _put_d(f, p(q, 3), pv)


def sm_widen_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DST]; t = element. A float32 word widened exactly to a float64 word (the one quiet NaN for a NaN)."""
    var v = raw(f, p(q, 0) + t)
    _put_d(f, p(q, 1) + 2 * t, D64_NAN if is_nan(v) else dfrom_f32(ftz(v)))


def sm_fsum_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, DST, W]; t = chunk. DST[t] = the sum of SRC[t W .. min(n, t W + W)) ascending from zero: one level of
    a fixed sum tree (the entry stages levels until one word is left, a shape-only tree)."""
    var w = p(q, 3)
    var lo = t * w
    var hi = min(p(q, 1), lo + w)
    var s = Float32(0)
    for i in range(lo, hi):
        s = add(s, ld(f, p(q, 0) + i))
    st(f, p(q, 2) + t, s)


def sm_flag_unit(t: Int, f: FP, q: IP):
    """q = [SRC, stride, NEED, OUT, MODE]; t = feature c. OUT[c] = 1 or 0 (float words the entry sums by SM_FSUM, so a
    refusal reads one word): MODE SM_FLAG_FLOAT_BELOW the float count at SRC + stride c below NEED, SM_FLAG_INT_BELOW
    the int count there below NEED, SM_FLAG_ZERO the float word there equal to zero."""
    var at = p(q, 0) + p(q, 1) * t
    var mode = p(q, 4)
    var hit = False
    if mode == SM_FLAG_FLOAT_BELOW:
        hit = Int(ld(f, at)) < p(q, 2)
    elif mode == SM_FLAG_INT_BELOW:
        hit = ldi(f, at) < p(q, 2)
    else:
        hit = ld(f, at) == Float32(0)
    st(f, p(q, 3) + t, Float32(1) if hit else Float32(0))


def sm_i64_fold_unit(t: Int, f: FP, q: IP):
    """q = [SRC, cnt, DST, W, ng, R]; t = c*ng + g. DST record c*ng + g = the sum, word by word, of SRC records
    c*cnt + [g W, min(cnt, g W + W)), R int64 words a record: exact, so any tree gives the same words."""
    var cnt = p(q, 1)
    var w = p(q, 3)
    var ng = p(q, 4)
    var nr = p(q, 5)
    var c = t // ng
    var g = t - c * ng
    var lo = g * w
    var hi = min(cnt, lo + w)
    var src = p(q, 0) + 2 * nr * c * cnt
    var dst = p(q, 2) + 2 * nr * t
    for k in range(nr):  # small-loop(the record's words)
        var s = 0
        for r in range(lo, hi):
            s += st_get64(f, src + 2 * nr * r + 2 * k)
        st_put64(f, dst + 2 * k, s)


# ---------------------------------------------------------------- iqr


def sm_iqr_unit(t: Int, f: FP, q: IP):
    """q = [Q, B, SC, OUT]; t = line b. Q: SP_ORDER_QUANTILE's answers (quantile j of line b at Q + j B + b) of the
    lower and upper percentile; OUT[b] = (upper - lower) / scale (SciPy's iqr: the difference, then the division by
    the scale word SC, in the data's float32); NaN stays the one quiet NaN word."""
    var nb = p(q, 1)
    var lo = raw(f, p(q, 0) + t)
    var hi = raw(f, p(q, 0) + nb + t)
    if is_nan(lo) or is_nan(hi):
        f.unsafe_store(p(q, 3) + t, canonical_nan())
        return
    _put(f, p(q, 3) + t, div(sub(ftz(hi), ftz(lo)), ld(f, p(q, 2))))


# ---------------------------------------------------------------- kendalltau (module note: KENDALL'S TAU IN O(n log n))


def sm_kt_mask_unit(t: Int, f: FP, q: IP):
    """q = [X, Y, MX, MY]; t = element of the lines. x and y copied raw, both the one quiet NaN where either is NaN."""
    var x = raw(f, p(q, 0) + t)
    var y = raw(f, p(q, 1) + t)
    if is_nan(x) or is_nan(y):
        f.unsafe_store(p(q, 2) + t, canonical_nan())
        f.unsafe_store(p(q, 3) + t, canonical_nan())
    else:
        f.unsafe_store(p(q, 2) + t, x)
        f.unsafe_store(p(q, 3) + t, y)


def sm_kt_keys_unit(t: Int, f: FP, q: IP):
    """q = [MX, MY, n, PX, PY, SEQ, nch, KREC]; t = c*nch + k. For each value i of line c in [k KT_C, (k+1) KT_C) with
    x and y given: its counts in x's and y's sorted chunks (PX, PY: THE RANK) by `_rank_before` (less, up to, own:
    exact), the pair (less x, less y) at SEQ + 2 (c n + own y) (the y-sorted order: ties by index), and, when i heads
    its x (or y) tie group (own == less), the group's terms with g = up to - less: g(g-1)/2, g(g-1)(g-2), g(g-1)(2g+5)
    (two words each) and one distinct value. The chunk's sums: the int64 record KREC + 2 SM_KT_KREC t."""
    var n = p(q, 2)
    var nch = p(q, 6)
    var c = t // nch
    var k = t - c * nch
    var kx = p(q, 0) + c * n
    var ky = p(q, 1) + c * n
    var px = p(q, 3) + 2 * c * n
    var py = p(q, 4) + 2 * c * n
    var seq = p(q, 5) + 2 * c * n
    var xt = 0
    var yt = 0
    var x0h = 0
    var x0l = 0
    var x1h = 0
    var x1l = 0
    var y0h = 0
    var y0l = 0
    var y1h = 0
    var y1l = 0
    var xd = 0
    var yd = 0
    for i in range(k * KT_C, min(n, k * KT_C + KT_C)):
        var vx = ld(f, kx + i)
        var vy = ld(f, ky + i)
        if is_nan(vx) or is_nan(vy):
            continue
        var wx = UInt64(_rank_order(vx, False)) << 32
        var wy = UInt64(_rank_order(vy, False)) << 32
        var lx = _rank_before(f, kx, -1, 0, px, n, UInt64(0), wx)
        var ux = _rank_before(f, kx, -1, 0, px, n, UInt64(0), wx | UInt64(0xFFFFFFFF))
        var ox = _rank_before(f, kx, -1, 0, px, n, UInt64(0), wx | UInt64(UInt32(i)))
        var ly = _rank_before(f, ky, -1, 0, py, n, UInt64(0), wy)
        var uy = _rank_before(f, ky, -1, 0, py, n, UInt64(0), wy | UInt64(0xFFFFFFFF))
        var oy = _rank_before(f, ky, -1, 0, py, n, UInt64(0), wy | UInt64(UInt32(i)))
        sti(f, seq + 2 * oy, lx)
        sti(f, seq + 2 * oy + 1, ly)
        if ox == lx:
            xd += 1
            var g = ux - lx
            if g > 1:
                xt += g * (g - 1) // 2
                _mul2_add(g * (g - 1), g - 2, x0h, x0l)
                _mul2_add(g * (g - 1), 2 * g + 5, x1h, x1l)
        if oy == ly:
            yd += 1
            var g = uy - ly
            if g > 1:
                yt += g * (g - 1) // 2
                _mul2_add(g * (g - 1), g - 2, y0h, y0l)
                _mul2_add(g * (g - 1), 2 * g + 5, y1h, y1l)
    _carry(x0h, x0l)
    _carry(x1h, x1l)
    _carry(y0h, y0l)
    _carry(y1h, y1l)
    var rec = p(q, 7) + 2 * SM_KT_KREC * t
    st_put64(f, rec, xt)
    st_put64(f, rec + 2, yt)
    st_put64(f, rec + 4, x0h)
    st_put64(f, rec + 6, x0l)
    st_put64(f, rec + 8, x1h)
    st_put64(f, rec + 10, x1l)
    st_put64(f, rec + 12, y0h)
    st_put64(f, rec + 14, y0l)
    st_put64(f, rec + 16, y1h)
    st_put64(f, rec + 18, y1l)
    st_put64(f, rec + 20, xd)
    st_put64(f, rec + 22, yd)


@always_inline
def _kt_base[W: Int, COUNT: Bool](t: Int, f: FP, q: IP):
    """q = [SRC, DST, n, START, nch, CNT]; t = c*nch + k. Block [k KT_C, min(m, (k+1) KT_C)) of line c (m = the line's
    valid count, START[2 c + 1]; W int words an item, the key its first) copied from SRC to DST and insertion-sorted
    there by key, stably (an item moves left only past strictly greater keys). COUNT: CNT[t] (int64) = the moves, the
    block's inversions (pairs out of order, strictly)."""
    var n = p(q, 2)
    var nch = p(q, 4)
    var c = t // nch
    var k = t - c * nch
    var m = ldi(f, p(q, 3) + 2 * c + 1)
    var o = k * KT_C
    var end = min(m, o + KT_C)
    var src = p(q, 0) + W * c * n
    var dst = p(q, 1) + W * c * n
    var cnt = 0
    for j in range(o, end):
        comptime for u in range(W):
            f.unsafe_store(dst + W * j + u, raw(f, src + W * j + u))
    for j in range(o + 1, end):
        var key = ldi(f, dst + W * j)
        var save = SIMD[DType.float32, W](0)
        comptime for u in range(W):
            save[u] = raw(f, dst + W * j + u)
        var i = j
        while i > o and ldi(f, dst + W * (i - 1)) > key:
            comptime for u in range(W):
                f.unsafe_store(dst + W * i + u, raw(f, dst + W * (i - 1) + u))
            i -= 1
        cnt += j - i
        comptime for u in range(W):
            f.unsafe_store(dst + W * i + u, save[u])
    comptime if COUNT:
        st_put64(f, p(q, 5) + 2 * t, cnt)


@always_inline
def _kt_merge[W: Int, COUNT: Bool](t: Int, f: FP, q: IP):
    """q = [SRC, DST, n, w, START, nch, CNT]; t = c*nch + k. One level of the merge sort of line c's first m items (runs
    of w sorted items in SRC, pairs of runs merged into DST): output chunk [k KT_C, min(m, (k+1) KT_C)) (inside one pair
    of runs: KT_C divides 2w). Its split, a left items and r - a right items before it, by a binary search on the
    merge path (ties take the left item first: the merge is stable); then its items in order. COUNT: each right item
    emitted adds the left items still waiting (every one strictly greater) to CNT[t] (int64): the discordant pairs."""
    var n = p(q, 2)
    var w = p(q, 3)
    var nch = p(q, 5)
    var c = t // nch
    var k = t - c * nch
    var m = ldi(f, p(q, 4) + 2 * c + 1)
    var o = k * KT_C
    var cnt = 0
    if o < m:
        var s = (o // (2 * w)) * (2 * w)
        var lend = min(s + w, m)
        var rend = min(s + 2 * w, m)
        var wl = lend - s
        var wr = rend - lend
        var src = p(q, 0) + W * c * n
        var dst = p(q, 1) + W * c * n
        var r = o - s
        var lo = max(0, r - wr)
        var hi = min(r, wl)
        while lo < hi:
            var mid = (lo + hi) // 2
            # left item mid goes before right item r - 1 - mid (ties: left first): more than mid left items lead
            if ldi(f, src + W * (s + mid)) <= ldi(f, src + W * (lend + r - 1 - mid)):
                lo = mid + 1
            else:
                hi = mid
        var a = lo
        var b = r - lo
        for j in range(o, min(m, o + KT_C)):
            var left = a < wl and (b >= wr or ldi(f, src + W * (s + a)) <= ldi(f, src + W * (lend + b)))
            var at = src + W * (s + a) if left else src + W * (lend + b)
            comptime for u in range(W):
                f.unsafe_store(dst + W * j + u, raw(f, at + u))
            if left:
                a += 1
            else:
                comptime if COUNT:
                    cnt += wl - a
                b += 1
    comptime if COUNT:
        st_put64(f, p(q, 6) + 2 * t, st_get64(f, p(q, 6) + 2 * t) + cnt)


def sm_kt_base2_unit(t: Int, f: FP, q: IP):
    """Phase A's base blocks: the (x key, y key) pairs by x key (`_kt_base[2, False]`)."""
    _kt_base[2, False](t, f, q)


def sm_kt_merge2_unit(t: Int, f: FP, q: IP):
    """Phase A's merge levels (`_kt_merge[2, False]`)."""
    _kt_merge[2, False](t, f, q)


def sm_kt_base1_unit(t: Int, f: FP, q: IP):
    """Phase B's base blocks: the y keys, counting inversions (`_kt_base[1, True]`)."""
    _kt_base[1, True](t, f, q)


def sm_kt_merge1_unit(t: Int, f: FP, q: IP):
    """Phase B's merge levels, counting the discordant pairs (`_kt_merge[1, True]`)."""
    _kt_merge[1, True](t, f, q)


def sm_kt_joint_unit(t: Int, f: FP, q: IP):
    """q = [SEQ, n, START, nch, JREC, KY]; t = c*nch + k. Over positions [k KT_C, min(m, (k+1) KT_C)) of line c's pairs
    in SciPy's (x, y) order (phase A's result): the y key to KY (phase B's input), and, at the head of each run of equal
    pairs, its length g (the run's end by a binary search: equal pairs are contiguous) adding g(g-1)/2, the joint ties:
    JREC[t] (int64)."""
    var n = p(q, 1)
    var nch = p(q, 3)
    var c = t // nch
    var k = t - c * nch
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var seq = p(q, 0) + 2 * c * n
    var ky = p(q, 5) + c * n
    var nt = 0
    var o = k * KT_C
    for pos in range(o, min(m, o + KT_C)):
        var a = ldi(f, seq + 2 * pos)
        var b = ldi(f, seq + 2 * pos + 1)
        sti(f, ky + pos, b)
        if pos > 0 and ldi(f, seq + 2 * (pos - 1)) == a and ldi(f, seq + 2 * (pos - 1) + 1) == b:
            continue
        var lo = pos + 1
        var hi = m
        while lo < hi:
            var mid = (lo + hi) // 2
            if ldi(f, seq + 2 * mid) == a and ldi(f, seq + 2 * mid + 1) == b:
                lo = mid + 1
            else:
                hi = mid
        var g = lo - pos
        nt += g * (g - 1) // 2
    st_put64(f, p(q, 4) + 2 * t, nt)


@always_inline
def _kendall_p_exact(f: FP, ws: Int, n: Int, c_in: Int, alt: Int) -> D64:
    """SciPy's mstats `_kendall_p_exact(n, c, alternative)`: the exact p-value of c concordant pairs among n untied
    values (Kendall's recursion over the counts of inversions, the left tail, then the alternative's side), in float64
    words: the counts summed in numpy's order of its cumulative sums. The counts live in the test's workspace (ws:
    c + 1 float64 words, the entry sizes it)."""
    var tot = n * (n - 1) // 2
    var in_right = c_in >= tot - c_in
    var greater = alt == D_TAIL_GREATER
    var c = min(c_in, tot - c_in)
    var prob = D64_ONE
    var mass = D64_ONE
    if n == 1:
        prob = D64_ONE
        mass = D64_ONE
    elif n == 2:
        prob = D64_ONE
        mass = D64_HALF
    elif c == 0:
        prob = ddiv(D64_TWO, dfactorial(n)) if n < 171 else D64_ZERO
        mass = dmul(D64_HALF, prob)
    elif c == 1:
        prob = ddiv(D64_TWO, dfactorial(n - 1)) if n < 172 else D64_ZERO
        mass = ddiv(dfrom_int(n - 1), dfactorial(n))
    elif 4 * c == n * (n - 1) and alt != D_TAIL_LESS and alt != D_TAIL_GREATER:
        prob = D64_ONE
    else:
        _put_d(f, ws, D64_ONE)
        _put_d(f, ws + 2, D64_ONE)
        for i in range(2, c + 1):  # small-loop(the inversion counts: the workspace's words)
            _put_d(f, ws + 2 * i, D64_ZERO)
        var big = n >= 171
        for j in range(3, n + 1):  # small-loop(Kendall's recursion steps: n, a parameter)
            var acc = D64_ZERO
            var over = dfrom_int(j)
            for i in range(c + 1):  # small-loop(the inversion counts: the cumulative sum)
                acc = dadd(acc, _get_d(f, ws + 2 * i))
                _put_d(f, ws + 2 * i, ddiv(acc, over) if big else acc)
            if j <= c:
                var i = c
                while i >= j:  # small-loop(the counts past j, descending: the subtrahend unchanged)
                    _put_d(f, ws + 2 * i, dsub(_get_d(f, ws + 2 * i), _get_d(f, ws + 2 * (i - j))))
                    i -= 1
        var s = D64_ZERO
        for i in range(c + 1):  # small-loop(the inversion counts)
            s = dadd(s, _get_d(f, ws + 2 * i))
        if big:
            prob = s
            mass = dmul(D64_HALF, _get_d(f, ws + 2 * c))
        else:
            var fact = dfactorial(n)
            prob = ddiv(dmul(D64_TWO, s), fact)
            mass = ddiv(_get_d(f, ws + 2 * c), fact)
    if alt == D_TAIL_LESS or alt == D_TAIL_GREATER:
        if in_right == greater:
            prob = dmul(D64_HALF, prob)
        else:
            prob = dadd(dsub(D64_ONE, dmul(D64_HALF, prob)), mass)
    if dlt(prob, D64_ZERO):
        prob = D64_ZERO
    if dgt(prob, D64_ONE):
        prob = D64_ONE
    return prob


def sm_kt_fin_unit(t: Int, f: FP, q: IP):
    """`kt_finish` of scipy.stats.kendalltau."""
    kt_finish[False](t, f, q)


@always_inline
def kt_finish[MASKED: Bool](t: Int, f: FP, q: IP):
    """q = [K, J, D, STY, n, FLAGS, W, WLEN, TAU, PV, NANF, TIEF]; t = test c. SciPy's `_kendalltau` after its sorts
    from the folded records (K: SM_KT_KREC words; J: joint ties; D: discordant pairs; STY: y's valid count m):
    tau-b = (con - dis) / sqrt((tot - x ties)(tot - y ties)) or tau-c = 2 (con - dis) / (size^2 (mc - 1) / mc), and the
    p-value: the exact null (`_kendall_p_exact`, workspace W + 2 WLEN c) when FLAGS asks for it or, 'auto', without ties
    for at most 33 values or at most one pair from perfect order; else the normal approximation with SciPy's
    tie-corrected variance (lane t2's `d_normal_p`). Float64 words. NANF[c] = 1 for a test holding a NaN, TIEF[c] = 1
    for one with ties (the entry's 'raise' and method='exact' refusals read their sums).
    MASKED (audit w1241a: scipy.stats.mstats.kendalltau, x_prep/stats_masked.mojo MA_KENDALL): the pairs left out are the masked ones,
    with SM_KT_PLAIN tau is over all size (size - 1) / 2 pairs and the variance that of a sample without ties, and with EXTRA (-1:
    none; q's word 12) every masked pair stands at the mean rank in both samples: two binary64 sums, how many of the others lie on
    one side of it in both samples and how many on two. NANF[c] is 1 where the concordant pairs are then more than there are pairs.
    Every such choice is made at compile time: nothing of it is in `sm_kt_fin_unit`."""
    var n = p(q, 4)
    var flags = p(q, 5)
    var omit = (flags & SM_KT_OMIT) != 0
    var alt = flags >> 4
    var plain = False
    comptime if MASKED:
        alt = alt & 3
        plain = (flags & SM_KT_PLAIN) != 0
    var m = ldi(f, p(q, 3) + 2 * t + 1)
    var at = p(q, 0) + 2 * SM_KT_KREC * t
    var xt = st_get64(f, at)
    var yt = st_get64(f, at + 2)
    comptime if MASKED:
        st(f, p(q, 10) + t, Float32(0))
    else:
        st(f, p(q, 10) + t, Float32(1) if m < n else Float32(0))
    st(f, p(q, 11) + t, Float32(1) if (xt != 0 or yt != 0) else Float32(0))
    var size = m if omit else n
    var tot = size * (size - 1) // 2
    var tau = D64_NAN
    var pv = D64_NAN
    var level = xt == tot or yt == tot
    comptime if MASKED:
        level = level and not plain
    if not ((m < n and not omit) or size <= 1 or level):
        var nt = st_get64(f, p(q, 1) + 2 * t)
        var dis = st_get64(f, p(q, 2) + 2 * t)
        var cmd = tot - xt - yt + nt - 2 * dis
        comptime if MASKED:
            if p(q, 12) != -1:
                # each masked pair adds what lies on one side of the mean rank in both samples, less what lies on two
                var one = (n - m) * dto_int(_get_d(f, p(q, 12) + 4 * t))
                cmd += one - (n - m) * dto_int(_get_d(f, p(q, 12) + 4 * t + 2))
                # what is read below of `dis` without ties is the pairs less the concordant ones
                dis -= one
        if plain:
            tau = ddiv(dfrom_int(cmd), dfrom_int(tot))
        elif (flags & SM_KT_VARIANT_C) == 0:
            tau = dtau_b(cmd, tot - xt, tot - yt)
        else:
            var mc = min(st_get64(f, at + 20), st_get64(f, at + 22))
            var den = ddiv(dmul(dfrom_int(size * size), dfrom_int(mc - 1)), dfrom_int(mc))
            tau = ddiv(dmul(D64_TWO, dfrom_int(cmd)), den)
        var held = True
        comptime if MASKED:
            held = p(q, 12) == -1  # (with the masked pairs counted beside n, tau may pass 1, as SciPy's)
        if held and dgt(tau, D64_ONE):
            tau = D64_ONE
        if held and dlt(tau, dneg(D64_ONE)):
            tau = dneg(D64_ONE)
        var exact = (flags & SM_KT_EXACT) != 0
        if (flags & (SM_KT_EXACT | SM_KT_ASYMPTOTIC)) == 0:
            exact = xt == 0 and yt == 0 and (size <= 33 or min(dis, tot - dis) <= 1)
        var cc = min(tot - dis, dis)
        var beyond = False
        comptime if MASKED:
            beyond = exact and cc < 0  # (no order of `size` values has so many pairs)
            if beyond:
                st(f, p(q, 10) + t, Float32(1))
        if not beyond and exact and (cc <= 1 or cc + 1 <= p(q, 7)):
            pv = _kendall_p_exact(f, p(q, 6) + 2 * p(q, 7) * t, size, tot - dis, alt)
        elif not exact:
            var nn = dfrom_int(size)
            var mm = dmul(nn, dsub(nn, D64_ONE))
            var x0 = _two_word(st_get64(f, at + 4), st_get64(f, at + 6))
            var x1 = _two_word(st_get64(f, at + 8), st_get64(f, at + 10))
            var y0 = _two_word(st_get64(f, at + 12), st_get64(f, at + 14))
            var y1 = _two_word(st_get64(f, at + 16), st_get64(f, at + 18))
            var head = ddiv(dsub(dsub(dmul(mm, dadd(dmul(D64_TWO, nn), dfrom_int(5))), x1), y1), dfrom_int(18))
            var mid = ddiv(dmul(D64_TWO, dmul(dfrom_int(xt), dfrom_int(yt))), mm)
            var tail = ddiv(dmul(x0, y0), dmul(dmul(dfrom_int(9), mm), dsub(nn, D64_TWO)))
            comptime if MASKED:
                if plain:
                    head = ddiv(dmul(mm, dadd(dmul(D64_TWO, nn), dfrom_int(5))), dfrom_int(18))
                    mid = D64_ZERO
                if plain or size == 2:
                    tail = D64_ZERO
            pv = d_normal_p(ddiv(dfrom_int(cmd), dsqrt(dadd(dadd(head, mid), tail))), alt)
    _put_d(f, p(q, 8) + 2 * t, tau)
    _put_d(f, p(q, 9) + 2 * t, pv)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sm_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SM_PEARSON:
        sm_pearson_unit(t, f, q)
    comptime if OP == SM_PEARSON_FIN:
        sm_pearson_fin_unit(t, f, q)
    comptime if OP == SM_RANK2:
        sm_rank2_unit(t, f, q)
    comptime if OP == SM_SPEAR:
        sm_spear_unit(t, f, q)
    comptime if OP == SM_SPEAR_FIN:
        sm_spear_fin_unit(t, f, q)
    comptime if OP == SM_M34:
        sm_m34_unit(t, f, q)
    comptime if OP == SM_M34_FIN:
        sm_m34_fin_unit(t, f, q)
    comptime if OP == SM_ZSCALE:
        sm_zscale_unit(t, f, q)
    comptime if OP == SM_ZSCORE:
        sm_zscore_unit(t, f, q)
    comptime if OP == SM_ANOVA:
        sm_anova_unit(t, f, q)
    comptime if OP == SM_ANOVA_WELCH:
        sm_anova_welch_unit(t, f, q)
    comptime if OP == SM_CT_MARGIN:
        sm_ct_margin_unit(t, f, q)
    comptime if OP == SM_CT_PEARSON:
        _ct_cell[SM_CT_PEARSON](t, f, q)
    comptime if OP == SM_CT_LOG:
        _ct_cell[SM_CT_LOG](t, f, q)
    comptime if OP == SM_CT_MODLOG:
        _ct_cell[SM_CT_MODLOG](t, f, q)
    comptime if OP == SM_CT_POW:
        _ct_cell[SM_CT_POW](t, f, q)
    comptime if OP == SM_FSUM:
        sm_fsum_unit(t, f, q)
    comptime if OP == SM_I64_FOLD:
        sm_i64_fold_unit(t, f, q)
    comptime if OP == SM_IQR:
        sm_iqr_unit(t, f, q)
    comptime if OP == SM_PAIRMASK:
        sm_pairmask_unit(t, f, q)
    comptime if OP == SM_KT_MASK:
        sm_kt_mask_unit(t, f, q)
    comptime if OP == SM_KT_KEYS:
        sm_kt_keys_unit(t, f, q)
    comptime if OP == SM_KT_BASE2:
        sm_kt_base2_unit(t, f, q)
    comptime if OP == SM_KT_MERGE2:
        sm_kt_merge2_unit(t, f, q)
    comptime if OP == SM_KT_JOINT:
        sm_kt_joint_unit(t, f, q)
    comptime if OP == SM_KT_BASE1:
        sm_kt_base1_unit(t, f, q)
    comptime if OP == SM_KT_MERGE1:
        sm_kt_merge1_unit(t, f, q)
    comptime if OP == SM_KT_FIN:
        sm_kt_fin_unit(t, f, q)
    comptime if OP == SM_FIN_PEARSON:
        sm_fin_pearson_unit(t, f, q)
    comptime if OP == SM_FIN_SPEAR:
        sm_fin_spear_unit(t, f, q)
    comptime if OP == SM_SPEAR_MATRIX:
        sm_spear_matrix_unit(t, f, q)
    comptime if OP == SM_FIN_F:
        sm_fin_f_unit(t, f, q)
    comptime if OP == SM_FIN_CHI2:
        sm_fin_chi2_unit(t, f, q)
    comptime if OP == SM_FIN_DESCRIBE:
        sm_fin_describe_unit(t, f, q)
    comptime if OP == SM_FIN_SEM:
        sm_fin_sem_unit(t, f, q)
    comptime if OP == SM_WIDEN:
        sm_widen_unit(t, f, q)
    comptime if OP == SM_FIN_CI:
        sm_fin_ci_unit(t, f, q)
    comptime if OP == SM_FLAG:
        sm_flag_unit(t, f, q)
