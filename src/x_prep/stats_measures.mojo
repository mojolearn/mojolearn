# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE PUBLIC STATISTICS MEASURES (lane w530-t14, 2026-12-22; task T14 of the expose list): scipy.stats
`pearsonr`, `spearmanr`, `kendalltau`, `f_oneway`, `chi2_contingency`, `describe`, `sem`, `iqr` and `zscore`, in the
prep lane's program model (x_prep/common.mojo: one function per work item, run by the host over its cores and by one
device thread per item, every loop inside a unit ascending, so the host column and every GPU vendor hold the same
words by construction). The programs around them, and the float64 p-values and finishing on the host, are
x_prep/stats_measures_entry.mojo's.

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
  the ranks                        x_prep/sc_prep.mojo THE RANKDATA (`rankdata`'s), staged by the entry
  the standardization              x_prep/prims.mojo _affine_body (StandardScaler.transform's)
  the quantiles                    x_prep/order_quantile.mojo SP_ORDER_QUANTILE (numpy's quantile family, lane w530-t20),
                                   staged by the entry; SM_IQR only subtracts and scales its two answers
What is new here is only what no unit had: the gather of an operand into columns, the third and fourth central moment
sums (describe's skewness and kurtosis), the zscore scale, the k-sample ANOVA over k separate samples (and Welch's
form), the contingency table's margins and cells, the Kendall pair classes, a fixed-tree float sum and an exact int64
record fold.

KENDALL'S PAIR CLASSES. The survival family's concordance counts (survival/metrics.mojo `pair_counts`, PC_*) count
comparable pairs under censoring and fold ties into "tied risk" and "tied time" classes; tau-b needs the discordant
pairs and the x, y and joint tie pairs separately with the tie-group size sums (SciPy's `_kendalltau`), so the classes
are counted here, directly: one unit per (feature, value i) walks every other value j (O(n) per unit, exact integers,
no sort, no order), the first value of each tie group adding its group's size terms.

THE LAYOUT. An operand of any rank reduced along one axis is the view (outer, n, inner): feature c = (o, ii) holds its
n samples at o n inner + i inner + ii. SM_GATHER copies such a view into the column matrix Z (n rows of `ld` words,
feature c at column coff + c) when the reduced axis is not already the second-to-last one, and SM_SCATTER copies a
column result back; every column unit reads Z (row-major, a feature per column).

Every operand is flushed (`ld`), every product rounded (`mul`), no fused multiply-add, a NaN answer is the one quiet NaN
word. Integer words (the int tables the entry puts, the int64 records) are read with `ldi` / `st_get64`.
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, is_nan, canonical_nan
from x_prep.prims import add, acc_add, sub, mul, div, sqrtf, logf, expf, F32_EPS, _affine_body
from x_prep.blocked import XB
from x_prep.stats import anova_between, anova_f, pearson_take, pearson_r, chi2_cell, pos_inf
from x_linear.spearman import sp_term, sp_split_add, sp_carry
from checks.numerics import ftz

#: The op range of these units: right after the statistics tests' (x_prep/stats_tests.mojo ST_BASE 400 .. 430), the last
#: kinds of the stage table (x_prep/stats_tests.mojo's ST_N covers them: ST_BASE + ST_N = SM_BASE + SM_N = 452 < 512, so
#: the device's binary stage split keeps its nine compares).
comptime SM_BASE = 430
comptime SM_GATHER = SM_BASE + 0
comptime SM_SCATTER = SM_BASE + 1
comptime SM_PEARSON = SM_BASE + 2
comptime SM_PEARSON_FIN = SM_BASE + 3
comptime SM_SPEAR = SM_BASE + 4
comptime SM_SPEAR_FIN = SM_BASE + 5
comptime SM_M34 = SM_BASE + 6
comptime SM_M34_FIN = SM_BASE + 7
comptime SM_ZSCALE = SM_BASE + 8
comptime SM_ZSCORE = SM_BASE + 9
comptime SM_ANOVA = SM_BASE + 10
comptime SM_CT_MARGIN = SM_BASE + 11
#: the contingency cells, one kind per power-divergence family (a compile-time choice of formula: AGENTS.md part 6,
#: no run-time choice among float formulas inside a kernel)
comptime SM_CT_PEARSON = SM_BASE + 12
comptime SM_CT_LOG = SM_BASE + 13
comptime SM_CT_MODLOG = SM_BASE + 14
comptime SM_CT_POW = SM_BASE + 15
comptime SM_FSUM = SM_BASE + 16
comptime SM_KT_PAIR = SM_BASE + 17
comptime SM_I64_FOLD = SM_BASE + 18
comptime SM_IQR = SM_BASE + 19
comptime SM_PAIRMASK = SM_BASE + 20
#: Welch's ANOVA (f_oneway's equal_var=False), its own kind: a compile-time choice of formula
comptime SM_ANOVA_WELCH = SM_BASE + 21
comptime SM_N = 22

#: the column statistics' rows (x_prep/blocked.mojo colb_fold / colb_var: count, mean, population variance, minimum,
#: maximum, max |x|), `ld` words each
comptime SM_CS_COUNT = 0
comptime SM_CS_MEAN = 1
comptime SM_CS_VAR = 2
comptime SM_CS_MIN = 3
comptime SM_CS_MAX = 4
comptime SM_CS_ROWS = 6
#: int64 words of one Kendall record: valid, nan, discordant, x ties, y ties, joint ties, x0, x1, y0, y1 (the tie
#: groups' size sums, SciPy's count_rank_tie), x and y group heads (distinct values)
comptime SM_KT_REC = 12
#: int64 words of one Spearman partial record (S_ab, S_aa, S_bb) and of its folded two-word form (hi, lo each)
comptime SM_SP_REC = 3
comptime SM_SP_OUT = 6


@always_inline
def is_sm_op(op: Int) -> Bool:
    return op >= SM_BASE and op < SM_BASE + SM_N


# ---------------------------------------------------------------- shared words


@always_inline
def st_put64(f: FP, i: Int, v: Int):
    """A 64-bit integer (any sign) as two int words (low, high), through its unsigned bits (moved here from
    x_prep/stats_tests.mojo, which imports it back: one helper)."""
    var u = bitcast[DType.uint64](Int64(v))
    var w = f.bitcast[UInt32]()
    w.unsafe_store(i, (u & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
    w.unsafe_store(i + 1, (u >> UInt64(32)).cast[DType.uint32]())


@always_inline
def st_get64(f: FP, i: Int) -> Int:
    var w = f.bitcast[UInt32]()
    var u = (UInt64(w.unsafe_load(i + 1)) << UInt64(32)) | UInt64(w.unsafe_load(i))
    return Int(bitcast[DType.int64](u))


@always_inline
def _put(f: FP, i: Int, v: Float32):
    """A float answer: the one quiet NaN word for any NaN (a computed NaN's payload differs by vendor), else flushed."""
    if is_nan(v):
        f.unsafe_store(i, canonical_nan())
    else:
        st(f, i, v)


@always_inline
def _view_base(c: Int, n: Int, inner: Int) -> Int:
    """Feature c's first word in the (outer, n, inner) view."""
    var o = c // inner
    return o * n * inner + (c - o * inner)


# ---------------------------------------------------------------- the layout


def sm_gather_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, d, inner, DST, ld, coff, cstride]; t = i*d + c. DST[i*ld + coff + c*cstride] = SRC's sample i of
    feature c in the (outer, n, inner) view, the raw word (NaN payloads and signed zeros kept): the column matrix Z
    (ld its width, cstride 1) or the feature-major lines (ld 1, cstride n)."""
    var d = p(q, 2)
    var i = t // d
    var c = t - i * d
    var inner = p(q, 3)
    var src = p(q, 0) + _view_base(c, p(q, 1), inner) + i * inner
    f.unsafe_store(p(q, 4) + i * p(q, 5) + p(q, 6) + c * p(q, 7), raw(f, src))


def sm_scatter_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, d, inner, DST, ld, coff, cstride]; t = i*d + c: SM_GATHER's inverse, DST in the (outer, n, inner)
    view."""
    var d = p(q, 2)
    var i = t // d
    var c = t - i * d
    var inner = p(q, 3)
    var dst = p(q, 4) + _view_base(c, p(q, 1), inner) + i * inner
    f.unsafe_store(dst, raw(f, p(q, 0) + i * p(q, 5) + p(q, 6) + c * p(q, 7)))


def sm_pairmask_unit(t: Int, f: FP, q: IP):
    """q = [Z, n, ld, PAIRS, M, np]; t = i*np + k. Pair k's two columns (PAIRS[2k], PAIRS[2k + 1] of Z) side by side in
    M (2 np words a row), each NaN where either is NaN: spearmanr's nan_policy='omit' drops the rows of a PAIR
    (SciPy's mstats `_spearmanr_2cols`, called per pair)."""
    var np = p(q, 5)
    var i = t // np
    var k = t - i * np
    var row = p(q, 0) + i * p(q, 2)
    var xa = raw(f, row + ldi(f, p(q, 3) + 2 * k))
    var xb = raw(f, row + ldi(f, p(q, 3) + 2 * k + 1))
    var at = p(q, 4) + i * 2 * np + 2 * k
    if is_nan(xa) or is_nan(xb):
        f.unsafe_store(at, canonical_nan())
        f.unsafe_store(at + 1, canonical_nan())
    else:
        f.unsafe_store(at, xa)
        f.unsafe_store(at + 1, xb)


# ---------------------------------------------------------------- Pearson (pearsonr)


def sm_pearson_unit(t: Int, f: FP, q: IP):
    """q = [Z, n, ld, PAIRS, CS, P, nb, np]; t = b*np + k. Over rows [b XB, min(n, (b+1) XB)) ascending, the centred
    cross sums of pair k (Z's columns PAIRS[2k], PAIRS[2k + 1], about their means in the column statistics CS) by
    x_prep/stats.mojo `pearson_take`, from zero, rows with a NaN left out: P rows of nb*np words are S_xy, S_xx, S_yy."""
    var np = p(q, 7)
    var nbn = p(q, 6) * np
    var b = t // np
    var k = t - b * np
    var ldz = p(q, 2)
    var ca = ldi(f, p(q, 3) + 2 * k)
    var cb = ldi(f, p(q, 3) + 2 * k + 1)
    var cs = p(q, 4)
    var mx = ld(f, cs + SM_CS_MEAN * ldz + ca)
    var my = ld(f, cs + SM_CS_MEAN * ldz + cb)
    var lo = b * XB
    var hi = min(p(q, 1), lo + XB)
    var sxy = Float32(0)
    var sxx = Float32(0)
    var syy = Float32(0)
    var z = p(q, 0)
    for i in range(lo, hi):
        var x = raw(f, z + i * ldz + ca)
        var y = raw(f, z + i * ldz + cb)
        if is_nan(x) or is_nan(y):
            continue
        pearson_take(ftz(x), ftz(y), mx, my, sxy, sxx, syy)
    st(f, p(q, 5) + t, sxy)
    st(f, p(q, 5) + nbn + t, sxx)
    st(f, p(q, 5) + 2 * nbn + t, syy)


def sm_pearson_fin_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, np, CS, ld, n, PAIRS, R]; t = pair k. SM_PEARSON's partials folded ascending from zero, then r by
    `pearson_r`, held to [-1, 1] (SciPy's clip). NaN where a column holds a NaN (its count below n: SciPy's pearsonr
    propagates it) or is constant (its minimum equals its maximum: SciPy's ConstantInputWarning case), or a spread is
    not positive."""
    var nb = p(q, 1)
    var np = p(q, 2)
    var nbn = nb * np
    var src = p(q, 0)
    var sxy = Float32(0)
    var sxx = Float32(0)
    var syy = Float32(0)
    for b in range(nb):
        var at = src + b * np + t
        sxy = add(sxy, ld(f, at))
        sxx = add(sxx, ld(f, at + nbn))
        syy = add(syy, ld(f, at + 2 * nbn))
    var ldz = p(q, 4)
    var cs = p(q, 3)
    var n = Float32(p(q, 5))
    var ca = ldi(f, p(q, 6) + 2 * t)
    var cb = ldi(f, p(q, 6) + 2 * t + 1)
    var r = canonical_nan()
    var full = ld(f, cs + ca) >= n and ld(f, cs + cb) >= n
    var varies = (ld(f, cs + SM_CS_MIN * ldz + ca) != ld(f, cs + SM_CS_MAX * ldz + ca)
                  and ld(f, cs + SM_CS_MIN * ldz + cb) != ld(f, cs + SM_CS_MAX * ldz + cb))
    if full and varies and sxx > Float32(0) and syy > Float32(0):
        r = pearson_r(sxy, sxx, syy)
        if r > Float32(1):
            r = Float32(1)
        elif r < Float32(-1):
            r = Float32(-1)
    _put(f, p(q, 7) + t, r)


# ---------------------------------------------------------------- Spearman (spearmanr)


def sm_spear_unit(t: Int, f: FP, q: IP):
    """q = [R, n, ld, PAIRS, CS, P, nb, np]; t = b*np + k. R: the average ranks (1-based, float32: THE RANKDATA) of
    each column, NaN where left out. Over rows [b XB, min(n, (b+1) XB)) with both ranks given, the exact doubled-rank
    sums of pair k by x_linear/spearman.mojo `sp_term`, m = the column's ranked count - 1 (the doubled ranks' mean):
    S_ab, S_aa, S_bb as int64 at P + 2 SM_SP_REC t. Each product is below m^2 < 2^46 (m <= 2^23: the entry's bound),
    a block's sum below 2^57."""
    var np = p(q, 7)
    var b = t // np
    var k = t - b * np
    var ldz = p(q, 2)
    var ca = ldi(f, p(q, 3) + 2 * k)
    var cb = ldi(f, p(q, 3) + 2 * k + 1)
    var m = Int64(Int(ld(f, p(q, 4) + ca)) - 1)
    var lo = b * XB
    var hi = min(p(q, 1), lo + XB)
    var sab = Int64(0)
    var saa = Int64(0)
    var sbb = Int64(0)
    var r0 = p(q, 0)
    for i in range(lo, hi):
        var ra = raw(f, r0 + i * ldz + ca)
        var rb = raw(f, r0 + i * ldz + cb)
        if is_nan(ra) or is_nan(rb):
            continue
        # twice an average rank is an exact integer (first + last 1-based positions), less 2: the 0-based doubled rank
        var a2 = Int64(Int(mul(ra, Float32(2)))) - 2
        var b2 = Int64(Int(mul(rb, Float32(2)))) - 2
        sab += sp_term(a2, b2, m)
        saa += sp_term(a2, a2, m)
        sbb += sp_term(b2, b2, m)
    var at = p(q, 5) + 2 * SM_SP_REC * t
    st_put64(f, at, Int(sab))
    st_put64(f, at + 2, Int(saa))
    st_put64(f, at + 4, Int(sbb))


def sm_spear_fin_unit(t: Int, f: FP, q: IP):
    """q = [P, nb, np, OUT]; t = pair k. SM_SPEAR's block sums of pair k folded exactly into two words each
    (`sp_split_add`, `sp_carry`: hi 2^32 + lo, lo in [0, 2^32)): OUT + 2 SM_SP_OUT k = hi, lo of S_ab, S_aa, S_bb as
    int64 words."""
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
        sp_split_add(h0, l0, Int64(st_get64(f, at)))
        sp_split_add(h1, l1, Int64(st_get64(f, at + 2)))
        sp_split_add(h2, l2, Int64(st_get64(f, at + 4)))
    sp_carry(h0, l0)
    sp_carry(h1, l1)
    sp_carry(h2, l2)
    var out = p(q, 3) + 2 * SM_SP_OUT * t
    st_put64(f, out, Int(h0))
    st_put64(f, out + 2, Int(l0))
    st_put64(f, out + 4, Int(h1))
    st_put64(f, out + 6, Int(l1))
    st_put64(f, out + 8, Int(h2))
    st_put64(f, out + 10, Int(l2))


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
    """q = [CS, k, d, TAB, -, OMIT, RES]; t = feature c. CS: the k samples' column statistics, SM_CS_ROWS rows of d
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
                sw = add(sw, w)
                swy = add(swy, mul(w, ld(f, base + SM_CS_MEAN * d + t)))
            var yhat = div(swy, sw)
            var num = Float32(0)
            var tmp = Float32(0)
            for j in range(k):  # small-loop(the samples)
                var base = cs + j * stride
                var nj = ld(f, base + t)
                var part = ldi(f, tab + 3 * j)
                var ss = Float32(0)
                for b in range(ldi(f, tab + 3 * j + 1)):  # small-loop(the sample's row blocks)
                    ss = add(ss, ld(f, part + b * d + t))
                var w = div(nj, div(ss, sub(nj, Float32(1))))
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


# ---------------------------------------------------------------- kendalltau


def sm_kt_pair_unit(t: Int, f: FP, q: IP):
    """q = [X, Y, n, inner, REC]; t = c*n + i. Value i of feature c (the (outer, n, inner) view of x and y): against
    every other value j of the feature with neither x nor y NaN, the pairs (i, j > i) it starts: discordant (x and y
    ordered oppositely, strictly), tied in x, tied in y, tied in both; and, when i is the first value of its x (or y)
    tie group (no earlier j holds its value), the group's size terms g(g-1)(g-2) and g(g-1)(2g+5) and one distinct
    value. A value with a NaN in x or y counts nothing and marks the record's nan word. REC + 2 SM_KT_REC t: the int64
    record (module note)."""
    var n = p(q, 2)
    var c = t // n
    var i = t - c * n
    var inner = p(q, 3)
    var base = _view_base(c, n, inner)
    var xs = p(q, 0) + base
    var ys = p(q, 1) + base
    var rec = p(q, 4) + 2 * SM_KT_REC * t
    var xi = raw(f, xs + i * inner)
    var yi = raw(f, ys + i * inner)
    for w in range(SM_KT_REC):  # small-loop(the record's words)
        st_put64(f, rec + 2 * w, 0)
    if is_nan(xi) or is_nan(yi):
        st_put64(f, rec + 2, 1)
        return
    xi = ftz(xi)
    yi = ftz(yi)
    var dis = 0
    var xt = 0
    var yt = 0
    var nt = 0
    var xfirst = True
    var yfirst = True
    for j in range(n):
        if j == i:
            continue
        var xj = raw(f, xs + j * inner)
        var yj = raw(f, ys + j * inner)
        if is_nan(xj) or is_nan(yj):
            continue
        xj = ftz(xj)
        yj = ftz(yj)
        var ex = xj == xi
        var ey = yj == yi
        if j < i:
            if ex:
                xfirst = False
            if ey:
                yfirst = False
            continue
        if ex:
            xt += 1
        if ey:
            yt += 1
        if ex and ey:
            nt += 1
        if (xj > xi and yj < yi) or (xj < xi and yj > yi):
            dis += 1
    st_put64(f, rec, 1)
    st_put64(f, rec + 4, dis)
    st_put64(f, rec + 6, xt)
    st_put64(f, rec + 8, yt)
    st_put64(f, rec + 10, nt)
    if xfirst:
        var g = xt + 1
        st_put64(f, rec + 12, g * (g - 1) * (g - 2))
        st_put64(f, rec + 14, g * (g - 1) * (2 * g + 5))
        st_put64(f, rec + 20, 1)
    if yfirst:
        var g = yt + 1
        st_put64(f, rec + 16, g * (g - 1) * (g - 2))
        st_put64(f, rec + 18, g * (g - 1) * (2 * g + 5))
        st_put64(f, rec + 22, 1)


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


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sm_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SM_GATHER:
        sm_gather_unit(t, f, q)
    comptime if OP == SM_SCATTER:
        sm_scatter_unit(t, f, q)
    comptime if OP == SM_PEARSON:
        sm_pearson_unit(t, f, q)
    comptime if OP == SM_PEARSON_FIN:
        sm_pearson_fin_unit(t, f, q)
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
    comptime if OP == SM_KT_PAIR:
        sm_kt_pair_unit(t, f, q)
    comptime if OP == SM_I64_FOLD:
        sm_i64_fold_unit(t, f, q)
    comptime if OP == SM_IQR:
        sm_iqr_unit(t, f, q)
    comptime if OP == SM_PAIRMASK:
        sm_pairmask_unit(t, f, q)
    comptime if OP == SM_ANOVA_WELCH:
        sm_anova_welch_unit(t, f, q)
