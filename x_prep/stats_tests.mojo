# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The statistics functions' units (lane stats-kit-1, 2026-11-29): `mannwhitneyu`, `ranksums`, `wilcoxon`,
`ttest_ind`, `ttest_rel`, `ttest_1samp`, `false_discovery_control` and `multipletests`, in the prep lane's
program model (x_prep/common.mojo: one source, the device launches one thread per unit, the host column runs the
same function over its pool, every loop inside a unit ascending, so CPU == GPU bit for bit by construction).

References: SciPy 1.18 `scipy/stats/_mannwhitneyu.py` (`_get_mwu_z`, `_MWU`), `_wilcoxon.py`
(`_wilcoxon_statistic`, `_wilcoxon_nd`), `_stats_py.py` (`ranksums`, `ttest_ind`, `_unequal_var_ttest_denom`,
`_equal_var_ttest_denom`, `_ttest_trim_var_mean_len`, `ttest_1samp`, `ttest_rel`), `_morestats.py`
(`false_discovery_control`), `_resampling.py` (`permutation_test`'s exact p-values), statsmodels 0.14
`stats/multitest.py` (`multipletests`, `fdrcorrection`). Nothing of either is imported or called.

ONE KERNEL PER STATISTIC. The rank sums, the group means and variances, the segment sorts, the Wilcoxon variance,
Welch's degrees of freedom, the two-sided tails and the Benjamini-Hochberg rows are rank_genes_groups' own bodies
(x_prep/markers.mojo), called here with per-feature group starts (`PER_COL`); this file adds only what no unit
had: the gathers that leave NaNs out per feature, the signed ranks, Student's and the one-sample t, Yuen's trimmed
statistics, the exact null distributions, the step-down corrections and the one-sided tails. The tails are the
float32 series of x_prep/stats.mojo, evaluated once per feature by the score unit; every statistic is either an
exact integer (rank sums, null counts) or a float32 fold in one fixed order, so every device column and the host
column hold the same words.

Layout. A test runs over `d` features (the independent units, one thread each) of `n` samples. Sample i of
feature c of an input lies at X + i*si + c*sc (the door's strides: axis 0 of a C-order matrix is si = d, sc = 1;
axis 1 is si = 1, sc = n; a vector is si = 1, sc = 0). The gathered block G is feature-major, G[c*n + pos], each
feature's non-NaN values first (x's, then y's), with its own group starts START[c*KS ..] (KS = 3: [0, m0, m0+m1];
KS = 2: [0, m]).
"""
from std.memory import bitcast
from checks.numerics import ftz, identical_log1p
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, is_nan, canon, canonical_nan
from x_prep.prims import add, sub, mul, div, sqrtf
from x_prep.sc_prep import seg_sum, seg_ss, expm1f
from x_prep.stats import pos_inf
from x_prep.markers import (
    _rg_seg_sort, _rg_stats, _rg_ranksum, _ld64, _f32, rg_wilcoxon_var, rg_normal_two_sided, rg_welch_den,
    rg_student_two_sided, RG_BH_BLOCK, rg_bh_blocks,
)

#: The op range of these units: above the count-data lane's SP range (x_prep/sc_prep.mojo SP_BASE + SP_N = 355),
#: with room for that range to grow; the last range of the dispatch chains.
comptime ST_BASE = 400
comptime ST_N = 17

comptime ST_GATHER2 = ST_BASE + 0
comptime ST_GATHER1 = ST_BASE + 1
comptime ST_SEG_SORT = ST_BASE + 2
comptime ST_STATS = ST_BASE + 3
comptime ST_RANKSUM = ST_BASE + 4
comptime ST_ANY = ST_BASE + 5
comptime ST_RS_SCORE = ST_BASE + 6
comptime ST_SIGNED_RANK = ST_BASE + 7
comptime ST_SR_SCORE = ST_BASE + 8
comptime ST_TRIM_STATS = ST_BASE + 9
comptime ST_T_SCORE = ST_BASE + 10
comptime ST_FDR_GATHER = ST_BASE + 11
comptime ST_SCALE_CLIP = ST_BASE + 12
comptime ST_STEP_PART = ST_BASE + 13
comptime ST_STEP_SCAN = ST_BASE + 14
comptime ST_SIDAK = ST_BASE + 15
comptime ST_REJECT = ST_BASE + 16

#: FLAGS of the score units: the alternative in bits 0-1.
comptime ST_ALT_TWO = 0
comptime ST_ALT_LESS = 1
comptime ST_ALT_GREATER = 2
#: the continuity correction (mannwhitneyu use_continuity, wilcoxon correction)
comptime ST_F_CONT = 4
#: nan_policy 'omit' (else 'propagate'; 'raise' is refused by the door from the NaN flag before any result is read)
comptime ST_F_OMIT = 8
#: the rank-sum score is Mann-Whitney's U (else ranksums' z)
comptime ST_F_MWU = 16
#: the p-value method in bits 5-6
comptime ST_M_ASYMPTOTIC = 0
comptime ST_M_EXACT = 32
comptime ST_M_AUTO = 64
comptime ST_M_MASK = 96
#: (internal) wilcoxon 'auto' chose the exact sign-flip enumeration (SciPy's permutation test)
comptime ST_M_PERM = 96
#: the exact null counts of the whole sizes fit 63 bits (the door's sizes check)
comptime ST_F_FITS = 128
#: wilcoxon zero_method in bits 8-9
comptime ST_Z_SHIFT = 8
comptime ST_Z_WILCOX = 0
comptime ST_Z_PRATT = 1
comptime ST_Z_ZSPLIT = 2
#: ST_T_SCORE kinds
comptime ST_T_WELCH = 0
comptime ST_T_STUDENT = 1
comptime ST_T_ONE = 2
#: ST_STEP_* methods
comptime ST_STEP_HOLM = 0
comptime ST_STEP_HOLM_SIDAK = 1
#: words a feature an ST_ANY unit folds
comptime ST_ANY_BLOCK = 1024
#: words per feature of the signed-rank sums: S+ (2), S- (2), S0 (2) (64-bit, twice the rank sums), the tie
#: sum (a float), the has-ties flag
comptime ST_SR_WORDS = 8
#: the largest sample the exact signed-rank counts take (2^n fits 63 bits with the two-sided doubling)
comptime ST_SR_EXACT_MAX = 60


@always_inline
def is_st_op(op: Int) -> Bool:
    return op >= ST_BASE and op < ST_BASE + ST_N


# ---------------------------------------------------------------- shared pieces


@always_inline
def _sti64(f: FP, i: Int, v: Int):
    """A 64-bit integer (any sign) as two int words (low, high), through its unsigned bits."""
    var u = bitcast[DType.uint64](Int64(v))
    var w = f.bitcast[UInt32]()
    w.unsafe_store(i, (u & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
    w.unsafe_store(i + 1, (u >> UInt64(32)).cast[DType.uint32]())


@always_inline
def _ldi64(f: FP, i: Int) -> Int:
    var w = f.bitcast[UInt32]()
    var u = (UInt64(w.unsafe_load(i + 1)) << UInt64(32)) | UInt64(w.unsafe_load(i))
    return Int(bitcast[DType.int64](u))


@always_inline
def _is_inf(x: Float32) -> Bool:
    return x == pos_inf() or x == sub(Float32(0), pos_inf())


@always_inline
def _log1p(x: Float32) -> Float32:
    return ftz(identical_log1p(ftz(x)))


@always_inline
def _normal_two(z: Float32) -> Float32:
    """P(|Z| > |z|), NaN for NaN, 0 at an infinite z."""
    if is_nan(z):
        return canonical_nan()
    if _is_inf(z):
        return Float32(0)
    return rg_normal_two_sided(z)


@always_inline
def _student_two(dof: Float32, t: Float32) -> Float32:
    """P(|T| > |t|) with `dof` degrees of freedom, NaN for NaN or dof <= 0, 0 at an infinite t."""
    if is_nan(t) or is_nan(dof) or not (dof > Float32(0)):
        return canonical_nan()
    if _is_inf(t):
        return Float32(0)
    return rg_student_two_sided(dof, t)


@always_inline
def _sf_of(x: Float32, two: Float32) -> Float32:
    """P(X > x) of a symmetric distribution from `two` = P(|X| > |x|)."""
    var h = mul(Float32(0.5), two)
    if x >= Float32(0):
        return h
    return sub(Float32(1), h)


@always_inline
def _alt_p(x: Float32, two: Float32, alt: Int) -> Float32:
    """The p-value of statistic x under the alternative, from its two-sided tail, clipped to [0, 1] (SciPy's
    `_get_pvalue`: 'less' the CDF, 'greater' the survival function, 'two-sided' twice the survival of |x|)."""
    if is_nan(two) or is_nan(x):
        return canonical_nan()
    var pv = two
    if alt == ST_ALT_GREATER:
        pv = _sf_of(x, two)
    elif alt == ST_ALT_LESS:
        pv = _sf_of(sub(Float32(0), x), two)
    if pv > Float32(1):
        pv = Float32(1)
    if pv < Float32(0):
        pv = Float32(0)
    return pv


@always_inline
def _corr_sign(num: Int, alt: Int) -> Int:
    """SciPy's `_correction_sign`: +1 'greater', -1 'less', the sign of the statistic's distance 'two-sided'."""
    if alt == ST_ALT_GREATER:
        return 1
    if alt == ST_ALT_LESS:
        return -1
    if num > 0:
        return 1
    if num < 0:
        return -1
    return 0


@always_inline
def _put_nan(f: FP, out: Int, d: Int, c: Int, blocks: Int):
    for b in range(blocks):  # small-loop(result blocks of one feature: at most five)
        st(f, out + b * d + c, canonical_nan())


@always_inline
def _clip1(v: Float32) -> Float32:
    if v > Float32(1):
        return Float32(1)
    return v


def _gcd(a: Int, b: Int) -> Int:
    var x = a
    var y = b
    while y != 0:
        var r = x % y
        x = y
        y = r
    return x


def st_binom(big: Int, m: Int) -> Int:
    """C(big + m, m) exactly (each step's quotient is exact: C(big + i, i) = C(big + i - 1, i - 1) (big + i) / i,
    divided through the gcd first, so no step exceeds the result). The caller keeps the result below 2^62."""
    var total = 1
    for i in range(1, m + 1):
        var g = _gcd(total, i)
        total = (total // g) * ((big + i) // (i // g))
    return total


def st_binom_fits(big: Int, m: Int) -> Bool:
    """C(big + m, m) < 2^62 (the door's sizes check for the exact Mann-Whitney counts), without overflow: the
    product of `st_binom` tested before each step; it stops at the first step past the bound."""
    comptime LIM = 1 << 62
    var total = 1
    for i in range(1, m + 1):  # driver-loop: over the smaller sample's size, sizes only; stops past 2^62
        var g = _gcd(total, i)
        var a = total // g
        var b = (big + i) // (i // g)
        if a > LIM // b:
            return False
        total = a * b
        if total >= LIM:
            return False
    return True


@always_inline
def _lower(f: FP, base: Int, m: Int, v: Float32) -> Int:
    """The words of the sorted run base[0 .. m) below v (a binary search)."""
    var lo = 0
    var hi = m
    while lo < hi:
        var mid = (lo + hi) // 2
        if ld(f, base + mid) < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _upper(f: FP, base: Int, m: Int, v: Float32) -> Int:
    """The words of the sorted run base[0 .. m) at or below v."""
    var lo = 0
    var hi = m
    while lo < hi:
        var mid = (lo + hi) // 2
        if ld(f, base + mid) <= v:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ---------------------------------------------------------------- gathers


def st_gather2_unit(t: Int, f: FP, q: IP):
    """q = [X, nx, xsi, xsc, Y, ny, ysi, ysc, G, START, NANS]; t = feature c. G[c*n ..] (n = nx + ny) = c's
    non-NaN x values then its non-NaN y values, in sample order (`canon`: -0.0 is +0.0); START[3c ..] = [0, m0,
    m0 + m1] (int words); NANS[c] = the NaNs left out (an int word)."""
    var nx = p(q, 1)
    var ny = p(q, 5)
    var n = nx + ny
    var g = p(q, 8) + t * n
    var nanc = 0
    var pos = 0
    var xb = p(q, 0) + t * p(q, 3)
    var xsi = p(q, 2)
    for i in range(nx):
        var v = canon(ld(f, xb + i * xsi))
        if is_nan(v):
            nanc += 1
        else:
            st(f, g + pos, v)
            pos += 1
    var m0 = pos
    var yb = p(q, 4) + t * p(q, 7)
    var ysi = p(q, 6)
    for i in range(ny):
        var v = canon(ld(f, yb + i * ysi))
        if is_nan(v):
            nanc += 1
        else:
            st(f, g + pos, v)
            pos += 1
    var sb = p(q, 9) + 3 * t
    sti(f, sb, 0)
    sti(f, sb + 1, m0)
    sti(f, sb + 2, pos)
    sti(f, p(q, 10) + t, nanc)


def st_gather1_unit(t: Int, f: FP, q: IP):
    """q = [X, n, xsi, xsc, Y, ysi, ysc, D, A, START, NANS, ZDROP, KS, NZ]; t = feature c. The one-sample (Y < 0)
    or paired difference d = x - y (`sub`, then `canon`) of each sample; a NaN d is left out (NANS[c] counts it),
    a zero d counted in NZ[c] and left out when ZDROP != 0 (wilcoxon's zero_method 'wilcox'). D[c*n ..] the kept
    d in sample order, A[c*n ..] their |d| (A < 0: not written); START[KS*c ..] = [0, m] (KS = 2) or [0, m, m]
    (KS = 3: a second, empty group, so the group statistics take the one-sample case as a reference group)."""
    var n = p(q, 1)
    var xb = p(q, 0) + t * p(q, 3)
    var xsi = p(q, 2)
    var y = p(q, 4)
    var yb = y + t * p(q, 6)
    var ysi = p(q, 5)
    var dcol = p(q, 7) + t * n
    var a = p(q, 8)
    var acol = a + t * n
    var zdrop = p(q, 11) != 0
    var pos = 0
    var nanc = 0
    var nz = 0
    for i in range(n):
        var v = canon(ld(f, xb + i * xsi))
        if y >= 0:
            v = canon(sub(v, ld(f, yb + i * ysi)))
        if is_nan(v):
            nanc += 1
            continue
        if v == Float32(0):
            nz += 1
            if zdrop:
                continue
        st(f, dcol + pos, v)
        if a >= 0:
            st(f, acol + pos, abs(v))
        pos += 1
    var ks = p(q, 12)
    var sb = p(q, 9) + ks * t
    sti(f, sb, 0)
    sti(f, sb + 1, pos)
    if ks > 2:
        sti(f, sb + 2, pos)
    sti(f, p(q, 10) + t, nanc)
    sti(f, p(q, 13) + t, nz)


def st_seg_sort_unit(t: Int, f: FP, q: IP):
    """rank_genes_groups' segment sort over per-feature starts: q = [G, n, d, START, K] (`_rg_seg_sort[True]`)."""
    _rg_seg_sort[True](t, f, q)


def st_stats_unit(t: Int, f: FP, q: IP):
    """rank_genes_groups' group means and variances (ddof 1) over per-feature starts, against a reference group:
    q = [G, n, K, d, START, REF, STATS] (`_rg_stats[True]`)."""
    _rg_stats[True](t, f, q)


def st_ranksum_unit(t: Int, f: FP, q: IP):
    """rank_genes_groups' exact rank sums (twice the sum, a 64-bit integer) and float tie sums over per-feature
    starts: q = [G, n, K, d, START, REF, CUR, R2T, TIES] (`_rg_ranksum[True]`)."""
    _rg_ranksum[True](t, f, q)


def st_any_unit(t: Int, f: FP, q: IP):
    """q = [SRC, count, stride, off, DST, block, isfloat]; t = block b. DST[b] = 1 (an int word) when some item
    i of [b*block, min(count, (b + 1)*block)) has SRC[i*stride + off] > 0 (an int word, or a float word when
    isfloat != 0), else 0. Called twice (items, then the blocks' flags) it is one flag over every feature."""
    var count = p(q, 1)
    var stride = p(q, 2)
    var off = p(q, 3)
    var blk = p(q, 5)
    var isf = p(q, 6) != 0
    var lo = t * blk
    var hi = min(count, lo + blk)
    var hit = 0
    for i in range(lo, hi):
        var at = p(q, 0) + i * stride + off
        if isf:
            if ld(f, at) > Float32(0):
                hit = 1
                break
        elif ldi(f, at) > 0:
            hit = 1
            break
    sti(f, p(q, 4) + t, hit)


# ---------------------------------------------------------------- rank-sum scores


def _mwu_exact(f: FP, base: Int, n1: Int, n2: Int, u2x: Int, alt: Int) -> Float32:
    """SciPy's exact Mann-Whitney p-value (`_MWU.sf`, the statistic truncated to an integer as SciPy's int64
    cast): the null counts of U are the coefficients of the Gaussian binomial [n1 + n2, m]_q = prod over
    i = 1 .. m of (1 - q^(big + i)) / (1 - q^i) (m, big the smaller and larger size), formed in 64-bit integers
    at base[2u ..] up to the one bound the tail needs, min(k, n1 n2 - k): ring operations only, so a transient
    wrap cannot change a count below 2^62 (the door's sizes check). sf(k) = 1 - cdf(k) + pmf(k) below the middle,
    cdf(n1 n2 - k) from it (the symmetry); one division by C(n1 + n2, m) at the end."""
    var mn = n1 * n2
    var k: Int
    var fac = 1
    if alt == ST_ALT_GREATER:
        k = u2x // 2
    elif alt == ST_ALT_LESS:
        k = (2 * mn - u2x) // 2
    else:
        k = max(u2x, 2 * mn - u2x) // 2
        fac = 2
    var kc = mn - k
    var lim = k if k < kc else kc
    if lim < 0:
        lim = 0
    var m = min(n1, n2)
    var big = max(n1, n2)
    for v in range(lim + 1):
        _sti64(f, base + 2 * v, 0)
    _sti64(f, base, 1)
    for i in range(1, m + 1):
        # times (1 - q^(big + i)): descending, so each read is the old coefficient
        var s = big + i
        var v = lim
        while v >= s:
            _sti64(f, base + 2 * v, _ldi64(f, base + 2 * v) - _ldi64(f, base + 2 * (v - s)))
            v -= 1
        # over (1 - q^i): ascending, a running sum at stride i
        for w in range(i, lim + 1):
            _sti64(f, base + 2 * w, _ldi64(f, base + 2 * w) + _ldi64(f, base + 2 * (w - i)))
    var cum = 0
    for v in range(lim + 1):
        cum += _ldi64(f, base + 2 * v)
    var total = st_binom(big, m)
    var num = cum
    if k < kc:
        num = total - cum + _ldi64(f, base + 2 * lim)
    return _clip1(div(_f32(fac * num), _f32(total)))


def st_rs_score_unit(t: Int, f: FP, q: IP):
    """q = [START, R2T, NANS, OUT, d, FLAGS, ANYW, SCR, KMAX, N1F, N2F]; t = feature c. OUT: three blocks of d
    words, the statistic, the p-value, the z statistic.

    ranksums (FLAGS without ST_F_MWU): z = (R1 - n1 (N + 1) / 2) / sqrt(n1 n2 (N + 1) / 12), the statistic.
    mannwhitneyu: U1 = R1 - n1 (n1 + 1) / 2 (half the exact integer 2 R1 - n1 (n1 + 1)); asymptotic: z = (U1 -
    n1 n2 / 2 - sign / 2) / s with the tie-corrected s (`rg_wilcoxon_var`) and SciPy's continuity sign, from the
    exact doubled numerator; exact: `_mwu_exact`; 'auto' (SciPy's `_mwu_choose_method`): exact when a size is at
    most 8, no feature has ties and the counts fit (ANYW = [any tie, any NaN]; under 'omit' with a NaN present
    SciPy decides per feature, so the feature's own sizes and ties). A NaN in the feature under 'propagate', or
    an empty sample, gives NaN outputs."""
    var c = t
    var d = p(q, 4)
    var flags = p(q, 5)
    var out = p(q, 3)
    var sb = p(q, 0) + 3 * c
    var n1 = ldi(f, sb + 1) - ldi(f, sb)
    var n2 = ldi(f, sb + 2) - ldi(f, sb + 1)
    var omit = (flags & ST_F_OMIT) != 0
    if (ldi(f, p(q, 2) + c) > 0 and not omit) or n1 < 1 or n2 < 1:
        _put_nan(f, out, d, c, 3)
        return
    var at = p(q, 1) + 4 * c
    var r2 = _ld64(f, at)
    var big_n = n1 + n2
    # 2 (R1 - n1 (N + 1) / 2) = 2 (U1 - n1 n2 / 2), an exact integer
    var num2 = r2 - n1 * (big_n + 1)
    var alt = flags & 3
    if (flags & ST_F_MWU) == 0:
        var var0 = rg_wilcoxon_var(f, at + 2, n1, n2, False)
        var z0 = div(_f32(num2), mul(Float32(2), sqrtf(var0)))
        st(f, out + c, z0)
        st(f, out + d + c, _alt_p(z0, _normal_two(z0), alt))
        st(f, out + 2 * d + c, z0)
        return
    var u2x = r2 - n1 * (n1 + 1)
    st(f, out + c, mul(Float32(0.5), _f32(u2x)))
    var method = flags & ST_M_MASK
    var exact = method == ST_M_EXACT
    if method == ST_M_AUTO:
        var anyw = p(q, 6)
        var tied: Bool
        var a1: Int
        var a2: Int
        if omit and ldi(f, anyw + 1) > 0:
            tied = ld(f, at + 2) > Float32(0)
            a1 = n1
            a2 = n2
        else:
            tied = ldi(f, anyw) > 0
            a1 = p(q, 9)
            a2 = p(q, 10)
        exact = (a1 <= 8 or a2 <= 8) and not tied and (flags & ST_F_FITS) != 0
    var var_ = rg_wilcoxon_var(f, at + 2, n1, n2, True)
    var numc = num2
    if (flags & ST_F_CONT) != 0:
        numc = num2 - _corr_sign(num2, alt)
    var z = div(_f32(numc), mul(Float32(2), sqrtf(var_)))
    var pv: Float32
    if exact:
        pv = _mwu_exact(f, p(q, 7) + c * 2 * (p(q, 8) + 1), n1, n2, u2x, alt)
    else:
        pv = _alt_p(z, _normal_two(z), alt)
    st(f, out + d + c, pv)
    st(f, out + 2 * d + c, z)


# ---------------------------------------------------------------- signed ranks


def st_signed_rank_unit(t: Int, f: FP, q: IP):
    """q = [D, A, n, START, SR, ZMODE]; t = feature c, after A's segment [0, m) is sorted (ST_SEG_SORT). Each kept
    d takes the average rank of |d| among the m kept |d| (ties averaged): twice it is lo + hi + 1, lo and hi the
    sorted words below and at or below |d| (two binary searches), an exact integer. SR[8c ..] = the 64-bit sums of
    those doubled ranks over d > 0, d < 0 and d == 0, the tie sum T = sum (t - 1) t (t + 1) over the runs of tied
    |d| in ascending order (a float fold; 'pratt' leaves the zeros' run out, as SciPy), and whether any run ties."""
    var n = p(q, 2)
    var dcol = p(q, 0) + t * n
    var acol = p(q, 1) + t * n
    var m = ldi(f, p(q, 3) + 2 * t + 1)
    var pratt = p(q, 5) == ST_Z_PRATT
    var sp = 0
    var sn = 0
    var sz = 0
    for j in range(m):
        var v = ld(f, dcol + j)
        var av = abs(v)
        var tw = _lower(f, acol, m, av) + _upper(f, acol, m, av) + 1
        if v > Float32(0):
            sp += tw
        elif v < Float32(0):
            sn += tw
        else:
            sz += tw
    var ties = Float32(0)
    var hastie = 0
    var j = 0
    while j < m:
        var v = ld(f, acol + j)
        var e = j + 1
        while e < m and ld(f, acol + e) == v:
            e += 1
        var run = e - j
        if run > 1:
            hastie = 1
            if not (pratt and v == Float32(0)):
                var ft = _f32(run)
                ties = add(ties, mul(mul(sub(ft, Float32(1)), ft), add(ft, Float32(1))))
        j = e
    var o = p(q, 4) + ST_SR_WORDS * t
    _sti64(f, o, sp)
    _sti64(f, o + 2, sn)
    _sti64(f, o + 4, sz)
    st(f, o + 6, ties)
    sti(f, o + 7, hastie)


def _sr_cdf_count(f: FP, base: Int, big: Int, h: Int, total: Int, k: Int) -> Int:
    """The subsets of {1 .. n} whose sum is at most k (n (n + 1) / 2 = big), from the counts base[2s ..] for s up
    to h = big / 2 and the symmetry P(T <= k) = 1 - P(T <= big - k - 1)."""
    if k < 0:
        return 0
    if k >= big:
        return total
    var kk = k if k <= h else big - k - 1
    var s = 0
    for v in range(kk + 1):
        s += _ldi64(f, base + 2 * v)
    if k <= h:
        return s
    return total - s


def _sr_exact(f: FP, base: Int, cnt: Int, rp4: Int, alt: Int) -> Float32:
    """SciPy's exact signed-rank p-value (`WilcoxonDistribution`): the counts of the subsets of {1 .. cnt} by sum
    (64-bit integers at base[2s ..], up to half the largest sum), 'less' the CDF at ceil(r+), 'greater' the
    survival at floor(r+), 'two-sided' twice the smaller, clipped; one division by 2^cnt."""
    var big = cnt * (cnt + 1) // 2
    var h = big // 2
    for s in range(h + 1):
        _sti64(f, base + 2 * s, 0)
    _sti64(f, base, 1)
    for j in range(1, cnt + 1):
        var s = h
        while s >= j:
            _sti64(f, base + 2 * s, _ldi64(f, base + 2 * s) + _ldi64(f, base + 2 * (s - j)))
            s -= 1
    var total = 1 << cnt
    var lo = rp4 // 4
    var hi = (rp4 + 3) // 4
    var cdf_hi = _sr_cdf_count(f, base, big, h, total, hi)
    var sf_lo = _sr_cdf_count(f, base, big, h, total, big - lo)
    var num: Int
    if alt == ST_ALT_LESS:
        num = cdf_hi
    elif alt == ST_ALT_GREATER:
        num = sf_lo
    else:
        num = 2 * min(sf_lo, cdf_hi)
    return _clip1(div(_f32(num), _f32(total)))


def _sr_perm(f: FP, base: Int, dcol: Int, acol: Int, m: Int, rp4: Int, zs: Int, alt: Int) -> Float32:
    """SciPy's exact permutation test of the signed-rank statistic (wilcoxon 'auto' with ties or zeros and at most
    13 samples, `permutation_test(permutation_type='samples')` enumerating every sign flip): the doubled ranks of
    the nonzero d (zeros flip to themselves and add nothing, or zsplit's constant zs) at base[k], then every
    subset's 4 r+; p 'less' = #(null <= r+) / 2^k, 'greater' = #(null >= r+) / 2^k, 'two-sided' twice the
    smaller, clipped. Exact integer comparisons, so SciPy's relative tolerance has nothing to absorb."""
    var k = 0
    for j in range(m):
        var v = ld(f, dcol + j)
        if v != Float32(0):
            var av = abs(v)
            sti(f, base + k, _lower(f, acol, m, av) + _upper(f, acol, m, av) + 1)
            k += 1
    var masks = 1 << k
    var le = 0
    var ge = 0
    for mask in range(masks):
        var s = zs
        for b in range(k):
            if ((mask >> b) & 1) != 0:
                s += 2 * ldi(f, base + b)
        if s <= rp4:
            le += 1
        if s >= rp4:
            ge += 1
    var num: Int
    if alt == ST_ALT_LESS:
        num = le
    elif alt == ST_ALT_GREATER:
        num = ge
    else:
        num = 2 * min(le, ge)
    return _clip1(div(_f32(num), _f32(masks)))


def st_sr_score_unit(t: Int, f: FP, q: IP):
    """q = [START, SR, NANS, OUT, d, FLAGS, ANYW, SCR, HW, NFULL, A, n, NZ, D]; t = feature c. OUT: the statistic
    (two-sided min(r+, r-), else r+), the p-value, the z statistic (asymptotic; -|z| two-sided, SciPy's).

    SciPy's `_wilcoxon_statistic` on the kept d (m of them; zeros left out by 'wilcox', kept by 'pratt' and
    'zsplit'), with r+ = S+ / 2 (+ S0 / 4 'zsplit') formed as 4 r+, an exact integer: mean m (m + 1) / 4, the
    square m (m + 1) (2m + 1), less the zeros' terms under 'pratt', se = sqrt((that - T / 2) / 24); z = (r+ -
    mean [- sign / 2]) / se from the exact quarter-unit numerator. 'exact': `_sr_exact` on m; 'auto' (SciPy's
    `_wilcoxon_nd`): asymptotic above 50 samples, exact with no ties and no zeros, else the sign-flip
    enumeration (`_sr_perm`) up to 13 samples, else asymptotic, decided over every feature (ANYW = [any tie, any
    zero, any NaN]) or, under 'omit' with a NaN present, per feature, as SciPy's slice-wise call. SCR: HW words
    per feature for the counts or the doubled ranks."""
    var c = t
    var d = p(q, 4)
    var flags = p(q, 5)
    var out = p(q, 3)
    var omit = (flags & ST_F_OMIT) != 0
    if ldi(f, p(q, 2) + c) > 0 and not omit:
        _put_nan(f, out, d, c, 3)
        return
    var m = ldi(f, p(q, 0) + 2 * c + 1)
    var zm = (flags >> ST_Z_SHIFT) & 3
    var o = p(q, 1) + ST_SR_WORDS * c
    var sp = _ldi64(f, o)
    var sn = _ldi64(f, o + 2)
    var sz = _ldi64(f, o + 4)
    var ties = ld(f, o + 6)
    var nzc = ldi(f, p(q, 12) + c)
    var zs = sz if zm == ST_Z_ZSPLIT else 0
    var rp4 = 2 * sp + zs
    var rm4 = 2 * sn + zs
    var alt = flags & 3
    var rplus = mul(Float32(0.25), _f32(rp4))
    var rminus = mul(Float32(0.25), _f32(rm4))
    var stat = rplus
    if alt == ST_ALT_TWO and rminus < rplus:
        stat = rminus
    st(f, out + c, stat)
    var which = flags & ST_M_MASK
    if which == ST_M_AUTO:
        var anyw = p(q, 6)
        var nlen: Int
        var tied: Bool
        var zeros: Bool
        if omit and ldi(f, anyw + 2) > 0:
            nlen = m + (nzc if zm == ST_Z_WILCOX else 0)
            tied = ldi(f, o + 7) > 0
            zeros = nzc > 0
        else:
            nlen = p(q, 9)
            tied = ldi(f, anyw) > 0
            zeros = ldi(f, anyw + 1) > 0
        if nlen > 50:
            which = ST_M_ASYMPTOTIC
        elif not tied and not zeros:
            which = ST_M_EXACT
        elif nlen <= 13:
            which = ST_M_PERM
        else:
            which = ST_M_ASYMPTOTIC
    var scr = p(q, 7) + c * p(q, 8)
    if which == ST_M_EXACT:
        st(f, out + d + c, _sr_exact(f, scr, m, rp4, alt))
        st(f, out + 2 * d + c, canonical_nan())
        return
    if which == ST_M_PERM:
        var n = p(q, 11)
        st(f, out + d + c, _sr_perm(f, scr, p(q, 13) + c * n, p(q, 10) + c * n, m, rp4, zs, alt))
        st(f, out + 2 * d + c, canonical_nan())
        return
    var mn4 = m * (m + 1)
    var se2 = mul(mul(_f32(m), _f32(m + 1)), _f32(2 * m + 1))
    if zm == ST_Z_PRATT:
        mn4 -= nzc * (nzc + 1)
        se2 = sub(se2, mul(mul(_f32(nzc), _f32(nzc + 1)), _f32(2 * nzc + 1)))
    var se = sqrtf(div(sub(se2, mul(Float32(0.5), ties)), Float32(24)))
    var num4 = rp4 - mn4
    if (flags & ST_F_CONT) != 0:
        # SciPy subtracts sign * 0.5 / se from z, the sign that of the uncorrected statistic: 2 quarter units
        num4 -= 2 * _corr_sign(num4, alt)
    var z = div(mul(Float32(0.25), _f32(num4)), se)
    st(f, out + d + c, _alt_p(z, _normal_two(z), alt))
    if alt == ST_ALT_TWO:
        z = sub(Float32(0), abs(z))
    st(f, out + 2 * d + c, z)


# ---------------------------------------------------------------- t-tests


def st_trim_stats_unit(t: Int, f: FP, q: IP):
    """q = [G, n, START, GT, STATS, d, H]; t = feature c, after both segments are sorted (ST_SEG_SORT). Yuen's
    statistics of each sample (SciPy's `_ttest_trim_var_mean_len`): g = GT[m] (the door's int(m * trim) table),
    h = m - 2g; the trimmed mean of the sorted [g, m - g); the g-times winsorized variance (the g lowest words
    replaced by the (g+1)-th, the g highest by the (g+1)-th from the top) with ddof 2g + 1, as one two-pass fold
    in ascending order. STATS as `rg_stats_unit`'s four blocks (mean, var of x, mean, var of y); H[c], H[d + c]
    the two h (int words)."""
    var n = p(q, 1)
    var d = p(q, 5)
    var col = p(q, 0) + t * n
    var sb = p(q, 2) + 3 * t
    var stats = p(q, 4)
    for s in range(2):  # small-loop(the two samples of one feature)
        var lo = ldi(f, sb + s)
        var hi = ldi(f, sb + s + 1)
        var m = hi - lo
        var mean = canonical_nan()
        var var_ = canonical_nan()
        var h = 0
        if m > 0:
            var g = ldi(f, p(q, 3) + m)
            h = m - 2 * g
            mean = div(seg_sum(f, col, lo + g, hi - g, Float32(0)), _f32(h))
            var ss: Float32
            if g == 0:
                ss = seg_ss(f, col, lo, hi, mean, Float32(0))
            else:
                var xl = ld(f, col + lo + g)
                var xh = ld(f, col + hi - g - 1)
                var sw = Float32(0)
                for _ in range(g):
                    sw = add(sw, xl)
                sw = seg_sum(f, col, lo + g, hi - g, sw)
                for _ in range(g):
                    sw = add(sw, xh)
                var wmean = div(sw, _f32(m))
                var el = sub(xl, wmean)
                var eh = sub(xh, wmean)
                ss = Float32(0)
                for _ in range(g):
                    ss = add(ss, mul(el, el))
                ss = seg_ss(f, col, lo + g, hi - g, wmean, ss)
                for _ in range(g):
                    ss = add(ss, mul(eh, eh))
            var_ = div(ss, _f32(m - 2 * g - 1))
        st(f, stats + 2 * s * d + t, mean)
        st(f, stats + (2 * s + 1) * d + t, var_)
        sti(f, p(q, 6) + s * d + t, h)


def st_t_score_unit(t: Int, f: FP, q: IP):
    """q = [START, STATS, NANS, OUT, d, FLAGS, POP, KIND, H, PS]; t = feature c. OUT: five blocks of d words, the t
    statistic, the p-value, the degrees of freedom, the standard error, the estimate.

    KIND ST_T_WELCH (SciPy's `_unequal_var_ttest_denom`): se = sqrt(v1/n1 + v2/n2), dof Welch-Satterthwaite
    (`rg_welch_den`; 1 where it is 0/0, SciPy's); ST_T_STUDENT (`_equal_var_ttest_denom`): dof n1 + n2 - 2, the
    pooled variance (a one-value sample's variance taken as 0); ST_T_ONE (ttest_1samp, ttest_rel's differences):
    se = sqrt(v/n), dof n - 1, the estimate mean - POP[c*PS] (PS 0: one popmean for every feature; POP < 0: 0).
    H >= 0: Yuen's h counts (ST_TRIM_STATS)
    replace the sizes. t = estimate / se (an infinite t has p-value 0), the p-value Student's tail by the
    alternative. A NaN in the feature under 'propagate', or too few values, gives NaN outputs."""
    var c = t
    var d = p(q, 4)
    var flags = p(q, 5)
    var out = p(q, 3)
    var omit = (flags & ST_F_OMIT) != 0
    if ldi(f, p(q, 2) + c) > 0 and not omit:
        _put_nan(f, out, d, c, 5)
        return
    var sb = p(q, 0) + 3 * c
    var n1 = ldi(f, sb + 1) - ldi(f, sb)
    var n2 = ldi(f, sb + 2) - ldi(f, sb + 1)
    var hw = p(q, 8)
    if hw >= 0:
        n1 = ldi(f, hw + c)
        n2 = ldi(f, hw + d + c)
    var stats = p(q, 1)
    var m1 = ld(f, stats + c)
    var v1 = ld(f, stats + d + c)
    var m2 = ld(f, stats + 2 * d + c)
    var v2 = ld(f, stats + 3 * d + c)
    var kind = p(q, 7)
    var est: Float32
    var den: Float32
    var dof: Float32
    if kind == ST_T_ONE:
        if n1 < 2:
            _put_nan(f, out, d, c, 5)
            return
        var pop = Float32(0)
        if p(q, 6) >= 0:
            pop = ld(f, p(q, 6) + c * p(q, 9))
        est = sub(m1, pop)
        den = sqrtf(div(v1, _f32(n1)))
        dof = _f32(n1 - 1)
    elif kind == ST_T_WELCH:
        if n1 < 2 or n2 < 2:
            _put_nan(f, out, d, c, 5)
            return
        est = sub(m1, m2)
        var e1 = div(v1, _f32(n1))
        var e2 = div(v2, _f32(n2))
        var s = add(e1, e2)
        den = sqrtf(s)
        dof = div(mul(s, s), rg_welch_den(e1, e2, n1, n2))
        if is_nan(dof):
            dof = Float32(1)
    else:
        if n1 < 1 or n2 < 1 or n1 + n2 < 3:
            _put_nan(f, out, d, c, 5)
            return
        est = sub(m1, m2)
        var w1 = v1 if n1 > 1 else Float32(0)
        var w2 = v2 if n2 > 1 else Float32(0)
        dof = _f32(n1 + n2 - 2)
        var svar = div(add(mul(_f32(n1 - 1), w1), mul(_f32(n2 - 1), w2)), dof)
        den = sqrtf(mul(svar, add(div(Float32(1), _f32(n1)), div(Float32(1), _f32(n2)))))
    var tv = div(est, den)
    st(f, out + c, tv)
    st(f, out + d + c, _alt_p(tv, _student_two(dof, tv), flags & 3))
    st(f, out + 2 * d + c, dof)
    st(f, out + 3 * d + c, den)
    st(f, out + 4 * d + c, est)


# ---------------------------------------------------------------- multiple-testing corrections


def st_fdr_gather_unit(t: Int, f: FP, q: IP):
    """q = [P, m, B, si, sb, PV, XS, BAD]; t = b*m + i (B batches of m p-values; p-value i of batch b at P + i*si
    + b*sb). PV[t] the value (`canon`), batch-major; XS[i*B + b] the same value, the m x B layout the column sort
    reads; BAD[t] = 1 (an int word) for a NaN or a value outside [0, 1]."""
    var m = p(q, 1)
    var nb = p(q, 2)
    var b = t // m
    var i = t - b * m
    var v = canon(ld(f, p(q, 0) + i * p(q, 3) + b * p(q, 4)))
    st(f, p(q, 5) + t, v)
    st(f, p(q, 6) + i * nb + b, v)
    var bad = 1 if (is_nan(v) or v < Float32(0) or v > Float32(1)) else 0
    sti(f, p(q, 7) + t, bad)


def st_scale_clip_unit(t: Int, f: FP, q: IP):
    """q = [SRC, CM, DST]; DST[t] = min(1, SRC[t] * CM[0]): Benjamini-Yekutieli from Benjamini-Hochberg. A
    rounded product by a positive constant is monotone, so scaling the running minimum is scaling each term
    before it (the same words as statsmodels' order of the two steps would give from these terms)."""
    st(f, p(q, 2) + t, _clip1(mul(ld(f, p(q, 0) + t), ld(f, p(q, 1)))))


@always_inline
def _sidak(pv: Float32, k: Int) -> Float32:
    """1 - (1 - p)^k as -expm1(k log1p(-p)) (statsmodels' 'sidak' spelling), exact near p = 0."""
    return sub(Float32(0), expm1f(mul(_f32(k), _log1p(sub(Float32(0), pv)))))


@always_inline
def _step_term(f: FP, s: Int, l: Int, m: Int, method: Int) -> Float32:
    """The step-down term of sorted position l of m: Holm p (m - l), Holm-Sidak 1 - (1 - p)^(m - l)."""
    var pv = ld(f, s + l)
    if method == ST_STEP_HOLM_SIDAK:
        return _sidak(pv, m - l)
    return mul(pv, _f32(m - l))


def st_step_part_unit(t: Int, f: FP, q: IP):
    """q = [S, m, PART, METHOD]; t = j*NB + b (NB = `rg_bh_blocks(m)`). PART[t] = the running maximum of block b
    of row j's step-down terms from 0, positions ascending (the word as it is)."""
    var m = p(q, 1)
    var nb = rg_bh_blocks(m)
    var j = t // nb
    var b = t - j * nb
    var s = p(q, 0) + j * m
    var lo = b * RG_BH_BLOCK
    var hi = min(m, lo + RG_BH_BLOCK)
    var method = p(q, 3)
    var running = Float32(0)
    for l in range(lo, hi):
        var v = _step_term(f, s, l, m, method)
        if v > running:
            running = v
    f.unsafe_store(p(q, 2) + t, running)


def st_step_scan_unit(t: Int, f: FP, q: IP):
    """q = [S, m, Q, PART, METHOD]; t = j*NB + b. Q[j, l] = min(1, max over l' <= l of the step-down term):
    statsmodels' maximum.accumulate from the smallest p-value up, entered with the maximum of the blocks below
    (THE BENJAMINI-HOCHBERG ROWS' scheme, x_prep/markers.mojo, mirrored: the maximum only ever takes a strictly
    larger value, so the words are the serial walk's)."""
    var m = p(q, 1)
    var nb = rg_bh_blocks(m)
    var j = t // nb
    var b = t - j * nb
    var s = p(q, 0) + j * m
    var o = p(q, 2) + j * m
    var part = p(q, 3) + j * nb
    var method = p(q, 4)
    var running = Float32(0)
    for below in range(b):  # small-loop(the row's blocks below this one: m / RG_BH_BLOCK words)
        var w = raw(f, part + below)
        if w > running:
            running = w
    var lo = b * RG_BH_BLOCK
    var hi = min(m, lo + RG_BH_BLOCK)
    for l in range(lo, hi):
        var v = _step_term(f, s, l, m, method)
        if v > running:
            running = v
        st(f, o + l, _clip1(running))


def st_sidak_unit(t: Int, f: FP, q: IP):
    """q = [S, m, Q]; Q[t] = 1 - (1 - S[t])^m (statsmodels' 'sidak')."""
    st(f, p(q, 2) + t, _clip1(_sidak(ld(f, p(q, 0) + t), p(q, 1))))


def st_reject_unit(t: Int, f: FP, q: IP):
    """q = [SRC, THR, DST]; byte t of the words from DST = 1 when SRC[t] <= THR[0], else 0 (a boolean mask)."""
    var hit = UInt8(1) if ld(f, p(q, 0) + t) <= ld(f, p(q, 1)) else UInt8(0)
    f.bitcast[UInt8]().unsafe_store(p(q, 2) * 4 + t, hit)


@always_inline
def run_st_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == ST_GATHER2:
        st_gather2_unit(t, f, q)
    comptime if OP == ST_GATHER1:
        st_gather1_unit(t, f, q)
    comptime if OP == ST_SEG_SORT:
        st_seg_sort_unit(t, f, q)
    comptime if OP == ST_STATS:
        st_stats_unit(t, f, q)
    comptime if OP == ST_RANKSUM:
        st_ranksum_unit(t, f, q)
    comptime if OP == ST_ANY:
        st_any_unit(t, f, q)
    comptime if OP == ST_RS_SCORE:
        st_rs_score_unit(t, f, q)
    comptime if OP == ST_SIGNED_RANK:
        st_signed_rank_unit(t, f, q)
    comptime if OP == ST_SR_SCORE:
        st_sr_score_unit(t, f, q)
    comptime if OP == ST_TRIM_STATS:
        st_trim_stats_unit(t, f, q)
    comptime if OP == ST_T_SCORE:
        st_t_score_unit(t, f, q)
    comptime if OP == ST_FDR_GATHER:
        st_fdr_gather_unit(t, f, q)
    comptime if OP == ST_SCALE_CLIP:
        st_scale_clip_unit(t, f, q)
    comptime if OP == ST_STEP_PART:
        st_step_part_unit(t, f, q)
    comptime if OP == ST_STEP_SCAN:
        st_step_scan_unit(t, f, q)
    comptime if OP == ST_SIDAK:
        st_sidak_unit(t, f, q)
    comptime if OP == ST_REJECT:
        st_reject_unit(t, f, q)
