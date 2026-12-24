# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
statistics and the exact null distributions' counts. Every statistic is either an exact integer (rank sums, null
counts) or a float32 fold in one fixed order, so every device column and the host column hold the same words.

THE TAILS ARE NOT HERE (lane stats-kit-2, 2026-11-29). A score unit writes the statistic and what its p-value needs
(z; t and its degrees of freedom; an exact distribution's count and total as 64-bit integers; which of these the
feature's method chose) and the door evaluates the p-value once per feature on the host in float64 by the one tail
home, core/tails64.mojo, as SciPy returns it (bindings/stats_tests_native_door.mojo `_tails`). The corrections
(false_discovery_control, multipletests) are core/padjust64.mojo on float64 p-values, with no program at all.

Layout. A test runs over `d` features (the independent units, one thread each) of `n` samples. Sample i of
feature c of an input lies at X + i*si + c*sc (the door's strides: axis 0 of a C-order matrix is si = d, sc = 1;
axis 1 is si = 1, sc = n; a vector is si = 1, sc = 0). The gathered block G is feature-major, G[c*n + pos], each
feature's non-NaN values first (x's, then y's), with its own group starts START[c*KS ..] (KS = 3: [0, m0, m0+m1];
KS = 2: [0, m]).
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ld, raw, st, ldi, sti, is_nan, canon, canonical_nan, heap_sort
from x_prep.prims import add, sub, mul, div, sqrtf
from x_prep.sc_prep import seg_sum, seg_ss
from x_prep.markers import _rg_seg_sort, _rg_stats, _rg_ranksum, _ld64, _f32, rg_wilcoxon_var, rg_welch_dof
from core.tails64 import TAIL_TWO_SIDED, TAIL_LESS, TAIL_GREATER
# lane stats-resample-1: the resample family's position map (the counter-based draws of its permutation tests) and
# the neural stream's one normal body (Box-Muller through the identical seams), read by the resampling units below
from core.philox import PhiloxState
from core.philox_neural import neural_normal_words
from core.resample_index_map import draw_row_index, draw_pair_flip, key_join, position_subsequence
# lane w530-t14: the public statistics measures' units (scipy.stats pearsonr, spearmanr, kendalltau, f_oneway,
# chi2_contingency, describe, sem, iqr, zscore) are the last kinds of this range, ST_BASE + 30 .. (x_prep/stats_measures.mojo
# SM_*), dispatched below; the 64-bit word helpers are that file's
from x_prep.stats_measures import SM_BASE, SM_N, run_sm_unit, st_put64 as _sti64, st_get64 as _ldi64
# lane w731: the k-sample, goodness-of-fit, normality and exact tests' units follow the measures' (SK_*), dispatched below
from x_prep.stats_ktests import SK_BASE, SK_N, run_sk_unit
from x_prep.stats_fit import SF_BASE, SF_N, run_sf_unit
# audit w760: FunctionTransformer's elementwise special functions, one kind of many words, the last of the range
from x_prep.func_special import SE_N, se_func_unit, se_served
# lane w765: the summary statistics' table of terms and forms, one kind of many words, after every older one
from x_prep.stats_summary import SU_BASE, SU_N, run_su_unit
from x_prep.stats_pairs import SV_BASE, SV_N, run_sv_unit
from x_prep.stats_shares import SW_BASE, SW_N, run_sw_unit
from x_prep.stats_ranks import SR_BASE, SR_N, run_sr_unit
from x_prep.stats_goodness import SG_BASE, SG_N, run_sg_unit
from x_prep.stats_multiple import SQ_BASE, SQ_N, run_sq_unit
from x_prep.stats_bins import SB_BASE, SB_N, run_sb_unit
from x_prep.stats_vectors import SH_BASE, SH_N, run_sh_unit
from x_prep.stats_matrices import SZ_BASE, SZ_N, run_sz_unit
from x_prep.stats_space import SJ_BASE, SJ_N, run_sj_unit
from x_prep.stats_censored import censored_block, place_block
from core.special_tails_eval import ST_DIST_COUNT

#: The op range of these units: above the count-data lane's SP range (x_prep/sc_prep.mojo SP_BASE + SP_N = 383),
#: with room for that range to grow; the last range of the stage table (x_prep/device.mojo, x_prep/host/program.mojo).
#: The measures' SM_N kinds follow the tests' 30, then the k-sample tests' SK_N, then the fits' SF_N, then the SE_N words of
#: FunctionTransformer's elementwise special functions (x_prep/func_special.mojo; no statistic: they stand here because the
#: count-data range below has no room for them). The range may pass 512: what the stage dispatch bounds is the number of
#: kinds (x_prep/stage_split.mojo).
comptime ST_BASE = 400
comptime ST_TESTS_N = 30
comptime SE_BASE = SF_BASE + SF_N
comptime ST_N = ST_TESTS_N + SM_N + SK_N + SF_N + SE_N + SU_N + SV_N + SW_N + SR_N + SG_N + SQ_N + SB_N + SH_N + SZ_N + SJ_N + SX_N
#: (lane w805) the censored fits' (x_prep/stats_censored.mojo), the LAST words of the table whatever stands before them: the
#: start's sample, then the likelihood's blocks, a word a distribution (x_prep/stage_split.mojo STAGE_CENSORED)
comptime SX_N = 1 + ST_DIST_COUNT
comptime SX_PLACE = ST_BASE + ST_N - SX_N
comptime SX_CENSORED = SX_PLACE + 1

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
#: THE SAMPLE ROUTE (lane devices-gaps-a, 2026-11-29), after every older kind: see "the sample route" below.
comptime ST_P_COPY = ST_BASE + 11
comptime ST_P_DIFF = ST_BASE + 12
comptime ST_P_RANK = ST_BASE + 13
comptime ST_P_FOLD = ST_BASE + 14
comptime ST_P_RS_FIN = ST_BASE + 15
comptime ST_P_SRANK = ST_BASE + 16
comptime ST_P_SR_FIN = ST_BASE + 17
comptime ST_P_TSUM = ST_BASE + 18
comptime ST_P_TSS = ST_BASE + 19
comptime ST_P_T_FIN = ST_BASE + 20
comptime ST_P_TRIM1 = ST_BASE + 21
comptime ST_P_TRIM2 = ST_BASE + 22
comptime ST_P_TRIM_FIN = ST_BASE + 23
#: THE RESAMPLING METHODS (lane stats-resample-1, 2026-11-29), after every older kind: see "the resampling methods"
#: below. Only a call with `method=PermutationMethod(...)` / `MonteCarloMethod(...)` builds these stages.
comptime ST_R_W2 = ST_BASE + 24
comptime ST_R_SW = ST_BASE + 25
comptime ST_R_IND = ST_BASE + 26
comptime ST_R_FLIP = ST_BASE + 27
comptime ST_R_T = ST_BASE + 28
comptime ST_R_FIN = ST_BASE + 29
# REMOVED (lane stats-kit-2, 2026-11-29; not an experiment): the float32 correction units ST_FDR_GATHER, ST_SCALE_CLIP, ST_STEP_PART,
# ST_STEP_SCAN, ST_SIDAK, ST_REJECT (lane stats-kit-1, never merged) left for the float64 host correction,
# core/padjust64.mojo; recoverable at 2936088ccc.

#: FLAGS of the score units: the alternative in bits 0-1 (the tail home's words, core/tails64.mojo).
comptime ST_ALT_TWO = TAIL_TWO_SIDED
comptime ST_ALT_LESS = TAIL_LESS
comptime ST_ALT_GREATER = TAIL_GREATER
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


# (lane w530-t14) `_sti64` / `_ldi64`, a 64-bit integer as two int words (low, high), are x_prep/stats_measures.mojo's
# `st_put64` / `st_get64`, imported above under these names: one helper for both files' units.


#: THE TAIL WORDS (lane stats-kit-2). A rank-sum or signed-rank score unit writes, per feature c, its OUT blocks
#: (d words each): 0 the statistic, 1 the tail kind (an int word), 2 the z statistic; then four words at
#: OUT + 3d + 4c: the exact distribution's count (the two-sided doubling in) and total, two 64-bit integers. The
#: door's float64 tail reads them (bindings/stats_tests_native_door.mojo `_tails`).
comptime ST_TAIL_NORMAL = 0
comptime ST_TAIL_EXACT = 1
comptime ST_RANK_BLOCKS = 7
#: the t-tests' OUT: 0 t, 1 (not written: the door's p-value), 2 df, 3 standard error, 4 estimate
comptime ST_T_BLOCKS = 5


@always_inline
def _put_exact(f: FP, dst: Int, d: Int, c: Int, num: Int, total: Int):
    """An exact p-value's words: kind ST_TAIL_EXACT, the count and the total (64-bit integers)."""
    sti(f, dst + d + c, ST_TAIL_EXACT)
    _sti64(f, dst + 3 * d + 4 * c, num)
    _sti64(f, dst + 3 * d + 4 * c + 2, total)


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
def _put_nan(f: FP, dst: Int, d: Int, c: Int, blocks: Int):
    for b in range(blocks):  # small-loop(result blocks of one feature: at most five)
        st(f, dst + b * d + c, canonical_nan())


@always_inline
def _put_nan_rank(f: FP, dst: Int, d: Int, c: Int):
    """A rank test's NaN feature: statistic and z NaN, kind ST_TAIL_NORMAL (so the door's tail of NaN is NaN)."""
    st(f, dst + c, canonical_nan())
    sti(f, dst + d + c, ST_TAIL_NORMAL)
    st(f, dst + 2 * d + c, canonical_nan())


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


def _mwu_exact(f: FP, base: Int, n1: Int, n2: Int, u2x: Int, alt: Int, dst: Int, d: Int, c: Int):
    """SciPy's exact Mann-Whitney p-value (`_MWU.sf`, the statistic truncated to an integer as SciPy's int64
    cast): the null counts of U are the coefficients of the Gaussian binomial [n1 + n2, m]_q = prod over
    i = 1 .. m of (1 - q^(big + i)) / (1 - q^i) (m, big the smaller and larger size), formed in 64-bit integers
    at base[2u ..] up to the one bound the tail needs, min(k, n1 n2 - k): ring operations only, so a transient
    wrap cannot change a count below 2^62 (the door's sizes check). sf(k) = 1 - cdf(k) + pmf(k) below the middle,
    cdf(n1 n2 - k) from it (the symmetry); the count (doubled two-sided) and C(n1 + n2, m) go to the tail words (`_put_exact`): the door divides once, in float64."""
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
    _put_exact(f, dst, d, c, fac * num, total)


def st_rs_score_unit(t: Int, f: FP, q: IP):
    """q = [START, R2T, NANS, OUT, d, FLAGS, ANYW, SCR, KMAX, N1F, N2F]; t = feature c. OUT: ST_RANK_BLOCKS blocks
    of d words (THE TAIL WORDS): the statistic, the tail kind, the z statistic, the exact count and total.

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
        _put_nan_rank(f, out, d, c)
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
        sti(f, out + d + c, ST_TAIL_NORMAL)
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
    if exact:
        _mwu_exact(f, p(q, 7) + c * 2 * (p(q, 8) + 1), n1, n2, u2x, alt, out, d, c)
    else:
        sti(f, out + d + c, ST_TAIL_NORMAL)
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


def _sr_exact(f: FP, base: Int, cnt: Int, rp4: Int, alt: Int, dst: Int, d: Int, c: Int):
    """SciPy's exact signed-rank p-value (`WilcoxonDistribution`): the counts of the subsets of {1 .. cnt} by sum
    (64-bit integers at base[2s ..], up to half the largest sum), 'less' the CDF at ceil(r+), 'greater' the
    survival at floor(r+), 'two-sided' twice the smaller, the count and 2^cnt to the tail words (the door divides once, in float64, and clips)."""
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
    _put_exact(f, dst, d, c, num, total)


def _sr_perm(f: FP, base: Int, acol: Int, m: Int, rp4: Int, zs: Int, alt: Int, dst: Int, d: Int, c: Int):
    """SciPy's exact permutation test of the signed-rank statistic (wilcoxon 'auto' with ties or zeros and at most
    13 samples, `permutation_test(permutation_type='samples')` enumerating every sign flip): the doubled ranks of
    the nonzero d (zeros flip to themselves and add nothing, or zsplit's constant zs) at base[k], then every
    subset's 4 r+; p 'less' = #(null <= r+) / 2^k, 'greater' = #(null >= r+) / 2^k, 'two-sided' twice the
    smaller (the count and 2^k to the tail words). Exact integer comparisons, so SciPy's relative tolerance has nothing to absorb.
    The ranks are read off the sorted |d| (acol[0 .. m)), not the d in sample order (lane devices-gaps-a): the
    counts over every sign flip do not depend on the order of the ranks, so the words are the same, and the
    sample route (which keeps no compacted d) shares this body."""
    var k = 0
    for j in range(m):
        var av = ld(f, acol + j)
        if av != Float32(0):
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
    _put_exact(f, dst, d, c, num, masks)


def st_sr_score_unit(t: Int, f: FP, q: IP):
    """q = [START, SR, NANS, OUT, d, FLAGS, ANYW, SCR, HW, NFULL, A, n, NZ, D]; t = feature c. OUT: the statistic
    (two-sided min(r+, r-), else r+), the tail words (THE TAIL WORDS), the z statistic (asymptotic; -|z| two-sided).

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
        _put_nan_rank(f, out, d, c)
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
        _sr_exact(f, scr, m, rp4, alt, out, d, c)
        st(f, out + 2 * d + c, canonical_nan())
        return
    if which == ST_M_PERM:
        var n = p(q, 11)
        _sr_perm(f, scr, p(q, 10) + c * n, m, rp4, zs, alt, out, d, c)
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
    sti(f, out + d + c, ST_TAIL_NORMAL)
    if alt == ST_ALT_TWO:
        z = sub(Float32(0), abs(z))
    st(f, out + 2 * d + c, z)


# ---------------------------------------------------------------- t-tests


@always_inline
def st_yuen_of(f: FP, col: Int, lo: Int, hi: Int, g: Int) -> SIMD[DType.float32, 2]:
    """Yuen's (trimmed mean, winsorized variance) of the sorted words col[lo .. hi) (m = hi - lo > 0, g = int(m *
    trim)): the trimmed mean of [g, m - g); the g-times winsorized variance with ddof 2g + 1 as one two-pass fold in
    ascending order. The ONE body of both: `st_trim_stats_unit` (the asymptotic test, lane stats-kit-1's operations
    in their order, moved here by lane stats-resample-1) and the Monte Carlo null of a trimmed test (`st_r_t_unit`)."""
    var m = hi - lo
    var h = m - 2 * g
    var mean = div(seg_sum(f, col, lo + g, hi - g, Float32(0)), _f32(h))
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
    var r = SIMD[DType.float32, 2](0)
    r[0] = mean
    r[1] = div(ss, _f32(m - 2 * g - 1))
    return r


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
            var mv = st_yuen_of(f, col, lo, hi, g)
            mean = mv[0]
            var_ = mv[1]
        st(f, stats + 2 * s * d + t, mean)
        st(f, stats + (2 * s + 1) * d + t, var_)
        sti(f, p(q, 6) + s * d + t, h)


@always_inline
def st_t_sizes_ok(kind: Int, n1: Int, n2: Int) -> Bool:
    """The sizes for which `st_t_two` defines the statistic: Welch at least two values per sample; Student one per
    sample and three in all (the outputs are NaN otherwise)."""
    if kind == ST_T_WELCH:
        return n1 >= 2 and n2 >= 2
    return n1 >= 1 and n2 >= 1 and n1 + n2 >= 3


@always_inline
def st_t_two(kind: Int, m1: Float32, v1: Float32, n1: Int, m2: Float32, v2: Float32,
             n2: Int) -> SIMD[DType.float32, 4]:
    """(0, degrees of freedom, standard error, estimate) of two samples from their means, variances (ddof 1; Yuen's
    winsorized variances with the h counts as sizes) and sizes. ST_T_WELCH (SciPy's `_unequal_var_ttest_denom`):
    se = sqrt(v1/n1 + v2/n2), dof Welch-Satterthwaite (`rg_welch_dof`, scale-free; 1 where it is 0/0, SciPy's); ST_T_STUDENT
    (`_equal_var_ttest_denom`): dof n1 + n2 - 2, the pooled variance (a one-value sample's variance taken as 0).
    The ONE body of the two-sample statistic: the asymptotic score (`st_t_score_unit`) and every resampled
    statistic of the permutation and Monte Carlo nulls (`st_r_t_unit`)."""
    var est = sub(m1, m2)
    var den: Float32
    var dof: Float32
    if kind == ST_T_WELCH:
        var e1 = div(v1, _f32(n1))
        var e2 = div(v2, _f32(n2))
        var s = add(e1, e2)
        den = sqrtf(s)
        dof = rg_welch_dof(e1, e2, n1, n2)
        if is_nan(dof):
            dof = Float32(1)
    else:
        var w1 = v1 if n1 > 1 else Float32(0)
        var w2 = v2 if n2 > 1 else Float32(0)
        dof = _f32(n1 + n2 - 2)
        var svar = div(add(mul(_f32(n1 - 1), w1), mul(_f32(n2 - 1), w2)), dof)
        den = sqrtf(mul(svar, add(div(Float32(1), _f32(n1)), div(Float32(1), _f32(n2)))))
    # the statistic itself is div(est, den), formed by the caller (the asymptotic score once per feature, as before)
    var r = SIMD[DType.float32, 4](0)
    r[1] = dof
    r[2] = den
    r[3] = est
    return r


def st_t_score_unit(t: Int, f: FP, q: IP):
    """q = [START, STATS, NANS, OUT, d, FLAGS, POP, KIND, H, PS]; t = feature c. OUT: five blocks of d words, the t
    statistic, (block 1 left to the door: the float64 p-value), the degrees of freedom, the standard error, the estimate.

    KIND ST_T_WELCH (SciPy's `_unequal_var_ttest_denom`): se = sqrt(v1/n1 + v2/n2), dof Welch-Satterthwaite
    (`rg_welch_dof`, scale-free; 1 where it is 0/0, SciPy's); ST_T_STUDENT (`_equal_var_ttest_denom`): dof n1 + n2 - 2, the
    pooled variance (a one-value sample's variance taken as 0); ST_T_ONE (ttest_1samp, ttest_rel's differences):
    se = sqrt(v/n), dof n - 1, t = (mean - POP[c*PS]) / se (PS 0: one popmean for every feature; POP < 0: 0) and
    the estimate the sample mean (SciPy's `TtestResult(..., estimate=mean)`, whose confidence interval is centred on
    it; ttest_rel's mean of the differences).
    H >= 0: Yuen's h counts (ST_TRIM_STATS)
    replace the sizes. t = estimate / se (ST_T_ONE: (estimate - popmean) / se); the door forms the p-value from t and the degrees of freedom (Student's tail by the
    alternative, core/tails64.mojo). A NaN in the feature under 'propagate', or too few values, gives NaN outputs."""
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
    var diff: Float32
    var den: Float32
    var dof: Float32
    if kind == ST_T_ONE:
        if n1 < 2:
            _put_nan(f, out, d, c, 5)
            return
        var pop = Float32(0)
        if p(q, 6) >= 0:
            pop = ld(f, p(q, 6) + c * p(q, 9))
        # SciPy's ttest_1samp: t from mean - popmean, the estimate the mean itself (it published mean - popmean
        # before, and its confidence interval was shifted by -popmean with it)
        est = m1
        diff = sub(m1, pop)
        den = sqrtf(div(v1, _f32(n1)))
        dof = _f32(n1 - 1)
    else:
        # Welch's and Student's two-sample statistic: `st_t_two`, the one body this unit and the resampling nulls
        # (`st_r_t_unit`) share (lane stats-resample-1 moved the two arms there, operations and order unchanged)
        if not st_t_sizes_ok(kind, n1, n2):
            _put_nan(f, out, d, c, 5)
            return
        var two = st_t_two(kind, m1, v1, n1, m2, v2, n2)
        dof = two[1]
        den = two[2]
        est = two[3]
        diff = est
    var tv = div(diff, den)
    st(f, out + c, tv)
    st(f, out + 2 * d + c, dof)
    st(f, out + 3 * d + c, den)
    st(f, out + 4 * d + c, est)


# ---------------------------------------------------------------- the sample route (lane devices-gaps-a)
#
# THE SAMPLE ROUTE (lane devices-gaps-a, 2026-11-29). The units above run one thread per FEATURE, each walking
# its feature's n samples (the gather, a heap sort per segment, the rank walk, the moment folds): right when the
# features fill the machine, but the 1-D API (d = 1) ran on ONE GPU thread. The builders
# (x_prep/stats_tests_run.mojo `st_par_chunk`) take this route instead when the shape says the features cannot
# fill the device (d below ST_PAR_FEATURES) and a feature is long (n at least ST_PAR_MIN_SAMPLES); the rule reads
# the shape only, so every column (each GPU and the host) runs the same stages and holds the same words. Here the
# units are (feature, chunk of ST_PAR_CHUNK samples):
#   sort        each sample's values through the lane's parallel column sort (`sort_cols`, op 0: the device's
#               bitonic / radix sort, the host's split column sort), canonical words, NaN last, so the first m
#               words of a sorted column are the feature's sorted non-NaN values (the per-feature route's sorted
#               segments, word for word) and m is found by one binary search (`_nonnan`);
#   partials    each chunk forms its part of the exact integer sums (doubled ranks by binary searches in the
#               sorted samples, counts) and of the float folds (tie terms, sums, squared deviations), its samples
#               ascending, into one ST_PREC-word record;
#   fold        `st_p_fold_unit` folds the records in groups of W, groups ascending, level after level until one
#               record per feature is left: a fixed tree set by the shape alone;
#   finish      one thread per feature writes the per-feature route's words (START, NANS, R2T, SR, STATS, H), so
#               the score units, the flags and the float64 tails are the same functions on both routes.
# The integers are the per-feature route's exactly; a float fold's order is the tree's, so the two ROUTES can
# differ in the last bit of a tie sum or a moment (one route per shape: every column agrees).

#: words of one partial record: six 64-bit integers (two int words each) at 0, 2, .. 10, four float words at 12 .. 15
comptime ST_PREC = 16
comptime _RF = 12


@always_inline
def _rec_put(f: FP, at: Int, i0: Int, i1: Int, i2: Int, i3: Int, i4: Int, i5: Int, f0: Float32, f1: Float32,
             f2: Float32, f3: Float32):
    _sti64(f, at, i0)
    _sti64(f, at + 2, i1)
    _sti64(f, at + 4, i2)
    _sti64(f, at + 6, i3)
    _sti64(f, at + 8, i4)
    _sti64(f, at + 10, i5)
    st(f, at + _RF, f0)
    st(f, at + _RF + 1, f1)
    st(f, at + _RF + 2, f2)
    st(f, at + _RF + 3, f3)


@always_inline
def _nonnan(f: FP, base: Int, n: Int) -> Int:
    """The non-NaN words of a column sorted by `key` (NaN last): the first NaN's position (a binary search)."""
    var lo = 0
    var hi = n
    while lo < hi:
        var mid = (lo + hi) // 2
        if is_nan(raw(f, base + mid)):
            hi = mid
        else:
            lo = mid + 1
    return lo


@always_inline
def _tie_term(run: Int) -> Float32:
    """(t - 1) t (t + 1) of a run of t tied values, in float32 (the per-feature route's term, operation for operation)."""
    var ft = _f32(run)
    return mul(mul(sub(ft, Float32(1)), ft), add(ft, Float32(1)))


def st_p_copy_unit(t: Int, f: FP, q: IP):
    """q = [X, n, si, sc, T, d]; t = i*d + c. T[i*d + c] = X[i*si + c*sc] (the raw word): an operand whose samples
    are not rows of a d-wide matrix laid out for `sort_cols`."""
    var d = p(q, 5)
    var i = t // d
    var c = t - i * d
    f.unsafe_store(p(q, 4) + t, raw(f, p(q, 0) + i * p(q, 2) + c * p(q, 3)))


def st_p_diff_unit(t: Int, f: FP, q: IP):
    """q = [X, n, xsi, xsc, Y, ysi, ysc, A, D, d, ZDROP]; t = i*d + c. `st_gather1_unit`'s value of sample i (x, or
    the paired difference x - y, `canon`) without the compaction: D[c*n + i] = the value (NaN kept), A[i*d + c] =
    its |d|, or NaN when it is left out (a NaN, or a zero under ZDROP), the layout `sort_cols` reads."""
    var n = p(q, 1)
    var d = p(q, 9)
    var i = t // d
    var c = t - i * d
    var v = canon(ld(f, p(q, 0) + i * p(q, 2) + c * p(q, 3)))
    var y = p(q, 4)
    if y >= 0:
        v = canon(sub(v, ld(f, y + i * p(q, 5) + c * p(q, 6))))
    st(f, p(q, 8) + c * n + i, v)
    if is_nan(v) or (v == Float32(0) and p(q, 10) != 0):
        st(f, p(q, 7) + t, canonical_nan())
    else:
        st(f, p(q, 7) + t, abs(v))


def st_p_rank_unit(t: Int, f: FP, q: IP):
    """q = [SX, nx, SY, ny, REC, CH, nch, TIE]; t = c*nch + k. SX[c*nx ..], SY[c*ny ..]: the two samples of feature
    c sorted (`sort_cols`, NaN last). Chunk k of the pooled positions (x's sorted positions, then, with TIE, y's):
    an x value v of the m0 non-NaN adds twice its average rank, 2 (lx + ly) + t + 1 (lx, ly the words below v in
    each sample, t its tied count over both: four binary searches), to I0; the first word of each run of tied
    pooled values (an x run start, or a y run start whose value x lacks) adds its tie term to F0, positions
    ascending. REC[(c*nch + k)*ST_PREC ..] = the record."""
    var nx = p(q, 1)
    var ny = p(q, 3)
    var ch = p(q, 5)
    var nch = p(q, 6)
    var tie = p(q, 7) != 0
    var c = t // nch
    var k = t - c * nch
    var sx = p(q, 0) + c * nx
    var sy = p(q, 2) + c * ny
    var m0 = _nonnan(f, sx, nx)
    var m1 = _nonnan(f, sy, ny)
    var pooled = nx + (ny if tie else 0)
    var lo = k * ch
    var hi = min(pooled, lo + ch)
    var own = 0
    var ties = Float32(0)
    for pos in range(lo, hi):
        if pos < nx:
            if pos >= m0:
                continue
            var v = ld(f, sx + pos)
            var lx = _lower(f, sx, m0, v)
            var ux = _upper(f, sx, m0, v)
            var ly = _lower(f, sy, m1, v)
            var uy = _upper(f, sy, m1, v)
            var run = (ux - lx) + (uy - ly)
            own += 2 * (lx + ly) + run + 1
            if tie and pos == lx and run > 1:
                ties = add(ties, _tie_term(run))
        else:
            var j = pos - nx
            if j >= m1:
                continue
            var v = ld(f, sy + j)
            var ly = _lower(f, sy, m1, v)
            if j != ly:
                continue
            if _upper(f, sx, m0, v) != _lower(f, sx, m0, v):
                continue
            var run = _upper(f, sy, m1, v) - ly
            if run > 1:
                ties = add(ties, _tie_term(run))
    _rec_put(f, p(q, 4) + t * ST_PREC, own, 0, 0, 0, 0, 0, ties, Float32(0), Float32(0), Float32(0))


def st_p_fold_unit(t: Int, f: FP, q: IP):
    """q = [SRC, cnt, DST, W, ng]; t = c*ng + g. DST record c*ng + g = the fold of SRC records c*cnt + [g*W,
    min(cnt, g*W + W)), ascending: the six integers added exactly, the four floats folded in that order."""
    var cnt = p(q, 1)
    var w = p(q, 3)
    var ng = p(q, 4)
    var c = t // ng
    var g = t - c * ng
    var src = p(q, 0) + c * cnt * ST_PREC
    var lo = g * w
    var hi = min(cnt, lo + w)
    var i0 = 0
    var i1 = 0
    var i2 = 0
    var i3 = 0
    var i4 = 0
    var i5 = 0
    var f0 = Float32(0)
    var f1 = Float32(0)
    var f2 = Float32(0)
    var f3 = Float32(0)
    for r in range(lo, hi):
        var at = src + r * ST_PREC
        i0 += _ldi64(f, at)
        i1 += _ldi64(f, at + 2)
        i2 += _ldi64(f, at + 4)
        i3 += _ldi64(f, at + 6)
        i4 += _ldi64(f, at + 8)
        i5 += _ldi64(f, at + 10)
        f0 = add(f0, ld(f, at + _RF))
        f1 = add(f1, ld(f, at + _RF + 1))
        f2 = add(f2, ld(f, at + _RF + 2))
        f3 = add(f3, ld(f, at + _RF + 3))
    _rec_put(f, p(q, 2) + t * ST_PREC, i0, i1, i2, i3, i4, i5, f0, f1, f2, f3)


def st_p_rs_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, SX, nx, SY, ny, START, NANS, R2T, TIE]; t = c. The rank sums' words of the per-feature route from
    feature c's folded record: START[3c ..] = [0, m0, m0 + m1], NANS[c], twice x's rank sum at R2T + 4c (a 64-bit
    integer) and, with TIE, the tie sum at R2T + 4c + 2."""
    var nx = p(q, 2)
    var ny = p(q, 4)
    var m0 = _nonnan(f, p(q, 1) + t * nx, nx)
    var m1 = _nonnan(f, p(q, 3) + t * ny, ny)
    var sb = p(q, 5) + 3 * t
    sti(f, sb, 0)
    sti(f, sb + 1, m0)
    sti(f, sb + 2, m0 + m1)
    sti(f, p(q, 6) + t, (nx - m0) + (ny - m1))
    var rec = p(q, 0) + t * ST_PREC
    var at = p(q, 7) + 4 * t
    _sti64(f, at, _ldi64(f, rec))
    if p(q, 8) != 0:
        st(f, at + 2, ld(f, rec + _RF))


def st_p_srank_unit(t: Int, f: FP, q: IP):
    """q = [D, SA, n, REC, CH, nch, ZDROP, ZMODE]; t = c*nch + k, after SA's column c (the kept |d|, NaN last)
    is sorted. Chunk k of the samples i: a NaN d counts in I3, a zero in I4; a kept d adds its doubled rank (two
    binary searches in the m sorted |d|, `st_signed_rank_unit`'s lo + hi + 1) to I0 (d > 0), I1 (d < 0) or I2
    (d == 0). The same chunk of SORTED positions j < m: a run start of tied |d| adds 1 to I5 when the run ties
    and its tie term to F0 ('pratt' leaves the zeros' run out), positions ascending."""
    var n = p(q, 2)
    var ch = p(q, 4)
    var nch = p(q, 5)
    var zdrop = p(q, 6) != 0
    var pratt = p(q, 7) == ST_Z_PRATT
    var c = t // nch
    var k = t - c * nch
    var dcol = p(q, 0) + c * n
    var acol = p(q, 1) + c * n
    var m = _nonnan(f, acol, n)
    var lo = k * ch
    var hi = min(n, lo + ch)
    var sp = 0
    var sn = 0
    var sz = 0
    var nanc = 0
    var nz = 0
    var runs = 0
    var ties = Float32(0)
    for i in range(lo, hi):
        var v = ld(f, dcol + i)
        if is_nan(v):
            nanc += 1
        else:
            var zero = v == Float32(0)
            if zero:
                nz += 1
            if not (zero and zdrop):
                var av = abs(v)
                var tw = _lower(f, acol, m, av) + _upper(f, acol, m, av) + 1
                if v > Float32(0):
                    sp += tw
                elif v < Float32(0):
                    sn += tw
                else:
                    sz += tw
        if i < m:
            var a = ld(f, acol + i)
            if i == 0 or ld(f, acol + i - 1) != a:
                var run = _upper(f, acol, m, a) - i
                if run > 1:
                    runs += 1
                    if not (pratt and a == Float32(0)):
                        ties = add(ties, _tie_term(run))
    _rec_put(f, p(q, 3) + t * ST_PREC, sp, sn, sz, nanc, nz, runs, ties, Float32(0), Float32(0), Float32(0))


def st_p_sr_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, n, SR, START, NANS, NZ, ZDROP]; t = c. `st_signed_rank_unit`'s and `st_gather1_unit`'s words from
    feature c's folded record: SR[8c ..] (S+, S-, S0, the tie sum, whether a run ties), START[2c ..] = [0, m],
    NANS[c], NZ[c]; m = n less the NaNs and, under ZDROP, the zeros."""
    var rec = p(q, 0) + t * ST_PREC
    var nanc = _ldi64(f, rec + 6)
    var nz = _ldi64(f, rec + 8)
    var m = p(q, 1) - nanc - (nz if p(q, 6) != 0 else 0)
    var o = p(q, 2) + ST_SR_WORDS * t
    _sti64(f, o, _ldi64(f, rec))
    _sti64(f, o + 2, _ldi64(f, rec + 2))
    _sti64(f, o + 4, _ldi64(f, rec + 4))
    st(f, o + 6, ld(f, rec + _RF))
    sti(f, o + 7, 1 if _ldi64(f, rec + 10) > 0 else 0)
    var sb = p(q, 3) + 2 * t
    sti(f, sb, 0)
    sti(f, sb + 1, m)
    sti(f, p(q, 4) + t, nanc)
    sti(f, p(q, 5) + t, nz)


@always_inline
def _t_value(f: FP, q: IP, c: Int, pos: Int, one: Bool) -> Float32:
    """Pooled position pos of feature c for the t-test partials (q = [X, nx, xsi, xsc, Y, ny, ysi, ysc, ..]): an
    x sample (pos < nx), or a y sample; with `one`, the one-sample value x (Y < 0) or the difference x - y, as
    `st_gather1_unit` forms it. `canon` either way, as the gathers store it."""
    var nx = p(q, 1)
    if pos < nx:
        var v = canon(ld(f, p(q, 0) + pos * p(q, 2) + c * p(q, 3)))
        if one and p(q, 4) >= 0:
            v = canon(sub(v, ld(f, p(q, 4) + pos * p(q, 6) + c * p(q, 7))))
        return v
    var j = pos - nx
    return canon(ld(f, p(q, 4) + j * p(q, 6) + c * p(q, 7)))


@always_inline
def _mean_of(s: Float32, m: Int) -> Float32:
    """`_rg_stats`' mean: the sum over m values, 0 for no value."""
    if m > 0:
        return div(s, _f32(m))
    return Float32(0)


def st_p_tsum_unit(t: Int, f: FP, q: IP):
    """q = [X, nx, xsi, xsc, Y, ny, ysi, ysc, REC, CH, nch, ONE]; t = c*nch + k. The t-tests' first pass over chunk
    k of the pooled samples (x's, then y's; ONE: x or the differences x - y alone): the non-NaN count of x in I0,
    of y in I1, the NaNs in I2, the sums of the non-NaN values in F0 (x) and F1 (y), samples ascending."""
    var nx = p(q, 1)
    var ch = p(q, 9)
    var nch = p(q, 10)
    var one = p(q, 11) != 0
    var c = t // nch
    var k = t - c * nch
    var pooled = nx + (0 if one else p(q, 5))
    var lo = k * ch
    var hi = min(pooled, lo + ch)
    var mx = 0
    var my = 0
    var nanc = 0
    var sx = Float32(0)
    var sy = Float32(0)
    for pos in range(lo, hi):
        var v = _t_value(f, q, c, pos, one)
        if is_nan(v):
            nanc += 1
        elif pos < nx:
            mx += 1
            sx = add(sx, v)
        else:
            my += 1
            sy = add(sy, v)
    _rec_put(f, p(q, 8) + t * ST_PREC, mx, my, nanc, 0, 0, 0, sx, sy, Float32(0), Float32(0))


def st_p_tss_unit(t: Int, f: FP, q: IP):
    """q = [X, nx, xsi, xsc, Y, ny, ysi, ysc, REC, CH, nch, ONE, R1]; t = c*nch + k. The second pass: the squared
    deviations of the non-NaN values about the means of feature c's first-pass record R1[c] (`_mean_of`), x's in
    F0 and y's in F1, samples ascending."""
    var nx = p(q, 1)
    var ch = p(q, 9)
    var nch = p(q, 10)
    var one = p(q, 11) != 0
    var c = t // nch
    var k = t - c * nch
    var r1 = p(q, 12) + c * ST_PREC
    var meanx = _mean_of(ld(f, r1 + _RF), _ldi64(f, r1))
    var meany = _mean_of(ld(f, r1 + _RF + 1), _ldi64(f, r1 + 2))
    var pooled = nx + (0 if one else p(q, 5))
    var lo = k * ch
    var hi = min(pooled, lo + ch)
    var ssx = Float32(0)
    var ssy = Float32(0)
    for pos in range(lo, hi):
        var v = _t_value(f, q, c, pos, one)
        if is_nan(v):
            continue
        if pos < nx:
            var e = sub(v, meanx)
            ssx = add(ssx, mul(e, e))
        else:
            var e = sub(v, meany)
            ssy = add(ssy, mul(e, e))
    _rec_put(f, p(q, 8) + t * ST_PREC, 0, 0, 0, 0, 0, 0, ssx, ssy, Float32(0), Float32(0))


def st_p_t_fin_unit(t: Int, f: FP, q: IP):
    """q = [R1, R2, START, NANS, STATS, d]; t = c. `_rg_stats[True]`'s words (a group against a reference group)
    from feature c's two folded records: STATS mean, variance (ddof 1; 0 below two values) of x, then of y (the
    reference; 0, 0 for a one-sample test), START[3c ..] = [0, m0, m0 + m1], NANS[c]."""
    var d = p(q, 5)
    var r1 = p(q, 0) + t * ST_PREC
    var r2 = p(q, 1) + t * ST_PREC
    var m0 = _ldi64(f, r1)
    var m1 = _ldi64(f, r1 + 2)
    var stats = p(q, 4)
    var vx = Float32(0)
    if m0 > 1:
        vx = div(ld(f, r2 + _RF), _f32(m0 - 1))
    var vy = Float32(0)
    if m1 > 1:
        vy = div(ld(f, r2 + _RF + 1), _f32(m1 - 1))
    st(f, stats + t, _mean_of(ld(f, r1 + _RF), m0))
    st(f, stats + d + t, vx)
    st(f, stats + 2 * d + t, _mean_of(ld(f, r1 + _RF + 1), m1))
    st(f, stats + 3 * d + t, vy)
    var sb = p(q, 2) + 3 * t
    sti(f, sb, 0)
    sti(f, sb + 1, m0)
    sti(f, sb + 2, m0 + m1)
    sti(f, p(q, 3) + t, _ldi64(f, r1 + 4))


@always_inline
def _winsor(f: FP, col: Int, i: Int, g: Int, m: Int) -> Float32:
    """Sorted position i of a sample of m with its g lowest and g highest words replaced (Yuen's winsorizing)."""
    return ld(f, col + min(max(i, g), m - g - 1))


def st_p_trim1_unit(t: Int, f: FP, q: IP):
    """q = [SX, nx, SY, ny, GT, REC, CH, nch]; t = c*nch + k, both samples sorted (`sort_cols`, NaN last). Yuen's
    first pass over chunk k of the pooled sorted positions: with m a sample's non-NaN words and g = GT[m], the
    trimmed sum of [g, m - g) and the winsorized sum of [0, m) (`_winsor`), x's in F0, F1 and y's in F2, F3."""
    var nx = p(q, 1)
    var ny = p(q, 3)
    var ch = p(q, 6)
    var nch = p(q, 7)
    var c = t // nch
    var k = t - c * nch
    var sx = p(q, 0) + c * nx
    var sy = p(q, 2) + c * ny
    var m0 = _nonnan(f, sx, nx)
    var m1 = _nonnan(f, sy, ny)
    var g0 = ldi(f, p(q, 4) + m0)
    var g1 = ldi(f, p(q, 4) + m1)
    var lo = k * ch
    var hi = min(nx + ny, lo + ch)
    var tx = Float32(0)
    var wx = Float32(0)
    var ty = Float32(0)
    var wy = Float32(0)
    for pos in range(lo, hi):
        if pos < nx:
            if pos >= m0:
                continue
            if pos >= g0 and pos < m0 - g0:
                tx = add(tx, ld(f, sx + pos))
            wx = add(wx, _winsor(f, sx, pos, g0, m0))
        else:
            var j = pos - nx
            if j >= m1:
                continue
            if j >= g1 and j < m1 - g1:
                ty = add(ty, ld(f, sy + j))
            wy = add(wy, _winsor(f, sy, j, g1, m1))
    _rec_put(f, p(q, 5) + t * ST_PREC, 0, 0, 0, 0, 0, 0, tx, wx, ty, wy)


def st_p_trim2_unit(t: Int, f: FP, q: IP):
    """q = [SX, nx, SY, ny, GT, REC, CH, nch, R1]; t = c*nch + k. Yuen's second pass: the squared deviations of the
    winsorized words about the winsorized mean (R1's winsorized sum over m), x's in F0 and y's in F1."""
    var nx = p(q, 1)
    var ny = p(q, 3)
    var ch = p(q, 6)
    var nch = p(q, 7)
    var c = t // nch
    var k = t - c * nch
    var sx = p(q, 0) + c * nx
    var sy = p(q, 2) + c * ny
    var m0 = _nonnan(f, sx, nx)
    var m1 = _nonnan(f, sy, ny)
    var g0 = ldi(f, p(q, 4) + m0)
    var g1 = ldi(f, p(q, 4) + m1)
    var r1 = p(q, 8) + c * ST_PREC
    var wmx = _mean_of(ld(f, r1 + _RF + 1), m0)
    var wmy = _mean_of(ld(f, r1 + _RF + 3), m1)
    var lo = k * ch
    var hi = min(nx + ny, lo + ch)
    var ssx = Float32(0)
    var ssy = Float32(0)
    for pos in range(lo, hi):
        if pos < nx:
            if pos >= m0:
                continue
            var e = sub(_winsor(f, sx, pos, g0, m0), wmx)
            ssx = add(ssx, mul(e, e))
        else:
            var j = pos - nx
            if j >= m1:
                continue
            var e = sub(_winsor(f, sy, j, g1, m1), wmy)
            ssy = add(ssy, mul(e, e))
    _rec_put(f, p(q, 5) + t * ST_PREC, 0, 0, 0, 0, 0, 0, ssx, ssy, Float32(0), Float32(0))


def st_p_trim_fin_unit(t: Int, f: FP, q: IP):
    """q = [SX, nx, SY, ny, GT, R1, R2, START, NANS, STATS, d, H]; t = c. `st_trim_stats_unit`'s words from feature
    c's folded records: per sample the trimmed mean (the trimmed sum over h = m - 2g) and the winsorized variance
    (ddof 2g + 1), NaN for an empty sample; H[c], H[d + c] the two h; START[3c ..] = [0, m0, m0 + m1], NANS[c]."""
    var nx = p(q, 1)
    var ny = p(q, 3)
    var d = p(q, 10)
    var r1 = p(q, 5) + t * ST_PREC
    var r2 = p(q, 6) + t * ST_PREC
    var stats = p(q, 9)
    var m0 = _nonnan(f, p(q, 0) + t * nx, nx)
    var m1 = _nonnan(f, p(q, 2) + t * ny, ny)
    for s in range(2):  # small-loop(the two samples of one feature)
        var m = m0 if s == 0 else m1
        var mean = canonical_nan()
        var var_ = canonical_nan()
        var h = 0
        if m > 0:
            var g = ldi(f, p(q, 4) + m)
            h = m - 2 * g
            mean = div(ld(f, r1 + _RF + 2 * s), _f32(h))
            var_ = div(ld(f, r2 + _RF + s), _f32(m - 2 * g - 1))
        st(f, stats + 2 * s * d + t, mean)
        st(f, stats + (2 * s + 1) * d + t, var_)
        sti(f, p(q, 11) + s * d + t, h)
    var sb = p(q, 7) + 3 * t
    sti(f, sb, 0)
    sti(f, sb + 1, m0)
    sti(f, sb + 2, m0 + m1)
    sti(f, p(q, 8) + t, (nx - m0) + (ny - m1))


# ---------------------------------------------------------------- the resampling methods (lane stats-resample-1)
#
# THE RESAMPLING METHODS (lane stats-resample-1, 2026-11-29): `method=PermutationMethod(...)` of mannwhitneyu,
# wilcoxon and ttest_ind, `method=MonteCarloMethod(...)` of ttest_ind (SciPy 1.18 `stats/_resampling.py`
# `permutation_test` :2060-2153 and `monte_carlo_test` :795-1012, `_mannwhitneyu.py:520-527`, `_wilcoxon.py:268-273`,
# `_stats_py.py:6848-6866`). Each resample's statistic is the test's OWN statistic, by the asymptotic path's
# bodies: the doubled pooled midranks of the rank sums (lo + hi + 1, as `st_signed_rank_unit` and `st_p_rank_unit`
# form them), the signed doubled ranks, and the two-sample t of `st_t_two` (Yuen's samples by `st_yuen_of`, or the
# same fold over a replicate's members). The draws are the resample family's position map
# (resample/checks/index_map.mojo, DEVIATION 1690 there: a pure function of (key, replicate, position)), so a
# replicate's arrangement is the same on every device and the host, whatever the launch or the worker count.
#   operand  ST_R_W2 (Mann-Whitney: each pooled position's doubled midrank) or ST_R_SW (Wilcoxon: each difference's
#            signed doubled rank), units (feature, position), once per call;
#   null     ST_R_IND / ST_R_FLIP / ST_R_T: units (feature, chunk of RCH replicates): EVERY resample of every
#            feature in this ONE launch; a unit counts its replicates at or below / at or above the observed
#            statistic into a record [le, ge, count, exact] (exact -1: a NaN feature);
#   finish   ST_R_FIN: per feature, the records added (integers: any order gives the same words) into SciPy's
#            p-value as a count over a total (THE TAIL WORDS of the rank tests; the t-tests' four words per feature).
# Arrangements. An independent-sample null with C(N, n1) <= n_resamples (SciPy `_calculate_null_both`) enumerates
# every split (replicate r is the r-th n1-subset in lexicographic order, exact integer unranking) and drops the +1;
# else replicate r keeps a uniform n1-subset of the N pooled positions by selection sampling (pooled position j of
# feature c joins when `draw_row_index(key, r, c*L + j, left) < need`, exact integers). A sign-flip null with 2^n <=
# n_resamples (n the feature's samples, zeros included, SciPy's `d.shape[-1]`) enumerates the sign patterns of the
# nonzero differences (a zero difference flips to itself: every count over the 2^n patterns is the count over these
# times one power of two, so the float64 ratio is the same); else each difference flips by `draw_pair_flip`. Monte
# Carlo draws every value as a standard normal (SciPy's `rvs` for ttest_ind, rng.normal: the t statistic does not
# depend on location or scale) by the neural stream's Box-Muller body (core/philox_neural.mojo
# `neural_normal_words`) on the position's two Philox words.
# P-values (`_resampling.py:2101-2153`; monte_carlo_test the same with adj 1): less = (#{null <= obs + gamma} + adj)
# / (n + adj), greater with null >= obs - gamma, two-sided twice the smaller, clipped to 1; adj 0 for an enumerated
# null, else 1; gamma = 100 eps |obs| for the float32 t (eps = 2^-23, SciPy's rule for a float32 statistic). The rank
# statistics are exact integers compared exactly (SciPy's float64 gamma separates no two of its half-integer values).

#: replicates per null unit: a launch-cost size (enough per thread to cover its setup, few enough that one feature's
#: 9999 resamples fill hundreds of threads); the builder raises it only to bound the Monte Carlo trimmed scratch
comptime ST_R_CHUNK = 16
#: words of one null record: [le, ge, count, exact]
comptime ST_R_REC = 4
#: 100 eps of float32: SciPy's relative tolerance for a float32 statistic
comptime ST_R_GAMMA = Float32(1.1920928955078125e-05)
#: THE PARAMETER BLOCK of the null units (int words, the builder's `put_ints`), by index
comptime ST_RP_R = 0
comptime ST_RP_USER = 1
comptime ST_RP_KLO = 2
comptime ST_RP_KHI = 3
comptime ST_RP_RCH = 4
comptime ST_RP_NCH = 5
comptime ST_RP_L = 6
comptime ST_RP_D = 7
comptime ST_RP_MODE = 8
comptime ST_RP_KIND = 9
comptime ST_RP_OMIT = 10
comptime ST_RP_NX = 11
comptime ST_RP_XSI = 12
comptime ST_RP_XSC = 13
comptime ST_RP_NY = 14
comptime ST_RP_YSI = 15
comptime ST_RP_YSC = 16
comptime ST_RP_TRIM = 17
comptime ST_RP_XS = 18
comptime ST_RP_YS = 19
comptime ST_RP_YREL = 20
comptime ST_RP_WORDS = 21
#: ST_RP_MODE: a permutation null, or Monte Carlo
comptime ST_R_PERM = 0
comptime ST_R_MC = 1


@always_inline
def _rkey(f: FP, prm: Int) -> UInt64:
    """The stream key of the call (the builder's `resample_key(seed, kind)`, two int words)."""
    return key_join(Int32(ldi(f, prm + ST_RP_KLO)), Int32(ldi(f, prm + ST_RP_KHI)))


@always_inline
def _rec4(f: FP, at: Int, le: Int, ge: Int, cnt: Int, exact: Int):
    sti(f, at, le)
    sti(f, at + 1, ge)
    sti(f, at + 2, cnt)
    sti(f, at + 3, exact)


def st_binom_upto(big: Int, m: Int, bound: Int) -> Int:
    """C(big + m, m) when it is at most `bound`, else -1: `st_binom`'s exact steps, each product tested before it is
    formed (the steps grow, so the first one past the bound ends it); `bound` below 2^31."""
    var total = 1
    for i in range(1, m + 1):  # driver-loop: over the smaller sample's size, sizes only; stops past the bound
        var g = _gcd(total, i)
        var a = total // g
        var b = (big + i) // (i // g)
        if a > bound // b:
            return -1
        total = a * b
    return total


struct _Pick(Movable):
    """Replicate r's first-group membership of N pooled positions, one position at a time, ascending. Mode 1: the
    r-th n1-subset in lexicographic order (a position taken first), by exact integer unranking (`c` = C(left - 1,
    need - 1), the subsets left that take this position); mode 0: selection sampling, the position joins when
    `draw_row_index(key, r, pos, left) < need` (every n1-subset equally likely, exact integers); mode 2: the observed
    split, the first n1 positions."""

    var mode: Int
    var key: UInt64
    var r: Int
    var pos: Int
    var need: Int
    var left: Int
    var rem: Int
    var c: Int

    def __init__(out self, mode: Int, key: UInt64, r: Int, pos0: Int, big: Int, k1: Int):
        self.mode = mode
        self.key = key
        self.r = r
        self.pos = pos0
        self.need = k1
        self.left = big
        self.rem = r
        self.c = 0
        if mode == 1 and k1 > 0:
            # C(big - 1, k1 - 1): at most the call's C(big, k1) <= n_resamples < 2^31
            self.c = st_binom(big - k1, k1 - 1)

    @always_inline
    def take(mut self) -> Bool:
        var m = False
        if self.need > 0:
            if self.mode == 2:
                m = True
            elif self.mode == 1:
                var a = self.left - 1
                if self.rem < self.c:
                    m = True
                    if a > 0:
                        self.c = self.c * (self.need - 1) // a
                else:
                    self.rem -= self.c
                    if a > 0:
                        self.c = self.c * (a - self.need + 1) // a
            else:
                m = Int(draw_row_index(self.key, self.r, self.pos, Int32(self.left))) < self.need
        if m:
            self.need -= 1
        self.left -= 1
        self.pos += 1
        return m


def st_r_w2_unit(t: Int, f: FP, q: IP):
    """q = [XS, XST, YS, YST, YREL, START, L, W]; t = c*L + j. Mann-Whitney's operand: W[c*L + j] (an int word) = twice
    the average rank of pooled position j of feature c among its m0 + m1 values (x's sorted run XS + c*XST, m0
    words, then y's sorted run YS + c*YST, plus m0 with YREL when both runs lie in one gathered column; START[3c ..] =
    [0, m0, m0 + m1]): lo + hi + 1 over both runs by four binary searches, the doubled rank of the asymptotic rank
    sums; 0 past the feature's values."""
    var l = p(q, 6)
    var c = t // l
    var j = t - c * l
    var sb = p(q, 5) + 3 * c
    var m0 = ldi(f, sb + 1) - ldi(f, sb)
    var m1 = ldi(f, sb + 2) - ldi(f, sb + 1)
    var xs = p(q, 0) + c * p(q, 1)
    var ys = p(q, 2) + c * p(q, 3)
    if p(q, 4) != 0:
        ys += m0
    var wv = 0
    if j < m0 + m1:
        var v: Float32
        if j < m0:
            v = ld(f, xs + j)
        else:
            v = ld(f, ys + j - m0)
        wv = _lower(f, xs, m0, v) + _upper(f, xs, m0, v) + _lower(f, ys, m1, v) + _upper(f, ys, m1, v) + 1
    sti(f, p(q, 7) + t, wv)


def st_r_sw_unit(t: Int, f: FP, q: IP):
    """q = [D, A, n, START, SAMPLE, ZDROP, W]; t = c*n + j. Wilcoxon's operand: W[c*n + j] (an int word) = the signed
    doubled rank of difference j of feature c, +-(lo + hi + 1) of |d| among the feature's m kept |d| (A + c*n, sorted;
    START[2c + 1] = m), 0 for a zero difference or a left-out sample. The per-feature route (SAMPLE 0) holds the m
    kept d at D + c*n; the sample route (SAMPLE 1) every sample's d (a NaN, or a zero under ZDROP, left out)."""
    var n = p(q, 2)
    var c = t // n
    var j = t - c * n
    var m = ldi(f, p(q, 3) + 2 * c + 1)
    var acol = p(q, 1) + c * n
    var keep: Bool
    var v = Float32(0)
    if p(q, 4) == 0:
        keep = j < m
        if keep:
            v = ld(f, p(q, 0) + c * n + j)
    else:
        v = ld(f, p(q, 0) + c * n + j)
        keep = not is_nan(v) and not (v == Float32(0) and p(q, 5) != 0)
    var wv = 0
    if keep and v != Float32(0):
        var av = abs(v)
        var tw = _lower(f, acol, m, av) + _upper(f, acol, m, av) + 1
        wv = tw if v > Float32(0) else -tw
    sti(f, p(q, 6) + t, wv)


def st_r_ind_unit(t: Int, f: FP, q: IP):
    """q = [PRM, W, START, NANS, REC]; t = c*nch + k. Mann-Whitney's permutation null over replicates [k*RCH, ..) of
    feature c: a replicate's statistic is the sum of W (ST_R_W2) over its first group (`_Pick`), twice U1 plus the
    constant n1 (n1 + 1), compared exactly with the observed sum over the first m0 positions. REC record t: [le, ge,
    count, exact]."""
    var prm = p(q, 0)
    var nch = ldi(f, prm + ST_RP_NCH)
    var c = t // nch
    var k = t - c * nch
    var at = p(q, 4) + ST_R_REC * t
    var sb = p(q, 2) + 3 * c
    var n1 = ldi(f, sb + 1) - ldi(f, sb)
    var n2 = ldi(f, sb + 2) - ldi(f, sb + 1)
    if (ldi(f, p(q, 3) + c) > 0 and ldi(f, prm + ST_RP_OMIT) == 0) or n1 < 1 or n2 < 1:
        _rec4(f, at, 0, 0, 0, -1)
        return
    var big = n1 + n2
    var l = ldi(f, prm + ST_RP_L)
    var w = p(q, 1) + c * l
    var obs = 0
    for j in range(n1):
        obs += ldi(f, w + j)
    var user = ldi(f, prm + ST_RP_USER)
    var nmax = st_binom_upto(max(n1, n2), min(n1, n2), user if user > 0 else ldi(f, prm + ST_RP_R))
    var exact = nmax > 0
    if not exact and user < 0:
        _rec4(f, at, 0, 0, 0, -1)
        return
    var limit = nmax if exact else user
    var rch = ldi(f, prm + ST_RP_RCH)
    var lo = k * rch
    var hi = min(limit, lo + rch)
    var key = _rkey(f, prm)
    var le = 0
    var ge = 0
    var cnt = 0
    for r in range(lo, hi):
        var pick = _Pick(1 if exact else 0, key, r, c * l, big, n1)
        var s = 0
        for j in range(big):
            if pick.take():
                s += ldi(f, w + j)
        if s <= obs:
            le += 1
        if s >= obs:
            ge += 1
        cnt += 1
    _rec4(f, at, le, ge, cnt, 1 if exact else 0)


def st_r_flip_unit(t: Int, f: FP, q: IP):
    """q = [PRM, W, NANS, REC, n]; t = c*nch + k. Wilcoxon's sign-flip null (`permutation_type='samples'`) over
    replicates [k*RCH, ..) of feature c: a replicate's statistic is the sum of |W| (ST_R_SW) over the differences
    positive after their flips, twice r+ less the zero split's constant, compared exactly with the observed sum of
    the positive W. Enumerated (2^n <= n_resamples, n the feature's non-NaN samples): bit b of r flips the b-th
    nonzero difference; else `draw_pair_flip(key, r, c*n + j)`."""
    var prm = p(q, 0)
    var nch = ldi(f, prm + ST_RP_NCH)
    var c = t // nch
    var k = t - c * nch
    var at = p(q, 3) + ST_R_REC * t
    var n = p(q, 4)
    var nanc = ldi(f, p(q, 2) + c)
    if nanc > 0 and ldi(f, prm + ST_RP_OMIT) == 0:
        _rec4(f, at, 0, 0, 0, -1)
        return
    var w = p(q, 1) + c * n
    var obs = 0
    var nzw = 0
    for j in range(n):
        var wv = ldi(f, w + j)
        if wv > 0:
            obs += wv
        if wv != 0:
            nzw += 1
    var nfull = n - nanc
    var user = ldi(f, prm + ST_RP_USER)
    var exact = user < 0 or (nfull < 31 and (1 << nfull) <= user)
    var limit = (1 << nzw) if exact else user
    var rch = ldi(f, prm + ST_RP_RCH)
    var lo = k * rch
    var hi = min(limit, lo + rch)
    var key = _rkey(f, prm)
    var le = 0
    var ge = 0
    var cnt = 0
    for r in range(lo, hi):
        var s = 0
        var b = 0
        for j in range(n):
            var wv = ldi(f, w + j)
            if wv == 0:
                continue
            var flip: Bool
            if exact:
                flip = ((r >> b) & 1) != 0
            else:
                flip = draw_pair_flip(key, r, c * n + j)
            b += 1
            if (wv > 0) != flip:
                s += abs(wv)
        if s <= obs:
            le += 1
        if s >= obs:
            ge += 1
        cnt += 1
    _rec4(f, at, le, ge, cnt, 1 if exact else 0)


@always_inline
def _var_of(ss: Float32, m: Int) -> Float32:
    """`_rg_stats`' variance: ddof 1, 0 below two values."""
    if m > 1:
        return div(ss, _f32(m - 1))
    return Float32(0)


def _rt_raw(f: FP, prm: Int, xb: Int, yb: Int, mode: Int, key: UInt64, r: Int, pos0: Int, n1: Int, n2: Int,
            kind: Int) -> Float32:
    """Replicate r's t over the raw samples of one feature (x's words from xb, then y's from yb, NaNs left out, in
    sample order: the per-feature route's gathered order), its first group by `_Pick` (mode 2: the observed split):
    two walks, the sums then the squared deviations about the group means, each re-deriving the same membership
    (nothing is stored per replicate), then `st_t_two`."""
    var nx = ldi(f, prm + ST_RP_NX)
    var xsi = ldi(f, prm + ST_RP_XSI)
    var ny = ldi(f, prm + ST_RP_NY)
    var ysi = ldi(f, prm + ST_RP_YSI)
    var big = n1 + n2
    var s1 = Float32(0)
    var s2 = Float32(0)
    var pick = _Pick(mode, key, r, pos0, big, n1)
    for i in range(nx + ny):
        var v = canon(ld(f, xb + i * xsi)) if i < nx else canon(ld(f, yb + (i - nx) * ysi))
        if is_nan(v):
            continue
        if pick.take():
            s1 = add(s1, v)
        else:
            s2 = add(s2, v)
    var mean1 = _mean_of(s1, n1)
    var mean2 = _mean_of(s2, n2)
    var q1 = Float32(0)
    var q2 = Float32(0)
    var again = _Pick(mode, key, r, pos0, big, n1)
    for i in range(nx + ny):
        var v = canon(ld(f, xb + i * xsi)) if i < nx else canon(ld(f, yb + (i - nx) * ysi))
        if is_nan(v):
            continue
        if again.take():
            var e = sub(v, mean1)
            q1 = add(q1, mul(e, e))
        else:
            var e = sub(v, mean2)
            q2 = add(q2, mul(e, e))
    if not st_t_sizes_ok(kind, n1, n2):
        return canonical_nan()
    var two = st_t_two(kind, mean1, _var_of(q1, n1), n1, mean2, _var_of(q2, n2), n2)
    return div(two[3], two[2])


@always_inline
def _merge_next(f: FP, xs: Int, ys: Int, m0: Int, m1: Int, mut i: Int, mut jy: Int, mut from_x: Bool) -> Float32:
    """The next word of the merged ascending walk of two sorted runs (x's first on a tie), advancing its run."""
    if i < m0 and (jy >= m1 or ld(f, xs + i) <= ld(f, ys + jy)):
        from_x = True
        i += 1
        return ld(f, xs + i - 1)
    from_x = False
    jy += 1
    return ld(f, ys + jy - 1)


def _rt_yuen(f: FP, xs: Int, ys: Int, ident: Bool, mode: Int, key: UInt64, r: Int, pos0: Int, n1: Int, n2: Int,
             g1: Int, g2: Int, kind: Int) -> Float32:
    """Replicate r's Yuen t of one feature from its two sorted runs (x's n1 words at xs, y's n2 at ys): the pooled
    values ascending by a merge walk, the first group by `_Pick` (`ident`: the observed split, the words from x's
    run), so each group's members come in ascending order and `st_yuen_of`'s fold is formed over them: walk 1 the
    trimmed sums and the winsorizing words (group positions g and m - g - 1), walk 2 the winsorized sums (or, at
    g = 0, the squared deviations), walk 3 the winsorized squared deviations; then `st_t_two` with the h counts."""
    var big = n1 + n2
    var h1 = n1 - 2 * g1
    var h2 = n2 - 2 * g2
    if not st_t_sizes_ok(kind, h1, h2):
        return canonical_nan()
    # walk 1: the trimmed sums [g, m - g) and the words at g and m - g - 1, members in ascending order
    var t1 = Float32(0)
    var t2 = Float32(0)
    var l1 = Float32(0)
    var u1 = Float32(0)
    var l2 = Float32(0)
    var u2 = Float32(0)
    var a1 = 0
    var a2 = 0
    var i = 0
    var jy = 0
    var from_x = False
    var pick = _Pick(mode, key, r, pos0, big, n1)
    for _ in range(big):
        var v = _merge_next(f, xs, ys, n1, n2, i, jy, from_x)
        var first = pick.take()
        if ident:
            first = from_x
        if first:
            if a1 >= g1 and a1 < n1 - g1:
                t1 = add(t1, v)
            if a1 == g1:
                l1 = v
            if a1 == n1 - g1 - 1:
                u1 = v
            a1 += 1
        else:
            if a2 >= g2 and a2 < n2 - g2:
                t2 = add(t2, v)
            if a2 == g2:
                l2 = v
            if a2 == n2 - g2 - 1:
                u2 = v
            a2 += 1
    var mean1 = div(t1, _f32(h1))
    var mean2 = div(t2, _f32(h2))
    # walk 2: at g = 0 the squared deviations about the mean; else the winsorized sum, g words at g first
    var w1 = Float32(0)
    var w2 = Float32(0)
    for _ in range(g1):
        w1 = add(w1, l1)
    for _ in range(g2):
        w2 = add(w2, l2)
    a1 = 0
    a2 = 0
    i = 0
    jy = 0
    var again = _Pick(mode, key, r, pos0, big, n1)
    for _ in range(big):
        var v = _merge_next(f, xs, ys, n1, n2, i, jy, from_x)
        var first = again.take()
        if ident:
            first = from_x
        if first:
            if g1 == 0:
                var e = sub(v, mean1)
                w1 = add(w1, mul(e, e))
            elif a1 >= g1 and a1 < n1 - g1:
                w1 = add(w1, v)
            a1 += 1
        else:
            if g2 == 0:
                var e = sub(v, mean2)
                w2 = add(w2, mul(e, e))
            elif a2 >= g2 and a2 < n2 - g2:
                w2 = add(w2, v)
            a2 += 1
    var ss1 = w1
    var ss2 = w2
    if g1 > 0 or g2 > 0:
        # walk 3: the winsorized squared deviations about the winsorized means, g words at each end
        var wm1 = div(_add_g(w1, u1, g1), _f32(n1))
        var wm2 = div(_add_g(w2, u2, g2), _f32(n2))
        var e1l = sub(l1, wm1)
        var e1h = sub(u1, wm1)
        var e2l = sub(l2, wm2)
        var e2h = sub(u2, wm2)
        var z1 = Float32(0)
        var z2 = Float32(0)
        for _ in range(g1):
            z1 = add(z1, mul(e1l, e1l))
        for _ in range(g2):
            z2 = add(z2, mul(e2l, e2l))
        a1 = 0
        a2 = 0
        i = 0
        jy = 0
        var third = _Pick(mode, key, r, pos0, big, n1)
        for _ in range(big):
            var v = _merge_next(f, xs, ys, n1, n2, i, jy, from_x)
            var first = third.take()
            if ident:
                first = from_x
            if first:
                if g1 > 0 and a1 >= g1 and a1 < n1 - g1:
                    var e = sub(v, wm1)
                    z1 = add(z1, mul(e, e))
                a1 += 1
            else:
                if g2 > 0 and a2 >= g2 and a2 < n2 - g2:
                    var e = sub(v, wm2)
                    z2 = add(z2, mul(e, e))
                a2 += 1
        for _ in range(g1):
            z1 = add(z1, mul(e1h, e1h))
        for _ in range(g2):
            z2 = add(z2, mul(e2h, e2h))
        if g1 > 0:
            ss1 = z1
        if g2 > 0:
            ss2 = z2
    var two = st_t_two(kind, mean1, div(ss1, _f32(n1 - 2 * g1 - 1)), h1, mean2, div(ss2, _f32(n2 - 2 * g2 - 1)), h2)
    return div(two[3], two[2])


@always_inline
def _add_g(s: Float32, v: Float32, g: Int) -> Float32:
    """s plus g additions of v, one at a time (`st_yuen_of`'s winsorized tail)."""
    var acc = s
    for _ in range(g):
        acc = add(acc, v)
    return acc


@always_inline
def _rt_normal(key: UInt64, r: Int, pos: Int) -> Float32:
    """The standard normal of replicate r at position pos: two words of the position's Philox stream through the
    neural stream's Box-Muller body."""
    var gen = PhiloxState.init(key, position_subsequence(UInt64(r), UInt64(pos)), UInt64(0))
    var x0 = gen.next_u32()
    var x1 = gen.next_u32()
    return neural_normal_words(x0, x1)


def _rt_mc(key: UInt64, r: Int, pos0: Int, n1: Int, n2: Int, kind: Int) -> Float32:
    """Replicate r's Monte Carlo t: n1 then n2 standard normals at positions pos0 .., two passes (the sums, then the
    squared deviations, every value drawn again), then `st_t_two`."""
    if not st_t_sizes_ok(kind, n1, n2):
        return canonical_nan()
    var s1 = Float32(0)
    var s2 = Float32(0)
    for i in range(n1):
        s1 = add(s1, _rt_normal(key, r, pos0 + i))
    for i in range(n2):
        s2 = add(s2, _rt_normal(key, r, pos0 + n1 + i))
    var mean1 = _mean_of(s1, n1)
    var mean2 = _mean_of(s2, n2)
    var q1 = Float32(0)
    var q2 = Float32(0)
    for i in range(n1):
        var e = sub(_rt_normal(key, r, pos0 + i), mean1)
        q1 = add(q1, mul(e, e))
    for i in range(n2):
        var e = sub(_rt_normal(key, r, pos0 + n1 + i), mean2)
        q2 = add(q2, mul(e, e))
    var two = st_t_two(kind, mean1, _var_of(q1, n1), n1, mean2, _var_of(q2, n2), n2)
    return div(two[3], two[2])


def _rt_mc_yuen(f: FP, scr: Int, key: UInt64, r: Int, pos0: Int, n1: Int, n2: Int, g1: Int, g2: Int,
                kind: Int) -> Float32:
    """Replicate r's Monte Carlo Yuen t: the n1 + n2 normals into this unit's scratch, each sample sorted (the lane's
    heap sort), then `st_yuen_of` per sample (the asymptotic test's body) and `st_t_two` with the h counts."""
    var h1 = n1 - 2 * g1
    var h2 = n2 - 2 * g2
    if not st_t_sizes_ok(kind, h1, h2):
        return canonical_nan()
    for i in range(n1 + n2):
        st(f, scr + i, _rt_normal(key, r, pos0 + i))
    heap_sort(f, scr, n1)
    heap_sort(f, scr + n1, n2)
    var a = st_yuen_of(f, scr, 0, n1, g1)
    var b = st_yuen_of(f, scr, n1, n1 + n2, g2)
    var two = st_t_two(kind, a[0], a[1], h1, b[0], b[1], h2)
    return div(two[3], two[2])


def st_r_t_unit(t: Int, f: FP, q: IP):
    """q = [PRM, X, Y, START, NANS, GT, REC, SCR]; t = c*nch + k. ttest_ind's null over replicates [k*RCH, ..) of
    feature c (sizes n1, n2 from START[3c ..]): the observed t by the replicate body on the observed split (so equal
    arrangements give equal words), then each replicate's t: a permutation of the raw samples (`_rt_raw`; X, Y the
    inputs with the block's strides) or of Yuen's sorted runs (TRIM: `_rt_yuen`; X, Y the runs with XS, YS, YREL;
    GT the door's int(m * trim) table), or Monte Carlo normals (`_rt_mc`, `_rt_mc_yuen` on SCR + t*L); counted against
    obs +- gamma. A NaN observed t (a NaN feature, too few values) writes exact -1 (a NaN p-value)."""
    var prm = p(q, 0)
    var nch = ldi(f, prm + ST_RP_NCH)
    var c = t // nch
    var k = t - c * nch
    var at = p(q, 6) + ST_R_REC * t
    var sb = p(q, 3) + 3 * c
    var n1 = ldi(f, sb + 1) - ldi(f, sb)
    var n2 = ldi(f, sb + 2) - ldi(f, sb + 1)
    if ldi(f, p(q, 4) + c) > 0 and ldi(f, prm + ST_RP_OMIT) == 0:
        _rec4(f, at, 0, 0, 0, -1)
        return
    var mode = ldi(f, prm + ST_RP_MODE)
    var kind = ldi(f, prm + ST_RP_KIND)
    var trim = ldi(f, prm + ST_RP_TRIM) != 0
    var l = ldi(f, prm + ST_RP_L)
    var key = _rkey(f, prm)
    var big = n1 + n2
    var g1 = 0
    var g2 = 0
    var xs = p(q, 1)
    var ys = p(q, 2)
    var obs: Float32
    if trim:
        if n1 < 1 or n2 < 1:
            _rec4(f, at, 0, 0, 0, -1)
            return
        g1 = ldi(f, p(q, 5) + n1)
        g2 = ldi(f, p(q, 5) + n2)
        xs += c * ldi(f, prm + ST_RP_XS)
        ys += c * ldi(f, prm + ST_RP_YS)
        if ldi(f, prm + ST_RP_YREL) != 0:
            ys += n1
        obs = _rt_yuen(f, xs, ys, True, 2, key, 0, c * l, n1, n2, g1, g2, kind)
    else:
        xs += c * ldi(f, prm + ST_RP_XSC)
        ys += c * ldi(f, prm + ST_RP_YSC)
        obs = _rt_raw(f, prm, xs, ys, 2, key, 0, c * l, n1, n2, kind)
    if is_nan(obs):
        _rec4(f, at, 0, 0, 0, -1)
        return
    var gam = abs(mul(ST_R_GAMMA, obs))
    var up = add(obs, gam)
    var dn = sub(obs, gam)
    var user = ldi(f, prm + ST_RP_USER)
    var exact = False
    var limit = user
    if mode == ST_R_PERM:
        var nmax = st_binom_upto(max(n1, n2), min(n1, n2), user if user > 0 else ldi(f, prm + ST_RP_R))
        exact = nmax > 0
        if not exact and user < 0:
            _rec4(f, at, 0, 0, 0, -1)
            return
        if exact:
            limit = nmax
    var pmode = 1 if exact else 0
    var rch = ldi(f, prm + ST_RP_RCH)
    var lo = k * rch
    var hi = min(limit, lo + rch)
    var scr = p(q, 7) + t * l
    var le = 0
    var ge = 0
    var cnt = 0
    for r in range(lo, hi):
        var tv: Float32
        if mode == ST_R_MC:
            if trim:
                tv = _rt_mc_yuen(f, scr, key, r, c * l, n1, n2, g1, g2, kind)
            else:
                tv = _rt_mc(key, r, c * l, n1, n2, kind)
        elif trim:
            tv = _rt_yuen(f, xs, ys, False, pmode, key, r, c * l, n1, n2, g1, g2, kind)
        else:
            tv = _rt_raw(f, prm, xs, ys, pmode, key, r, c * l, n1, n2, kind)
        if tv <= up:
            le += 1
        if tv >= dn:
            ge += 1
        cnt += 1
    _rec4(f, at, le, ge, cnt, 1 if exact else 0)


def st_r_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, nch, DST, d, ALT, TMODE]; t = feature c. The records of c's nch null units added (integers: the same
    words in any order) into SciPy's p-value as a count and a total, adj = 0 for an enumerated null, else 1: 'less'
    (le + adj) / (count + adj), 'greater' with ge, 'two-sided' 2 (min(le, ge) + adj) over the same total (the door
    divides once in float64 and clips to 1). TMODE 0 (the rank tests): THE TAIL WORDS at DST (`_put_exact`); TMODE 1
    (ttest_ind): DST + 4c the count and the total (64-bit integers). A NaN feature gets total 0 (the door's ratio is
    then NaN, SciPy's p-value of a NaN statistic)."""
    var nch = p(q, 1)
    var rec = p(q, 0) + ST_R_REC * t * nch
    var dst = p(q, 2)
    var ex = ldi(f, rec + 3)
    var tmode = p(q, 5) != 0
    if ex < 0:
        if tmode:
            _sti64(f, dst + 4 * t, 0)
            _sti64(f, dst + 4 * t + 2, 0)
        else:
            _put_exact(f, dst, p(q, 3), t, 0, 0)
        return
    var le = 0
    var ge = 0
    var cnt = 0
    for k in range(nch):  # driver-loop: over one feature's null units (replicates / RCH of them), integer counts
        le += ldi(f, rec + ST_R_REC * k)
        ge += ldi(f, rec + ST_R_REC * k + 1)
        cnt += ldi(f, rec + ST_R_REC * k + 2)
    var adj = 0 if ex == 1 else 1
    var alt = p(q, 4)
    var num: Int
    if alt == ST_ALT_LESS:
        num = le + adj
    elif alt == ST_ALT_GREATER:
        num = ge + adj
    else:
        num = 2 * (min(le, ge) + adj)
    var total = cnt + adj
    if tmode:
        _sti64(f, dst + 4 * t, num)
        _sti64(f, dst + 4 * t + 2, total)
    else:
        _put_exact(f, dst, p(q, 3), t, num, total)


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
    # the sample route (lane devices-gaps-a), after every older kind
    comptime if OP == ST_P_COPY:
        st_p_copy_unit(t, f, q)
    comptime if OP == ST_P_DIFF:
        st_p_diff_unit(t, f, q)
    comptime if OP == ST_P_RANK:
        st_p_rank_unit(t, f, q)
    comptime if OP == ST_P_FOLD:
        st_p_fold_unit(t, f, q)
    comptime if OP == ST_P_RS_FIN:
        st_p_rs_fin_unit(t, f, q)
    comptime if OP == ST_P_SRANK:
        st_p_srank_unit(t, f, q)
    comptime if OP == ST_P_SR_FIN:
        st_p_sr_fin_unit(t, f, q)
    comptime if OP == ST_P_TSUM:
        st_p_tsum_unit(t, f, q)
    comptime if OP == ST_P_TSS:
        st_p_tss_unit(t, f, q)
    comptime if OP == ST_P_T_FIN:
        st_p_t_fin_unit(t, f, q)
    comptime if OP == ST_P_TRIM1:
        st_p_trim1_unit(t, f, q)
    comptime if OP == ST_P_TRIM2:
        st_p_trim2_unit(t, f, q)
    comptime if OP == ST_P_TRIM_FIN:
        st_p_trim_fin_unit(t, f, q)
    # the resampling methods (lane stats-resample-1), after every older kind
    comptime if OP == ST_R_W2:
        st_r_w2_unit(t, f, q)
    comptime if OP == ST_R_SW:
        st_r_sw_unit(t, f, q)
    comptime if OP == ST_R_IND:
        st_r_ind_unit(t, f, q)
    comptime if OP == ST_R_FLIP:
        st_r_flip_unit(t, f, q)
    comptime if OP == ST_R_T:
        st_r_t_unit(t, f, q)
    comptime if OP == ST_R_FIN:
        st_r_fin_unit(t, f, q)
    # the public statistics measures (lane w530-t14), after every older kind
    comptime assert SM_BASE == ST_BASE + ST_TESTS_N, "x_prep: the measures' kinds follow the tests' kinds"
    comptime if OP >= SM_BASE and OP < SM_BASE + SM_N:
        run_sm_unit[OP](t, f, q)
    # the k-sample, goodness-of-fit, normality and exact tests (lane w731), after every older kind
    comptime if OP >= SK_BASE and OP < SK_BASE + SK_N:
        run_sk_unit[OP](t, f, q)
    # the maximum-likelihood fits (lane w745), after every older kind
    comptime if OP >= SF_BASE and OP < SF_BASE + SF_N:
        run_sf_unit[OP](t, f, q)
    # FunctionTransformer's elementwise special functions (audit w760), after every older kind
    comptime if OP >= SE_BASE and OP < SE_BASE + SE_N:
        comptime if se_served(OP - SE_BASE):
            se_func_unit[OP - SE_BASE](t, f, q)
    # the summary statistics (lane w765), after every older kind
    comptime assert SU_BASE == SE_BASE + SE_N, "x_prep: the summary statistics' words follow the special functions' words"
    comptime if OP >= SU_BASE and OP < SU_BASE + SU_N:
        run_su_unit[OP](t, f, q)
    # further rows of the same kind: the location, scale and slope tests (lane w765)
    comptime if OP >= SV_BASE and OP < SV_BASE + SV_N:
        run_sv_unit[OP](t, f, q)
    # and the frequency, p-value, entropy and distance functions (lane w765)
    comptime if OP >= SW_BASE and OP < SW_BASE + SW_N:
        run_sw_unit[OP](t, f, q)
    # and the rank associations and the cross table (lane w765b)
    comptime if OP >= SR_BASE and OP < SR_BASE + SR_N:
        run_sr_unit[OP](t, f, q)
    # and the goodness-of-fit tests (lane w765b)
    comptime if OP >= SG_BASE and OP < SG_BASE + SG_N:
        run_sg_unit[OP](t, f, q)
    # and the multiple comparisons (lane w765b)
    comptime if OP >= SQ_BASE and OP < SQ_BASE + SQ_N:
        run_sq_unit[OP](t, f, q)
    # and the binned and empirical statistics (lane w765b)
    comptime if OP >= SB_BASE and OP < SB_BASE + SB_N:
        run_sb_unit[OP](t, f, q)
    # and the distributions of vectors (lane w765b)
    comptime if OP >= SH_BASE and OP < SH_BASE + SH_N:
        run_sh_unit[OP](t, f, q)
    # and the distributions of matrices (lane w765b)
    comptime if OP >= SZ_BASE and OP < SZ_BASE + SZ_N:
        run_sz_unit[OP](t, f, q)
    # and the measures of a sample's spread (lane w765b)
    comptime if OP >= SJ_BASE and OP < SJ_BASE + SJ_N:
        run_sj_unit[OP](t, f, q)
    # and, last, the fits over censored data (lane w805)
    comptime if OP == SX_PLACE:
        place_block(t, f, q)
    comptime if OP >= SX_CENSORED and OP < SX_CENSORED + ST_DIST_COUNT:
        censored_block[OP - SX_CENSORED](t, f, q)
