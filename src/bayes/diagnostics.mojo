# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The convergence diagnostics of the Bayesian sampling family (lane nf-mcmc, 2026-12-01; GPU path lane
cov-nf-c-gpu-bayesbe, 2026-12-01): split R-hat, the bulk, tail and other effective sample sizes, and the Monte Carlo
standard errors, as ArviZ defines them (Vehtari, Gelman, Simpson, Carpenter and Buerkner 2021).

ONE BODY, TWO COLUMNS. A parameter's whole computation is `diag_series`, written over float64 WORDS
(core/d64_words.mojo: on the host each operation is the native double operation, in a kernel the soft binary64 twin,
the same IEEE word). The host loop (`diag_run`, one host task per block of parameters) and the device kernel
(bayes/diag_device.mojo `k_diag`, one thread per parameter: the batch is the parameters) both call it, each series
in its own workspace of `diag_stride(m, n)` words (no List inside the body). Every parameter's answer is a function
of its own draws only, so the task count, the thread count and the launch blocks move no bit.

A parameter's draws are a (chains m, draws n) block, chain-major. The pieces, after ArviZ (arviz/stats/diagnostics.py):
    split(x)       2m chains of n // 2 draws: rows q < m are the first halves of chain q, rows q >= m the LAST
                   n // 2 draws of chain q - m (the middle draw of an odd n is dropped), ArviZ's vstack order
    z_scale(x)     the normal quantile of (rank - 3/8) / (N + 1/4), rank the average rank of ties over all N values
                   (AS241 over words, core/special_d64.mojo `sd_ndtri`, the public `special.ndtri` body)
    rhat(x)        sqrt((B / W + n - 1) / n), B = n var(chain means), W = mean(chain variances), both ddof 1
    ess(x)         m n / tau, tau = -1 + 2 sum_{t <= T} rho_t + rho_{T + 1} with Geyer's initial positive and
                   monotone sequences over the lag autocorrelations rho_t = 1 - (W' - mean_c acov_c(t)) / var_plus
                   (W' the mean of the chains' lag-0 autocovariances times n / (n - 1); var_plus = W' (n - 1) / n plus
                   the chain means' variance when m > 1); tau is at least 1 / log10(m n); a NaN rho gives NaN
    acov_c(t)      (1/n) sum_{i < n - t} (x_i - mean_c)(x_{i+t} - mean_c), lag by lag as the walk needs them
    quantile(x,q)  NumPy's linear rule on the sorted values; median = quantile 0.5
  R-hat methods: rank = max(rhat(z_scale(split x)), rhat(z_scale(|split x - median|))); split = rhat(split x);
    folded = rhat(z_scale(|split x - median|)); z_scale = rhat(z_scale(split x)); identity = rhat(x)
  ESS methods: bulk = z_scale = ess(z_scale(split x)); tail = min over q in {q_low, q_high} of
    ess(split(x <= quantile(x, q))) (low first on a tie); quantile = ess(split(x <= quantile(x, q_low)));
    local = ess(split(quantile(x, q_low) <= x <= quantile(x, q_high))); folded = ess(z_scale(|split x - median|));
    mad = ess(z_scale(split(|x - median x| <= median |x - median x|))); mean = ess(split x);
    sd = ess(split (x - mean x)^2); median = ess(split(x <= median(x))); identity = ess(x).
    `prob` (ArviZ 1.3's `ess(..., prob=)`, `ess_prob_words`): the q_low / q_high words, resolved and checked once per
    call. tail: none -> ArviZ's rcParams stats.ci_prob 0.89 sorted with 1 - 0.89 (the summary's ess_tail too);
    a number p -> sorted (p, 1 - p); a pair -> as given. quantile: none -> 0.89; a number. local: a pair.
    relative=True divides by the draws of the array the ESS was formed on. An array whose max - min is below 1e-15
    (numpy's float64 resolution) has ESS = its size (relative: 1), as ArviZ returns.
  MCSE: mean = sd(x) / sqrt(ess mean); sd = sqrt(((mean c^4 - E2^2) / ess sd) / E2 / 4), c = x - mean x, E2 = mean
    c^2 (ArviZ 1.x arviz_stats `_mcse_sd`, the form of the posterior R package). quantile q (median: q = 1/2): with
    e = ess(split(x <= quantile(x, q))) and p-, p+ the beta(e q + 1, e (1 - q) + 1) law's quantiles at one normal
    standard deviation (0.1586553, 0.8413447), half the distance between the sorted draws at floor(max(N p- - 1, 0))
    and ceil(min(N p+ - 1, N - 1)) (`_mcse_quantile`; Vehtari et al. 2021 section 4.3's interval for a quantile). A NaN
    level reads the first and the last draw, as numpy's nanmax / nanmin do there.

THE PINNED DECISIONS (the same on every column, because every column runs this body):
- every sum ascending over its index (one running word); products through `dmul` (never fused); log the
  portable float64 function `dlog`, sqrt and division IEEE;
- the sort of the rank normalization and of the quantiles: each value's order-preserving 64-bit key (-0 read as +0,
  the host `<`'s tie), heap-sorted in the series' workspace; the sorted multiset of keys is unique, so the sort's
  algorithm decides nothing. A value's rank is its count of keys below and at or below it (binary searches on the
  keys): ties share their average rank;
- comparisons on words (`dlt`, `dle`, false for NaN); min / max of two answers is NaN if either is NaN, else the
  left one on a tie; every published word is canonical (`dcanon`: one NaN word on every column).
BITS (2026-12-04, lane oracle-G1b, checked against ArviZ 1.3.0 / arviz_stats 1.3.3 by the oracle fixtures
checks/oracle_fixtures/bayes): ESS sd and MCSE sd move from ArviZ 0.12's forms (min(ess(x), ess(x^2)) and the
normal-theory factor sqrt(e (1 - 1/E)^(E - 1) - 1)) to ArviZ 1.x's (above), so `mcse(method='sd')`, `ess(method='sd')`
and the summary's mcse_sd column change; a constant series (max - min < 1e-15) now has ESS its size where it was NaN.
Every R-hat method of one chain is now NaN, as in ArviZ 1.x (it was the split R-hat of the two halves).
BITS (2026-12-01, against the host-only float64 version): unchanged on the host except (a) MCSE sd, whose power is
now exp((E - 1) log(1 - 1/E)) instead of the portable pow, (b) a NaN answer, now the canonical quiet word, and (c) a
-0 draw, now ranked and sorted as +0 in the median and quantiles. The device column equals the host column by IEEE.

Module state: none.
"""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, dw, dadd, dsub, dmul, ddiv, dsqrt, dlog, disnan, dlt, dle,
    dgt, dge, dabs, dcanon, dfrom_int, dto_int, dceil_int,
)
from core.d64_math import dlerp  # numpy's step between two order statistics (lane w886)
from core.soft_f64 import SF64_SIGN
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from bayes.common import U64P, u64p
from core.tails_d64 import d_betaincinv
from core.special_d64 import sd_ndtri  # lane w530-t1: the one float64 normal quantile (bayes/d64_normal.mojo deleted)

comptime DIAG_RHAT = 0
comptime DIAG_ESS = 1
comptime DIAG_MCSE = 2
#: `which` of the summary (SUM_COUNT words per parameter)
comptime DIAG_SUMMARY = -1

comptime RHAT_RANK = 0
comptime RHAT_SPLIT = 1
comptime RHAT_FOLDED = 2
comptime RHAT_Z_SCALE = 3
comptime RHAT_IDENTITY = 4

comptime ESS_BULK = 0
comptime ESS_TAIL = 1
comptime ESS_MEAN = 2
comptime ESS_SD = 3
comptime ESS_MEDIAN = 4
comptime ESS_IDENTITY = 5
comptime ESS_QUANTILE = 6
comptime ESS_LOCAL = 7
comptime ESS_Z_SCALE = 8
comptime ESS_FOLDED = 9
comptime ESS_MAD = 10

#: how `prob` was given (the adapter's reading of the language value): none, one number, a pair
comptime ESS_PROB_NONE = 0
comptime ESS_PROB_ONE = 1
comptime ESS_PROB_PAIR = 2

comptime MCSE_MEAN = 0
comptime MCSE_SD = 1
#: `mcse`'s spelling "median" (the entry asks for the quantile 1/2: bayes/host_entry.mojo) and the quantile itself
comptime MCSE_MEDIAN = 2
comptime MCSE_QUANTILE = 3

#: the summary's columns, in order
comptime SUM_MEAN = 0
comptime SUM_SD = 1
comptime SUM_MCSE_MEAN = 2
comptime SUM_MCSE_SD = 3
comptime SUM_ESS_BULK = 4
comptime SUM_ESS_TAIL = 5
comptime SUM_RHAT = 6
comptime SUM_COUNT = 7

#: constants as their IEEE words (no float64 value exists in a kernel)
comptime _LN10 = UInt64(0x40026BB1BBB55516)    # 2.302585092994046
comptime _NEG_ONE = UInt64(0xBFF0000000000000)  # -1.0
comptime _Q375 = UInt64(0x3FD8000000000000)    # 0.375
comptime _Q25 = UInt64(0x3FD0000000000000)     # 0.25
#: the summary's tail quantiles: arviz_stats.summary calls ess(method="tail") with no prob, which takes
#: rcParams["stats.ci_prob"] = 0.89, and `_ess_tail` sorts (0.89, 1 - 0.89): 1 - 0.89 is 0.10999999999999999
comptime _Q89 = UInt64(0x3FEC7AE147AE147B)     # 0.89
comptime _Q11 = UInt64(0x3FBC28F5C28F5C28)     # 1 - 0.89 in float64
#: ArviZ 1.3's tail default (rcParams stats.ci_prob 0.89 and 1 - 0.89), the words `ess_prob_words` resolves `prob`
#: None to; the summary's ess_tail column uses the same pair
comptime ESS_CI_LOW = _Q11
comptime ESS_CI_HIGH = _Q89
comptime _RESOLUTION = UInt64(0x3CD203AF9EE75616)  # 1e-15, numpy.finfo(float64).resolution
comptime _Q4 = UInt64(0x4010000000000000)      # 4.0
#: the normal law's one-sigma levels as ArviZ's `_mcse_quantile` writes them
comptime _SIGMA_LOW = bitcast[DType.uint64](Float64(0.1586553))
comptime _SIGMA_HIGH = bitcast[DType.uint64](Float64(0.8413447))


# ================================================================ the workspace of one series


@always_inline
def diag_stride(m: Int, n: Int) -> Int:
    """The words of one series' workspace: the draws X, two derived series A and B, the sorted keys S (N = m n words
    each), the chain means (2m) and the autocorrelations (n)."""
    return 4 * m * n + 2 * m + n


# ================================================================ sorting and quantiles


@always_inline
def _key(w: D64) -> UInt64:
    """The order-preserving key of a non-NaN word (-0 read as +0): integer order = float order."""
    var v = w
    if (v & ~SF64_SIGN) == 0:
        v = UInt64(0)
    if (v & SF64_SIGN) != 0:
        return ~v
    return v | SF64_SIGN


@always_inline
def _unkey(k: UInt64) -> D64:
    if (k & SF64_SIGN) != 0:
        return k & ~SF64_SIGN
    return ~k


def _sift(s: U64P, root_in: Int, count: Int):
    """Heap sift-down of s[root_in] within s[0:count] (a max-heap of keys)."""
    var root = root_in
    while True:
        var child = 2 * root + 1
        if child >= count:
            return
        if child + 1 < count and s[unsafe_offset=child] < s[unsafe_offset=child + 1]:
            child += 1
        if s[unsafe_offset=root] < s[unsafe_offset=child]:
            var t = s[unsafe_offset=root]
            s[unsafe_offset=root] = s[unsafe_offset=child]
            s[unsafe_offset=child] = t
            root = child
        else:
            return


def sort_keys(src: U64P, count: Int, s: U64P):
    """s[0:count] = the keys of src[0:count], ascending (heap sort in place, no scratch)."""
    for i in range(count):
        s[unsafe_offset=i] = _key(src[unsafe_offset=i])
    var start = count // 2
    while start > 0:
        start -= 1
        _sift(s, start, count)
    var end = count
    while end > 1:
        end -= 1
        var t = s[unsafe_offset=0]
        s[unsafe_offset=0] = s[unsafe_offset=end]
        s[unsafe_offset=end] = t
        _sift(s, 0, end)


@always_inline
def _lower(s: U64P, count: Int, k: UInt64) -> Int:
    """The count of sorted keys below k."""
    var lo = 0
    var hi = count
    while lo < hi:
        var mid = (lo + hi) // 2
        if s[unsafe_offset=mid] < k:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _upper(s: U64P, count: Int, k: UInt64) -> Int:
    """The count of sorted keys at or below k."""
    var lo = 0
    var hi = count
    while lo < hi:
        var mid = (lo + hi) // 2
        if s[unsafe_offset=mid] <= k:
            lo = mid + 1
        else:
            hi = mid
    return lo


def quantile_sorted(s: U64P, count: Int, q: D64) -> D64:
    """NumPy's linear quantile of sorted keys: h = (N - 1) q, lower index floor(h), weight h - floor(h), and NumPy's
    lerp (b - (b - a)(1 - t) when t >= 0.5, else a + (b - a) t)."""
    if count == 1:
        return _unkey(s[unsafe_offset=0])
    var h = dmul(dfrom_int(count - 1), q)
    var lo = dto_int(h)
    if lo >= count - 1:
        return _unkey(s[unsafe_offset=count - 1])
    var t = dsub(h, dfrom_int(lo))
    return dlerp(_unkey(s[unsafe_offset=lo]), _unkey(s[unsafe_offset=lo + 1]), t)


# ================================================================ the transforms (dst may be src: each i reads
# src[i] before it writes dst[i], and the sorted keys live in s)


def split_chains(src: U64P, m: Int, n: Int, dst: U64P):
    """dst = split(src): (2m, n // 2), first halves then last halves, chains in order. dst is not src."""
    var half = n // 2
    for q in range(m):  # the first halves, chains in order
        for i in range(half):
            dst[unsafe_offset=q * half + i] = src[unsafe_offset=q * n + i]
    for q in range(m):  # the last halves, chains in order
        for i in range(half):
            dst[unsafe_offset=(m + q) * half + i] = src[unsafe_offset=q * n + (n - half) + i]


def z_scale(src: U64P, count: Int, s: U64P, dst: U64P):
    sort_keys(src, count, s)
    var den = dadd(dfrom_int(count), _Q25)
    for i in range(count):  # every value's average rank of its ties
        var k = _key(src[unsafe_offset=i])
        var lo = _lower(s, count, k)
        var hi = _upper(s, count, k)
        var rank = ddiv(dfrom_int(lo + 1 + hi), D64_TWO)
        dst[unsafe_offset=i] = sd_ndtri(ddiv(dsub(rank, _Q375), den))


def fold_abs(src: U64P, count: Int, s: U64P, dst: U64P):
    """|x - median(x)| over all values."""
    sort_keys(src, count, s)
    var med = quantile_sorted(s, count, D64_HALF)
    for i in range(count):
        dst[unsafe_offset=i] = dabs(dsub(src[unsafe_offset=i], med))


def indicator(src: U64P, count: Int, s: U64P, q: D64, dst: U64P):
    """x <= quantile(x, q) as 1.0 or 0.0."""
    sort_keys(src, count, s)
    var cut = quantile_sorted(s, count, q)
    for i in range(count):
        dst[unsafe_offset=i] = D64_ONE if dle(src[unsafe_offset=i], cut) else D64_ZERO


def between(src: U64P, count: Int, s: U64P, q_low: D64, q_high: D64, dst: U64P):
    """quantile(x, q_low) <= x <= quantile(x, q_high) as 1.0 or 0.0 (ArviZ's `_ess_local`), one sort for both."""
    sort_keys(src, count, s)
    var lo = quantile_sorted(s, count, q_low)
    var hi = quantile_sorted(s, count, q_high)
    for i in range(count):
        dst[unsafe_offset=i] = D64_ONE if dle(lo, src[unsafe_offset=i]) and dle(src[unsafe_offset=i], hi) else D64_ZERO


# ================================================================ R-hat and ESS of one (m, n) series


def _chain_mean(x: U64P, n: Int, c: Int) -> D64:
    var s = D64_ZERO
    for i in range(n):
        s = dadd(s, x[unsafe_offset=c * n + i])
    return ddiv(s, dfrom_int(n))


def var_ddof1(v: U64P, count: Int) -> D64:
    var s = D64_ZERO
    for i in range(count):
        s = dadd(s, v[unsafe_offset=i])
    var mean = ddiv(s, dfrom_int(count))
    var ss = D64_ZERO
    for i in range(count):
        var d = dsub(v[unsafe_offset=i], mean)
        ss = dadd(ss, dmul(d, d))
    return ddiv(ss, dfrom_int(count - 1))


def rhat_of(x: U64P, m: Int, n: Int, means: U64P) -> D64:
    var within = D64_ZERO
    var nm1 = dfrom_int(n - 1)
    for c in range(m):
        var mean = _chain_mean(x, n, c)
        means[unsafe_offset=c] = mean
        var ss = D64_ZERO
        for i in range(n):
            var d = dsub(x[unsafe_offset=c * n + i], mean)
            ss = dadd(ss, dmul(d, d))
        within = dadd(within, ddiv(ss, nm1))
    within = ddiv(within, dfrom_int(m))
    var nf = dfrom_int(n)
    var between = dmul(nf, var_ddof1(means, m))  # m >= 2: rhat_method answers NaN below two chains
    return dsqrt(ddiv(dsub(dadd(ddiv(between, within), nf), D64_ONE), nf))


def _acov(x: U64P, n: Int, c: Int, mean: D64, lag: Int) -> D64:
    var s = D64_ZERO
    var base = c * n
    for i in range(n - lag):
        s = dadd(s, dmul(dsub(x[unsafe_offset=base + i], mean), dsub(x[unsafe_offset=base + i + lag], mean)))
    return ddiv(s, dfrom_int(n))


def _mean_acov(x: U64P, m: Int, n: Int, means: U64P, lag: Int) -> D64:
    var s = D64_ZERO
    for c in range(m):
        s = dadd(s, _acov(x, n, c, means[unsafe_offset=c], lag))
    return ddiv(s, dfrom_int(m))


def ess_of(x: U64P, m: Int, n: Int, means: U64P, rho: U64P, relative: Bool) -> D64:
    """ArviZ's `_ess` (module docstring). `rho` holds n words."""
    var lo = x[unsafe_offset=0]
    var hi = x[unsafe_offset=0]
    for i in range(1, m * n):  # ArviZ's constant-series answer: max - min below the float64 resolution
        if dlt(x[unsafe_offset=i], lo):
            lo = x[unsafe_offset=i]
        if dgt(x[unsafe_offset=i], hi):
            hi = x[unsafe_offset=i]
    if dlt(dsub(hi, lo), _RESOLUTION):
        return D64_ONE if relative else dfrom_int(m * n)
    var nf = dfrom_int(n)
    var nm1 = dsub(nf, D64_ONE)
    for c in range(m):
        means[unsafe_offset=c] = _chain_mean(x, n, c)
    var mean_var = ddiv(dmul(_mean_acov(x, m, n, means, 0), nf), nm1)
    var var_plus = ddiv(dmul(mean_var, nm1), nf)
    if m > 1:
        var_plus = dadd(var_plus, var_ddof1(means, m))
    for i in range(n):
        rho[unsafe_offset=i] = D64_ZERO
    var rho_even = D64_ONE
    rho[unsafe_offset=0] = rho_even
    var rho_odd = dsub(D64_ONE, ddiv(dsub(mean_var, _mean_acov(x, m, n, means, 1)), var_plus))
    rho[unsafe_offset=1] = rho_odd
    var any_nan = disnan(rho_odd)
    var t = 1
    while t < n - 3 and dgt(dadd(rho_even, rho_odd), D64_ZERO):  # Geyer's initial positive sequence
        rho_even = dsub(D64_ONE, ddiv(dsub(mean_var, _mean_acov(x, m, n, means, t + 1)), var_plus))
        rho_odd = dsub(D64_ONE, ddiv(dsub(mean_var, _mean_acov(x, m, n, means, t + 2)), var_plus))
        if dge(dadd(rho_even, rho_odd), D64_ZERO):
            rho[unsafe_offset=t + 1] = rho_even
            rho[unsafe_offset=t + 2] = rho_odd
        any_nan = any_nan or disnan(rho_even) or disnan(rho_odd)
        t += 2
    var max_t = t - 2
    if dgt(rho_even, D64_ZERO):
        rho[unsafe_offset=max_t + 1] = rho_even
    var u = 1
    while u <= max_t - 2:  # Geyer's initial monotone sequence
        if dgt(dadd(rho[unsafe_offset=u + 1], rho[unsafe_offset=u + 2]), dadd(rho[unsafe_offset=u - 1], rho[unsafe_offset=u])):
            rho[unsafe_offset=u + 1] = ddiv(dadd(rho[unsafe_offset=u - 1], rho[unsafe_offset=u]), D64_TWO)
            rho[unsafe_offset=u + 2] = rho[unsafe_offset=u + 1]
        u += 2
    var total = dfrom_int(m * n)
    var s = D64_ZERO
    for i in range(max_t + 1):
        s = dadd(s, rho[unsafe_offset=i])
    var tau = dadd(_NEG_ONE, dmul(D64_TWO, s))
    if max_t + 1 < n:
        tau = dadd(tau, rho[unsafe_offset=max_t + 1])
    var least = ddiv(D64_ONE, ddiv(dlog(total), _LN10))
    if not dgt(tau, least):
        tau = least
    if any_nan or disnan(rho_even):
        return D64_NAN
    return ddiv(D64_ONE if relative else total, tau)


@always_inline
def _min(a: D64, b: D64) -> D64:
    """The smaller, NaN if either is NaN (numpy's min over a NaN); `a` on a tie."""
    if disnan(a) or disnan(b):
        return D64_NAN
    return a if dle(a, b) else b


@always_inline
def _max(a: D64, b: D64) -> D64:
    if disnan(a) or disnan(b):
        return D64_NAN
    return a if dge(a, b) else b


# ================================================================ the methods over one workspace
# ws: X = ws[0:N] (the draws), A = ws[N:2N], B = ws[2N:3N], S = ws[3N:4N], means = ws[4N:4N+2m],
# rho = ws[4N+2m:4N+2m+n]; N = m n.


def rhat_method(ws: U64P, m: Int, n: Int, method: Int) -> D64:
    var big = m * n
    var x = ws
    var a = ws.unsafe_offset(big)
    var b = ws.unsafe_offset(2 * big)
    var s = ws.unsafe_offset(3 * big)
    var means = ws.unsafe_offset(4 * big)
    if m < 2:  # ArviZ 1.x: every R-hat method needs at least two chains
        return D64_NAN
    if method == RHAT_IDENTITY:
        return rhat_of(x, m, n, means)
    var half = n // 2
    var m2 = 2 * m
    var nh = m2 * half
    split_chains(x, m, n, a)
    if method == RHAT_SPLIT:
        return rhat_of(a, m2, half, means)
    z_scale(a, nh, s, b)
    var bulk = rhat_of(b, m2, half, means)
    if method == RHAT_Z_SCALE:
        return bulk
    fold_abs(a, nh, s, b)
    z_scale(b, nh, s, b)
    var folded = rhat_of(b, m2, half, means)
    if method == RHAT_FOLDED:
        return folded
    return _max(bulk, folded)


def _ess_quantile(ws: U64P, m: Int, n: Int, q: D64, relative: Bool) -> D64:
    """ess(split(x <= quantile(x, q))): the indicator of X into A, its split into B."""
    var big = m * n
    var a = ws.unsafe_offset(big)
    var b = ws.unsafe_offset(2 * big)
    indicator(ws, big, ws.unsafe_offset(3 * big), q, a)
    split_chains(a, m, n, b)
    return ess_of(b, 2 * m, n // 2, ws.unsafe_offset(4 * big), ws.unsafe_offset(4 * big).unsafe_offset(2 * m), relative)


@always_inline
def _ess_tail(ws: U64P, m: Int, n: Int, q_low: D64, q_high: D64, relative: Bool) -> D64:
    """ArviZ's `_ess_tail`: the smaller of the two quantile ESSs (low first, its tie rule `min`)."""
    return _min(_ess_quantile(ws, m, n, q_low, relative), _ess_quantile(ws, m, n, q_high, relative))


def _ess_local(ws: U64P, m: Int, n: Int, q_low: D64, q_high: D64, relative: Bool) -> D64:
    """ess(split(quantile(x, q_low) <= x <= quantile(x, q_high))): the indicator of X into A, its split into B."""
    var big = m * n
    var a = ws.unsafe_offset(big)
    var b = ws.unsafe_offset(2 * big)
    between(ws, big, ws.unsafe_offset(3 * big), q_low, q_high, a)
    split_chains(a, m, n, b)
    return ess_of(b, 2 * m, n // 2, ws.unsafe_offset(4 * big), ws.unsafe_offset(4 * big).unsafe_offset(2 * m), relative)


def _prob_ok(p: Float64, allow_0: Bool) -> Bool:
    """ArviZ's `validate_prob` (false for NaN)."""
    if allow_0:
        return 1.0 >= p and p >= 0.0
    return 1.0 >= p and p > 0.0


def _prob_check(p: Float64, allow_0: Bool) raises:
    if not _prob_ok(p, allow_0):
        raise Error("ValueError: mojolearn.bayes.ess: the value of prob should be in the interval "
                    + (String("[0, 1]") if allow_0 else String("(0, 1]")) + " but got " + String(p))


def ess_prob_words(method: Int, given: Int, a: Float64, b: Float64) raises -> Tuple[D64, D64]:
    """`prob` of `ess` checked and resolved to the (q_low, q_high) words `ess_method` reads, once per call, as
    ArviZ 1.3 (arviz_stats 1.3.3, the latest release) reads it for dict / Dataset input: `given` ESS_PROB_NONE,
    ESS_PROB_ONE (a) or ESS_PROB_PAIR (a, b). tail: none -> (1 - 0.89, 0.89) (rcParams stats.ci_prob); one p in
    (0, 1] -> sorted (p, 1 - p); a pair (low in [0, 1], high in (0, 1]) as given. quantile: none -> 0.89; one p in
    (0, 1]; a pair is refused. local: a pair only. Every other method refuses a prob (ArviZ: an unexpected keyword).
    The answer words of a method that reads none are zero."""
    if method == ESS_TAIL:
        if given == ESS_PROB_NONE:
            return (ESS_CI_LOW, ESS_CI_HIGH)
        if given == ESS_PROB_ONE:
            _prob_check(a, False)
            var other = 1.0 - a
            if other < a:  # Python's sorted((p, 1 - p)), stable on a tie
                return (dw(other), dw(a))
            return (dw(a), dw(other))
        _prob_check(a, True)
        _prob_check(b, False)
        return (dw(a), dw(b))
    if method == ESS_QUANTILE:
        if given == ESS_PROB_PAIR:
            raise Error("TypeError: mojolearn.bayes.ess: method='quantile' takes prob as one number, not a pair")
        if given == ESS_PROB_NONE:
            return (ESS_CI_HIGH, ESS_CI_HIGH)
        _prob_check(a, False)
        return (dw(a), dw(a))
    if method == ESS_LOCAL:
        if given != ESS_PROB_PAIR:
            raise Error("TypeError: mojolearn.bayes.ess: method='local' needs prob as a pair (lower, upper) of "
                        + "probabilities")
        _prob_check(a, True)
        _prob_check(b, False)
        return (dw(a), dw(b))
    if given != ESS_PROB_NONE:
        raise Error("TypeError: mojolearn.bayes.ess: prob is read only by method='tail', 'quantile' or 'local'")
    return (D64_ZERO, D64_ZERO)


def ess_method(ws: U64P, m: Int, n: Int, method: Int, relative: Bool, q_low: D64, q_high: D64) -> D64:
    """One ESS method of the workspace's series; `q_low` / `q_high` are `ess_prob_words`' answer (read by tail,
    quantile and local only)."""
    var big = m * n
    var a = ws.unsafe_offset(big)
    var b = ws.unsafe_offset(2 * big)
    var s = ws.unsafe_offset(3 * big)
    var means = ws.unsafe_offset(4 * big)
    var rho = ws.unsafe_offset(4 * big).unsafe_offset(2 * m)
    if method == ESS_IDENTITY:
        return ess_of(ws, m, n, means, rho, relative)
    if method == ESS_TAIL:
        return _ess_tail(ws, m, n, q_low, q_high, relative)
    if method == ESS_QUANTILE:
        return _ess_quantile(ws, m, n, q_low, relative)
    if method == ESS_LOCAL:
        return _ess_local(ws, m, n, q_low, q_high, relative)
    if method == ESS_MEDIAN:
        return _ess_quantile(ws, m, n, D64_HALF, relative)
    if method == ESS_SD:
        _ = _centered_squares(ws, m * n, a)
        return _ess_split(ws, m, n, relative)
    var half = n // 2
    var m2 = 2 * m
    if method == ESS_MAD:
        # ArviZ's `_ess_mad`: |x - median x| <= its median, over all draws, then z_scale(split(.))
        fold_abs(ws, big, s, a)
        indicator(a, big, s, D64_HALF, a)
        split_chains(a, m, n, b)
        z_scale(b, m2 * half, s, b)
        return ess_of(b, m2, half, means, rho, relative)
    split_chains(ws, m, n, a)
    if method == ESS_BULK or method == ESS_Z_SCALE:  # ArviZ's `_ess_z_scale` is `_ess_bulk`'s computation
        z_scale(a, m2 * half, s, a)
        return ess_of(a, m2, half, means, rho, relative)
    if method == ESS_FOLDED:
        fold_abs(a, m2 * half, s, b)
        z_scale(b, m2 * half, s, b)
        return ess_of(b, m2, half, means, rho, relative)
    return ess_of(a, m2, half, means, rho, relative)  # ESS_MEAN


def _centered_squares(ws: U64P, big: Int, a: U64P) -> D64:
    """A = (X - mean X)^2 over all `big` draws; returns mean X."""
    var s = D64_ZERO
    for i in range(big):
        s = dadd(s, ws[unsafe_offset=i])
    var mean = ddiv(s, dfrom_int(big))
    for i in range(big):
        var d = dsub(ws[unsafe_offset=i], mean)
        a[unsafe_offset=i] = dmul(d, d)
    return mean


def _ess_split(ws: U64P, m: Int, n: Int, relative: Bool) -> D64:
    """ess(split A): A's split into B (A holds the series already)."""
    var big = m * n
    var b = ws.unsafe_offset(2 * big)
    split_chains(ws.unsafe_offset(big), m, n, b)
    return ess_of(b, 2 * m, n // 2, ws.unsafe_offset(4 * big), ws.unsafe_offset(4 * big).unsafe_offset(2 * m), relative)


@always_inline
def _sd_all(ws: U64P, m: Int, n: Int) -> D64:
    return dsqrt(var_ddof1(ws, m * n))


def mcse_method(ws: U64P, m: Int, n: Int, method: Int) -> D64:
    if method == MCSE_MEAN:
        return ddiv(_sd_all(ws, m, n), dsqrt(ess_method(ws, m, n, ESS_MEAN, False, D64_ZERO, D64_ZERO)))
    # ArviZ 1.x `_mcse_sd`: c = x - mean x; E2 = mean c^2, E4 = mean c^4; sqrt(((E4 - E2^2) / ess(split c^2)) / E2 / 4)
    var big = m * n
    var a = ws.unsafe_offset(big)
    _ = _centered_squares(ws, big, a)
    var e2 = D64_ZERO
    var e4 = D64_ZERO
    for i in range(big):
        e2 = dadd(e2, a[unsafe_offset=i])
        e4 = dadd(e4, dmul(a[unsafe_offset=i], a[unsafe_offset=i]))
    var nb = dfrom_int(big)
    e2 = ddiv(e2, nb)
    e4 = ddiv(e4, nb)
    var ess = _ess_split(ws, m, n, False)
    var varvar = ddiv(dsub(e4, dmul(e2, e2)), ess)
    return dsqrt(ddiv(ddiv(varvar, e2), _Q4))


def mcse_quantile(ws: U64P, m: Int, n: Int, q: D64) -> D64:
    """The Monte Carlo standard error of the draws' quantile q (module docstring, MCSE). `_ess_quantile` leaves the
    draws' sorted keys in S, so nothing is sorted twice."""
    var big = m * n
    var ess = _ess_quantile(ws, m, n, q, False)
    var s = ws.unsafe_offset(3 * big)
    var size = dfrom_int(big)
    var a = dadd(dmul(ess, q), D64_ONE)
    var b = dadd(dmul(ess, dsub(D64_ONE, q)), D64_ONE)
    var low = 0
    var high = big - 1
    for side in range(2):  # the interval's two ends, one site of the beta quantile
        var level = _SIGMA_LOW if side == 0 else _SIGMA_HIGH
        var place = dsub(dmul(d_betaincinv(a, b, level), size), D64_ONE)
        if disnan(place):
            continue
        # within [0, N - 1] first: the floor and the ceiling stay there
        if dlt(place, D64_ZERO):
            place = D64_ZERO
        if dgt(place, dfrom_int(big - 1)):
            place = dfrom_int(big - 1)
        if side == 0:
            low = dto_int(place)
        else:
            high = dceil_int(place)
    return ddiv(dsub(_unkey(s[unsafe_offset=high]), _unkey(s[unsafe_offset=low])), D64_TWO)


def diag_one(ws: U64P, m: Int, n: Int, which: Int, method: Int, relative: Bool, q_low: D64, q_high: D64) -> D64:
    if which == DIAG_RHAT:
        return rhat_method(ws, m, n, method)
    if which == DIAG_ESS:
        return ess_method(ws, m, n, method, relative, q_low, q_high)
    return mcse_method(ws, m, n, method)


def summary_one(ws: U64P, m: Int, n: Int, dst: U64P):
    """The summary's columns of one parameter (SUM_*), canonical words."""
    var big = m * n
    var s = D64_ZERO
    for i in range(big):
        s = dadd(s, ws[unsafe_offset=i])
    dst[unsafe_offset=SUM_MEAN] = dcanon(ddiv(s, dfrom_int(big)))
    dst[unsafe_offset=SUM_SD] = dcanon(_sd_all(ws, m, n))
    dst[unsafe_offset=SUM_MCSE_MEAN] = dcanon(mcse_method(ws, m, n, MCSE_MEAN))
    dst[unsafe_offset=SUM_MCSE_SD] = dcanon(mcse_method(ws, m, n, MCSE_SD))
    dst[unsafe_offset=SUM_ESS_BULK] = dcanon(ess_method(ws, m, n, ESS_BULK, False, D64_ZERO, D64_ZERO))
    # arviz_stats 1.3.3 summary's ess_tail is the tail ESS at its rcParams ci_prob 0.89 (quantiles 0.11 and 0.89):
    # ess(method='tail')'s default since lane numfix (2026-12-05), which made `prob` a parameter of `ess`
    dst[unsafe_offset=SUM_ESS_TAIL] = dcanon(_ess_tail(ws, m, n, ESS_CI_LOW, ESS_CI_HIGH, False))
    dst[unsafe_offset=SUM_RHAT] = dcanon(rhat_method(ws, m, n, RHAT_RANK))


# ================================================================ THE BODY (host loop and kernel)


@always_inline
def is_mcse_quantile(which: Int, method: Int) -> Bool:
    """Whether a request is the quantile's standard error: `diag_series`' form of its own, which reads the beta
    quantile (a kernel of its own on the device, so the other diagnostics' kernel does not hold that body)."""
    return which == DIAG_MCSE and method == MCSE_QUANTILE


@always_inline
def diag_series[QUANTILE: Bool = False](src: U64P, m: Int, n: Int, k: Int, j: Int, ws: U64P, which: Int, method: Int,
                                        relative: Bool, q_low: D64, q_high: D64, dst: U64P):
    """Parameter j of a C-order (m, n, k) float64 array `src` (as words): its draws gathered into the workspace's X,
    then one diagnostic into dst[j], or with `which` = DIAG_SUMMARY the SUM_COUNT columns into dst[j SUM_COUNT ..].
    `QUANTILE`: the request is `is_mcse_quantile`'s, at the level q_low. The host loop and the device kernels call
    this, nothing else."""
    for t in range(m * n):  # the parameter's draws, chain-major
        ws[unsafe_offset=t] = src[unsafe_offset=t * k + j]
    comptime if QUANTILE:
        dst[unsafe_offset=j] = dcanon(mcse_quantile(ws, m, n, q_low))
        return
    if which < 0:
        summary_one(ws, m, n, dst.unsafe_offset(j * SUM_COUNT))
    else:
        dst[unsafe_offset=j] = dcanon(diag_one(ws, m, n, which, method, relative, q_low, q_high))


def diag_run(which: Int, method: Int, relative: Bool, q_low: D64, q_high: D64, addr: Int, m: Int, n: Int, k: Int,
             dst: Int):
    """The host column: one diagnostic of every parameter of a C-order (m, n, k) float64 array at `addr`, answers
    at `dst` (k words; SUM_COUNT words per parameter, parameter-major, for the summary). One host task per block of
    parameters, each with its own workspace."""
    var units = host_predict_task_count_work(k, k * m * n * 16)
    if units < 1:
        units = 1
    var chunk = host_predict_chunk(k, units)
    var stride = diag_stride(m, n)

    def task(unit: Int) {imm which, imm method, imm relative, imm q_low, imm q_high, imm addr, imm m, imm n, imm k,
                         imm dst, imm chunk, imm stride}:
        var ws = List[UInt64](length=stride, fill=UInt64(0))
        var w = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if is_mcse_quantile(which, method):  # once per task
            for j in range(unit * chunk, min((unit + 1) * chunk, k)):  # this task's parameters
                diag_series[True](u64p(addr), m, n, k, j, w, which, method, relative, q_low, q_high, u64p(dst))
            _ = len(ws)
            return
        for j in range(unit * chunk, min((unit + 1) * chunk, k)):  # this task's parameters
            diag_series(u64p(addr), m, n, k, j, w, which, method, relative, q_low, q_high, u64p(dst))
        _ = len(ws)

    host_parallelize(task, units)
