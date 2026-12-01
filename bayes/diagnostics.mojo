# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The convergence diagnostics of the Bayesian sampling family (lane nf-mcmc, 2026-12-01): split R-hat, the bulk,
tail and other effective sample sizes, and the Monte Carlo standard errors, as ArviZ defines them (Vehtari,
Gelman, Simpson, Carpenter and Buerkner 2021). HOST ONLY, float64: the plan places them on the CPU (a few thousand
draws per parameter, "stays small"); the parallel axis is the parameter (one host task per block of parameters),
and every parameter's answer is a function of its own draws, so the task count moves no bit.

A parameter's draws are a (chains m, draws n) block, chain-major. The pieces, after ArviZ (arviz/stats/diagnostics.py):
    split(x)       2m chains of n // 2 draws: rows q < m are the first halves of chain q, rows q >= m the LAST
                   n // 2 draws of chain q - m (the middle draw of an odd n is dropped), ArviZ's vstack order
    z_scale(x)     the normal quantile of (rank - 3/8) / (N + 1/4), rank the average rank of ties over all N values
                   (the float64 AS241 quantile, bindings/normal_dist_helpers_run.mojo `normal_inv_cdf64`)
    rhat(x)        sqrt((B / W + n - 1) / n), B = n var(chain means), W = mean(chain variances), both ddof 1
    ess(x)         m n / tau, tau = -1 + 2 sum_{t <= T} rho_t + rho_{T + 1} with Geyer's initial positive and
                   monotone sequences over the lag autocorrelations rho_t = 1 - (W' - mean_c acov_c(t)) / var_plus
                   (W' the mean of the chains' lag-0 autocovariances times n / (n - 1); var_plus = W' (n - 1) / n plus
                   the chain means' variance when m > 1); tau is at least 1 / log10(m n); a NaN rho gives NaN
    acov_c(t)      (1/n) sum_{i < n - t} (x_i - mean_c)(x_{i+t} - mean_c), lag by lag as the walk needs them (the
                   same numbers ArviZ forms through an FFT, to rounding)
    quantile(x,q)  NumPy's linear rule on the sorted values; median = quantile 0.5
  R-hat methods: rank = max(rhat(z_scale(split x)), rhat(z_scale(|split x - median|))); split = rhat(split x);
    folded = rhat(z_scale(|split x - median|)); z_scale = rhat(z_scale(split x)); identity = rhat(x)
  ESS methods: bulk = ess(z_scale(split x)); tail = min over q in {0.05, 0.95} of ess(split(x <= quantile(x, q)));
    mean = ess(split x); sd = min(ess(split x), ess(split x^2)); median = ess(split(x <= median(x)));
    identity = ess(x). relative=True divides by the draws of the array the ESS was formed on.
  MCSE: mean = sd(x) / sqrt(ess mean); sd = sd(x) sqrt(e (1 - 1/E)^(E - 1) - 1), E = ess sd (ArviZ 0.12's form).
THE FOLD ORDER (host only, one column): every sum ascending over its index. Products through `identical_mul64`;
log and pow through the portable float64 functions; sqrt and division are IEEE.

Module state: none.
"""
from std.math import sqrt
from std.memory import bitcast
from std.builtin.sort import sort
from checks.numerics import identical_mul64, identical_log64, identical_pow64
from bindings.normal_dist_helpers_run import normal_inv_cdf64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime DIAG_RHAT = 0
comptime DIAG_ESS = 1
comptime DIAG_MCSE = 2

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

comptime MCSE_MEAN = 0
comptime MCSE_SD = 1

#: the summary's columns, in order
comptime SUM_MEAN = 0
comptime SUM_SD = 1
comptime SUM_MCSE_MEAN = 2
comptime SUM_MCSE_SD = 3
comptime SUM_ESS_BULK = 4
comptime SUM_ESS_TAIL = 5
comptime SUM_RHAT = 6
comptime SUM_COUNT = 7

comptime _E = 2.718281828459045
comptime _LN10 = 2.302585092994046


@always_inline
def _mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


def _nan() -> Float64:
    var z = 0.0
    return z / z


struct Series(Movable):
    """A (m chains, n draws) block of one parameter, chain-major."""
    var v: List[Float64]
    var m: Int
    var n: Int

    def __init__(out self, var v: List[Float64], m: Int, n: Int):
        self.v = v^
        self.m = m
        self.n = n


def split_chains(x: Series) -> Series:
    var half = x.n // 2
    var out = List[Float64](length=2 * x.m * half, fill=0.0)
    for q in range(x.m):  # the first halves, chains in order
        for i in range(half):
            out[q * half + i] = x.v[q * x.n + i]
    for q in range(x.m):  # the last halves, chains in order
        for i in range(half):
            out[(x.m + q) * half + i] = x.v[q * x.n + (x.n - half) + i]
    return Series(out^, 2 * x.m, half)


def _sorted(x: Series) -> List[Float64]:
    """The values ascending: sorted as their order-preserving 64-bit keys (a finite value's bits with the sign bit
    flipped, or every bit flipped for a negative value), the integer sort the tree already uses."""
    var keys = List[UInt64](capacity=len(x.v))
    for i in range(len(x.v)):
        var w = bitcast[DType.uint64](x.v[i])
        if (w >> 63) == UInt64(1):
            keys.append(~w)
        else:
            keys.append(w | (UInt64(1) << 63))
    sort(keys)
    var s = List[Float64](length=len(x.v), fill=0.0)
    for i in range(len(keys)):
        var k = keys[i]
        if (k >> 63) == UInt64(1):
            s[i] = bitcast[DType.float64](k & ~(UInt64(1) << 63))
        else:
            s[i] = bitcast[DType.float64](~k)
    return s^


def _lower(s: List[Float64], v: Float64) -> Int:
    """The count of sorted values below v."""
    var lo = 0
    var hi = len(s)
    while lo < hi:
        var mid = (lo + hi) // 2
        if s[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _upper(s: List[Float64], v: Float64) -> Int:
    """The count of sorted values at or below v."""
    var lo = 0
    var hi = len(s)
    while lo < hi:
        var mid = (lo + hi) // 2
        if s[mid] <= v:
            lo = mid + 1
        else:
            hi = mid
    return lo


def quantile_sorted(s: List[Float64], q: Float64) -> Float64:
    """NumPy's linear quantile of sorted values: h = (N - 1) q, lower index floor(h), weight h - floor(h), and
    NumPy's lerp (b - (b - a)(1 - t) when t >= 0.5, else a + (b - a) t)."""
    var n = len(s)
    if n == 1:
        return s[0]
    var h = _mul(Float64(n - 1), q)
    var lo = Int(h)
    if lo >= n - 1:
        return s[n - 1]
    var t = h - Float64(lo)
    var a = s[lo]
    var b = s[lo + 1]
    if t >= 0.5:
        return b - _mul(b - a, 1.0 - t)
    return a + _mul(b - a, t)


def z_scale(x: Series) -> Series:
    var s = _sorted(x)
    var size = Float64(len(x.v))
    var out = List[Float64](length=len(x.v), fill=0.0)
    for i in range(len(x.v)):  # every value's average rank of its ties
        var lo = _lower(s, x.v[i])
        var hi = _upper(s, x.v[i])
        var rank = Float64(lo + 1 + hi) / 2.0
        out[i] = normal_inv_cdf64((rank - 0.375) / (size + 0.25))
    return Series(out^, x.m, x.n)


def _fold_abs(x: Series) -> Series:
    """|x - median(x)| over all values."""
    var med = quantile_sorted(_sorted(x), 0.5)
    var out = List[Float64](length=len(x.v), fill=0.0)
    for i in range(len(x.v)):
        out[i] = abs(x.v[i] - med)
    return Series(out^, x.m, x.n)


def _indicator(x: Series, q: Float64) -> Series:
    """x <= quantile(x, q) as 1.0 or 0.0."""
    var cut = quantile_sorted(_sorted(x), q)
    var out = List[Float64](length=len(x.v), fill=0.0)
    for i in range(len(x.v)):
        out[i] = 1.0 if x.v[i] <= cut else 0.0
    return Series(out^, x.m, x.n)


def _square(x: Series) -> Series:
    var out = List[Float64](length=len(x.v), fill=0.0)
    for i in range(len(x.v)):
        out[i] = _mul(x.v[i], x.v[i])
    return Series(out^, x.m, x.n)


def _chain_mean(x: Series, c: Int) -> Float64:
    var s = 0.0
    for i in range(x.n):
        s += x.v[c * x.n + i]
    return s / Float64(x.n)


def _var_ddof1(v: List[Float64]) -> Float64:
    var n = len(v)
    var s = 0.0
    for i in range(n):
        s += v[i]
    var mean = s / Float64(n)
    var ss = 0.0
    for i in range(n):
        var d = v[i] - mean
        ss += _mul(d, d)
    return ss / Float64(n - 1)


def rhat_of(x: Series) -> Float64:
    var means = List[Float64](length=x.m, fill=0.0)
    var within = 0.0
    for c in range(x.m):
        var mean = _chain_mean(x, c)
        means[c] = mean
        var ss = 0.0
        for i in range(x.n):
            var d = x.v[c * x.n + i] - mean
            ss += _mul(d, d)
        within += ss / Float64(x.n - 1)
    within = within / Float64(x.m)
    var nf = Float64(x.n)
    var between = _mul(nf, _var_ddof1(means)) if x.m > 1 else 0.0
    return sqrt((between / within + nf - 1.0) / nf)


def _acov(x: Series, c: Int, mean: Float64, lag: Int) -> Float64:
    var s = 0.0
    var base = c * x.n
    for i in range(x.n - lag):
        s += _mul(x.v[base + i] - mean, x.v[base + i + lag] - mean)
    return s / Float64(x.n)


def _mean_acov(x: Series, means: List[Float64], lag: Int) -> Float64:
    var s = 0.0
    for c in range(x.m):
        s += _acov(x, c, means[c], lag)
    return s / Float64(x.m)


def ess_of(x: Series, relative: Bool) -> Float64:
    """ArviZ's `_ess` (module docstring)."""
    var m = x.m
    var n = x.n
    var nf = Float64(n)
    var means = List[Float64](length=m, fill=0.0)
    for c in range(m):
        means[c] = _chain_mean(x, c)
    var mean_var = _mul(_mean_acov(x, means, 0), nf) / (nf - 1.0)
    var var_plus = _mul(mean_var, nf - 1.0) / nf
    if m > 1:
        var_plus += _var_ddof1(means)
    var rho = List[Float64](length=n, fill=0.0)
    var rho_even = 1.0
    rho[0] = rho_even
    var rho_odd = 1.0 - (mean_var - _mean_acov(x, means, 1)) / var_plus
    rho[1] = rho_odd
    var any_nan = rho_odd != rho_odd
    var t = 1
    while t < n - 3 and (rho_even + rho_odd) > 0.0:  # Geyer's initial positive sequence
        rho_even = 1.0 - (mean_var - _mean_acov(x, means, t + 1)) / var_plus
        rho_odd = 1.0 - (mean_var - _mean_acov(x, means, t + 2)) / var_plus
        if (rho_even + rho_odd) >= 0.0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        any_nan = any_nan or rho_even != rho_even or rho_odd != rho_odd
        t += 2
    var max_t = t - 2
    if rho_even > 0.0:
        rho[max_t + 1] = rho_even
    var u = 1
    while u <= max_t - 2:  # Geyer's initial monotone sequence
        if (rho[u + 1] + rho[u + 2]) > (rho[u - 1] + rho[u]):
            rho[u + 1] = (rho[u - 1] + rho[u]) / 2.0
            rho[u + 2] = rho[u + 1]
        u += 2
    var total = Float64(m * n)
    var s = 0.0
    for i in range(max_t + 1):
        s += rho[i]
    var tau = -1.0 + 2.0 * s
    if max_t + 1 < n:
        tau += rho[max_t + 1]
    var floor = 1.0 / (identical_log64(total) / _LN10)
    if not (tau > floor):
        tau = floor
    if any_nan or rho_even != rho_even:
        return _nan()
    return (1.0 if relative else total) / tau


def _ess_quantile(x: Series, q: Float64, relative: Bool) -> Float64:
    return ess_of(split_chains(_indicator(x, q)), relative)


def _sd_all(x: Series) -> Float64:
    return sqrt(_var_ddof1(x.v))


def _min(a: Float64, b: Float64) -> Float64:
    """The smaller, NaN if either is NaN (numpy's min over a NaN)."""
    if a != a or b != b:
        return _nan()
    return a if a <= b else b


def _max(a: Float64, b: Float64) -> Float64:
    if a != a or b != b:
        return _nan()
    return a if a >= b else b


def rhat_method(x: Series, method: Int) -> Float64:
    if method == RHAT_IDENTITY:
        return rhat_of(x)
    var sp = split_chains(x)
    if method == RHAT_SPLIT:
        return rhat_of(sp)
    if method == RHAT_Z_SCALE:
        return rhat_of(z_scale(sp))
    var folded = rhat_of(z_scale(_fold_abs(sp)))
    if method == RHAT_FOLDED:
        return folded
    return _max(rhat_of(z_scale(sp)), folded)


def ess_method(x: Series, method: Int, relative: Bool) -> Float64:
    if method == ESS_IDENTITY:
        return ess_of(x, relative)
    if method == ESS_BULK:
        return ess_of(z_scale(split_chains(x)), relative)
    if method == ESS_TAIL:
        return _min(_ess_quantile(x, 0.05, relative), _ess_quantile(x, 0.95, relative))
    if method == ESS_MEDIAN:
        return _ess_quantile(x, 0.5, relative)
    var sp = split_chains(x)
    if method == ESS_MEAN:
        return ess_of(sp, relative)
    return _min(ess_of(sp, relative), ess_of(_square(sp), relative))


def mcse_method(x: Series, method: Int) -> Float64:
    var sd = _sd_all(x)
    if method == MCSE_MEAN:
        return sd / sqrt(ess_method(x, ESS_MEAN, False))
    var ess = ess_method(x, ESS_SD, False)
    var fac = sqrt(_mul(_E, identical_pow64(1.0 - 1.0 / ess, ess - 1.0)) - 1.0)
    return _mul(sd, fac)


def gather(addr: Int, wide: Bool, m: Int, n: Int, k: Int, j: Int) -> Series:
    """Parameter j's draws of a C-order (m, n, k) float32 (wide False) or float64 array at `addr`, as float64."""
    var out = List[Float64](length=m * n, fill=0.0)
    if wide:
        var p = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=addr)
        for t in range(m * n):
            out[t] = p[t * k + j]
    else:
        var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)
        for t in range(m * n):
            out[t] = Float64(p[t * k + j])
    return Series(out^, m, n)


def diag_one(which: Int, method: Int, relative: Bool, x: Series) -> Float64:
    if which == DIAG_RHAT:
        return rhat_method(x, method)
    if which == DIAG_ESS:
        return ess_method(x, method, relative)
    return mcse_method(x, method)


def summary_one(x: Series, dst: MutPointer[Float64, MutUntrackedOrigin]):
    """The summary's columns of one parameter (SUM_*)."""
    var s = 0.0
    for i in range(len(x.v)):
        s += x.v[i]
    dst[SUM_MEAN] = s / Float64(len(x.v))
    dst[SUM_SD] = _sd_all(x)
    dst[SUM_MCSE_MEAN] = mcse_method(x, MCSE_MEAN)
    dst[SUM_MCSE_SD] = mcse_method(x, MCSE_SD)
    dst[SUM_ESS_BULK] = ess_method(x, ESS_BULK, False)
    dst[SUM_ESS_TAIL] = ess_method(x, ESS_TAIL, False)
    dst[SUM_RHAT] = rhat_method(x, RHAT_RANK)


def diag_run(which: Int, method: Int, relative: Bool, addr: Int, wide: Bool, m: Int, n: Int, k: Int, dst: Int):
    """One diagnostic of every parameter of a C-order (m, n, k) array: float64 answers at `dst` (k words). With
    `which` < 0 the summary: SUM_COUNT words per parameter, parameter-major. One host task per block of
    parameters."""
    var units = host_predict_task_count_work(k, k * m * n * 16)
    if units < 1:
        units = 1
    var chunk = host_predict_chunk(k, units)

    def task(unit: Int) {imm which, imm method, imm relative, imm addr, imm wide, imm m, imm n, imm k, imm dst,
                         imm chunk}:
        var out = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for j in range(unit * chunk, min((unit + 1) * chunk, k)):  # this task's parameters
            var x = gather(addr, wide, m, n, k, j)
            if which < 0:
                summary_one(x, out + j * SUM_COUNT)
            else:
                out[j] = diag_one(which, method, relative, x)

    host_parallelize(task, units)
