# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Copulas (lane nf-montecarlo, 2026-12-01): Gaussian, Student t, Clayton, Gumbel and Frank; sampling, the density,
the distribution function (Archimedean) and the fit from Kendall's tau. Units: one sample (rvs), one observation
(density, cdf), one (pair of margins, row) for Kendall's counts; the device runs one thread per unit, the host column
unit ranges per core, both through the bodies below.

THE PREPARED PARAMETERS (`copula_prepare`, ONCE per call on the host, the same words for both columns):
    Gaussian   [L (d x d, the lower Cholesky factor of R), R^-1 (d x d), log det R]
    Student t  the Gaussian words, then [df, lgamma((df + d) / 2) + (d - 1) lgamma(df / 2) - d lgamma((df + 1) / 2),
               lgamma((df + 1) / 2) - lgamma(df / 2) - lgamma(1 / 2)], the last what every value of T_df reads
    Clayton    [theta, sum_j log(1 + j theta), j < d]        Gumbel  [theta]
    Frank      [theta, e^{-theta} - 1, log(1 - e^{-|theta|}), log|theta| + log(1 - e^{-|theta|})]
A correlation matrix that is not positive definite is refused (status 1). Every fold is ascending in its index.

SAMPLING (Marshall and Olkin for the Archimedean families; draws: mcrisk/streams.mojo, unit = the sample index):
    Gaussian   z_j = normal j of (seed, MC_PURPOSE_COPULA, i), parked in the sample's output row; x = L z formed
               from the last row up (row j reads z_0 .. z_j only), so it overwrites in place; u_j = N(x_j)
    t          x as above, W = 2 Gamma(df / 2) of (seed, MC_PURPOSE_MIX, i); u_j = T_df(x_j sqrt(df / W))
    Clayton    V = Gamma(1 / theta) (MIX); E_j = Exp(1) j of (COPULA); u_j = (1 + E_j / V)^(-1 / theta)
    Gumbel     alpha = 1 / theta; V positive stable (Chambers-Mallows-Stuck): U = pi (k + 1/2) 2^-24 from the
               24-bit uniform word k at MIX index GAMMA_FREE_AT (strictly inside (0, pi)), E = Exp(1) at MIX index
               GAMMA_FREE_AT + 1, V = sin(alpha U) / sin(U)^(1/alpha) (sin((1 - alpha) U) / E)^((1 - alpha) / alpha);
               theta == 1 gives V = 1 (pinned: independence); u_j = exp(-(E_j / V)^alpha)
    Frank      V ~ Logarithmic(1 - e^{-theta}) by Kemp's LK algorithm from the (0, 1] uniforms at MIX indices
               GAMMA_FREE_AT and GAMMA_FREE_AT + 1 (TIE RULES: U1 > p answers 1; U1 < q^2 answers
               floor(1 + log U1 / log q); otherwise U1 > q answers 1, else 2; q = -expm1(-theta U2)); u_j =
               -log1p(e^{-E_j / V} expm1(-theta)) / theta (log1p and expm1 without cancellation: a small theta keeps
               its digits and theta -> 0 gives e^{-E_j}, independence, continuously)
THE STUDENT t DISTRIBUTION: T_df(x) = 1 - I_{df / (df + x^2)}(df / 2, 1 / 2) / 2 for x > 0 (the mirror for x <= 0),
I the regularized incomplete beta in float32 (core/special_scalar.mojo `special_betainc`; the one tail body,
core/tails_d64.mojo, behind its A/B below). Its quantile (the density needs
it) is PINNED: the bracket [-1, 1] doubles (at most T_PPF_GROW times) until it holds p, then T_PPF_BISECT bisection
steps; at each step F(mid) < p moves the lower end, otherwise the upper (TIE RULE: equal moves the upper); the
answer is the midpoint of the last bracket. Once a step moves neither end (they are neighbours) every later one
would be the same step, so the steps end there: the same answer.
THE DENSITIES: Gaussian and t any dimension; Clayton any dimension (the closed form of its d-th mixed derivative);
Gumbel and Frank in two dimensions. Each is written as its log and the density is exp(log). An observation is a row of
u in (0, 1); a word outside gives NaN.
KENDALL'S TAU (the fit): per pair of margins (a, b), unit (pair, i) counts over j > i the concordant, discordant, tied
in a and tied in b pairs (sign tests on the words: exact), as Int32; per (pair, count) chunks of KT_CHUNK rows sum in
Int64, then the chunks; integer sums, so any order gives the same counts. The finish (float64, host) is tau-b =
(c - d) / sqrt((n0 - n_a)(n0 - n_b)); the elliptical fit is sin(pi tau / 2), Clayton 2 tau / (1 - tau), Gumbel
1 / (1 - tau) (tau <= 0 gives 1: independence), Frank the root of tau = 1 - 4 (1 - D1(theta)) / theta by PINNED
bisection (at most FRANK_BISECT steps on [1e-6, 1e4] for |tau|, until one moves neither end; the sign of tau kept), D1 the Debye function by the composite
Simpson rule on DEBYE_NODES intervals.
"""
# mathlint audit (2026-12-09): the fit's finish takes the owned float64 math (dsqrt64: IEEE on the host;
# identical_exp64: the portable exp, not the machine's libm), never std.math under an alias
from core.d64_words import dw, dv, dsqrt64
from core.d64_math import dsinpi, dtau_b
from mcrisk.arith import (
    FPtr, IPtr, LPtr, mc_m, mc_q, mc_a, mc_s, mc_exp, mc_expm1, mc_log, mc_log1p, mc_sqrt, mc_pow, mc_ncdf, mc_nppf, mc_nan,
)
from mcrisk.streams import (
    McSeed, mc_block, mc_normal_at, mc_normal_pair, mc_uniform_at, mc_uniform_open_at, MC_PURPOSE_COPULA, MC_PURPOSE_MIX,
)
from mcrisk.sampling import mc_gamma, mc_exponential, mc_exponential_of, GAMMA_FREE_AT
from checks.numerics import ftz, identical_sin, identical_exp64
from core.special_scalar import special_lgamma
from std.sys import is_defined
from std.memory import bitcast
from core.d64_words import dfrom_f32
from core.cast_in import f64_to_f32_bits
from core.tails_d64 import d_stdtr, d_stdtrit  # lane w530-t2: the one tail body (the A/B arm below)
from core.special_scalar import special_betainc_at, special_betainc_lead  # lane w530-t1: the one float32 incomplete beta (x_prep/stats.mojo betainc deleted)

comptime COP_GAUSS = 0
comptime COP_T = 1
comptime COP_CLAYTON = 2
comptime COP_GUMBEL = 3
comptime COP_FRANK = 4

comptime COP_RVS = 0
comptime COP_LOGPDF = 1
comptime COP_PDF = 2
comptime COP_CDF = 3
comptime COP_FIT = 4

comptime T_PPF_GROW = 64
comptime T_PPF_BISECT = 48
comptime KT_CHUNK = 4096
comptime KT_WORDS = 4
comptime FRANK_BISECT = 200
#: |theta| at or below which Frank's density and distribution function take the unscaled expm1 / log1p form
#: (`copula_density_unit`): there nothing overflows (|theta| <= 1) and the scaled form's logs near log |theta|
#: cancel; above it the scaled form, whose terms stay in [0, 1] at any |theta|. Both are exact algebra of the same
#: function and accurate at 1 (a numerical rule from the function, no data).
comptime FRANK_SMALL = Float32(1)
comptime DEBYE_NODES = 2000
#: pi, rounded once to float32.
comptime MC_PI = Float32(3.141592653589793)


def copula_check_theta(family: Int, task: Int, theta: Float64, where: String) raises:
    """The Archimedean parameter's domain, once per call on the host (the door calls it; so does the oracle check
    checks/native_tests/oracle_mcrisk.mojo): Clayton theta > 0, Gumbel theta >= 1, Frank any nonzero theta for the
    density and the distribution function (statsmodels' FrankCopula; negative is negative dependence) and theta > 0
    for sampling (Marshall and Olkin's logarithmic mixing). Lane oracle-G7, 2026-12-04."""
    if family == COP_GUMBEL and not (theta >= 1.0):
        raise Error("ValueError: " + where + ": theta must be at least 1")
    if family == COP_CLAYTON and not (theta > 0.0):
        raise Error("ValueError: " + where + ": theta must be positive")
    if family == COP_FRANK and not (theta != 0.0):
        raise Error("ValueError: " + where + ": theta must be nonzero")
    if family == COP_FRANK and task == COP_RVS and not (theta > 0.0):
        raise Error("ValueError: " + where + ": sampling needs theta > 0")


@always_inline
def cop_param_words(family: Int, d: Int) -> Int:
    if family == COP_GAUSS:
        return 2 * d * d + 1
    if family == COP_T:
        return 2 * d * d + 4
    if family == COP_FRANK:
        return 4
    return 2 if family == COP_CLAYTON else 1


def copula_prepare(family: Int, d: Int, corr: FPtr, theta: Float32, df: Float32, mut prm: List[Float32]) -> Int:
    """The prepared words (module docstring) into prm (cop_param_words long). Answers 0, or 1 when the correlation
    matrix is not positive definite."""
    if family == COP_CLAYTON or family == COP_GUMBEL:
        prm[0] = theta
        if family == COP_CLAYTON:
            var lead = Float32(0)
            for j in range(d):  # small-loop(the margins, ascending, once per call: every observation's density reads the sum)
                lead = mc_a(lead, mc_log(mc_a(Float32(1), mc_m(Float32(j), theta))))
            prm[1] = lead
        return 0
    if family == COP_FRANK:
        prm[0] = theta
        prm[1] = mc_expm1(-theta)  # e^-theta - 1 without the cancellation of exp - 1 for a small theta
        # the density's and the distribution function's constants (`_frank_bracket`), once per call: both are
        # finite for every nonzero theta (e^{-theta} - 1 itself overflows float32 for theta below -88.7)
        var t = abs(theta)
        prm[2] = mc_log(-mc_expm1(-t))
        prm[3] = mc_a(mc_log(t), prm[2])
        return 0
    var dd = d * d
    for j in range(d):  # small-loop(the factor's columns: d margins, once per call)
        var s = corr[unsafe_offset=j * d + j]
        for p in range(j):  # small-loop(the column's earlier entries, ascending)
            s = mc_s(s, mc_m(prm[j * d + p], prm[j * d + p]))
        if not (s > Float32(0)):
            return 1
        var ljj = mc_sqrt(s)
        prm[j * d + j] = ljj
        for i in range(j + 1, d):  # small-loop(the column's rows)
            var t = corr[unsafe_offset=i * d + j]
            for p in range(j):  # small-loop(ascending)
                t = mc_s(t, mc_m(prm[i * d + p], prm[j * d + p]))
            prm[i * d + j] = mc_q(t, ljj)
    # L^-1 by forward substitution, column by column; then R^-1 = L^-T L^-1
    var linv = List[Float32](length=dd, fill=Float32(0))
    for c in range(d):  # small-loop(the inverse's columns)
        for i in range(c, d):  # small-loop(forward substitution rows)
            var t = Float32(1) if i == c else Float32(0)
            for p in range(c, i):  # small-loop(ascending)
                t = mc_s(t, mc_m(prm[i * d + p], linv[p * d + c]))
            linv[i * d + c] = mc_q(t, prm[i * d + i])
    for i in range(d):  # small-loop(R^-1 rows)
        for j in range(d):  # small-loop(R^-1 columns)
            var t = Float32(0)
            for p in range(max(i, j), d):  # small-loop(ascending)
                t = mc_a(t, mc_m(linv[p * d + i], linv[p * d + j]))
            prm[dd + i * d + j] = t
    var logdet = Float32(0)
    for j in range(d):  # small-loop(the diagonal, ascending)
        logdet = mc_a(logdet, mc_log(prm[j * d + j]))
    prm[2 * dd] = mc_m(Float32(2), logdet)
    if family == COP_T:
        prm[2 * dd + 1] = df
        var fd = Float32(d)
        var c0 = special_lgamma(mc_m(Float32(0.5), mc_a(df, fd)))
        c0 = mc_a(c0, mc_m(mc_s(fd, Float32(1)), special_lgamma(mc_m(Float32(0.5), df))))
        c0 = mc_s(c0, mc_m(fd, special_lgamma(mc_m(Float32(0.5), mc_a(df, Float32(1))))))
        prm[2 * dd + 2] = c0
        prm[2 * dd + 3] = special_betainc_lead(mc_m(Float32(0.5), df), Float32(0.5))
    return 0


# ---------------------------------------------------------------- the Student t distribution
# ONE BODY, BEHIND ITS A/B (lane w530-t2, 2026-12-20; task T2 of the expose list). The tree's one tail body is
# core/tails_d64.mojo (the public `special.stdtr` / `stdtrit`, every statistics test); with
# -D MOJOLEARN_MCRISK_FAST_T_ONE_BODY the copula's margin reads it: t_cdf is `d_stdtr` and t_ppf `d_stdtrit` (Halley
# steps on the incomplete beta) on the widened words, rounded once to float32. The default is still the float32 path
# below (the float32 incomplete beta core/special_scalar.mojo `special_betainc`, this kernel's own, which no public
# function reaches: a public special.* / stats.* call computes in float64 on the one body and rounds once; and the
# pinned bisection), because these run per sample and per margin inside the copula kernels and the one body is
# binary64 (soft binary64 on Apple, a 1/64-rate unit on the L40S): AGENTS.md "When a removal needs a measurement"
# (a different precision on a hot path) times the replacement first (docs/apple-fast/EXPERIMENTS.md, the define's
# row). The winner stays and the other arm is deleted with its tombstone.
comptime MCRISK_T_ONE_BODY = is_defined["MOJOLEARN_MCRISK_FAST_T_ONE_BODY"]()


@always_inline
def t_cdf(x: Float32, df: Float32, lead: Float32) -> Float32:
    """T_df(x); `lead` the prepared words' last (module docstring), which no x moves (three log gammas a value before)."""
    comptime if MCRISK_T_ONE_BODY:
        return bitcast[DType.float32](f64_to_f32_bits(d_stdtr(dfrom_f32(df), dfrom_f32(x))))
    var z = mc_q(df, mc_a(df, mc_m(x, x)))
    var tail = mc_m(Float32(0.5), special_betainc_at(mc_m(Float32(0.5), df), Float32(0.5), z, lead))
    return mc_s(Float32(1), tail) if x > Float32(0) else tail


@always_inline
def t_ppf(p: Float32, df: Float32, lead: Float32) -> Float32:
    """The pinned quantile (module docstring); NaN outside (0, 1)."""
    if not (p > Float32(0) and p < Float32(1)):
        return mc_nan()
    comptime if MCRISK_T_ONE_BODY:
        return bitcast[DType.float32](f64_to_f32_bits(d_stdtrit(dfrom_f32(df), dfrom_f32(p))))
    var lo = Float32(-1)
    var hi = Float32(1)
    for _ in range(T_PPF_GROW):  # the pinned bracket growth
        if t_cdf(lo, df, lead) <= p:
            break
        lo = mc_m(lo, Float32(2))
    for _ in range(T_PPF_GROW):  # the pinned bracket growth
        if t_cdf(hi, df, lead) >= p:
            break
        hi = mc_m(hi, Float32(2))
    for _ in range(T_PPF_BISECT):  # the pinned bisection steps
        var mid = mc_m(Float32(0.5), mc_a(lo, hi))
        if t_cdf(mid, df, lead) < p:
            if mid == lo:
                break  # (neither end moves any more)
            lo = mid
        else:
            if mid == hi:
                break
            hi = mid
    return mc_m(Float32(0.5), mc_a(lo, hi))


# ---------------------------------------------------------------- sampling
@always_inline
def _frank_log_series(seed: McSeed, i: Int, theta: Float32, em1: Float32) -> Float32:
    """Kemp's LK draw of the logarithmic distribution with p = 1 - e^{-theta} = -em1 (module docstring)."""
    var p = -em1
    var u1 = mc_uniform_open_at(seed, MC_PURPOSE_MIX, i, GAMMA_FREE_AT)
    if u1 > p:
        return Float32(1)
    var u2 = mc_uniform_open_at(seed, MC_PURPOSE_MIX, i, GAMMA_FREE_AT + 1)
    # q = 1 - (1 - p)^u2 = 1 - e^{-theta u2} = -expm1(-theta u2). Lane audit-num (2026-12-05): was 1 -
    # exp(u2 log(1 + em1)), whose log of 1 + em1 (= e^{-theta}, rounded) and 1 - exp(.) both cancel for a small theta.
    var q = -mc_expm1(-mc_m(u2, theta))
    if u1 < mc_m(q, q):
        var k = mc_a(Float32(1), mc_q(mc_log(u1), mc_log(q)))
        return Float32(Int(k))  # floor: k >= 1 here
    if u1 > q:
        return Float32(1)
    return Float32(2)


@always_inline
def _gumbel_stable(seed: McSeed, i: Int, theta: Float32) -> Float32:
    if theta == Float32(1):
        return Float32(1)
    var alpha = mc_q(Float32(1), theta)
    var w = mc_uniform_at(seed, MC_PURPOSE_MIX, i, GAMMA_FREE_AT)
    var u = mc_m(MC_PI, mc_a(w, Float32(2.9802322387695312e-08)))  # pi (k + 1/2) 2^-24
    var e = mc_exponential(seed, MC_PURPOSE_MIX, i, GAMMA_FREE_AT + 1)
    var su = ftz(identical_sin(u))
    var a1 = mc_q(ftz(identical_sin(mc_m(alpha, u))), mc_pow(su, theta))
    var oma = mc_s(Float32(1), alpha)
    var a2 = mc_pow(mc_q(ftz(identical_sin(mc_m(oma, u))), e), mc_q(oma, alpha))
    return mc_m(a1, a2)


@always_inline
def copula_rvs_unit(family: Int, d: Int, prm: FPtr, seed: McSeed, dst: FPtr, i: Int):
    """Sample i: its d uniforms into dst[i, :]."""
    var at = i * d
    if family == COP_GAUSS or family == COP_T:
        var scale = Float32(1)
        var df = Float32(0)
        var lead = Float32(0)
        if family == COP_T:
            df = prm[unsafe_offset=2 * d * d + 1]
            lead = prm[unsafe_offset=2 * d * d + 3]
            var w = mc_m(Float32(2), mc_gamma(seed, MC_PURPOSE_MIX, i, mc_m(Float32(0.5), df)))
            scale = mc_sqrt(mc_q(df, w))
        for b in range(d // 2):  # the sample's normals, parked in its own output row, two a block
            var zz = mc_normal_pair(seed, MC_PURPOSE_COPULA, i, b)
            dst[unsafe_offset=at + 2 * b] = zz[0]
            dst[unsafe_offset=at + 2 * b + 1] = zz[1]
        if (d & 1) != 0:
            dst[unsafe_offset=at + d - 1] = mc_normal_at(seed, MC_PURPOSE_COPULA, i, d - 1)
        for back in range(d):  # rows of L z from the last: row j reads z_0 .. z_j, which rows below j no longer need
            var j = d - 1 - back
            var x = Float32(0)
            for p in range(j + 1):  # row j, ascending
                x = mc_a(x, mc_m(prm[unsafe_offset=j * d + p], dst[unsafe_offset=at + p]))
            if family == COP_T:
                dst[unsafe_offset=at + j] = t_cdf(mc_m(x, scale), df, lead)
            else:
                dst[unsafe_offset=at + j] = mc_ncdf(x)
        return
    var theta = prm[unsafe_offset=0]
    var v: Float32
    if family == COP_CLAYTON:
        v = mc_gamma(seed, MC_PURPOSE_MIX, i, mc_q(Float32(1), theta))
    elif family == COP_GUMBEL:
        v = _gumbel_stable(seed, i, theta)
    else:
        v = _frank_log_series(seed, i, theta, prm[unsafe_offset=1])
    var words = SIMD[DType.uint32, 4](UInt32(0))
    for j in range(d):  # the margins, whose four draws a block holds (`mc_exponential`, its block made once)
        if (j & 3) == 0:
            words = mc_block(seed, MC_PURPOSE_COPULA, i, j // 4)
        var e = mc_exponential_of(words, j)
        var t = mc_q(e, v)
        if family == COP_CLAYTON:
            dst[unsafe_offset=at + j] = mc_pow(mc_a(Float32(1), t), -mc_q(Float32(1), theta))
        elif family == COP_GUMBEL:
            dst[unsafe_offset=at + j] = mc_exp(-mc_pow(t, mc_q(Float32(1), theta)))
        else:
            # -log1p(e^{-t} em1) / theta. Lane audit-num (2026-12-05): was -log(1 + e^{-t} em1) / theta, whose
            # 1 + (a number near -theta) lost the digits of a small theta (about eps32 / theta relative).
            dst[unsafe_offset=at + j] = -mc_q(mc_log1p(mc_m(mc_exp(-t), prm[unsafe_offset=1])), theta)


# ---------------------------------------------------------------- the density and the distribution function
@always_inline
def _quad_rinv(prm: FPtr, d: Int, xs: FPtr, xb: Int) -> Float32:
    """x' R^-1 x, the rows of R^-1 x ascending, then the dot ascending."""
    var dd = d * d
    var acc = Float32(0)
    for i in range(d):  # rows
        var r = Float32(0)
        for j in range(d):  # columns, ascending
            r = mc_a(r, mc_m(prm[unsafe_offset=dd + i * d + j], xs[unsafe_offset=xb + j]))
        acc = mc_a(acc, mc_m(xs[unsafe_offset=xb + i], r))
    return acc


@always_inline
def copula_density_unit(family: Int, task: Int, d: Int, prm: FPtr, data: FPtr, work: FPtr, dst: FPtr, i: Int):
    """Observation i: its log density, density or (Archimedean) distribution function into dst[i]. `work` holds d
    words per observation (the margins' quantiles of an elliptical family)."""
    var at = i * d
    var y_out: Float32
    if family == COP_GAUSS or family == COP_T:
        var df = prm[unsafe_offset=2 * d * d + 1] if family == COP_T else Float32(0)
        var sq = Float32(0)
        var marg = Float32(0)
        for j in range(d):  # the margins' quantiles
            var x: Float32
            if family == COP_T:
                x = t_ppf(data[unsafe_offset=at + j], df, prm[unsafe_offset=2 * d * d + 3])
                marg = mc_a(marg, mc_log(mc_a(Float32(1), mc_q(mc_m(x, x), df))))
            else:
                x = mc_nppf(data[unsafe_offset=at + j])
                sq = mc_a(sq, mc_m(x, x))
            work[unsafe_offset=at + j] = x
        var qf = _quad_rinv(prm, d, work, at)
        var half_logdet = mc_m(Float32(0.5), prm[unsafe_offset=2 * d * d])
        if family == COP_GAUSS:
            y_out = mc_s(-half_logdet, mc_m(Float32(0.5), mc_s(qf, sq)))
        else:
            var c0 = prm[unsafe_offset=2 * d * d + 2]
            var main = mc_m(mc_m(Float32(0.5), mc_a(df, Float32(d))), mc_log(mc_a(Float32(1), mc_q(qf, df))))
            var tails = mc_m(mc_m(Float32(0.5), mc_a(df, Float32(1))), marg)
            y_out = mc_a(mc_s(mc_s(c0, half_logdet), main), tails)
    elif family == COP_CLAYTON:
        var theta = prm[unsafe_offset=0]
        if task == COP_CDF:
            var s = Float32(0)
            for j in range(d):  # ascending
                s = mc_a(s, mc_s(mc_pow(data[unsafe_offset=at + j], -theta), Float32(1)))
            y_out = mc_pow(mc_a(Float32(1), s), -mc_q(Float32(1), theta))
        else:
            var lead = prm[unsafe_offset=1]
            var logs = Float32(0)
            var pw = Float32(0)
            for j in range(d):  # ascending
                logs = mc_a(logs, mc_log(data[unsafe_offset=at + j]))
                pw = mc_a(pw, mc_pow(data[unsafe_offset=at + j], -theta))
            var base = mc_a(mc_s(pw, Float32(d)), Float32(1))
            y_out = mc_s(mc_s(lead, mc_m(mc_a(Float32(1), theta), logs)),
                       mc_m(mc_a(Float32(d), mc_q(Float32(1), theta)), mc_log(base)))
    elif family == COP_GUMBEL:
        var theta = prm[unsafe_offset=0]
        var u = data[unsafe_offset=at]
        var v = data[unsafe_offset=at + 1]
        var x = -mc_log(u)
        var y = -mc_log(v)
        var s = mc_a(mc_pow(x, theta), mc_pow(y, theta))
        var a = mc_pow(s, mc_q(Float32(1), theta))
        if task == COP_CDF:
            y_out = mc_exp(-a)
        else:
            y_out = mc_a(mc_a(mc_a(-a, x), y), mc_m(mc_s(theta, Float32(1)), mc_a(mc_log(x), mc_log(y))))
            y_out = mc_a(y_out, mc_m(mc_s(mc_q(Float32(2), theta), Float32(2)), mc_log(s)))
            y_out = mc_a(y_out, mc_log(mc_a(Float32(1), mc_q(mc_s(theta, Float32(1)), a))))
    else:
        # Frank through one scaled body for both tasks (audit-o3, 2026-12-05): with t = |theta|, w = 1 - v,
        # A = 1 - e^{-t v}, B = 1 - e^{-t w} (by mc_expm1) and d = u - v (theta > 0) or u - w (theta < 0),
        #   den = (1 - e^-th) - (1 - e^-th u)(1 - e^-th v) = sign(theta) e^{-th k} br,
        #   br = A + e^{-t|d|} B when d <= 0 (theta > 0) or d >= 0 (theta < 0), else e^{-t|d|} A + B,
        # k = min(u, v) for theta > 0; for theta < 0, |den| = e^{t (v + max(u, w))} br. Both terms of br are
        # positive and in [0, 1], so nothing cancels, underflows or overflows: the old forms took e^{-theta u}
        # unscaled (flushed to 0 for theta u above 87, inf for theta u below -88: logpdf inf / NaN once |theta|
        # passes ~90, where statsmodels' float64 still answers), and the distribution function 1 + (e^-th u - 1)(e^-th v - 1) /
        # (e^-th - 1) cancels to 0 for a large theta. Then
        #   log c = log t + log(1 - e^-t) - t |d| - 2 log br,
        #   C = min(u, v) - (log br - log(1 - e^-t)) / t (theta > 0), max(u - w, 0) + (log br - log(1 - e^-t)) / t
        #   (theta < 0; the lower Frechet bound plus the same term). prm[2] = log(1 - e^-t), prm[3] = log t +
        # prm[2] (`copula_prepare`). Bits change for Frank pdf / logpdf / cdf on every column.
        var theta = prm[unsafe_offset=0]
        var t = abs(theta)
        var u = data[unsafe_offset=at]
        var v = data[unsafe_offset=at + 1]
        if t <= FRANK_SMALL:
            # |theta| <= 1 (lane audit-num, 2026-12-05): the scaled body below takes C from (log br - log(1 - e^-t))
            # / t, two logs near log t whose difference cancels (eps32 |log t| / t absolute: 5e-3 at 1e-4, all
            # digits gone at 1e-6), and log c from four logs near log t summing to about 0. Here nothing is
            # large: a = expm1(-theta u), b = expm1(-theta v), em1 = expm1(-theta) (prm[1]), all of theta's sign
            # and size; C = -log1p(a b / em1) / theta and c = theta (-em1) e^{-theta (u + v)} / (em1 + a b)^2,
            # each a product of relatively exact factors (em1 + a b adds two numbers of one sign for theta < 0 and
            # |a b| <= |em1| (1 - e^{-t}) for theta > 0). Both signs; theta -> 0 gives uv and 1 continuously.
            # Lane audit-num (second pass, 2026-12-05): a b / em1 is taken as a (b / em1) and the density's ratio as
            # (theta / den) (-em1 / den): the products a b and theta (-em1) are about theta^2 and underflow below
            # |theta| ~ 1e-19 (C read 0, c NaN), while each quotient is about 1 or u; a theta that rounds to a
            # float32 zero (a nonzero float64 below the float32 range) is independence, uv and density 1.
            if t == Float32(0):
                y_out = mc_m(u, v) if task == COP_CDF else Float32(0)
                if task == COP_PDF:
                    y_out = Float32(1)
                dst[unsafe_offset=i] = y_out
                return
            var a_s = mc_expm1(-mc_m(theta, u))
            var b_s = mc_expm1(-mc_m(theta, v))
            if task == COP_CDF:
                y_out = -mc_q(mc_log1p(mc_m(a_s, mc_q(b_s, prm[unsafe_offset=1]))), theta)
            else:
                var sden = mc_a(prm[unsafe_offset=1], mc_m(a_s, b_s))
                var ratio = mc_m(mc_q(theta, sden), mc_q(-prm[unsafe_offset=1], sden))
                y_out = mc_s(mc_log(ratio), mc_m(theta, mc_a(u, v)))
            if task == COP_PDF:
                y_out = mc_exp(y_out)
            dst[unsafe_offset=i] = y_out
            return
        var w = mc_s(Float32(1), v)
        var pos = theta > Float32(0)
        var dd = mc_s(u, v) if pos else mc_s(u, w)
        var first = (dd <= Float32(0)) if pos else (dd >= Float32(0))
        var td = mc_m(t, abs(dd))
        var g = mc_exp(-td)
        var big_a = -mc_expm1(-mc_m(t, v))
        var big_b = -mc_expm1(-mc_m(t, w))
        var br = mc_a(big_a, mc_m(g, big_b)) if first else mc_a(mc_m(g, big_a), big_b)
        var lbr = mc_log(br)
        if task == COP_CDF:
            var tail = mc_q(mc_s(lbr, prm[unsafe_offset=2]), t)
            if pos:
                y_out = mc_s(u if first else v, tail)
            else:
                y_out = mc_a(dd if first else Float32(0), tail)
        else:
            y_out = mc_s(mc_s(prm[unsafe_offset=3], td), mc_m(Float32(2), lbr))
    if task == COP_PDF:
        y_out = mc_exp(y_out)
    dst[unsafe_offset=i] = y_out


# ---------------------------------------------------------------- Kendall's tau
@always_inline
def kt_pair(pi: Int, d: Int) -> Tuple[Int, Int]:
    """The margins (a, b), a < b, of pair index pi in row-major order of the upper triangle."""
    var k = pi
    for a in range(d):  # small-loop(the margins)
        var span = d - 1 - a
        if k < span:
            return (a, a + 1 + k)
        k -= span
    return (0, 1)


@always_inline
def kt_count_unit(data: FPtr, n: Int, d: Int, counts: IPtr, unit: Int):
    """Unit = (pair, i): concordant, discordant, tied-in-a and tied-in-b pairs (i, j > i) into counts[unit, 0:4]."""
    var pi = unit // n
    var i = unit - pi * n
    var ab = kt_pair(pi, d)
    var xa = data[unsafe_offset=i * d + ab[0]]
    var xb = data[unsafe_offset=i * d + ab[1]]
    var c = Int32(0)
    var dis = Int32(0)
    var ta = Int32(0)
    var tb = Int32(0)
    for j in range(i + 1, n):  # the later rows
        var da = data[unsafe_offset=j * d + ab[0]]
        var db = data[unsafe_offset=j * d + ab[1]]
        var sa = 0 if da == xa else (1 if da > xa else -1)
        var sb = 0 if db == xb else (1 if db > xb else -1)
        if sa == 0:
            ta += 1
        if sb == 0:
            tb += 1
        if sa != 0 and sb != 0:
            if sa == sb:
                c += 1
            else:
                dis += 1
    counts[unsafe_offset=unit * KT_WORDS] = c
    counts[unsafe_offset=unit * KT_WORDS + 1] = dis
    counts[unsafe_offset=unit * KT_WORDS + 2] = ta
    counts[unsafe_offset=unit * KT_WORDS + 3] = tb


@always_inline
def kt_chunks(n: Int) -> Int:
    return (n + KT_CHUNK - 1) // KT_CHUNK


@always_inline
def kt_chunk_unit(counts: IPtr, n: Int, partial: LPtr, unit: Int):
    """Unit = (pair, word, chunk): the chunk's Int64 sum of one count."""
    var chunks = kt_chunks(n)
    var ch = unit % chunks
    var rest = unit // chunks
    var w = rest % KT_WORDS
    var pi = rest // KT_WORDS
    var acc = Int64(0)
    for i in range(ch * KT_CHUNK, min(n, (ch + 1) * KT_CHUNK)):  # the chunk's rows
        acc += Int64(counts[unsafe_offset=(pi * n + i) * KT_WORDS + w])
    partial[unsafe_offset=unit] = acc


@always_inline
def kt_total_unit(partial: LPtr, n: Int, total: LPtr,
                  unit: Int):
    """Unit = (pair, word): the sum of its chunks."""
    var chunks = kt_chunks(n)
    var acc = Int64(0)
    for ch in range(chunks):  # the chunks
        acc += partial[unsafe_offset=unit * chunks + ch]
    total[unsafe_offset=unit] = acc


def _debye1(theta: Float64) -> Float64:
    """D1(theta) = (1 / theta) int_0^theta t / (e^t - 1) dt by the composite Simpson rule on DEBYE_NODES intervals
    (the integrand's limit 1 at t = 0), summed ascending."""
    var h = theta / Float64(DEBYE_NODES)
    var acc = 0.0
    for k in range(DEBYE_NODES + 1):  # small-loop(the quadrature nodes, once per bisection step)
        var t = h * Float64(k)
        var f = 1.0 if t == 0.0 else t / (identical_exp64(t) - 1.0)
        var wgt = 1.0 if (k == 0 or k == DEBYE_NODES) else (4.0 if k % 2 == 1 else 2.0)
        acc += wgt * f
    return acc * h / 3.0 / theta


def _frank_tau(theta: Float64) -> Float64:
    return 1.0 - 4.0 * (1.0 - _debye1(theta)) / theta


def copula_param_from_tau(family: Int, tau: Float64) -> Float64:
    """The fitted parameter from Kendall's tau (module docstring), float64 on the host for both columns."""
    if family == COP_GAUSS or family == COP_T:
        # sin(pi tau / 2) = sinpi(tau / 2) through the portable binary64 words (core/d64_math dsinpi): std `sin`
        # linked the platform libm into the CPU binary and the wheel's platform-math audit refused it (2026-12-03).
        return dv(dsinpi(dw(tau / 2.0)))
    if family == COP_CLAYTON:
        return 2.0 * tau / (1.0 - tau)
    if family == COP_GUMBEL:
        return 1.0 / (1.0 - tau) if tau > 0.0 else 1.0
    if tau == 0.0:
        return 0.0
    var target = abs(tau)
    var lo = 1e-6
    var hi = 1e4
    for _ in range(FRANK_BISECT):  # small-loop(the pinned bisection steps)
        var mid = 0.5 * (lo + hi)
        if _frank_tau(mid) < target:
            if mid == lo:
                break  # (neither end moves any more: some 60 steps of the 200, each a quadrature)
            lo = mid
        else:
            if mid == hi:
                break
            hi = mid
    var th = 0.5 * (lo + hi)
    return th if tau > 0.0 else -th


#: -D MOJOLEARN_MCRISK_FAST_TAU_B_ONE_BODY (default off, no A/B yet: docs/plans/OPEN_WORK_0.9.2.md section G): tau-b by
#: core/d64_math.mojo `dtau_b`, SciPy's form, one root and one division more for each pair of columns.
comptime MCRISK_TAU_B_ONE_BODY = is_defined["MOJOLEARN_MCRISK_FAST_TAU_B_ONE_BODY"]()


def kendall_tau_b(c: Int64, dis: Int64, ta: Int64, tb: Int64, n: Int) -> Float64:
    """tau-b of the counts; 0 for a line of one value. Once per pair of columns."""
    comptime if MCRISK_TAU_B_ONE_BODY:
        var pairs = n * (n - 1) // 2
        var untied_a = pairs - Int(ta)
        var untied_b = pairs - Int(tb)
        if untied_a <= 0 or untied_b <= 0:
            return 0.0
        return dv(dtau_b(Int(c) - Int(dis), untied_a, untied_b))
    else:
        var n0 = Float64(n) * Float64(n - 1) / 2.0
        var den = dsqrt64((n0 - Float64(ta)) * (n0 - Float64(tb)))
        if not (den > 0.0):
            return 0.0
        return (Float64(c) - Float64(dis)) / den


def copula_fit_finish(family: Int, d: Int, n: Int, totals: LPtr, dst: MutPointer[Float64, MutAnyOrigin]):
    """From the Kendall counts (pairs x KT_WORDS Int64) to the fitted parameters, on the host for both columns: the
    d x d correlation matrix of an elliptical family (unit diagonal), or the Archimedean theta (d = 2)."""
    if family == COP_GAUSS or family == COP_T:
        for a in range(d):  # small-loop(the diagonal)
            dst[unsafe_offset=a * d + a] = 1.0
        var pi = 0
        for a in range(d):  # small-loop(the upper triangle, row-major: the pair order of kt_pair)
            for b in range(a + 1, d):  # small-loop(the upper triangle)
                var at = pi * KT_WORDS
                var tau = kendall_tau_b(totals[unsafe_offset=at], totals[unsafe_offset=at + 1], totals[unsafe_offset=at + 2], totals[unsafe_offset=at + 3], n)
                var rho = copula_param_from_tau(family, tau)
                dst[unsafe_offset=a * d + b] = rho
                dst[unsafe_offset=b * d + a] = rho
                pi += 1
        return
    var tau = kendall_tau_b(totals[unsafe_offset=0], totals[unsafe_offset=1], totals[unsafe_offset=2], totals[unsafe_offset=3], n)
    dst[unsafe_offset=0] = copula_param_from_tau(family, tau)
