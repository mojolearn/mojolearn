# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Float64 functions over `core/d64_words.mojo`'s words that soft_f64 does not have, written ONCE for the host loop
and every kernel (lane cov-nf-a, 2026-12-01, the GPU-gap round): sin(pi x), cos(pi x), tan(pi x), pow, 10^x, the
hyperbolic functions, log Gamma and the modified Bessel I0.

Each function is signal/sig_math.mojo's (and signal/changepoint.mojo's `lgamma64`) STATEMENT FOR STATEMENT, every
operation the d64 word operation of the same IEEE operation (`dmul` the pinned product, `dexp` / `dlog` / `dpow` the
portable seams on the host and soft_f64's statement-for-statement copies in a kernel). So the host column keeps the
words the float64 code made, and every device column equals them. The constants are their float64 bit patterns
(a kernel holds no Float64).

FIXED EVALUATIONS (the pins):
  * sinpi / cospi: the exact reduction |x| mod 2 (Sterbenz), the folds of sig_math, then the Taylor polynomials
    through x^17 (sine) and x^18 (cosine) on [0, pi/4], Horner in x^2 with the pinned product;
  * lgamma: shifted up to x >= 15 (the product of the shifts pinned, divided out in log space), then Stirling's
    series through 1 / (156 x^13);
  * I0: the power series in ascending k, stopping after the first term <= sum * 2^-54 (ties stop) or 1000 terms.

No module state. Nothing here allocates, launches or reads Python.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu, is_gpu
from core.soft_f64 import sf64_pow
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dw, dv, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dlt, dle, dge, dneg,
    dabs, dfloor, dfrom_int,
)
from checks.numerics import identical_pow64
from core.classical_fast_nvamd import CF_D64_DEVICE_NATIVE  # the fast form is imported inside the branch it gates

comptime D64_PI = UInt64(0x400921FB54442D18)
comptime D64_LN10 = UInt64(0x40026BB1BBB55516)
comptime D64_QUARTER = UInt64(0x3FD0000000000000)
comptime D64_FIFTEEN = UInt64(0x402E000000000000)

comptime _S1 = UInt64(0xBFC5555555555555)
comptime _S2 = UInt64(0x3F81111111111111)
comptime _S3 = UInt64(0xBF2A01A01A01A01A)
comptime _S4 = UInt64(0x3EC71DE3A556C734)
comptime _S5 = UInt64(0xBE5AE64567F544E4)
comptime _S6 = UInt64(0x3DE6124613A86D09)
comptime _S7 = UInt64(0xBD6AE7F3E733B81F)
comptime _S8 = UInt64(0x3CE952C77030AD4A)
comptime _C1 = UInt64(0xBFE0000000000000)
comptime _C2 = UInt64(0x3FA5555555555555)
comptime _C3 = UInt64(0xBF56C16C16C16C17)
comptime _C4 = UInt64(0x3EFA01A01A01A01A)
comptime _C5 = UInt64(0xBE927E4FB7789F5C)
comptime _C6 = UInt64(0x3E21EED8EFF8D898)
comptime _C7 = UInt64(0xBDA93974A8C07C9D)
comptime _C8 = UInt64(0x3D2AE7F3E733B81F)
comptime _C9 = UInt64(0xBCA6827863B97D97)

#: Stirling's coefficients, in the order lgamma64 adds them
comptime _L156 = UInt64(0x3F7A41A41A41A41A)    # 1 / 156
comptime _L691 = UInt64(0xBF5F6AB0D9993C7D)    # -691 / 360360
comptime _L1188 = UInt64(0x3F4B951E2B18FF23)   # 1 / 1188
comptime _L1680 = UInt64(0xBF43813813813814)   # -1 / 1680
comptime _L1260 = UInt64(0x3F4A01A01A01A01A)   # 1 / 1260
comptime _L360 = UInt64(0xBF66C16C16C16C17)    # -1 / 360
comptime _L12 = UInt64(0x3FB5555555555555)     # 1 / 12
#: log(2 pi) / 2, the correctly rounded word (lane w530-t1a: was 0.5 dlog(2 pi), one logarithm in every call)
comptime _HALF_LOG_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178

#: I0's stopping fraction 2^-54
comptime _I0_STOP = UInt64(0x3C90000000000000)


@always_inline
def dpow(x: D64, p: D64) -> D64:
    """x ** p: `portable_pow64` (host: `identical_pow64`; kernel: `sf64_pow`, its statement-for-statement copy)."""
    comptime if CF_D64_DEVICE_NATIVE and is_gpu():
        from core.d64_words_fast import d64f_pow
        return d64f_pow(x, p)
    elif is_gpu():
        return sf64_pow(x, p)
    else:
        return dw(identical_pow64(dv(x), dv(p)))


@always_inline
def _horner(p: D64, x2: D64, c: D64) -> D64:
    return dadd(dmul(p, x2), c)


@always_inline
def _horner_pick(i: Int, c0: D64, c1: D64, c2: D64, c3: D64, c4: D64, c5: D64, c6: D64, c7: D64, c8: D64, c9: D64,
                 c10: D64, c11: D64) -> D64:
    """The i-th of twelve words (i a compile-time number at every call: the chain folds to the word)."""
    if i == 0:
        return c0
    if i == 1:
        return c1
    if i == 2:
        return c2
    if i == 3:
        return c3
    if i == 4:
        return c4
    if i == 5:
        return c5
    if i == 6:
        return c6
    if i == 7:
        return c7
    if i == 8:
        return c8
    if i == 9:
        return c9
    if i == 10:
        return c10
    return c11


@always_inline
def d_horner[N: Int, SD: Bool](x: D64, c0: D64, c1: D64, c2: D64 = D64_ZERO, c3: D64 = D64_ZERO, c4: D64 = D64_ZERO,
                               c5: D64 = D64_ZERO, c6: D64 = D64_ZERO, c7: D64 = D64_ZERO, c8: D64 = D64_ZERO,
                               c9: D64 = D64_ZERO, c10: D64 = D64_ZERO, c11: D64 = D64_ZERO) -> D64:
    """ONE HORNER CHAIN of N coefficients (2 <= N <= 12), given leading one first (lane w953, 2026-12-27): r = c0, then for
    each next coefficient c the step r = r x + c, written `dadd(dmul(r, x), c)` (`_horner` above) or, for SD,
    `dadd(c, dmul(x, r))` (core/special_d64.mojo `_sd_horner`); the product pinned, never fused.
    Everywhere but in an Apple kernel the steps are compile-time ones: the statements a chain written out step by step has,
    the same operations on the same operands in the same order, nothing added. In an Apple kernel, where the Mojo compiler's
    Metal path inlines every call and each step written out was one more copy of the soft product and sum, the coefficients
    are put into an array and the same steps run in one loop: one product and one sum inlined a chain, the same words. The
    coefficients are written once, at the call, for both forms."""
    comptime if is_apple_gpu():
        var c = Array[UInt64, 12](fill=D64_ZERO)
        comptime for j in range(1, N):
            c[j] = _horner_pick(j, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11)
        var r = c0
        for i in range(1, N):  # small-loop(the chain's steps of one scalar: at most eleven)
            comptime if SD:
                r = dadd(c[i], dmul(x, r))
            else:
                r = dadd(dmul(r, x), c[i])
        return r
    else:
        var r = c0
        comptime for j in range(1, N):
            comptime if SD:
                r = dadd(_horner_pick(j, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11), dmul(x, r))
            else:
                r = dadd(dmul(r, x), _horner_pick(j, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11))
        return r


@always_inline
def dsin_small(x: D64) -> D64:
    """sin(x), x in radians, |x| <= pi / 4: the Taylor polynomial through x^17."""
    var x2 = dmul(x, x)
    var ps = d_horner[9, False](x2, _S8, _S7, _S6, _S5, _S4, _S3, _S2, _S1, D64_ONE)
    return dmul(x, ps)


@always_inline
def _sin_poly(r: D64) -> D64:
    """sin(pi r) for 0 <= r <= 1/4."""
    return dsin_small(dmul(r, D64_PI))


@always_inline
def _cos_poly(r: D64) -> D64:
    """cos(pi r) for 0 <= r <= 1/4."""
    return dcos_small(dmul(r, D64_PI))


@always_inline
def dcos_small(x: D64) -> D64:
    """cos(x), x in radians, |x| <= pi / 4: the Taylor polynomial through x^18."""
    var x2 = dmul(x, x)
    return d_horner[10, False](x2, _C9, _C8, _C7, _C6, _C5, _C4, _C3, _C2, _C1, D64_ONE)


@always_inline
def _reduce(x: D64) -> D64:
    """|x| mod 2, in [0, 2), exact (sig_math `_reduce`)."""
    var a = dabs(x)
    if dlt(a, D64_TWO):
        return a
    return dsub(a, dmul(D64_TWO, dfloor(dmul(a, D64_HALF))))


@always_inline
def dsinpi(x: D64) -> D64:
    """sin(pi x) for any finite x (sig_math `sinpi64`)."""
    var negative = dlt(x, D64_ZERO)
    var r = _reduce(x)
    if dge(r, D64_ONE):
        negative = not negative
        r = dsub(r, D64_ONE)
    if dlt(D64_HALF, r):
        r = dsub(D64_ONE, r)
    var v: D64
    if dle(r, D64_QUARTER):
        v = _sin_poly(r)
    else:
        v = _cos_poly(dsub(D64_HALF, r))
    return dneg(v) if negative else v


@always_inline
def dcospi(x: D64) -> D64:
    """cos(pi x) for any finite x (sig_math `cospi64`)."""
    var r = _reduce(x)
    if dge(r, D64_ONE):
        r = dsub(D64_TWO, r)
    var negative = False
    if dlt(D64_HALF, r):
        negative = True
        r = dsub(D64_ONE, r)
    var v: D64
    if dle(r, D64_QUARTER):
        v = _cos_poly(r)
    else:
        v = _sin_poly(dsub(D64_HALF, r))
    return dneg(v) if negative else v


@always_inline
def dtanpi(x: D64) -> D64:
    return ddiv(dsinpi(x), dcospi(x))


@always_inline
def dpow10(x: D64) -> D64:
    return dexp(dmul(x, D64_LN10))


@always_inline
def dsinh(x: D64) -> D64:
    var e = dexp(x)
    return dmul(dsub(e, ddiv(D64_ONE, e)), D64_HALF)


@always_inline
def dcosh(x: D64) -> D64:
    var e = dexp(x)
    return dmul(dadd(e, ddiv(D64_ONE, e)), D64_HALF)


@always_inline
def dasinh(y: D64) -> D64:
    var a = dabs(y)
    var v = dlog(dadd(a, dsqrt(dadd(dmul(a, a), D64_ONE))))
    return dneg(v) if dlt(y, D64_ZERO) else v


@always_inline
def dlgamma(x_in: D64) -> D64:
    """log Gamma(x) for x > 0 (signal/changepoint.mojo `lgamma64`): the shift to 15 as one product, Stirling's series
    to x^-13, log(2 pi) / 2 a constant word (lane w530-t1a, bits change: was computed by a logarithm in every call). The
    one float64 log-gamma of the product (core/special_d64.mojo `sd_gammaln` for x > 0)."""
    var x = x_in
    var prod = D64_ONE
    while dlt(x, D64_FIFTEEN):  # small-loop(at most 15 shifts)
        prod = dmul(prod, x)
        x = dadd(x, D64_ONE)
    var r = ddiv(D64_ONE, x)
    var r2 = dmul(r, r)
    var series = d_horner[7, False](r2, _L156, _L691, _L1188, _L1680, _L1260, _L360, _L12)
    series = dmul(series, r)
    var half_log_2pi = _HALF_LOG_2PI
    var stirling = dadd(dadd(dsub(dmul(dsub(x, D64_HALF), dlog(x)), x), half_log_2pi), series)
    return dsub(stirling, dlog(prod))


# 1 / Gamma(1 + mu) = sum_k _RG[k] mu^k (Abramowitz and Stegun 6.1.34, whose table is of 1 / Gamma(z) = z / Gamma(1 + z)
# read at z = mu). Lane w744, 2026-12-23: moved here from core/special_bessel.mojo `rgamma1p_parts`, which calls it, so
# that a kernel runs the same series.
comptime _RG1 = bitcast[DType.uint64](Float64(0.5772156649015329))
comptime _RG2 = bitcast[DType.uint64](Float64(-0.6558780715202538))
comptime _RG3 = bitcast[DType.uint64](Float64(-0.0420026350340952))
comptime _RG4 = bitcast[DType.uint64](Float64(0.1665386113822915))
comptime _RG5 = bitcast[DType.uint64](Float64(-0.0421977345555443))
comptime _RG6 = bitcast[DType.uint64](Float64(-0.0096219715278770))
comptime _RG7 = bitcast[DType.uint64](Float64(0.0072189432466630))
comptime _RG8 = bitcast[DType.uint64](Float64(-0.0011651675918591))
comptime _RG9 = bitcast[DType.uint64](Float64(-0.0002152416741149))
comptime _RG10 = bitcast[DType.uint64](Float64(0.0001280502823882))
comptime _RG11 = bitcast[DType.uint64](Float64(-0.0000201348547807))
comptime _RG12 = bitcast[DType.uint64](Float64(-0.0000012504934821))
comptime _RG13 = bitcast[DType.uint64](Float64(0.0000011330272320))
comptime _RG14 = bitcast[DType.uint64](Float64(-0.0000002056338417))
comptime _RG15 = bitcast[DType.uint64](Float64(0.0000000061160950))
comptime _RG16 = bitcast[DType.uint64](Float64(0.0000000050020075))
comptime _RG17 = bitcast[DType.uint64](Float64(-0.0000000011812746))
comptime _RG18 = bitcast[DType.uint64](Float64(0.0000000001043427))
comptime _RG19 = bitcast[DType.uint64](Float64(0.0000000000077823))
comptime _RG20 = bitcast[DType.uint64](Float64(-0.0000000000036968))
comptime _RG21 = bitcast[DType.uint64](Float64(0.0000000000005100))


@always_inline
def drgamma1p_parts(z: D64) -> SIMD[DType.uint64, 2]:
    """(E, O) with 1 / Gamma(1 + mu) = 1 + mu (O + mu E), z = mu^2 <= 1/4: the power series less its 1, for a caller that
    must not lose the digits of a small mu to it."""
    var even = d_horner[10, False](z, _RG20, _RG18, _RG16, _RG14, _RG12, _RG10, _RG8, _RG6, _RG4, _RG2)
    var odd = d_horner[11, False](z, _RG21, _RG19, _RG17, _RG15, _RG13, _RG11, _RG9, _RG7, _RG5, _RG3, _RG1)
    return SIMD[DType.uint64, 2](even, odd)


@always_inline
def drgamma1p(mu: D64) -> SIMD[DType.uint64, 2]:
    """(even, odd) with 1 / Gamma(1 + mu) = even + mu odd and 1 / Gamma(1 - mu) = even - mu odd, |mu| <= 1/2: the
    even and the odd part of the power series, each Horner in mu^2. Exact at mu = 0: (1, Euler's constant)."""
    var z = dmul(mu, mu)
    var parts = drgamma1p_parts(z)
    return SIMD[DType.uint64, 2](_horner(parts[0], z, D64_ONE), parts[1])


@always_inline
def dbessel_i0(x: D64) -> D64:
    """I0(x) by its power series (sig_math `bessel_i0_64`)."""
    var q = dmul(D64_QUARTER, dmul(x, x))
    var term = D64_ONE
    var total = D64_ONE
    for k in range(1, 1001):  # small-loop(the series' terms, bounded; stops on the pinned test)
        var kk = dfrom_int(k)
        term = ddiv(dmul(term, q), dmul(kk, kk))
        total = dadd(total, term)
        if dle(term, dmul(total, _I0_STOP)):
            break
    return total


@always_inline
def dlerp(a: D64, b: D64, t: D64) -> D64:
    """numpy's `_lerp(a, b, t)` (numpy/lib/_function_base_impl.py): a + (b - a) t below the middle, b - (b - a) (1 - t) from it:
    the step between two order statistics of numpy.percentile's 'linear'. The one float64 body (lane w886: five stood in
    the outlier detectors, the graph pruning, the dummy regressor and the MCMC diagnostics, the isolation forest's not
    numpy's); the float32 one is x_prep/prims.mojo `quantile_lerp`."""
    var step = dsub(b, a)
    if dge(t, D64_HALF):
        return dsub(b, dmul(step, dsub(D64_ONE, t)))
    return dadd(a, dmul(step, t))


@always_inline
def lerp64(a: Float64, b: Float64, t: Float64) -> Float64:
    """`dlerp` on Float64 values (bitcasts: free)."""
    return dv(dlerp(dw(a), dw(b), dw(t)))


@always_inline
def choose_exact(n: Int, k: Int) -> Int:
    """C(n, k) in whole numbers for 0 <= k <= n (the caller's); exact while C(n, k) n < 2^63: every partial product is a binomial
    coefficient times an integer, so each quotient is whole. The one body of the small coefficients of a table or a
    schedule (lane w886: the Bernstein pieces, the wavelet filters and Kernel SHAP's schedule held one each); `special.comb` and
    `special.binom` are core/special_gamma_d64.mojo's, of any size and of real arguments."""
    var c = 1
    for j in range(min(k, n - k)):  # small-loop(the factors)
        c = c * (n - j) // (j + 1)
    return c


@always_inline
def dfactorial(n: Int) -> D64:
    """n! as the double of the running product, exact through 18! (lane w886: the exact null of Kendall's tau and the radial
    basis derivatives held one each)."""
    var product = D64_ONE
    for i in range(2, n + 1):  # small-loop(the factors)
        product = dmul(product, dfrom_int(i))
    return product


@always_inline
def dtau_b(more: Int, x_pairs: Int, y_pairs: Int) -> D64:
    """Kendall's tau-b: the concordant pairs less the discordant ones over the root of the pairs untied in x times those untied
    in y, both above 0; two divisions, as SciPy's kendalltau writes it, whose body this is (x_prep/stats_measures.mojo; the copulas'
    fit takes it under MOJOLEARN_MCRISK_FAST_TAU_B_ONE_BODY)."""
    return ddiv(ddiv(dfrom_int(more), dsqrt(dfrom_int(x_pairs))), dsqrt(dfrom_int(y_pairs)))
