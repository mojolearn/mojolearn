# SPDX-License-Identifier: Apache-2.0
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
from std.sys.info import is_gpu
from core.soft_f64 import sf64_pow
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dw, dv, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dlt, dle, dge, dneg,
    dabs, dfloor, dfrom_int, deq,
)
from checks.numerics import identical_pow64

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

#: I0's stopping fraction 2^-54
comptime _I0_STOP = UInt64(0x3C90000000000000)


@always_inline
def dpow(x: D64, p: D64) -> D64:
    """x ** p: `portable_pow64` (host: `identical_pow64`; kernel: `sf64_pow`, its statement-for-statement copy)."""
    comptime if is_gpu():
        return sf64_pow(x, p)
    else:
        return dw(identical_pow64(dv(x), dv(p)))


@always_inline
def _horner(p: D64, x2: D64, c: D64) -> D64:
    return dadd(dmul(p, x2), c)


@always_inline
def _sin_poly(r: D64) -> D64:
    """sin(pi r) for 0 <= r <= 1/4."""
    var x = dmul(r, D64_PI)
    var x2 = dmul(x, x)
    var ps = _horner(_S8, x2, _S7)
    ps = _horner(ps, x2, _S6)
    ps = _horner(ps, x2, _S5)
    ps = _horner(ps, x2, _S4)
    ps = _horner(ps, x2, _S3)
    ps = _horner(ps, x2, _S2)
    ps = _horner(ps, x2, _S1)
    ps = _horner(ps, x2, D64_ONE)
    return dmul(x, ps)


@always_inline
def _cos_poly(r: D64) -> D64:
    """cos(pi r) for 0 <= r <= 1/4."""
    var x = dmul(r, D64_PI)
    var x2 = dmul(x, x)
    var pc = _horner(_C9, x2, _C8)
    pc = _horner(pc, x2, _C7)
    pc = _horner(pc, x2, _C6)
    pc = _horner(pc, x2, _C5)
    pc = _horner(pc, x2, _C4)
    pc = _horner(pc, x2, _C3)
    pc = _horner(pc, x2, _C2)
    pc = _horner(pc, x2, _C1)
    return _horner(pc, x2, D64_ONE)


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
def dacosh(y: D64) -> D64:
    return dlog(dadd(y, dsqrt(dsub(dmul(y, y), D64_ONE))))


@always_inline
def dlgamma(x_in: D64) -> D64:
    """log Gamma(x) for x > 0 (signal/changepoint.mojo `lgamma64`)."""
    var x = x_in
    var prod = D64_ONE
    while dlt(x, D64_FIFTEEN):  # small-loop(at most 15 shifts)
        prod = dmul(prod, x)
        x = dadd(x, D64_ONE)
    var r = ddiv(D64_ONE, x)
    var r2 = dmul(r, r)
    var series = _L156
    series = dadd(dmul(series, r2), _L691)
    series = dadd(dmul(series, r2), _L1188)
    series = dadd(dmul(series, r2), _L1680)
    series = dadd(dmul(series, r2), _L1260)
    series = dadd(dmul(series, r2), _L360)
    series = dadd(dmul(series, r2), _L12)
    series = dmul(series, r)
    var half_log_2pi = dmul(D64_HALF, dlog(dmul(D64_TWO, D64_PI)))
    var stirling = dadd(dadd(dsub(dmul(dsub(x, D64_HALF), dlog(x)), x), half_log_2pi), series)
    return dsub(stirling, dlog(prod))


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
def dlog1p(x: D64) -> D64:
    """log(1 + x) for x > -1: core/tails64.mojo `log1p64` statement for statement (Goldberg: log(u) x / (u - 1),
    u = 1 + x rounded, exact where u == 1; lane gpu-owed, 2026-12-02)."""
    var u = dadd(D64_ONE, x)
    if deq(u, D64_ONE):
        return x
    return dmul(dlog(u), ddiv(x, dsub(u, D64_ONE)))


@always_inline
def dexpm1(x: D64) -> D64:
    """exp(x) - 1: core/tails64.mojo `expm1_64` statement for statement (Kahan: (u - 1) x / log(u), u = exp(x),
    exact where u == 1; lane gpu-owed, 2026-12-02)."""
    var u = dexp(x)
    if deq(u, D64_ONE):
        return x
    var um = dsub(u, D64_ONE)
    if deq(um, dneg(D64_ONE)):
        return dneg(D64_ONE)
    return dmul(um, ddiv(x, dlog(u)))
