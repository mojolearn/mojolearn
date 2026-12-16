# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Student's t quantile and tail over float64 words (lane cov-nf-c-gpu-bayesbe, 2026-12-01, the GPU-gap round): the
bioequivalence body's (pharmadev/be_bodies.mojo) interval and TOST p-values, on the host loop and in the device kernel,
one body.

These are core/tails64.mojo's `log_gamma`, `_betacf`, `_beta_front`, `betainc`, `student_sf2`, `_half_sf`, `tail_p`,
`student_p`, `_inv_betainc` and `student_ppf` statement for statement over core/d64_words.mojo: the same constants
(as their IEEE words, so no float64 value exists in a kernel), the same operation order, products through `dmul`
(never fused), log and exp through `dlog` / `dexp` (the portable float64 functions on the host, their soft twins on
the device), sqrt and quotients IEEE. Every decision (the continued fractions' stopping tests, the side of the
mean, Halley's clamps) is a word comparison, false for NaN, as the host's `<` is. One change of arithmetic: a power
x^p (the starting value of `_inv_betainc` when a or b is below 1, the branch Student's quantile always takes) is
exp(p log x) over words instead of the portable pow. core/tails64.mojo itself is unchanged (its other callers keep
their words); this family's bioequivalence reads only this port, on every column.

No module state.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp,
    dlog, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dfrom_int,
)

comptime BE_TAIL_TWO_SIDED = 0
comptime BE_TAIL_LESS = 1
comptime BE_TAIL_GREATER = 2

comptime _EPS = UInt64(0x3C9CD2B297D889BC)          # 1e-16
comptime _TINY = UInt64(0x01A56E1FC2F8F359)         # 1e-300
comptime _BETA_TERMS = 20000
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _SEVEN_HALF = UInt64(0x401E000000000000)    # 7.5
comptime _THREE = UInt64(0x4008000000000000)
comptime _SIX = UInt64(0x4018000000000000)
comptime _FIVE_SIXTHS = UInt64(0x3FEAAAAAAAAAAAAB)   # 5.0 / 6.0
comptime _NEG_TWO = UInt64(0xC000000000000000)
comptime _E8 = UInt64(0x3E45798EE2308C3A)            # 1e-8


@always_inline
def _pow(x: D64, p: D64) -> D64:
    """x^p for x > 0 as exp(p log x)."""
    return dexp(dmul(p, dlog(x)))


def be_log_gamma(a: D64) -> D64:
    """log Gamma(a) for a > 0 (Lanczos, g = 7, Godfrey's nine coefficients), the terms added in ascending k."""
    var x = dsub(a, D64_ONE)
    var s = UInt64(0x3FEFFFFFFFFFF950)  # 0.99999999999980993
    s = dadd(s, ddiv(UInt64(0x40852429B6C30B05), dadd(x, dfrom_int(1))))
    s = dadd(s, ddiv(UInt64(0xC093AC8E8ED4171B), dadd(x, dfrom_int(2))))
    s = dadd(s, ddiv(UInt64(0x40881A9661D3B4D8), dadd(x, dfrom_int(3))))
    s = dadd(s, ddiv(UInt64(0xC06613AE51A32F5D), dadd(x, dfrom_int(4))))
    s = dadd(s, ddiv(UInt64(0x402903C27F8B9C81), dadd(x, dfrom_int(5))))
    s = dadd(s, ddiv(UInt64(0xBFC1BCB2992B2855), dadd(x, dfrom_int(6))))
    s = dadd(s, ddiv(UInt64(0x3EE4F0514E4E324F), dadd(x, dfrom_int(7))))
    s = dadd(s, ddiv(UInt64(0x3E8435508F3FAEEF), dadd(x, dfrom_int(8))))
    var t = dadd(x, _SEVEN_HALF)
    return dadd(dsub(dadd(_LOG_SQRT_2PI, dmul(dadd(x, D64_HALF), dlog(t))), t), dlog(s))


@always_inline
def _clamp_tiny(d: D64) -> D64:
    return _TINY if dlt(dabs(d), _TINY) else d


def _betacf(a: D64, b: D64, x: D64) -> D64:
    """NR 6.4 `betacf`: the continued fraction of I_x(a, b) (modified Lentz)."""
    var qab = dadd(a, b)
    var qap = dadd(a, D64_ONE)
    var qam = dsub(a, D64_ONE)
    var c = D64_ONE
    var d = _clamp_tiny(dsub(D64_ONE, ddiv(dmul(qab, x), qap)))
    d = ddiv(D64_ONE, d)
    var h = d
    for m in range(1, _BETA_TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var fm = dfrom_int(m)
        var m2 = dmul(D64_TWO, fm)
        var aa = ddiv(dmul(dmul(fm, dsub(b, fm)), x), dmul(dadd(qam, m2), dadd(a, m2)))
        d = _clamp_tiny(dadd(D64_ONE, dmul(aa, d)))
        c = _clamp_tiny(dadd(D64_ONE, ddiv(aa, c)))
        d = ddiv(D64_ONE, d)
        h = dmul(h, dmul(d, c))
        aa = ddiv(dneg(dmul(dmul(dadd(a, fm), dadd(qab, fm)), x)), dmul(dadd(a, m2), dadd(qap, m2)))
        d = _clamp_tiny(dadd(D64_ONE, dmul(aa, d)))
        c = _clamp_tiny(dadd(D64_ONE, ddiv(aa, c)))
        d = ddiv(D64_ONE, d)
        var delta = dmul(d, c)
        h = dmul(h, delta)
        if dlt(dabs(dsub(delta, D64_ONE)), _EPS):
            break
    return h


def _beta_front(a: D64, b: D64, x: D64, y: D64) -> D64:
    """x^a y^b / B(a, b)."""
    var lbt = dadd(dsub(dsub(be_log_gamma(dadd(a, b)), be_log_gamma(a)), be_log_gamma(b)),
                   dadd(dmul(a, dlog(x)), dmul(b, dlog(y))))
    return dexp(lbt)


def be_betainc(a: D64, b: D64, x: D64, y: D64) -> D64:
    """The regularized incomplete beta I_x(a, b) for a, b > 0, 0 <= x <= 1, y = 1 - x formed by the caller."""
    if not dgt(x, D64_ZERO):
        return D64_ZERO
    if not dgt(y, D64_ZERO):
        return D64_ONE
    var bt = _beta_front(a, b, x, y)
    if dlt(x, ddiv(dadd(a, D64_ONE), dadd(dadd(a, b), D64_TWO))):
        return ddiv(dmul(bt, _betacf(a, b, x)), a)
    return dsub(D64_ONE, ddiv(dmul(bt, _betacf(b, a, y)), b))


def be_student_sf2(dof: D64, t: D64) -> D64:
    """P(|T| > |t|) for Student's T with `dof` > 0 degrees of freedom; NaN for NaN or dof <= 0; 0 at an infinite t."""
    if disnan(t) or disnan(dof) or not dgt(dof, D64_ZERO):
        return D64_NAN
    var t2 = dmul(t, t)
    if t2 == D64_INF:
        return D64_ZERO
    var den = dadd(dof, t2)
    return be_betainc(dmul(D64_HALF, dof), D64_HALF, ddiv(dof, den), ddiv(t2, den))


@always_inline
def _half_sf(x: D64, two: D64) -> D64:
    var h = dmul(D64_HALF, two)
    if dge(x, D64_ZERO):
        return h
    return dsub(D64_ONE, h)


def be_tail_p(x: D64, two: D64, alt: Int) -> D64:
    """The p-value of statistic x under the alternative from its two-sided tail `two`, clipped to [0, 1]."""
    if disnan(two) or disnan(x):
        return D64_NAN
    var pv = two
    if alt == BE_TAIL_GREATER:
        pv = _half_sf(x, two)
    elif alt == BE_TAIL_LESS:
        pv = _half_sf(dneg(x), two)
    if dgt(pv, D64_ONE):
        pv = D64_ONE
    if dlt(pv, D64_ZERO):
        pv = D64_ZERO
    return pv


def be_student_p(t: D64, dof: D64, alt: Int) -> D64:
    """Student's p-value of t with `dof` degrees of freedom (NaN for NaN or dof <= 0)."""
    var two = be_student_sf2(dof, t)
    if disnan(two):
        return D64_NAN
    return be_tail_p(t, two, alt)


def _inv_betainc(p: D64, a: D64, b: D64) -> D64:
    """x with I_x(a, b) = p (NR 3rd ed. 6.4 `invbetai`: the starting value, then at most ten Halley steps)."""
    if not dgt(p, D64_ZERO):
        return D64_ZERO
    if not dlt(p, D64_ONE):
        return D64_ONE
    var a1 = dsub(a, D64_ONE)
    var b1 = dsub(b, D64_ONE)
    var x: D64
    if dge(a, D64_ONE) and dge(b, D64_ONE):
        var pp = p if dlt(p, D64_HALF) else dsub(D64_ONE, p)
        var t = dsqrt(dmul(_NEG_TWO, dlog(pp)))
        x = dsub(ddiv(dadd(UInt64(0x400275D249E44FA0), dmul(t, UInt64(0x3FD151AC9AFE1DA8))),
                      dadd(D64_ONE, dmul(t, dadd(UInt64(0x3FEFC0D6F544BB1B), dmul(t, UInt64(0x3FA6F156191148FE)))))),
                 t)
        if dlt(p, D64_HALF):
            x = dneg(x)
        var al = ddiv(dsub(dmul(x, x), _THREE), _SIX)
        var ia = ddiv(D64_ONE, dsub(dmul(D64_TWO, a), D64_ONE))
        var ib = ddiv(D64_ONE, dsub(dmul(D64_TWO, b), D64_ONE))
        var h = ddiv(D64_TWO, dadd(ia, ib))
        var w = dsub(ddiv(dmul(x, dsqrt(dadd(al, h))), h),
                     dmul(dsub(ib, ia), dsub(dadd(al, _FIVE_SIXTHS), ddiv(D64_TWO, dmul(_THREE, h)))))
        x = ddiv(a, dadd(a, dmul(b, dexp(dmul(D64_TWO, w)))))
    else:
        var lna = dlog(ddiv(a, dadd(a, b)))
        var lnb = dlog(ddiv(b, dadd(a, b)))
        var t = ddiv(dexp(dmul(a, lna)), a)
        var u = ddiv(dexp(dmul(b, lnb)), b)
        var w = dadd(t, u)
        if dlt(p, ddiv(t, w)):
            x = _pow(dmul(dmul(a, w), p), ddiv(D64_ONE, a))
        else:
            x = dsub(D64_ONE, _pow(dmul(dmul(b, w), dsub(D64_ONE, p)), ddiv(D64_ONE, b)))
    var afac = dsub(dsub(be_log_gamma(dadd(a, b)), be_log_gamma(a)), be_log_gamma(b))
    for j in range(10):  # small-loop(Halley steps of one scalar, NR's bound)
        if deq(x, D64_ZERO) or deq(x, D64_ONE):
            return x
        var err = dsub(be_betainc(a, b, x, dsub(D64_ONE, x)), p)
        var t = dexp(dadd(dadd(dmul(a1, dlog(x)), dmul(b1, dlog(dsub(D64_ONE, x)))), afac))
        var u = ddiv(err, t)
        var corr = dmul(u, dsub(ddiv(a1, x), ddiv(b1, dsub(D64_ONE, x))))
        var step = ddiv(u, dsub(D64_ONE, dmul(D64_HALF, corr if dlt(corr, D64_ONE) else D64_ONE)))
        x = dsub(x, step)
        if dle(x, D64_ZERO):
            x = dmul(D64_HALF, dadd(x, step))
        if dge(x, D64_ONE):
            x = dmul(D64_HALF, dadd(dadd(x, step), D64_ONE))
        if dlt(dabs(step), dmul(_E8, x)) and j > 0:
            break
    return x


def be_student_ppf(q: D64, dof: D64) -> D64:
    """The q-quantile of Student's T with `dof` degrees of freedom (SciPy's `stdtrit(dof, q)`): -inf at q = 0, +inf
    at q = 1, NaN for NaN, q outside [0, 1] or dof <= 0."""
    if disnan(q) or disnan(dof) or not dgt(dof, D64_ZERO) or dlt(q, D64_ZERO) or dgt(q, D64_ONE):
        return D64_NAN
    if deq(q, D64_HALF):
        return D64_ZERO
    if deq(q, D64_ZERO):
        return D64_NEG_INF
    if deq(q, D64_ONE):
        return D64_INF
    var upper = dgt(q, D64_HALF)
    var tail = dmul(D64_TWO, dsub(D64_ONE, q)) if upper else dmul(D64_TWO, q)
    var x = _inv_betainc(tail, dmul(D64_HALF, dof), D64_HALF)
    var t = dsqrt(ddiv(dmul(dof, dsub(D64_ONE, x)), x))
    return t if upper else dneg(t)
