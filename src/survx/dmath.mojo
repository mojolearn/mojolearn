# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The survx family's float64 special functions over binary64 words (lane cov-nf-b, GPU-gap round, 2026-12-01).

ONE SPELLING FOR BOTH COLUMNS. Every function here is the float64 function the host column ran before this round,
rewritten statement for statement over core/d64_words.mojo: on the host each operation is the native IEEE double
operation (products pinned through `identical_mul64`, exp and log through `identical_exp64` / `identical_log64`), in a
kernel the correctly rounded soft binary64 of core/soft_f64.mojo. Same operations in the same order, so the host
column keeps the words it had and every device column writes the same words.

  d_log_gamma      core/tails64.mojo `log_gamma` (Lanczos, g = 7)
  d_upper_gamma_q  core/tails64.mojo `upper_gamma_q` (series below a + 1, modified Lentz above)
  d_normal_sf2     core/tails64.mojo `normal_sf2`
  d_log1p          core/tails64.mojo `log1p64` (Goldberg)
  d_softplus, d_mills_series, d_log_q, d_aft_expectation: survx/aft.mojo `softplus`, `_mills_series`, `log_q`,
                   `aft_expectation`

Constants are binary64 words (a kernel never holds a Float64; tools/metal_float64_lint.py). No module state, no GPU
import: the host column compiles this file unchanged.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_INF, dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dle, dgt, dge, deq,
    dneg, dabs, dfrom_int,
)

# the Lanczos coefficients of core/tails64.mojo `log_gamma`, as words
comptime _LG0 = UInt64(0x3FEFFFFFFFFFF950)  # 0.99999999999980993
comptime _LG1 = UInt64(0x40852429B6C30B05)  # 676.5203681218851
comptime _LG2 = UInt64(0xC093AC8E8ED4171B)  # -1259.1392167224028
comptime _LG3 = UInt64(0x40881A9661D3B4D8)  # 771.32342877765313
comptime _LG4 = UInt64(0xC06613AE51A32F5D)  # -176.61502916214059
comptime _LG5 = UInt64(0x402903C27F8B9C81)  # 12.507343278686905
comptime _LG6 = UInt64(0xBFC1BCB2992B2855)  # -0.13857109526572012
comptime _LG7 = UInt64(0x3EE4F0514E4E324F)  # 9.9843695780195716e-6
comptime _LG8 = UInt64(0x3E8435508F3FAEEF)  # 1.5056327351493116e-7
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _SEVEN_HALF = UInt64(0x401E000000000000)  # 7.5
comptime _EPS = UInt64(0x3C9CD2B297D889BC)  # 1.0e-16
comptime _TINY = UInt64(0x01A56E1FC2F8F359)  # 1.0e-300
comptime _TERMS = 1000
# survx/aft.mojo's constants, as words
comptime _INV_SQRT_2PI = UInt64(0x3FD9884533D43651)  # 0.3989422804014327
comptime _HALF_LOG_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.9189385332046728
comptime _TAIL_SWITCH = UInt64(0x403E000000000000)  # AFT_TAIL_SWITCH = 30.0
comptime _C105 = UInt64(0x405A400000000000)  # 105.0
comptime _C15 = UInt64(0x402E000000000000)  # 15.0
comptime _C3 = UInt64(0x4008000000000000)  # 3.0

# the model kinds of survx/aft.mojo (AFT_*), spelled again so this file imports nothing of the host-only module
comptime _EXPONENTIAL = 1
comptime _LOGNORMAL = 2
comptime _LOGLOGISTIC = 3


@always_inline
def _lanczos(k: Int) -> D64:
    """Coefficient k (1..8) of the Lanczos sum."""
    if k == 1:
        return _LG1
    if k == 2:
        return _LG2
    if k == 3:
        return _LG3
    if k == 4:
        return _LG4
    if k == 5:
        return _LG5
    if k == 6:
        return _LG6
    if k == 7:
        return _LG7
    return _LG8


@always_inline
def d_log_gamma(a: D64) -> D64:
    """log Gamma(a) for a > 0 (Lanczos, g = 7): core/tails64.mojo `log_gamma`."""
    var x = dsub(a, D64_ONE)
    var s = _LG0
    for k in range(1, 9):  # small-loop(the nine Lanczos coefficients)
        s = dadd(s, ddiv(_lanczos(k), dadd(x, dfrom_int(k))))
    var t = dadd(x, _SEVEN_HALF)
    return dadd(dsub(dadd(_LOG_SQRT_2PI, dmul(dadd(x, D64_HALF), dlog(t))), t), dlog(s))


@always_inline
def d_upper_gamma_q(a: D64, x: D64) -> D64:
    """Q(a, x) for a > 0, x >= 0: core/tails64.mojo `upper_gamma_q`."""
    if not dgt(x, D64_ZERO):
        return D64_ONE
    var front = dsub(dsub(dmul(a, dlog(x)), x), d_log_gamma(a))
    if dlt(x, dadd(a, D64_ONE)):
        # P by its series; Q = 1 - P
        var term = ddiv(D64_ONE, a)
        var total = term
        var ap = a
        for _ in range(_TERMS):  # small-loop(series terms of one scalar)
            ap = dadd(ap, D64_ONE)
            term = dmul(term, ddiv(x, ap))
            total = dadd(total, term)
            if dlt(dabs(term), dmul(dabs(total), _EPS)):
                break
        var p = dmul(total, dexp(front))
        return dsub(D64_ONE, p) if dlt(p, D64_ONE) else D64_ZERO
    # Q by its continued fraction (modified Lentz)
    var b = dsub(dadd(x, D64_ONE), a)
    var c = ddiv(D64_ONE, _TINY)
    var d = ddiv(D64_ONE, b)
    var h = d
    for i in range(1, _TERMS + 1):  # small-loop(continued-fraction terms of one scalar)
        var fi = dfrom_int(i)
        var an = dneg(dmul(fi, dsub(fi, a)))
        b = dadd(b, D64_TWO)
        d = dadd(dmul(an, d), b)
        if dlt(dabs(d), _TINY):
            d = _TINY
        c = dadd(b, ddiv(an, c))
        if dlt(dabs(c), _TINY):
            c = _TINY
        d = ddiv(D64_ONE, d)
        var delta = dmul(d, c)
        h = dmul(h, delta)
        if dlt(dabs(dsub(delta, D64_ONE)), _EPS):
            break
    return dmul(dexp(front), h)


@always_inline
def d_normal_sf2(z: D64) -> D64:
    """P(|N(0, 1)| > |z|): core/tails64.mojo `normal_sf2`."""
    var x = dmul(z, z)
    if not dgt(x, D64_ZERO):
        return D64_ONE
    if deq(x, D64_INF):
        return D64_ZERO
    return d_upper_gamma_q(D64_HALF, dmul(D64_HALF, x))


@always_inline
def d_log1p(x: D64) -> D64:
    """log(1 + x) for x > -1: core/tails64.mojo `log1p64` (Goldberg)."""
    var u = dadd(D64_ONE, x)
    if deq(u, D64_ONE):
        return x
    return dmul(dlog(u), ddiv(x, dsub(u, D64_ONE)))


@always_inline
def d_softplus(w: D64) -> D64:
    """log(1 + e^w), stable: survx/aft.mojo `softplus`."""
    if dgt(w, D64_ZERO):
        return dadd(w, d_log1p(dexp(dneg(w))))
    return d_log1p(dexp(w))


@always_inline
def d_mills_series(w: D64) -> D64:
    """1 - 1/w^2 + 3/w^4 - 15/w^6 + 105/w^8, Horner in 1/w^2: survx/aft.mojo `_mills_series`."""
    var r = ddiv(D64_ONE, dmul(w, w))
    var acc = _C105
    acc = dsub(dmul(acc, r), _C15)
    acc = dadd(dmul(acc, r), _C3)
    acc = dsub(dmul(acc, r), D64_ONE)
    acc = dadd(dmul(acc, r), D64_ONE)
    return acc


@always_inline
def d_log_q(w: D64) -> D64:
    """log Q(w), Q(w) = P(N(0, 1) > w): survx/aft.mojo `log_q`."""
    if dgt(w, _TAIL_SWITCH):
        var head = dsub(dneg(dmul(D64_HALF, dmul(w, w))), _HALF_LOG_2PI)
        return dsub(dadd(head, dlog(d_mills_series(w))), dlog(w))
    if dge(w, D64_ZERO):
        return dlog(dmul(D64_HALF, d_normal_sf2(w)))
    return d_log1p(dneg(dmul(D64_HALF, d_normal_sf2(dneg(w)))))


@always_inline
def d_aft_expectation(kind: Int, eta: D64, log_scale: D64) -> D64:
    """E[T] for location eta: survx/aft.mojo `aft_expectation` (Weibull exp(eta) Gamma(1 + sigma); exponential
    exp(eta); log-normal exp(eta + sigma^2 / 2); log-logistic exp(eta) Gamma(1 + sigma) Gamma(1 - sigma) for
    sigma < 1, else inf)."""
    if kind == _EXPONENTIAL:
        return dexp(eta)
    var sigma = dexp(log_scale)
    if kind == _LOGNORMAL:
        return dexp(dadd(eta, dmul(D64_HALF, dmul(sigma, sigma))))
    if kind == _LOGLOGISTIC:
        if not dlt(sigma, D64_ONE):
            return D64_INF
        return dexp(dadd(dadd(eta, d_log_gamma(dadd(D64_ONE, sigma))), d_log_gamma(dsub(D64_ONE, sigma))))
    return dexp(dadd(eta, d_log_gamma(dadd(D64_ONE, sigma))))
