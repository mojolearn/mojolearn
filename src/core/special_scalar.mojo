# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE ONE lgamma / digamma / trigamma OF THE PRODUCT (lane scvi-2, 2026-11-29; AGENTS.md "One body per operation").
#
# Three families computed these scalars, each with its own body: the decomposition family (x_decomp/cells.mojo
# lgamma / digamma: LDA's E-step, the chi-square prefactor), the preprocessing family (x_prep/stats.mojo lgammaf:
# the incomplete beta of the test statistics; x_prep/mutual_info.mojo and dmi: the KSG estimators) and the tape
# (autograd/special_fn.mojo, lane scvi-1: the count likelihoods and their gradients). They now call the bodies
# below; the orchestrator's decision (briefs-20261129/scvi-2.md item 5): every family is rebuilt in this release.
#
# WHICH SERIES, AND WHY (the most accurate of the three, and the cheapest):
#   lgamma: shift to z >= 6 as a PRODUCT P of the factors (one log of P, not one log a factor), then Stirling's
#     series to 1/(1260 z^5) (the next term, 1/(1680 z^7), is below 2.2e-9 at z = 6: under half an ulp of
#     lgamma(6) = 4.79). Against the decomposition body (shift to 6, one log a factor: up to six logs and six
#     roundings of the running sum) and the preprocessing body (shift to 8, one log a factor, the series'
#     constants rounded to 8 digits: 0.083333333, 0.91893853), it rounds less and calls one transcendental where
#     they call up to seven or nine. P < 6^6 never overflows; a tiny x keeps P ~ 120 x.
#   digamma: the same shift, carrying D = dP/dx with P (D = D z + P before P = P z), so the recurrence's sum of
#     1/(x + k) is D / P: ONE division where the other two bodies divide once a factor (up to six). The series to
#     1/(252 z^6) (the next term, 1/(240 z^8), is below 2.5e-9 at z = 6), its constants in full float32.
#   trigamma: the shift's squares (only the tape's digamma VJP calls it), the series to 1/(30 z^9).
# ACCURACY (FP32, by construction; checks/native_tests/special_fn.mojo asserts it against float64 oracles):
#   lgamma: a few ulps relative for x >= 6; ~2e-6 absolute below 6 (S(z) - log P cancels near the zeros at 1, 2).
#   digamma: a few ulps relative for x >= 6; ~1e-6 absolute below, plus an ulp or two relative of D / P.
#
# Two forms of each. The `_pos` bodies take a finite x > 0 already flushed (the families' callers guard their
# own domain exactly as before: the decomposition family's x <= 0 gives 0, its no-NaN-out contract), so they add
# no test to a caller. The checked forms (`special_lgamma`, `special_digamma`, `special_trigamma`) are the tape's
# and the float32 bodies of the public `special.gammaln`, `special.digamma` / `special.psi` (lane w530-t1,
# core/special_values.mojo): x = 0, +-inf and NaN give the reference's words, and lgamma / digamma of x < 0 are
# SciPy's (the reflection formulas, +inf / NaN at the poles); trigamma keeps NaN below 0 (only the tape reads it).
#
# The arithmetic is the flushed one every family uses (checks/numerics.mojo ftz around identical_mul,
# identical_div, identical_log, identical_sin, identical_cos; a sum is ftz(a + b)): no raw std.math call but floor
# (exact), no fused multiply-add, one fixed order, so the host column and every GPU write the same words. This
# module imports only checks/numerics.mojo.
from std.math import floor
from std.memory import bitcast
from checks.numerics import ftz, identical_mul, identical_div, identical_log, identical_exp, identical_sin, identical_cos

#: the shift threshold of the three series (z >= 6 before the asymptotic series)
comptime SPECIAL_SHIFT = Float32(6.0)
#: log(2 pi) / 2, rounded once to float32
comptime SPECIAL_HALF_LOG_2PI = Float32(0.9189385332046727)
#: pi and log(pi), rounded once to float32 (the reflection formulas of the negative axis)
comptime SPECIAL_PI = Float32(3.141592653589793)
comptime SPECIAL_LOG_PI = Float32(1.1447298858494002)


@always_inline
def _add(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def _sub(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


@always_inline
def _mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def _div(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def special_inf() -> Float32:
    return bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def special_nan() -> Float32:
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def special_finite(x: Float32) -> Bool:
    """True for a finite word (inf - inf and NaN - NaN are NaN)."""
    return _sub(x, x) == Float32(0)


@always_inline
def special_lgamma_pos(x: Float32) -> Float32:
    """log Gamma(x) for a flushed finite x > 0 (header: the shift product, Stirling's series to 1/(1260 z^5))."""
    var z = x
    var prod = Float32(1)
    while z < SPECIAL_SHIFT:  # at most six factors: z grows by one each step from x > 0
        prod = _mul(prod, z)
        z = _add(z, Float32(1))
    var inv = _div(Float32(1), z)
    var inv2 = _mul(inv, inv)
    # 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5), Horner in inv2
    var t = _mul(inv2, Float32(0.0007936507936507937))
    t = _sub(Float32(0.002777777777777778), t)
    t = _mul(inv2, t)
    t = _sub(Float32(0.08333333333333333), t)
    t = _mul(inv, t)
    var r = _mul(_sub(z, Float32(0.5)), ftz(identical_log(z)))
    r = _sub(r, z)
    r = _add(r, SPECIAL_HALF_LOG_2PI)
    r = _add(r, t)
    if prod == Float32(1):
        return r
    return _sub(r, ftz(identical_log(prod)))


@always_inline
def special_digamma_pos[SAB: Bool = False](x: Float32) -> Float32:
    """psi(x) for a flushed finite x > 0 (header: the shift's sum as D / P, the series to 1/(252 z^6)). SAB: the
    tape's DIGAMMA sabotage arm (autograd/special_sabotage.mojo: the -1/(12 z^2) term dropped); False everywhere
    in the product."""
    var z = x
    var prod = Float32(1)
    var dprod = Float32(0)
    while z < SPECIAL_SHIFT:  # at most six factors
        dprod = _add(_mul(dprod, z), prod)
        prod = _mul(prod, z)
        z = _add(z, Float32(1))
    var inv = _div(Float32(1), z)
    var inv2 = _mul(inv, inv)
    # 1/(12 z^2) - 1/(120 z^4) + 1/(252 z^6), Horner in inv2
    var t = _mul(inv2, Float32(0.003968253968253968))
    t = _sub(Float32(0.008333333333333333), t)
    t = _mul(inv2, t)
    t = _sub(Float32(0.08333333333333333), t)
    comptime if SAB:
        t = _sub(t, Float32(0.08333333333333333))  # SABOTAGE: the -1/(12 z^2) term dropped
    t = _mul(inv2, t)
    var r = ftz(identical_log(z))
    r = _sub(r, _mul(Float32(0.5), inv))
    r = _sub(r, t)
    if dprod == Float32(0):
        return r
    return _sub(r, _div(dprod, prod))


@always_inline
def special_trigamma_pos(x: Float32) -> Float32:
    """psi'(x) for a flushed finite x > 0 (header: the shift's squares, the series to 1/(30 z^9))."""
    var z = x
    var acc = Float32(0)
    while z < SPECIAL_SHIFT:  # at most six terms
        var q = _div(Float32(1), z)
        acc = _add(acc, _mul(q, q))
        z = _add(z, Float32(1))
    var inv = _div(Float32(1), z)
    var inv2 = _mul(inv, inv)
    # 1/z + 1/(2 z^2) + 1/(6 z^3) - 1/(30 z^5) + 1/(42 z^7) - 1/(30 z^9)
    #   = inv (1 + inv (1/2 + inv (1/6 + inv2 (-1/30 + inv2 (1/42 - inv2 / 30)))))
    var t = _mul(inv2, Float32(0.03333333333333333))
    t = _sub(Float32(0.023809523809523808), t)
    t = _mul(inv2, t)
    t = _sub(t, Float32(0.03333333333333333))
    t = _mul(inv2, t)
    t = _add(Float32(0.16666666666666666), t)
    t = _mul(inv, t)
    t = _add(Float32(0.5), t)
    t = _mul(inv, t)
    t = _add(Float32(1), t)
    t = _mul(inv, t)
    return _add(acc, t)


@always_inline
def _frac_half(x: Float32) -> Tuple[Float32, Bool]:
    """(t, flipped) for a finite non-integer x: f = x - floor(x) in (0, 1) (exact: floor is exact and the
    difference is representable), t = f when f <= 1/2 and 1 - f (exact, Sterbenz) otherwise; `flipped` says which.
    sin(pi x) has the magnitude of sin(pi t), and cot(pi x) = cot(pi f) = -cot(pi t) when flipped."""
    var f = _sub(x, floor(x))
    if f <= Float32(0.5):
        return (f, False)
    return (_sub(Float32(1), f), True)


@always_inline
def special_lgamma(x_in: Float32) -> Float32:
    """log|Gamma(x)| (SciPy's `gammaln`, torch.lgamma): `special_lgamma_pos` for x > 0; below 0 the reflection
    log(pi) - log|sin(pi x)| - lgamma(1 - x); +inf at 0, at the negative integers and at +-inf; NaN for NaN.
    Lane w530-t1 (2026-12-20): the negative axis was NaN (the tape's count likelihoods never reach it); it now has
    the reference's words, so `special.gammaln` and Session.lgamma share this one body on every input."""
    var x = ftz(x_in)
    if x != x:
        return special_nan()
    if not special_finite(x):
        return special_inf()
    if x > Float32(0):
        return special_lgamma_pos(x)
    if floor(x) == x:
        return special_inf()
    var tf = _frac_half(x)
    var s = abs(ftz(identical_sin(_mul(SPECIAL_PI, tf[0]))))
    var r = _sub(SPECIAL_LOG_PI, ftz(identical_log(s)))
    return _sub(r, special_lgamma_pos(_sub(Float32(1), x)))


@always_inline
def special_digamma[SAB: Bool = False](x_in: Float32) -> Float32:
    """psi(x) (SciPy's `psi` / `digamma`, torch.digamma): `special_digamma_pos` for x > 0; below 0 the reflection
    psi(1 - x) - pi cot(pi x); -inf at +0 and +inf at -0, +inf at +inf, NaN at the negative integers, at -inf and for
    NaN. Lane w530-t1 (2026-12-20): the negative axis was NaN; it now has the reference's words (one body for
    `special.digamma` / `special.psi` and Session.digamma)."""
    var x = ftz(x_in)
    if x != x:
        return special_nan()
    if x == Float32(0):
        if (bitcast[DType.uint32](x) >> 31) != 0:
            return special_inf()
        return -special_inf()
    if not special_finite(x):
        return special_inf() if x > Float32(0) else special_nan()
    if x > Float32(0):
        return special_digamma_pos[SAB](x)
    if floor(x) == x:
        return special_nan()
    var tf = _frac_half(x)
    var arg = _mul(SPECIAL_PI, tf[0])
    var cot = _div(ftz(identical_cos(arg)), ftz(identical_sin(arg)))
    if tf[1]:
        cot = -cot
    return _sub(special_digamma_pos[SAB](_sub(Float32(1), x)), _mul(SPECIAL_PI, cot))


@always_inline
def special_trigamma(x_in: Float32) -> Float32:
    """psi'(x) for x >= 0: +inf at 0, 0 at +inf, NaN for x < 0 and NaN."""
    var x = ftz(x_in)
    if x != x or x < Float32(0):
        return special_nan()
    if x == Float32(0):
        return special_inf()
    if not special_finite(x):
        return Float32(0)
    return special_trigamma_pos(x)


# ---------------------------------------------------------------- the float32 incomplete beta (lane w530-t1)
# THE ONE FLOAT32 I_x(a, b), an INTERNAL per-element kernel only: mcrisk/copula.mojo's Student CDF (once per sample and
# dimension, and many times in its quantile's bisection). No public function reaches it: a public `special.*` /
# `stats.*` function given float32 computes in float64 on core/tails_d64.mojo's one body (`d_betainc_pub`) and rounds
# once (SciPy's accuracy). It is kept for its cost (a measured-cost exception, AGENTS.md "One body per operation"):
# the float64 body would cost a binary64 continued fraction per element (soft binary64 on Apple, the slow double
# unit of the measurement GPUs); the A/B that decides whether it stays is `-D MOJOLEARN_MCRISK_FAST_T_ONE_BODY`
# (docs/apple-fast/EXPERIMENTS.md; the loser's code goes with its tombstone). Numerical Recipes 3rd ed. 6.4:
# the front factor x^a (1 - x)^b / B(a, b) from this file's log-gamma, then `betacf`'s continued fraction (modified
# Lentz, stopped at relative step 3e-7 or 300 terms) on the side of the mean that converges, the symmetry
# I_x(a, b) = 1 - I_{1-x}(b, a) on the other. It was x_prep/stats.mojo's `betainc` (deleted with its family's float32
# gamma tail; the F and chi-square p-values call the float64 bodies now, which keep their tail digits) in the flushed
# arithmetic of this file. The domain: NaN for NaN, a < 0, b < 0, a = b = 0, an infinite a or b, x outside [0, 1];
# 1 for a = 0, 0 for b = 0; 0 at x = 0, 1 at x = 1 (SciPy's `betainc`). ACCURACY: float32-class, about 1e-6 absolute
# (the front factor's log-gamma terms carry ~2e-6 below 6).

comptime _BETA_ITERS = 300
comptime _BETA_EPS = Float32(3.0e-7)
comptime _BETA_TINY = Float32(1.0e-30)


@always_inline
def _beta_clamp(d: Float32) -> Float32:
    return _BETA_TINY if abs(d) < _BETA_TINY else d


@always_inline
def _betacf32(a: Float32, b: Float32, x: Float32) -> Float32:
    """NR 6.4 `betacf` in this file's arithmetic (modified Lentz)."""
    var qab = _add(a, b)
    var qap = _add(a, Float32(1))
    var qam = _sub(a, Float32(1))
    var c = Float32(1)
    var d = _div(Float32(1), _beta_clamp(_sub(Float32(1), _div(_mul(qab, x), qap))))
    var h = d
    for m in range(1, _BETA_ITERS + 1):  # small-loop(continued-fraction terms of one scalar)
        var fm = Float32(m)
        var m2 = _mul(Float32(2), fm)
        var aa = _div(_mul(_mul(fm, _sub(b, fm)), x), _mul(_add(qam, m2), _add(a, m2)))
        d = _div(Float32(1), _beta_clamp(_add(Float32(1), _mul(aa, d))))
        c = _beta_clamp(_add(Float32(1), _div(aa, c)))
        h = _mul(h, _mul(d, c))
        aa = _div(-_mul(_mul(_add(a, fm), _add(qab, fm)), x), _mul(_add(a, m2), _add(qap, m2)))
        d = _div(Float32(1), _beta_clamp(_add(Float32(1), _mul(aa, d))))
        c = _beta_clamp(_add(Float32(1), _div(aa, c)))
        var delta = _mul(d, c)
        h = _mul(h, delta)
        if abs(_sub(delta, Float32(1))) < _BETA_EPS:
            break
    return h


@always_inline
def special_betainc(a_in: Float32, b_in: Float32, x_in: Float32) -> Float32:
    """The regularized incomplete beta I_x(a, b) in float32 (section note above)."""
    var a = ftz(a_in)
    var b = ftz(b_in)
    var x = ftz(x_in)
    if a != a or b != b or x != x or a < Float32(0) or b < Float32(0) or x < Float32(0) or x > Float32(1):
        return special_nan()
    if not special_finite(a) or not special_finite(b):
        return special_nan()
    if a == Float32(0):
        return special_nan() if b == Float32(0) else Float32(1)
    if b == Float32(0):
        return Float32(0)
    if x == Float32(0):
        return Float32(0)
    if x == Float32(1):
        return Float32(1)
    var y = _sub(Float32(1), x)
    var lbt = _sub(_sub(special_lgamma_pos(_add(a, b)), special_lgamma_pos(a)), special_lgamma_pos(b))
    lbt = _add(lbt, _add(_mul(a, ftz(identical_log(x))), _mul(b, ftz(identical_log(y)))))
    var bt = ftz(identical_exp(lbt))
    if x < _div(_add(a, Float32(1)), _add(_add(a, b), Float32(2))):
        return _div(_mul(bt, _betacf32(a, b, x)), a)
    return _sub(Float32(1), _div(_mul(bt, _betacf32(b, a, y)), b))
