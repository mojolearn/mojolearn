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
#   trigamma: polygamma of order 1, zeta(2, x): the order-2 instance of the float32 zeta body below
#     (`special_hurwitz_pos[2]`, lane w530-t19): the shift's 1/z^2 to z >= 6, the Euler-Maclaurin tail to 1/(30 z^9),
#     the statements and constants of the trigamma it replaced (only the tape's digamma VJP calls it).
# ACCURACY (FP32, by construction; checks/native_tests/special_fn.mojo asserts it against float64 oracles):
#   lgamma: a few ulps relative for x >= 6; ~2e-6 absolute below 6 (S(z) - log P cancels near the zeros at 1, 2).
#   digamma: a few ulps relative for x >= 6; ~1e-6 absolute below, plus an ulp or two relative of D / P.
#
# Two forms of each. The `_pos` bodies take a finite x > 0 already flushed (the families' callers guard their
# own domain exactly as before: the decomposition family's x <= 0 gives 0, its no-NaN-out contract), so they add
# no test to a caller. The checked forms (`special_lgamma`, `special_digamma`, `special_trigamma`) are the tape's
# and the float32 bodies of the public `special.gammaln`, `special.digamma` / `special.psi` (lane w530-t1,
# core/special_values.mojo): x = 0, +-inf and NaN give the reference's words, and lgamma / digamma of x < 0 are
# SciPy's (the reflection formulas, +inf / NaN at the poles); trigamma below 0 is the zeta body's reflected identity
# (lane w530-t19; it was NaN), and the float32 bodies of the public `special.zeta` and `special.polygamma` are below.
#
# The arithmetic is the flushed one every family uses (checks/numerics.mojo ftz around identical_mul,
# identical_div, identical_log, identical_sin, identical_cos; a sum is ftz(a + b)): no raw std.math call but floor
# (exact), no fused multiply-add, one fixed order, so the host column and every GPU write the same words. This
# module imports only checks/numerics.mojo.
from std.math import floor
from std.memory import bitcast
from checks.numerics import (
    ftz, identical_mul, identical_div, identical_log, identical_exp, identical_sin, identical_cos, identical_pow,
)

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
def special_expm1(x: Float32) -> Float32:
    """exp(x) - 1 for a flushed x, without the cancellation near 0 (Kahan's form): u = exp(x); x when u == 1, -1 when
    u - 1 == -1, else (u - 1) x / log(u). An overflowed exp (+inf) or a NaN x returns u itself: the quotient would be inf / inf.
    The one float32 expm1 of the algorithms (lane w886: the count-data and marker statistics, x_prep/sc_prep.mojo, and the
    copulas, mcrisk/arith.mojo, held one each, the same statements); the public `special.expm1` of a float32 array is the
    float64 body rounded once (core/special_values.mojo), as SciPy's float32 loop."""
    var u = ftz(identical_exp(x))
    if not special_finite(u):
        return u
    if u == Float32(1):
        return x
    var um = _sub(u, Float32(1))
    if um == Float32(-1):
        return Float32(-1)
    return _div(_mul(um, x), ftz(identical_log(u)))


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
def special_digamma_pos(x: Float32) -> Float32:
    """psi(x) for a flushed finite x > 0 (header: the shift's sum as D / P, the series to 1/(252 z^6))."""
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
    t = _mul(inv2, t)
    var r = ftz(identical_log(z))
    r = _sub(r, _mul(Float32(0.5), inv))
    r = _sub(r, t)
    if dprod == Float32(0):
        return r
    return _sub(r, _div(dprod, prod))


# TOMBSTONE-NOTE (lane w530-t19, 2026-12-22): `special_trigamma_pos` (the shift's (1/z)^2, the series to 1/(30 z^9)) is
# deleted: trigamma is the order-2 instance of the float32 zeta body below (`special_hurwitz_pos[2]`, the same shift,
# the same tail statements and constants; the direct term is now 1/(z z) where it was (1/z)^2, so the error of 1/z is
# not doubled by the square: bits change). Code recoverable at c3005f0e24.


@always_inline
def _frac_half(x: Float32) -> Tuple[Float32, Bool]:
    """(t, flipped) for a finite non-integer x: f = x - floor(x) in (0, 1), t = f when f <= 1/2 and 1 - f otherwise;
    `flipped` says which. sin(pi x) has the magnitude of sin(pi t), and cot(pi x) = cot(pi f) = -cot(pi t) when
    flipped. Every word is exact: for x > 0, f = x - floor(x) is (Sterbenz above 1, x itself below) and 1 - f is
    (Sterbenz). For x < 0 the fraction is taken of a = -x, g = a - floor(a) (exact the same way), so f = 1 - g and
    t = 1 - g (g >= 1/2, exact) or g (flipped). Audit w530-t19a: x - floor(x) of a negative x above -1/2 is x + 1
    rounded, which lost |x| (t = 1 - fl(1 + x) was 0 for x = -1e-10: lgamma +inf, digamma's cot infinite)."""
    if x < Float32(0):
        var a = -x
        var g = _sub(a, floor(a))
        if g >= Float32(0.5):
            return (_sub(Float32(1), g), False)
        return (g, True)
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
def special_digamma(x_in: Float32) -> Float32:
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
        return special_digamma_pos(x)
    if floor(x) == x:
        return special_nan()
    var tf = _frac_half(x)
    var arg = _mul(SPECIAL_PI, tf[0])
    var cot = _div(ftz(identical_cos(arg)), ftz(identical_sin(arg)))
    if tf[1]:
        cot = -cot
    return _sub(special_digamma_pos(_sub(Float32(1), x)), _mul(SPECIAL_PI, cot))


# ---------------------------------------------------------------- the float32 zeta, polygamma and trigamma
# THE ONE FLOAT32 ZETA OF THE PRODUCT (lane w530-t19, 2026-12-22; task T19 of the expose list). The float64 body is
# core/special_d64.mojo `_zd_hurwitz_pos`, and its module note is THE ALGORITHM of both: Euler-Maclaurin summation with
# the number of terms fixed by the arguments (never a convergence test), one summation order, every product pinned,
# z^-s by binary powers for a whole-number order up to 64. WHY A FLOAT32 BODY: the tape's trigamma (the digamma VJP,
# a float32 kernel on every vendor) and the public functions of a float32 array run here, in float32 arithmetic,
# because a binary64 operation would cost them soft arithmetic on the Apple GPU and the slow double unit of the
# measurement GPUs; float32's precision needs fewer terms. The precision's constants: W0 = 6 (the shift of this file's
# digamma and log-gamma), M = 4 tail terms (c_1 .. c_4: 1/(6 z^3) .. -1/(30 z^9) at s = 2), L = 20 (e^-20 * 5 = 1.0e-8
# is below 2^-25), at most 2 L + W0 + 2 = 48 terms in the large-order regime (the truncation bound at the worst
# admitted argument: core/special_d64.mojo THE TRUNCATION BOUND).
#
# ONE BODY FOR THE TAPE AND THE PUBLIC FUNCTION. `special_hurwitz_pos[S]` with S = 2 is the trigamma of the tape: the
# order is a compile-time number, so the coefficients (2/12 = 1/6, 24/(-720) = -1/30, 720/30240 = 1/42,
# 40320/(-1209600) = -1/30, each one compile-time float32 quotient of two exact float32 integers, the form of
# neighbors/impl/detail/certified_mma_knn.mojo:52 `Float32(1.0) / Float32(524288.0)`), 1/(s-1) = 1 and z^2 = z z are
# constants or one product, and the tape pays the shift and the Horner tail of the trigamma it replaced, statement for
# statement. With S = 0 the order is a run-time argument (the public `special.zeta` / `special.polygamma` of a float32
# array): the same statements, the rising factorials and quotients computed per element. For s = 2 the two give the
# SAME words: the rising factorials 2, 24, 720, 40320 are exact, each coefficient is the correctly rounded quotient of
# the same two numbers (IEEE division at compile time and at run time alike), `_zf_ipow(z, 2)` is the one product
# z z, and w^(1-s) is 1 / w either way, so `special.polygamma(1, x)` of a float32 array is bit for bit the tape's
# trigamma. Only S = 2 has a caller; a compile-time order is admitted for 2 alone (audit w530-t19a removed the
# general unrolled power `_zf_ipow_c` and its compile-time `_bit_length`, which no caller needed).
#
# ACCURACY (float32, by construction): x > 1, q > 0, a few ulps for a whole-number order (log2(s) + 3 roundings a
# term), the error of `identical_pow` (about |s log z| ulps of its exponent) for any other; trigamma within 2e-6 absolute
# plus 2e-6 relative (checks/native_tests/scvi_samplers.mojo asserts it); the Riemann zeta below 0 adds the float32
# log-gamma's absolute error (about 2e-6, so about 2e-6 relative) and |x log|x|| ulps of the exponential; q < 0, the
# conditioning of the three-sum identity. Flushed arithmetic throughout: a subnormal result is 0.

#: the shift of the small-order regime (2 s <= 6): this file's SPECIAL_SHIFT
comptime _ZF_W0 = SPECIAL_SHIFT
#: L of the large-order regime (header)
comptime _ZF_L = Float32(20.0)
#: the bound of the large-order regime's loop: 2 L + W0 + 2
comptime _ZF_KCAP = 48
#: the largest whole-number order whose direct terms are binary powers
comptime _ZF_PMAX = Float32(64.0)
#: A_j = (2j)! / B_2j, j = 1 .. 4 (exact in float32)
comptime _ZF_A1 = Float32(12.0)
comptime _ZF_A2 = Float32(-720.0)
comptime _ZF_A3 = Float32(30240.0)
comptime _ZF_A4 = Float32(-1209600.0)
#: log(2 pi), rounded once to float32: 0x3FEB3F8E (the double's mantissa D67F1C864BEB5 cut at 23 bits leaves
#: 0b0100..., below half: rounded down, far from a tie; twice SPECIAL_HALF_LOG_2PI exactly)
comptime _ZF_LOG_2PI = Float32(1.8378770664093454835606594728112)
#: the exponent above which exp(L) is taken as exp(L / 2)^2 (log of the largest float32 is 88.72)
comptime _ZF_EXP_SPLIT = Float32(88.0)
#: |x| below 2^-26: the Riemann zeta rounds to -1/2 (0.919 |x| below 2^-26, half an ulp of the values just above -1/2;
#: the lane's 2^-25 rounded x < 0 wrong: audit w530-t19a)
comptime _ZF_TINY = Float32(1.4901161193847656e-08)
#: the largest n whose n! is finite in float32
comptime _ZF_N34 = Float32(34.0)


@always_inline
def _zf_ipow(z: Float32, e: Int) -> Float32:
    """z^e for a whole number e >= 1, the right-to-left binary powers with pinned products (core/special_d64.mojo
    `_zd_ipow`'s statements). The first set bit takes the power itself."""
    var result = Float32(1)
    var have = False
    var base = z
    var k = e
    while k > 0:  # small-loop(the exponent's bits: at most 7 for e <= 64)
        if (k & 1) != 0:
            if have:
                result = _mul(result, base)
            else:
                result = base
                have = True
        k = k >> 1
        if k > 0:
            base = _mul(base, base)
    return result


@always_inline
def _zf_term(z: Float32, s: Float32, si: Int) -> Float32:
    """z^-s for z > 0: 1 / z^si for a whole-number order si (1 .. 64), else `identical_pow` (si = 0)."""
    if si > 0:
        return _div(Float32(1), _zf_ipow(z, si))
    return ftz(identical_pow(z, -s))


@always_inline
def _zf_coefs[S: Int](s: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """c_j = (s)_(2j-1) / A_j, j = 1 .. 4: compile-time constants for the compile-time order S = 2 (the exact rising
    factorials 2, 24, 720, 40320 over A_j, one quotient each), else the same quotients of the rising factorials
    computed by unit steps."""
    comptime if S > 0:
        comptime assert S == 2, "core/special_scalar.mojo _zf_coefs: the compile-time order is 2 (the trigamma)"
        comptime C1 = Float32(2.0) / Float32(12.0)
        comptime C2 = Float32(24.0) / Float32(-720.0)
        comptime C3 = Float32(720.0) / Float32(30240.0)
        comptime C4 = Float32(40320.0) / Float32(-1209600.0)
        return (C1, C2, C3, C4)
    else:
        var m = s
        var r1 = s
        m = _add(m, Float32(1))
        var r2 = _mul(r1, m)
        m = _add(m, Float32(1))
        r2 = _mul(r2, m)
        m = _add(m, Float32(1))
        var r3 = _mul(r2, m)
        m = _add(m, Float32(1))
        r3 = _mul(r3, m)
        m = _add(m, Float32(1))
        var r4 = _mul(r3, m)
        m = _add(m, Float32(1))
        r4 = _mul(r4, m)
        return (_div(r1, _ZF_A1), _div(r2, _ZF_A2), _div(r3, _ZF_A3), _div(r4, _ZF_A4))


@always_inline
def _zf_tail[S: Int, GUARD: Bool](w: Float32, s: Float32, sm1: Float32, si: Int) -> Float32:
    """The Euler-Maclaurin tail at w: w^(1-s) [1/(s-1) + 1/(2w) + sum_j c_j / w^(2j)] (core/special_d64.mojo
    `_zd_tail` with M = 4). GUARD (the large-order regime only): 0 where w^(1-s) is 0. At S = 2 the statements of the
    trigamma series (header)."""
    var inv = _div(Float32(1), w)
    var w1s: Float32
    comptime if S == 2:
        w1s = inv
    else:
        if si >= 2:
            w1s = _div(Float32(1), _zf_ipow(w, si - 1))
        else:
            w1s = ftz(identical_pow(w, -sm1))
    comptime if GUARD:
        if w1s == Float32(0):
            return Float32(0)
    var inv2 = _mul(inv, inv)
    var cs = _zf_coefs[S](s)
    var r1: Float32
    comptime if S == 2:
        r1 = Float32(1)
    else:
        r1 = _div(Float32(1), sm1)
    var t = _add(cs[2], _mul(inv2, cs[3]))
    t = _add(cs[1], _mul(inv2, t))
    t = _add(cs[0], _mul(inv2, t))
    t = _mul(inv, t)
    t = _add(Float32(0.5), t)
    t = _mul(inv, t)
    t = _add(r1, t)
    return _mul(w1s, t)


@always_inline
def special_hurwitz_pos[S: Int = 0](s_in: Float32, sm1_in: Float32, q: Float32) -> Float32:
    """zeta(s, q) for a flushed q > 0 (finite or +inf) and s > 0, s != 1, sm1 = s - 1 given exactly by the caller: THE
    ONE float32 Euler-Maclaurin body (header; the shift rule of core/special_d64.mojo `_zd_hurwitz_pos`). S = 2: the
    order is the compile-time 2 (the trigamma; the small-order regime), s_in and sm1_in are not read; S = 0: the
    run-time order s_in."""
    comptime if S > 0:
        comptime assert S == 2, "core/special_scalar.mojo special_hurwitz_pos: the compile-time order is 2"
        var acc = Float32(0)
        var z = q
        while z < _ZF_W0:  # at most six terms: z grows by one each step from q > 0
            acc = _add(acc, _div(Float32(1), _mul(z, z)))  # 1 / z^2: `_zf_ipow(z, 2)` is this one product
            z = _add(z, Float32(1))
        return _add(acc, _zf_tail[2, False](z, Float32(2), Float32(1), 2))
    else:
        var s = s_in
        var sm1 = sm1_in
        var si = 0
        if s <= _ZF_PMAX and floor(s) == s and sm1 == _sub(s, Float32(1)):
            si = Int(s)
        var acc = Float32(0)
        var z = q
        if _mul(Float32(2), s) <= _ZF_W0:
            while z < _ZF_W0:  # at most six terms
                acc = _add(acc, _zf_term(z, s, si))
                z = _add(z, Float32(1))
            return _add(acc, _zf_tail[0, False](z, s, sm1, si))
        var w2 = _mul(Float32(2), s)
        var wn = _mul(q, ftz(identical_exp(_div(_ZF_L, s))))
        var tail = True
        var bound = w2
        if wn < w2:
            tail = False
            bound = max(wn, _add(q, Float32(1)))
        var k = 0
        while z < bound and k < _ZF_KCAP:  # at most 2 L + 1 terms (core/special_d64.mojo's note)
            acc = _add(acc, _zf_term(z, s, si))
            z = _add(z, Float32(1))
            k += 1
        if not tail:
            return acc
        return _add(acc, _zf_tail[0, True](z, s, sm1, si))


@always_inline
def _zf_sum[S: Int](s: Float32, sm1: Float32, q: Float32) -> Float32:
    """zeta(s, q) for q > 0, or for a non-integer q < 0 and a whole-number s >= 2: core/special_d64.mojo `_zd_sum`
    (the reflected identity's three sums; one inlined copy of the body, run once or three times)."""
    var negative = q < Float32(0)
    var qa = q
    var qb = q
    var qc = q
    var r = Float32(0)
    var count = 1
    if negative:
        var fl = floor(q)
        r = _sub(q, fl)
        qa = r
        # 1 - r as (floor(q) + 1) - q: exact (core/special_d64.mojo THE NEGATIVE AXIS), where 1 - fl(q + 1) loses a tiny q
        qb = _sub(_add(fl, Float32(1)), q)
        qc = _sub(Float32(1), q)
        count = 3
    var a = Float32(0)
    var b = Float32(0)
    var c = Float32(0)
    for i in range(count):  # small-loop(one sum, or the reflected identity's three)
        var qi = qa if i == 0 else (qb if i == 1 else qc)
        var v = special_hurwitz_pos[S](s, sm1, qi)
        if i == 0:
            a = v
        elif i == 1:
            b = v
        else:
            c = v
    if not negative:
        return a
    var even: Bool
    comptime if S > 0:
        even = (S % 2) == 0
    else:
        var h = _mul(Float32(0.5), s)
        even = floor(h) == h
    if even:
        return _sub(_add(a, b), c)
    if not special_finite(a) and not special_finite(b):
        # both bases' powers overflow: the smaller base wins, equal ones cancel (the bases the sums started from)
        if r == qb:
            return c
        return special_inf() if r < qb else -special_inf()
    return _add(_sub(a, b), c)


@always_inline
def _zf_sinpi(u: Float32) -> Float32:
    """sin(pi u) for a finite flushed u with its sign: |u| mod 2 (exact), the half-period fold, then sin(pi t) for
    t in [0, 1/2] (core/d64_math.mojo `dsinpi`'s steps). Audit w530-t19a: the lane took u mod 2 of u itself, which for
    a small negative u is 2 + u rounded (2.0 for u = -5e-8: sin 0, so zeta(-1e-7) came out 0, not -1/2)."""
    var a = abs(u)
    var f = a
    if a >= Float32(2):
        f = _sub(a, _mul(Float32(2), floor(_mul(Float32(0.5), a))))
    var negative = u < Float32(0)
    if f >= Float32(1):
        f = _sub(f, Float32(1))
        negative = not negative
    if f > Float32(0.5):
        f = _sub(Float32(1), f)
    var r = ftz(identical_sin(_mul(SPECIAL_PI, f)))
    return -r if negative else r


@always_inline
def special_zeta_f32(x_in: Float32, q_in: Float32) -> Float32:
    """The Hurwitz zeta zeta(x, q) of float32 words (SciPy's `zeta(x, q)`; core/special_d64.mojo `sd_zeta`'s domain):
    +inf at x = 1, NaN below; +inf at q = 0, -1, ... and -inf, NaN for q < 0 with a non-integer x; x = +inf gives 0
    for q > 1, 1 at q = 1, +inf below; NaN for NaN."""
    var x = ftz(x_in)
    var q = ftz(q_in)
    if x != x or q != q:
        return special_nan()
    if x == Float32(1):
        return special_inf()
    if x < Float32(1):
        return special_nan()
    if q <= Float32(0) and (not special_finite(q) or floor(q) == q):
        return special_inf()
    if not special_finite(x):
        if q > Float32(1):
            return Float32(0)
        if q == Float32(1):
            return Float32(1)
        return special_inf()
    if q < Float32(0) and floor(x) != x:
        return special_nan()
    return _zf_sum[0](x, _sub(x, Float32(1)), q)


@always_inline
def special_riemann_zeta_f32(x_in: Float32) -> Float32:
    """The Riemann zeta zeta(x) of a float32 word (SciPy's `zeta(x)`; core/special_d64.mojo `sd_zeta_riemann`): +inf
    at 1, -1/2 at 0, 1 at +inf, 0 at the negative even integers, NaN at -inf and for NaN; below 0 the functional
    equation. One body call."""
    var x = ftz(x_in)
    if x != x:
        return special_nan()
    if not special_finite(x):
        return Float32(1) if x > Float32(0) else special_nan()
    if x == Float32(1):
        return special_inf()
    if abs(x) < _ZF_TINY:
        return Float32(-0.5)
    var h = _mul(Float32(0.5), x)
    var negative = x < Float32(0)
    if negative and floor(h) == h:
        return Float32(0)
    var s = x
    var sm1 = _sub(x, Float32(1))
    if negative:
        s = _sub(Float32(1), x)
        sm1 = -x
    var z = special_hurwitz_pos(s, sm1, Float32(1))
    if not negative:
        return z
    var lg = _sub(special_lgamma_pos(s), _mul(s, _ZF_LOG_2PI))
    var f = _mul(_mul(Float32(2), _zf_sinpi(h)), z)
    if lg > _ZF_EXP_SPLIT:
        var e = ftz(identical_exp(_mul(Float32(0.5), lg)))
        return _mul(_mul(f, e), e)
    return _mul(f, ftz(identical_exp(lg)))


@always_inline
def special_polygamma_f32(n_in: Float32, x_in: Float32) -> Float32:
    """psi^(n)(x) of float32 words (SciPy's `polygamma(n, x)`; core/special_d64.mojo `sd_polygamma`): the float32
    digamma at n = 0, (-1)^(n+1) n! zeta(n + 1, x) for a whole number n >= 1 (n! in order, +inf above 34!); NaN for a
    negative or non-integer n and for NaN. polygamma(1, x) is bit for bit `special_trigamma(x)` (header)."""
    var n = ftz(n_in)
    var x = ftz(x_in)
    if n != n or x != x:
        return special_nan()
    if n == Float32(0):
        return special_digamma(x)
    if n < Float32(0) or floor(n) != n:
        return special_nan()
    var z = special_zeta_f32(_add(n, Float32(1)), x)
    var fact = special_inf()
    if n <= _ZF_N34:
        fact = Float32(1)
        for i in range(2, Int(n) + 1):  # small-loop(n! in order: at most 33 products of one scalar)
            fact = _mul(fact, Float32(i))
    var r = _mul(fact, z)
    if special_finite(n):
        var h = _mul(Float32(0.5), n)
        if floor(h) == h:
            r = -r
    return r


@always_inline
def special_trigamma(x_in: Float32) -> Float32:
    """psi'(x) = zeta(2, x), polygamma of order 1 (the tape's digamma VJP): the order-2 instance of the zeta body for
    x > 0 (header: the statements of the trigamma it replaced), the reflected identity below 0 (lane w530-t19: it was
    NaN there); +inf at 0, the negative integers and -inf, 0 at +inf, NaN for NaN. The same words as the public
    `special.polygamma(1, x)` of a float32 array."""
    var x = ftz(x_in)
    if x != x:
        return special_nan()
    if x > Float32(0):
        if not special_finite(x):
            return Float32(0)
        return special_hurwitz_pos[2](Float32(2), Float32(1), x)
    if not special_finite(x) or floor(x) == x:
        return special_inf()
    return _zf_sum[2](Float32(2), Float32(1), x)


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
def special_betainc_lead(a_in: Float32, b_in: Float32) -> Float32:
    """log Gamma(a + b) - log Gamma(a) - log Gamma(b), a and b above 0: the part of `special_betainc` that no x moves. A caller
    with many x at one a and b makes it once and calls `special_betainc_at`."""
    var a = ftz(a_in)
    var b = ftz(b_in)
    return _sub(_sub(special_lgamma_pos(_add(a, b)), special_lgamma_pos(a)), special_lgamma_pos(b))


@always_inline
def special_betainc(a_in: Float32, b_in: Float32, x_in: Float32) -> Float32:
    """The regularized incomplete beta I_x(a, b) in float32 (section note above)."""
    var lead = Float32(0)
    if ftz(a_in) > Float32(0) and ftz(b_in) > Float32(0):  # (else `special_betainc_at` answers before it reads it)
        lead = special_betainc_lead(a_in, b_in)
    return special_betainc_at(a_in, b_in, x_in, lead)


@always_inline
def special_betainc_at(a_in: Float32, b_in: Float32, x_in: Float32, lead: Float32) -> Float32:
    """`special_betainc`, `lead` the word `special_betainc_lead` gives for the same a and b."""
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
    var lbt = _add(lead, _add(_mul(a, ftz(identical_log(x))), _mul(b, ftz(identical_log(y)))))
    var bt = ftz(identical_exp(lbt))
    if x < _div(_add(a, Float32(1)), _add(_add(a, b), Float32(2))):
        return _div(_mul(bt, _betacf32(a, b, x)), a)
    return _sub(Float32(1), _div(_mul(bt, _betacf32(b, a, y)), b))
