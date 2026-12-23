# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ELLIPTIC INTEGRALS AND JACOBI'S FUNCTIONS over binary64 words (lane w766, 2026-12-23), one body each for the host loop
and every kernel. The parameter is m = k^2, as in SciPy.

  sx_rf, sx_rc, sx_rd, sx_rj, sx_rg   Carlson's symmetric integrals by his duplication algorithms (B. C. Carlson, Numerical
                                      computation of real or complex elliptic integrals, 1995; DLMF 19.36)
  sx_ellipkm1                         K = pi / (2 agm(1, sqrt(1 - m))), the mean of core/special_elem_d64.mojo
  sx_ellipe, sx_ellipkinc, sx_ellipeinc   Legendre's integrals from Carlson's, each in the form whose terms are all positive
                                      (DLMF 19.25.1, 19.25.5, 19.25.9, 19.25.10), so nothing cancels at m near 1
  sx_jacobi, sx_ellipj                sn, cn and dn by Bulirsch's form of the descending Landen transformation; the
                                      amplitude from their angle

THE CAPS. A duplication divides the arguments' spread by 4 and stops when it is small enough for its series: some fifteen
steps, a dozen more for arguments 10^300 apart; 100 is the guard, at which the series is taken from where it is. The
descending transformation converges quadratically: under a dozen steps for the smallest 1 - m, 20 is the guard. No state,
no allocation, no launch.
"""
from std.memory import bitcast
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfloor,
    dfrom_int, dge, dgt, disnan, dle, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub,
)
from core.special_d64 import sd_expm1, _sd_is_inf
from core.special_elem_d64 import sx_agm, sx_sincos
from core.special_gamma_d64 import sx_is_odd

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FIVE = bitcast[DType.uint64](Float64(5.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _EIGHT = bitcast[DType.uint64](Float64(8.0))
comptime _THIRD = bitcast[DType.uint64](Float64(1.0 / 3.0))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _1EM9 = bitcast[DType.uint64](Float64(1.0e-9))
#: how far below the mean the spread must be, times it: (3 e)^(-1/6), (e / 4)^(-1/6) and (3 e)^(-1/8) at e = 2^-53
comptime _RF_SPREAD = bitcast[DType.uint64](Float64(400.0))
comptime _RD_SPREAD = bitcast[DType.uint64](Float64(600.0))
comptime _RC_SPREAD = bitcast[DType.uint64](Float64(100.0))
#: the coefficients of the series of R_F, R_D (and R_J) and R_C
comptime _F2 = bitcast[DType.uint64](Float64(-1.0 / 10.0))
comptime _F3 = bitcast[DType.uint64](Float64(1.0 / 14.0))
comptime _F22 = bitcast[DType.uint64](Float64(1.0 / 24.0))
comptime _F23 = bitcast[DType.uint64](Float64(-3.0 / 44.0))
comptime _D2 = bitcast[DType.uint64](Float64(-3.0 / 14.0))
comptime _D3 = bitcast[DType.uint64](Float64(1.0 / 6.0))
comptime _D22 = bitcast[DType.uint64](Float64(9.0 / 88.0))
comptime _D4 = bitcast[DType.uint64](Float64(-3.0 / 22.0))
comptime _D23 = bitcast[DType.uint64](Float64(-9.0 / 52.0))
comptime _D5 = bitcast[DType.uint64](Float64(3.0 / 26.0))
comptime _C2 = bitcast[DType.uint64](Float64(3.0 / 10.0))
comptime _C3 = bitcast[DType.uint64](Float64(1.0 / 7.0))
comptime _C4 = bitcast[DType.uint64](Float64(3.0 / 8.0))
comptime _C5 = bitcast[DType.uint64](Float64(9.0 / 22.0))
comptime _C6 = bitcast[DType.uint64](Float64(159.0 / 208.0))
comptime _C7 = bitcast[DType.uint64](Float64(9.0 / 8.0))
#: the duplication steps and the Landen steps, at most
comptime _STEPS = 100
comptime _LANDEN = 20


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


# ---------------------------------------------------------------- Carlson's integrals


def _rf(x_in: D64, y_in: D64, z_in: D64) -> D64:
    """R_F of finite arguments >= 0, at most one of them 0."""
    var x = x_in
    var y = y_in
    var z = z_in
    var a = dmul(dadd(dadd(x, y), z), _THIRD)
    var dx = dsub(a, x)
    var dy = dsub(a, y)
    var spread = dmul(_RF_SPREAD, dmax(dmax(dabs(dx), dabs(dy)), dabs(dsub(a, z))))
    var scale = D64_ONE
    for _ in range(_STEPS):  # small-loop(the duplications of one scalar)
        if dlt(dmul(scale, spread), a):
            break
        var rx = dsqrt(x)
        var ry = dsqrt(y)
        var rz = dsqrt(z)
        var step = dadd(dmul(rx, dadd(ry, rz)), dmul(ry, rz))
        x = dmul(_QUARTER, dadd(x, step))
        y = dmul(_QUARTER, dadd(y, step))
        z = dmul(_QUARTER, dadd(z, step))
        a = dmul(_QUARTER, dadd(a, step))
        scale = dmul(_QUARTER, scale)
    var unit = ddiv(scale, a)
    var u = dmul(dx, unit)
    var v = dmul(dy, unit)
    var w = dneg(dadd(u, v))
    var e2 = dsub(dmul(u, v), dmul(w, w))
    var e3 = dmul(dmul(u, v), w)
    var tail = dadd(dmul(e2, dadd(_F2, dadd(dmul(_F22, e2), dmul(_F23, e3)))), dmul(_F3, e3))
    return ddiv(dadd(D64_ONE, tail), dsqrt(a))


def sx_rf(x: D64, y: D64, z: D64) -> D64:
    """R_F(x, y, z) = 1/2 int_0^inf dt / sqrt((t + x)(t + y)(t + z)): +inf where two arguments are 0, 0 where one is +inf,
    NaN for a negative argument and for NaN."""
    if disnan(x) or disnan(y) or disnan(z) or dlt(x, D64_ZERO) or dlt(y, D64_ZERO) or dlt(z, D64_ZERO):
        return D64_NAN
    var zeros = Int(deq(x, D64_ZERO)) + Int(deq(y, D64_ZERO)) + Int(deq(z, D64_ZERO))
    if x == D64_INF or y == D64_INF or z == D64_INF:
        return D64_NAN if zeros > 1 else D64_ZERO
    if zeros > 1:
        return D64_INF
    return _rf(x, y, z)


def _rc(x_in: D64, y_in: D64) -> D64:
    """R_C of a finite x >= 0 and a finite y > 0."""
    var x = x_in
    var y = y_in
    var a = dmul(dadd(x, dmul(D64_TWO, y)), _THIRD)
    var dy = dsub(y, a)
    var spread = dmul(_RC_SPREAD, dabs(dsub(a, x)))
    var scale = D64_ONE
    for _ in range(_STEPS):  # small-loop(the duplications of one scalar)
        if dlt(dmul(scale, spread), a):
            break
        var step = dadd(dmul(dmul(D64_TWO, dsqrt(x)), dsqrt(y)), y)
        x = dmul(_QUARTER, dadd(x, step))
        y = dmul(_QUARTER, dadd(y, step))
        a = dmul(_QUARTER, dadd(a, step))
        scale = dmul(_QUARTER, scale)
    var s = ddiv(dmul(scale, dy), a)
    var t = dadd(dmul(_C7, s), _C6)
    t = dadd(dmul(t, s), _C5)
    t = dadd(dmul(t, s), _C4)
    t = dadd(dmul(t, s), _C3)
    t = dadd(dmul(t, s), _C2)
    return ddiv(dadd(D64_ONE, dmul(dmul(t, s), s)), dsqrt(a))


def sx_rc(x: D64, y: D64) -> D64:
    """R_C(x, y) = R_F(x, y, y); its Cauchy principal value for y < 0. +inf at y = 0, 0 where an argument is infinite, NaN
    for x < 0 and for NaN."""
    if disnan(x) or disnan(y) or dlt(x, D64_ZERO):
        return D64_NAN
    if deq(y, D64_ZERO):
        return D64_INF
    if _sd_is_inf(x) or _sd_is_inf(y):
        return D64_ZERO
    if dlt(y, D64_ZERO):
        var above = dsub(x, y)
        return dmul(dsqrt(ddiv(x, above)), _rc(above, dneg(y)))
    return _rc(x, y)


@always_inline
def _rd_series(e2: D64, e3: D64, e4: D64, e5: D64) -> D64:
    """The common series of R_D and R_J."""
    var by2 = dmul(e2, dadd(_D2, dadd(dmul(_D22, e2), dmul(_D23, e3))))
    return dadd(D64_ONE, dadd(by2, dadd(dmul(_D3, e3), dadd(dmul(_D4, e4), dmul(_D5, e5)))))


def _rd(x_in: D64, y_in: D64, z_in: D64) -> D64:
    """R_D of finite arguments >= 0, x and y not both 0, z > 0."""
    var x = x_in
    var y = y_in
    var z = z_in
    var a = ddiv(dadd(dadd(x, y), dmul(_THREE, z)), _FIVE)
    var dx = dsub(a, x)
    var dy = dsub(a, y)
    var spread = dmul(_RD_SPREAD, dmax(dmax(dabs(dx), dabs(dy)), dabs(dsub(a, z))))
    var scale = D64_ONE
    var total = D64_ZERO
    for _ in range(_STEPS):  # small-loop(the duplications of one scalar)
        if dlt(dmul(scale, spread), a):
            break
        var rx = dsqrt(x)
        var ry = dsqrt(y)
        var rz = dsqrt(z)
        var step = dadd(dmul(rx, dadd(ry, rz)), dmul(ry, rz))
        total = dadd(total, ddiv(scale, dmul(rz, dadd(z, step))))
        x = dmul(_QUARTER, dadd(x, step))
        y = dmul(_QUARTER, dadd(y, step))
        z = dmul(_QUARTER, dadd(z, step))
        a = dmul(_QUARTER, dadd(a, step))
        scale = dmul(_QUARTER, scale)
    var unit = ddiv(scale, a)
    var u = dmul(dx, unit)
    var v = dmul(dy, unit)
    var w = dneg(dmul(dadd(u, v), _THIRD))
    var uv = dmul(u, v)
    var ww = dmul(w, w)
    var e2 = dsub(uv, dmul(_SIX, ww))
    var e3 = dmul(dsub(dmul(_THREE, uv), dmul(_EIGHT, ww)), w)
    var e4 = dmul(dmul(_THREE, dsub(uv, ww)), ww)
    var e5 = dmul(dmul(uv, ww), w)
    var lead = ddiv(ddiv(scale, a), dsqrt(a))
    return dadd(dmul(lead, _rd_series(e2, e3, e4, e5)), dmul(_THREE, total))


def sx_rd(x: D64, y: D64, z: D64) -> D64:
    """R_D(x, y, z) = 3/2 int_0^inf dt / ((t + z) sqrt((t + x)(t + y)(t + z))): +inf at z = 0 and where x and y are both 0, 0
    where an argument is +inf, NaN for a negative argument and for NaN."""
    if disnan(x) or disnan(y) or disnan(z) or dlt(x, D64_ZERO) or dlt(y, D64_ZERO) or dlt(z, D64_ZERO):
        return D64_NAN
    if deq(z, D64_ZERO) or (deq(x, D64_ZERO) and deq(y, D64_ZERO)):
        return D64_INF
    if x == D64_INF or y == D64_INF or z == D64_INF:
        return D64_ZERO
    return _rd(x, y, z)


def _rj(x_in: D64, y_in: D64, z_in: D64, p_in: D64) -> D64:
    """R_J of finite arguments >= 0, at most one of x, y, z 0, p > 0."""
    var x = x_in
    var y = y_in
    var z = z_in
    var p = p_in
    var a = ddiv(dadd(dadd(dadd(x, y), z), dmul(D64_TWO, p)), _FIVE)
    var dx = dsub(a, x)
    var dy = dsub(a, y)
    var dz = dsub(a, z)
    var gap = dmul(dmul(dsub(p, x), dsub(p, y)), dsub(p, z))
    var spread = dmul(_RD_SPREAD, dmax(dmax(dabs(dx), dabs(dy)), dmax(dabs(dz), dabs(dsub(a, p)))))
    var scale = D64_ONE
    var total = D64_ZERO
    for _ in range(_STEPS):  # small-loop(the duplications of one scalar)
        if dlt(dmul(scale, spread), a):
            break
        var rx = dsqrt(x)
        var ry = dsqrt(y)
        var rz = dsqrt(z)
        var rp = dsqrt(p)
        var step = dadd(dmul(rx, dadd(ry, rz)), dmul(ry, rz))
        var d = dmul(dmul(dadd(rp, rx), dadd(rp, ry)), dadd(rp, rz))
        var e = ddiv(ddiv(dmul(dmul(dmul(scale, scale), scale), gap), d), d)
        total = dadd(total, dmul(ddiv(scale, d), _rc(D64_ONE, dadd(D64_ONE, e))))
        x = dmul(_QUARTER, dadd(x, step))
        y = dmul(_QUARTER, dadd(y, step))
        z = dmul(_QUARTER, dadd(z, step))
        p = dmul(_QUARTER, dadd(p, step))
        a = dmul(_QUARTER, dadd(a, step))
        scale = dmul(_QUARTER, scale)
    var unit = ddiv(scale, a)
    var u = dmul(dx, unit)
    var v = dmul(dy, unit)
    var w = dmul(dz, unit)
    var q = dneg(dmul(D64_HALF, dadd(dadd(u, v), w)))
    var qq = dmul(q, q)
    var uvw = dmul(dmul(u, v), w)
    var e2 = dsub(dadd(dmul(u, dadd(v, w)), dmul(v, w)), dmul(_THREE, qq))
    var e3 = dadd(dadd(uvw, dmul(D64_TWO, dmul(e2, q))), dmul(dfrom_int(4), dmul(qq, q)))
    var e4 = dmul(dadd(dadd(dmul(D64_TWO, uvw), dmul(e2, q)), dmul(_THREE, dmul(qq, q))), q)
    var e5 = dmul(uvw, qq)
    var lead = ddiv(ddiv(scale, a), dsqrt(a))
    return dadd(dmul(lead, _rd_series(e2, e3, e4, e5)), dmul(_SIX, total))


def sx_rj(x_in: D64, y_in: D64, z_in: D64, p: D64) -> D64:
    """R_J(x, y, z, p) = 3/2 int_0^inf dt / ((t + p) sqrt((t + x)(t + y)(t + z))); for p < 0 its Cauchy principal value (DLMF
    19.20.14). +inf at p = 0 and where two of x, y, z are 0, 0 where an argument is infinite, NaN for a negative x, y or z
    and for NaN."""
    if disnan(x_in) or disnan(y_in) or disnan(z_in) or disnan(p):
        return D64_NAN
    if dlt(x_in, D64_ZERO) or dlt(y_in, D64_ZERO) or dlt(z_in, D64_ZERO):
        return D64_NAN
    if deq(p, D64_ZERO) or Int(deq(x_in, D64_ZERO)) + Int(deq(y_in, D64_ZERO)) + Int(deq(z_in, D64_ZERO)) > 1:
        return D64_INF
    if x_in == D64_INF or y_in == D64_INF or z_in == D64_INF or _sd_is_inf(p):
        return D64_ZERO
    if dgt(p, D64_ZERO):
        return _rj(x_in, y_in, z_in, p)
    # x <= y <= z
    var low = dmin(x_in, y_in)
    var high = dmax(x_in, y_in)
    var z = dmax(high, z_in)
    var rest = dmin(high, z_in)
    var x = dmin(low, rest)
    var y = dmax(low, rest)
    var q = dneg(p)
    var xy = dmul(x, y)
    var over = dadd(z, q)
    var mirror = ddiv(dsub(dmul(z, dadd(dadd(x, y), q)), xy), over)
    var square = dadd(xy, dmul(mirror, q))
    var total = dsub(dmul(dsub(mirror, z), _rj(x, y, z, mirror)), dmul(_THREE, _rf(x, y, z)))
    var last = dmul(dsqrt(ddiv(dmul(xy, z), square)), _rc(square, dmul(mirror, q)))
    return ddiv(dadd(total, dmul(_THREE, last)), over)


def sx_rg(x_in: D64, y_in: D64, z_in: D64) -> D64:
    """R_G(x, y, z), the symmetric integral of the second kind, by DLMF 19.21.10 with the middle argument for z (all its
    terms are then positive). +inf where an argument is +inf, NaN for a negative one and for NaN."""
    if disnan(x_in) or disnan(y_in) or disnan(z_in):
        return D64_NAN
    if dlt(x_in, D64_ZERO) or dlt(y_in, D64_ZERO) or dlt(z_in, D64_ZERO):
        return D64_NAN
    var low = dmin(x_in, y_in)
    var high = dmax(x_in, y_in)
    var y = dmax(high, z_in)
    var rest = dmin(high, z_in)
    var x = dmin(low, rest)
    var z = dmax(low, rest)
    if y == D64_INF:
        return D64_INF
    if deq(z, D64_ZERO):
        return dmul(D64_HALF, dsqrt(y))
    var cross = dmul(dmul(dmul(dsub(z, x), dsub(y, z)), _THIRD), _rd(x, y, z))
    var root = dmul(dsqrt(x), dsqrt(ddiv(y, z)))
    return dmul(D64_HALF, dadd(dadd(dmul(z, _rf(x, y, z)), cross), root))


# ---------------------------------------------------------------- Legendre's integrals


def sx_ellipkm1(p: D64) -> D64:
    """K(1 - p) = int_0^(pi / 2) dt / sqrt(1 - (1 - p) sin^2 t): +inf at p = 0, 0 at +inf, NaN for p < 0 and for NaN."""
    if disnan(p) or dlt(p, D64_ZERO):
        return D64_NAN
    if deq(p, D64_ZERO):
        return D64_INF
    return ddiv(_HALF_PI, sx_agm(D64_ONE, dsqrt(p)))


def sx_ellipk(m: D64, complement: D64) -> D64:
    """K(m), or K(1 - m) where `complement` is 1."""
    return sx_ellipkm1(dsub(D64_ONE, m) if deq(complement, D64_ZERO) else m)


def sx_ellipe(m: D64) -> D64:
    """E(m) = int_0^(pi / 2) sqrt(1 - m sin^2 t) dt = (1 - m) (R_D(0, 1 - m, 1) + R_D(0, 1, 1 - m)) / 3: 1 at m = 1, +inf at
    -inf, NaN for m > 1 and for NaN."""
    if disnan(m) or dgt(m, D64_ONE):
        return D64_NAN
    var p = dsub(D64_ONE, m)
    if deq(p, D64_ZERO):
        return D64_ONE
    if p == D64_INF:
        return D64_INF
    return dmul(dmul(p, _THIRD), dadd(_rd(D64_ZERO, p, D64_ONE), _rd(D64_ZERO, D64_ONE, p)))


@always_inline
def _half_turns(phi: D64) -> D64:
    """The whole number of half turns nearest phi."""
    return dfloor(dadd(ddiv(phi, D64_PI), D64_HALF))


def sx_ellipkinc(phi: D64, m: D64) -> D64:
    """F(phi, m) = int_0^phi dt / sqrt(1 - m sin^2 t), odd in phi: F(phi - n pi) + 2 n K for the nearest half turn n. +-inf
    beyond a quarter turn at m = 1; 0 at m = -inf; phi itself at +-inf; NaN for m > 1 and for NaN."""
    if disnan(phi) or disnan(m) or dgt(m, D64_ONE):
        return D64_NAN
    if _sd_is_inf(phi):
        return D64_NAN if _sd_is_inf(m) else phi
    if m == D64_NEG_INF:
        return D64_ZERO
    if deq(m, D64_ZERO):
        return phi
    var n = _half_turns(phi)
    var turned = not deq(n, D64_ZERO)
    var p = dsub(D64_ONE, m)
    if turned and deq(p, D64_ZERO):
        return _signed(D64_INF, dlt(phi, D64_ZERO))
    var wave = sx_sincos(phi)
    var s = _signed(wave[0], sx_is_odd(n))
    var cc = dmul(wave[1], wave[1])
    var ss = dmul(wave[0], wave[0])
    var part = dmul(s, _rf(cc, dadd(cc, dmul(p, ss)), D64_ONE))
    if turned:
        return dadd(dmul(dmul(D64_TWO, n), sx_ellipkm1(p)), part)
    return part


def sx_ellipeinc(phi: D64, m: D64) -> D64:
    """E(phi, m) = int_0^phi sqrt(1 - m sin^2 t) dt, odd in phi: E(phi - n pi) + 2 n E for the nearest half turn n. phi itself
    at +-inf, the signed infinity at m = -inf (0 at phi = 0), NaN for m > 1 and for NaN."""
    if disnan(phi) or disnan(m) or dgt(m, D64_ONE):
        return D64_NAN
    if _sd_is_inf(phi):
        return D64_NAN if _sd_is_inf(m) else phi
    if deq(m, D64_ZERO) or deq(phi, D64_ZERO):
        return phi
    if m == D64_NEG_INF:
        return _signed(D64_INF, dlt(phi, D64_ZERO))
    var n = _half_turns(phi)
    var p = dsub(D64_ONE, m)
    var wave = sx_sincos(phi)
    var s = _signed(wave[0], sx_is_odd(n))
    var cc = dmul(wave[1], wave[1])
    var ss = dmul(wave[0], wave[0])
    var d = dadd(cc, dmul(p, ss))
    var part: D64
    if deq(p, D64_ZERO):
        part = s
    elif dgt(m, D64_ZERO):
        var inner = dadd(_rf(cc, d, D64_ONE), dmul(dmul(dmul(m, _THIRD), ss), _rd(cc, D64_ONE, d)))
        part = dmul(s, dadd(dmul(p, inner), ddiv(dmul(m, dabs(wave[1])), dsqrt(d))))
    else:
        part = dmul(s, dsub(_rf(cc, d, D64_ONE), dmul(dmul(dmul(m, _THIRD), ss), _rd(cc, d, D64_ONE))))
    if deq(n, D64_ZERO):
        return part
    return dadd(dmul(dmul(D64_TWO, n), sx_ellipe(m)), part)


# ---------------------------------------------------------------- Jacobi's functions


def sx_jacobi(u: D64, complement: D64) -> SIMD[DType.uint64, 4]:
    """(sn, cn, dn, v) of a finite u at 1 - m = `complement` in [0, 1]; v is the angle of the last Landen step, which never
    differs from the amplitude by a quarter turn or more (0 at complement 0)."""
    if deq(complement, D64_ZERO):
        var a = dabs(u)
        var rise = sd_expm1(dmul(D64_TWO, a))
        var tanh = D64_ONE if rise == D64_INF else ddiv(rise, dadd(rise, D64_TWO))
        var fall = dexp(dneg(a))
        var sech = ddiv(dmul(D64_TWO, fall), dadd(D64_ONE, dmul(fall, fall)))
        return SIMD[DType.uint64, 4](_signed(tanh, dlt(u, D64_ZERO)), sech, sech, D64_ZERO)
    # the means a_i, then the geometric ones
    var means = Array[UInt64, 2 * _LANDEN](fill=D64_ZERO)
    var a = D64_ONE
    var kc = complement
    var c = D64_ONE
    var steps = 0
    for i in range(_LANDEN):  # small-loop(the descending steps of one scalar)
        means[i] = a
        kc = dsqrt(kc)
        means[_LANDEN + i] = kc
        steps = i + 1
        c = dmul(D64_HALF, dadd(a, kc))
        if dle(dabs(dsub(a, kc)), dmul(_1EM9, a)):
            break
        kc = dmul(kc, a)
        a = c
    var v = dmul(u, c)
    var wave = sx_sincos(v)
    var s = wave[0]
    var k = wave[1]
    var d = D64_ONE
    if not deq(s, D64_ZERO):
        var t = ddiv(k, s)
        c = dmul(c, t)
        for back in range(steps):  # small-loop(the same steps back)
            var i = steps - 1 - back
            var b = means[i]
            t = dmul(t, c)
            c = dmul(c, d)
            d = ddiv(dadd(means[_LANDEN + i], t), dadd(b, t))
            t = ddiv(c, b)
        s = _signed(ddiv(D64_ONE, dsqrt(dadd(dmul(c, c), D64_ONE))), dlt(s, D64_ZERO))
        k = dmul(c, s)
    return SIMD[DType.uint64, 4](s, k, d, v)


def sx_ellipj(u: D64, m: D64) -> SIMD[DType.uint64, 4]:
    """(sn, cn, dn, ph) of a real u at the parameter 0 <= m <= 1, ph the amplitude, sn = sin ph and cn = cos ph. NaN for
    another m, for an infinite u and for NaN."""
    if disnan(u) or disnan(m) or _sd_is_inf(u) or dlt(m, D64_ZERO) or dgt(m, D64_ONE):
        return SIMD[DType.uint64, 4](D64_NAN, D64_NAN, D64_NAN, D64_NAN)
    var r = sx_jacobi(u, dsub(D64_ONE, m))
    if deq(m, D64_ZERO):
        return SIMD[DType.uint64, 4](r[0], r[1], r[2], u)
    var angle = datan2_words(r[0], r[1])
    if deq(m, D64_ONE):
        return SIMD[DType.uint64, 4](r[0], r[1], r[2], angle)
    var turns = dfloor(dadd(ddiv(dsub(r[3], angle), _TWO_PI), D64_HALF))
    return SIMD[DType.uint64, 4](r[0], r[1], r[2], dadd(angle, dmul(_TWO_PI, turns)))
