# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Closed-form three-compartment pharmacokinetics (lane pk-ode-1): IV bolus, zero-order infusion and first-order oral
absorption, multiple doses and steady state, in the state-transition form of NONMEM's ADVAN11 (IV) and ADVAN12
(oral): the amounts in every compartment are advanced exactly from one event time to the next.

Parameters (one row per subject): CL, V1, Q2, V2, Q3, V3, KA (KA read for the oral route only). Micro constants
k10 = CL/V1, k12 = Q2/V1, k21 = Q2/V2, k13 = Q3/V1, k31 = Q3/V3. Compartments (NONMEM numbering): IV route 1 central,
2 and 3 peripheral; oral route 1 depot, 2 central, 3 and 4 peripheral.

The disposition rate constants lambda_1..3 are the roots of
    l^3 - a2 l^2 + a1 l - a0 = 0,  a2 = k10 + k12 + k13 + k21 + k31,
    a1 = k10 k21 + k10 k31 + k12 k31 + k13 k21 + k21 k31,  a0 = k10 k21 k31,
by the trigonometric (Viete) form ADVAN11 uses; the oral route adds lambda_4 = KA. With A the system matrix
(dx/dt = A x + r) and distinct rate constants, the spectral projectors
    P_i = prod_{j != i} (A + lambda_j I) / (lambda_j - lambda_i)
give exp(A t) = sum_i exp(-lambda_i t) P_i (Sylvester's formula), so one interval with a constant infusion input r is
    x(t0 + d) = sum_i P_i (exp(-lambda_i d) x(t0) + (1 - exp(-lambda_i d)) / lambda_i r),
and the steady state of a dose repeated every II is one scalar factor per mode (no iteration): see `pk3_ss_coef`.
The propagator and the steady-state factors are written for any count of distinct rate constants; the one- and
two-compartment models need only their one or two roots (unification note in the lane RESULT).
Rate constants closer than 1e-4 of the largest (a flip-flop KA equal to a disposition constant, a triple root) are
refused per subject (`PK_ERR_DEGENERATE`), as NONMEM's ADVAN routines fail there.
"""
from pkpd.bodies import (
    FPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_exp, pk_sqrt, pk_acos, pk_cos, pk_abs, pk_max, pk_one_minus_exp,
    pk_mm, pk_mv, pk_copy, pk_identity, pk_finite, pk_ceil,
)

from pkpd.codes import PK_ROUTE_IV, PK_ROUTE_ORAL, PK3_PARAMS
comptime PK3_OK = 0
comptime PK3_BAD_PARAMS = 11
comptime PK3_DEGENERATE = 3


@always_inline
def pk3_states(route: Int) -> Int:
    return 4 if route == PK_ROUTE_ORAL else 3


@always_inline
def pk3_ws_words(route: Int) -> Int:
    """lambda (4), the projectors (ne n^2), A (n^2) and two n^2 scratch blocks."""
    var n = pk3_states(route)
    return 4 + (n + 3) * n * n


def pk3_setup(prm: FPtr, pb: Int, route: Int, ws: FPtr, wb: Int) -> Int:
    """Rate constants and projectors of one subject into its workspace at wb (layout of `pk3_ws_words`)."""
    var n = pk3_states(route)
    var ne = n
    var nn = n * n
    var lam = wb
    var proj = wb + 4
    var a_at = proj + ne * nn
    var t1 = a_at + nn
    var t2 = t1 + nn
    var cl = prm[unsafe_offset=pb + 0]
    var v1 = prm[unsafe_offset=pb + 1]
    var q2 = prm[unsafe_offset=pb + 2]
    var v2 = prm[unsafe_offset=pb + 3]
    var q3 = prm[unsafe_offset=pb + 4]
    var v3 = prm[unsafe_offset=pb + 5]
    var ka = prm[unsafe_offset=pb + 6]
    if not (cl > Float32(0) and v1 > Float32(0) and q2 > Float32(0) and v2 > Float32(0) and q3 > Float32(0)
            and v3 > Float32(0)):
        return PK3_BAD_PARAMS
    if not (pk_finite(cl) and pk_finite(v1) and pk_finite(q2) and pk_finite(v2) and pk_finite(q3) and pk_finite(v3)):
        return PK3_BAD_PARAMS
    if route == PK_ROUTE_ORAL and not (ka > Float32(0) and pk_finite(ka)):
        return PK3_BAD_PARAMS
    var k10 = pk_q(cl, v1)
    var k12 = pk_q(q2, v1)
    var k21 = pk_q(q2, v2)
    var k13 = pk_q(q3, v1)
    var k31 = pk_q(q3, v3)
    # A, column-major; c = index of the central compartment
    var c = 1 if route == PK_ROUTE_ORAL else 0
    for i in range(nn):
        ws[unsafe_offset=a_at + i] = Float32(0)
    ws[unsafe_offset=a_at + c + c * n] = -pk_a(pk_a(k10, k12), k13)
    ws[unsafe_offset=a_at + c + (c + 1) * n] = k21
    ws[unsafe_offset=a_at + c + (c + 2) * n] = k31
    ws[unsafe_offset=a_at + (c + 1) + c * n] = k12
    ws[unsafe_offset=a_at + (c + 1) + (c + 1) * n] = -k21
    ws[unsafe_offset=a_at + (c + 2) + c * n] = k13
    ws[unsafe_offset=a_at + (c + 2) + (c + 2) * n] = -k31
    if route == PK_ROUTE_ORAL:
        ws[unsafe_offset=a_at + 0] = -ka
        ws[unsafe_offset=a_at + 1] = ka
    # the cubic's roots (trigonometric form)
    var a2 = pk_a(pk_a(pk_a(pk_a(k10, k12), k13), k21), k31)
    var a1 = pk_fma(k10, k21, pk_m(k10, k31))
    a1 = pk_fma(k12, k31, a1)
    a1 = pk_fma(k13, k21, a1)
    a1 = pk_fma(k21, k31, a1)
    var a0 = pk_m(pk_m(k10, k21), k31)
    var sh = pk_q(a2, Float32(3.0))
    var p = pk_s(a1, pk_m(a2, sh))  # a1 - a2^2 / 3
    var q = pk_s(pk_fma(a1, sh, pk_m(Float32(-2.0), pk_m(pk_m(sh, sh), sh))), a0)  # a1 a2/3 - 2 (a2/3)^3 - a0
    if not (p < Float32(0)):
        return PK3_DEGENERATE
    var r = pk_sqrt(pk_q(-p, Float32(3.0)))
    # y = 2 r cos(phi) solves y^3 + p y + q = 0 when 2 r^3 cos(3 phi) + q = 0 (r^2 = -p / 3)
    var arg = pk_q(-q, pk_m(Float32(2.0), pk_m(pk_m(r, r), r)))
    var phi = pk_q(pk_acos(arg), Float32(3.0))
    comptime TWO_PI_3 = Float32(2.0943951023931957)
    for k in range(3):
        var ang = pk_s(phi, pk_m(Float32(k), TWO_PI_3))
        ws[unsafe_offset=lam + k] = pk_a(sh, pk_m(pk_m(Float32(2.0), r), pk_cos(ang)))
    ws[unsafe_offset=lam + 3] = ka if route == PK_ROUTE_ORAL else Float32(0)
    var top = Float32(0)
    for i in range(ne):
        if not (ws[unsafe_offset=lam + i] > Float32(0)) or not pk_finite(ws[unsafe_offset=lam + i]):
            return PK3_DEGENERATE
        top = pk_max(top, ws[unsafe_offset=lam + i])
    for i in range(ne):
        for j in range(i + 1, ne):
            if pk_abs(pk_s(ws[unsafe_offset=lam + i], ws[unsafe_offset=lam + j])) <= pk_m(Float32(1e-4), top):
                return PK3_DEGENERATE
    # projectors: P_i = prod_{j != i, ascending} (A + lambda_j I) / (lambda_j - lambda_i)
    for i in range(ne):
        var pi = proj + i * nn
        pk_identity(ws, pi, n)
        for j in range(ne):
            if j == i:
                continue
            var inv = pk_q(Float32(1.0), pk_s(ws[unsafe_offset=lam + j], ws[unsafe_offset=lam + i]))
            for col in range(n):
                for row in range(n):
                    var v = ws[unsafe_offset=a_at + row + col * n]
                    if row == col:
                        v = pk_a(v, ws[unsafe_offset=lam + j])
                    ws[unsafe_offset=t1 + row + col * n] = pk_m(v, inv)
            pk_mm(ws, pi, ws, t1, ws, t2, n)
            pk_copy(ws, t2, ws, pi, nn)
    return PK3_OK


@always_inline
def pk3_gain(lam: Float32, d: Float32) -> Float32:
    """(1 - exp(-lam d)) / lam, the infusion gain of one mode over d (d when lam d is tiny, by the series)."""
    var x = pk_m(lam, d)
    if x < Float32(0.03125):
        # d (1 - x/2 + x^2/6 - x^3/24)
        var t = pk_fma(x, Float32(-1.0 / 24.0), Float32(1.0 / 6.0))
        t = pk_fma(x, t, Float32(-0.5))
        t = pk_fma(x, t, Float32(1.0))
        return pk_m(d, t)
    return pk_q(pk_one_minus_exp(x), lam)


def pk3_advance(route: Int, ws: FPtr, wb: Int, x: FPtr, xb: Int, r: FPtr, rb: Int, d: Float32, tmp: FPtr, tb: Int):
    """x <- x(t0 + d) under the constant input r (amount per time into each compartment). tmp: 2n words."""
    var n = pk3_states(route)
    var nn = n * n
    var lam = wb
    var proj = wb + 4
    var acc = tb + n
    for i in range(n):
        tmp[unsafe_offset=acc + i] = Float32(0)
    for i in range(n):
        var e = pk_exp(-pk_m(ws[unsafe_offset=lam + i], d))
        var g = pk3_gain(ws[unsafe_offset=lam + i], d)
        for k in range(n):
            tmp[unsafe_offset=tb + k] = pk_fma(e, x[unsafe_offset=xb + k], pk_m(g, r[unsafe_offset=rb + k]))
        # acc += P_i tmp
        for row in range(n):
            var s = tmp[unsafe_offset=acc + row]
            for k in range(n):
                s = pk_fma(ws[unsafe_offset=proj + i * nn + row + k * n], tmp[unsafe_offset=tb + k], s)
            tmp[unsafe_offset=acc + row] = s
    for i in range(n):
        x[unsafe_offset=xb + i] = tmp[unsafe_offset=acc + i]


@always_inline
def pk3_overlap(ii: Float32, dur: Float32) -> Int:
    """m = ceil(dur / ii) - 1: the earlier infusions of a steady-state regimen still running when a dose starts."""
    var m = pk_ceil(pk_q(dur, ii)) - 1
    return m if m > 0 else 0


#: The overlap counts summed term by term (`pk3_overlap_sum`): the counts the engine's queue held before lane w802,
#: so every regimen it served then keeps its operations and its bits.
comptime PK3_OVERLAP_TERMS = 32


def pk3_overlap_sum(lam: Float32, ii: Float32, m: Int) -> Float32:
    """sum_{k=1..m} (1 - exp(-lam k ii)) / lam: what the m earlier infusions of a steady-state regimen that still
    run have given by the time a dose starts. Up to PK3_OVERLAP_TERMS terms are summed as they were. Beyond that
    (lane w802: the count is a function of a modelled duration and must not matter) the geometric series is
    summed in closed form, with q = exp(-lam ii):
        (m - q (1 - q^m) / (1 - q)) / lam,
    which loses digits where y = m lam ii is small (m and q (1 - q^m) / (1 - q) then agree to y / 2), so below
    y = 1/4 the series in x = lam ii is taken instead, with u = 1 / m:
        ii m^2 [ (1 + u) / 2 - y (1 + u)(2 + u) / 12 + y^2 (1 + u)^2 / 24 - y^3 (1 + u)(2 + u)(3 + 3u - u^2) / 720
                 + y^4 (1 + u)^2 (2 + 2u - u^2) / 1440 ]
    (the sums of k, k^2 .. k^5 over 1 .. m, each over m^(p+1) and its factorial; the next term is under
    y^5 / 2160 < 5e-7 of the first). At m = 1 both are (1 - exp(-x)) / lam's own series."""
    if m <= PK3_OVERLAP_TERMS:
        var s = Float32(0)
        for k in range(1, m + 1):
            s = pk_a(s, pk3_gain(lam, pk_m(Float32(k), ii)))
        return s
    var mf = Float32(m)
    var x = pk_m(lam, ii)
    var y = pk_m(mf, x)
    if y < Float32(0.25):
        var u = pk_q(Float32(1.0), mf)
        var a1 = pk_a(Float32(1.0), u)
        var a2 = pk_a(Float32(2.0), u)
        var t4 = pk_q(pk_m(pk_m(a1, a1), pk_s(pk_a(Float32(2.0), pk_m(Float32(2.0), u)), pk_m(u, u))), Float32(1440.0))
        var t3 = pk_q(pk_m(pk_m(a1, a2), pk_s(pk_a(Float32(3.0), pk_m(Float32(3.0), u)), pk_m(u, u))), Float32(720.0))
        var t2 = pk_q(pk_m(a1, a1), Float32(24.0))
        var t1 = pk_q(pk_m(a1, a2), Float32(12.0))
        var t0 = pk_m(Float32(0.5), a1)
        var p = pk_s(t3, pk_m(y, t4))
        p = pk_s(t2, pk_m(y, p))
        p = pk_s(t1, pk_m(y, p))
        p = pk_s(t0, pk_m(y, p))
        return pk_m(pk_m(ii, pk_m(mf, mf)), p)
    var q = pk_exp(-x)
    var tail = pk_q(pk_m(q, pk_one_minus_exp(y)), pk_one_minus_exp(x))
    return pk_q(pk_s(mf, tail), lam)


def pk3_ss_coef(lam: Float32, ii: Float32, dur: Float32, bolus: Bool) -> Float32:
    """The steady-state factor of one mode, for the state just BEFORE a dose of a regimen repeated every ii:
    bolus amount b:   x_pre = sum_i P_i b exp(-l ii) / (1 - exp(-l ii));
    infusion rate R lasting dur (any dur > 0, also dur > ii, where m = ceil(dur / ii) - 1 earlier infusions still run):
        x_pre = sum_i P_i R [ sum_{k=1..m} (1 - exp(-l k ii)) / l
                              + exp(-l ((m + 1) ii - dur)) (1 - exp(-l dur)) / (l (1 - exp(-l ii))) ]."""
    var om_ii = pk_one_minus_exp(pk_m(lam, ii))
    if bolus:
        return pk_q(pk_exp(-pk_m(lam, ii)), om_ii)
    var m = pk3_overlap(ii, dur)
    var s = pk3_overlap_sum(lam, ii, m)
    var tail = pk_exp(-pk_m(lam, pk_s(pk_m(Float32(m + 1), ii), dur)))
    tail = pk_q(pk_m(tail, pk3_gain(lam, dur)), om_ii)
    return pk_a(s, tail)


@always_inline
def _pk3_ss[CONSTANT: Bool](route: Int, ws: FPtr, wb: Int, u: FPtr, ub: Int, ii: Float32, dur: Float32, bolus: Bool,
                            dst: FPtr, db: Int, tmp: FPtr, tb: Int):
    """dst = sum_i cf_i P_i u, the one body of both steady states: cf_i the regimen's factor (`pk3_ss_coef`), or with
    `CONSTANT` (a compile-time word: each caller compiles its own factor and no test of it) 1 / lambda_i."""
    var n = pk3_states(route)
    var nn = n * n
    var lam = wb
    var proj = wb + 4
    for i in range(n):
        tmp[unsafe_offset=tb + i] = Float32(0)
    for i in range(n):
        var cf: Float32
        comptime if CONSTANT:
            cf = pk_q(Float32(1.0), ws[unsafe_offset=lam + i])
        else:
            cf = pk3_ss_coef(ws[unsafe_offset=lam + i], ii, dur, bolus)
        for row in range(n):
            var s = Float32(0)
            for k in range(n):
                s = pk_fma(ws[unsafe_offset=proj + i * nn + row + k * n], u[unsafe_offset=ub + k], s)
            tmp[unsafe_offset=tb + row] = pk_fma(cf, s, tmp[unsafe_offset=tb + row])
    for i in range(n):
        dst[unsafe_offset=db + i] = tmp[unsafe_offset=tb + i]


def pk3_ss_state(route: Int, ws: FPtr, wb: Int, u: FPtr, ub: Int, ii: Float32, dur: Float32, bolus: Bool,
                 dst: FPtr, db: Int, tmp: FPtr, tb: Int):
    """dst = the pre-dose steady state of the regimen whose dose vector (bolus amounts, or infusion rates) is u."""
    _pk3_ss[False](route, ws, wb, u, ub, ii, dur, bolus, dst, db, tmp, tb)


def pk3_ss_const(route: Int, ws: FPtr, wb: Int, u: FPtr, ub: Int, dst: FPtr, db: Int, tmp: FPtr, tb: Int):
    """dst = the steady state under the constant input u (amount per time into each compartment) that never ends:
    x = sum_i P_i u / lambda_i = -A^-1 u (the limit of `pk3_advance`'s gain (1 - exp(-lambda_i d)) / lambda_i as d
    grows). Every lambda_i is positive (`pk3_setup` refuses the rest), so the limit exists for every subject."""
    _pk3_ss[True](route, ws, wb, u, ub, Float32(0), Float32(0), False, dst, db, tmp, tb)
