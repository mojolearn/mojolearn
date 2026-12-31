# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family's orbit checks (lane nf-orbit, 2026-12-01), through the host column's table path
(astro/host/host.mojo `astro_run_host`, the same items the device runs), against references this check derives:

    elements: kepler_to_state -> state_to_kepler returns the elements (an inclined eccentric orbit and a nearly
        circular one)
    the closed form: a circular orbit's position at t is R (cos n t, sin n t, 0) in float64; kepler_propagate,
        RK45, RK4, leapfrog and Yoshida 4 each follow it over one period; kepler_propagate returns to r0 after a
        period of an eccentric orbit
    J2: the node regresses at the secular rate -3/2 n J2 (R / p)^2 cos i (within 15 % over one day: the
        short-period terms are far smaller)
    drag: three orbits through a dense exponential atmosphere lower the semi-major axis by more than 50 m; without
        drag it stays within 50 m (both at rtol 1e-8, where RK45's truncation is not the drift)
    ballistic: without drag RK4 and leapfrog follow the parabola x = vx t, z = vz t - g t^2 / 2; drag shortens the
        range
    the ensemble: a body's words are the same alone and among others (an item reads only its own words); an
        output time at t0 returns the initial state word for word
    constants body by body: a body with its own mu has the words of a call that gives that mu as a number (RK4, RK45, RK23, LSODA)

    pixi run check-native-cpu astro_check
"""
from std.math import sin, cos, sqrt
from checks.native_tests.testsuite_cases import require
from astro.checks.support import addr, call_words, call_floats, close, same_words
from astro.host.host import astro_run_host
from astro.orbit import coe_to_rv, rv_to_coe
from astro.plan import (
    ASTRO_OP_KEPLER_PROPAGATE, ASTRO_OP_PROPAGATE_RK4, ASTRO_OP_PROPAGATE_RK45, ASTRO_OP_PROPAGATE_LEAPFROG,
    ASTRO_OP_PROPAGATE_YOSHIDA4, ASTRO_WS, OW_T, OW_FORCE, OW_MAXIT, F_PARAM, F_MU, F_J2, F_REQ, F_BC, F_RHO0, F_H0,
    F_HSCALE, F_OMEGA, F_G, F_DT, F_RTOL, F_ATOL, F_MAXSTEP, F_T0, ASTRO_FORCE_TWO_BODY, ASTRO_FORCE_J2,
    ASTRO_FORCE_DRAG, ASTRO_FORCE_BALLISTIC, ASTRO_CONSTANTS_SLOT, ASTRO_OP_PROPAGATE_LSODA, ASTRO_OP_PROPAGATE_RK23,
    OW_EACH, OW_GIVEN, W_CNT, astro_is_ivs, astro_native_words,
)
from astro.orbit_ivs import orbit_ivs_floats, orbit_ivs_scratch

comptime _PI = 3.141592653589793
comptime _MU = 3.986004418e14
comptime _J2 = 1.08262668e-3
comptime _REQ = 6378137.0


def _floats(force: Int) -> List[Float64]:
    var f = call_floats()
    f[F_MU] = _MU
    f[F_J2] = _J2
    f[F_REQ] = _REQ
    f[F_RHO0] = 1.225
    f[F_HSCALE] = 8500.0
    f[F_OMEGA] = 7.292115e-5
    f[F_G] = 9.80665
    f[F_RTOL] = 1e-6
    f[F_ATOL] = 1e-3
    f[F_MAXSTEP] = 1e30
    return f^


def _propagate(op: Int, force: Int, var r0: List[Float32], var v0: List[Float32], var te: List[Float32],
               f: List[Float64], mut vo: List[Float32]) raises -> List[Float32]:
    """One call of the table: the bodies of r0 / v0 (3 words each) at the times te; returns r, fills vo."""
    var n = len(r0) // 3
    var t = len(te)
    var ro = List[Float32](length=n * 3 * t, fill=Float32(0))
    vo = List[Float32](length=n * 3 * t, fill=Float32(0))
    var scratch = 0 if op == ASTRO_OP_KEPLER_PROPAGATE else ASTRO_WS
    var counts: List[Int] = [n * 3, n * 3, t, n * 3 * t, n * 3 * t]
    var strides: List[Int] = [3, 3, 0, 3 * t, 3 * t]
    if scratch > 0:
        counts.append(n * ASTRO_WS)
        strides.append(ASTRO_WS)
    var p = call_words(n, 3, 2, counts, strides, scratch)
    p[OW_T] = t
    p[OW_FORCE] = force
    p[OW_MAXIT] = 12 if op == ASTRO_OP_KEPLER_PROPAGATE else 1000000
    var a: List[Int] = [addr(r0), addr(v0), addr(te), addr(ro), addr(vo)]
    astro_native_words(op, a, p, f)
    astro_run_host(op, a, p, f)
    _ = len(r0)
    _ = len(v0)
    _ = len(te)
    return ro^


def _times(t_end: Float64, k: Int) -> List[Float32]:
    var te = List[Float32]()
    for i in range(k + 1):
        te.append(Float32(t_end * Float64(i) / Float64(k)))
    return te^


def check_elements() raises:
    var cases: List[Float32] = [
        Float32(7.2e6), Float32(0.1), Float32(0.9), Float32(0.5), Float32(1.2), Float32(2.0),
        Float32(4.2e7), Float32(0.01), Float32(0.3), Float32(4.0), Float32(5.5), Float32(-1.0),
    ]
    for c in range(2):
        var rx = Float32(0)
        var ry = Float32(0)
        var rz = Float32(0)
        var vx = Float32(0)
        var vy = Float32(0)
        var vz = Float32(0)
        var b = 6 * c
        coe_to_rv(cases[b], cases[b + 1], cases[b + 2], cases[b + 3], cases[b + 4], cases[b + 5], Float32(_MU),
                  rx, ry, rz, vx, vy, vz)
        var a = Float32(0)
        var e = Float32(0)
        var inc = Float32(0)
        var raan = Float32(0)
        var argp = Float32(0)
        var nu = Float32(0)
        rv_to_coe(rx, ry, rz, vx, vy, vz, Float32(_MU), a, e, inc, raan, argp, nu)
        var tol_angle = 2e-5 / Float64(cases[b + 1])
        require(close(a, Float64(cases[b]), 4e-6 * Float64(cases[b])), "elements " + String(c) + ": a " + String(a))
        require(close(e, Float64(cases[b + 1]), 2e-6), "elements " + String(c) + ": ecc " + String(e))
        require(close(inc, Float64(cases[b + 2]), 2e-6), "elements " + String(c) + ": inc " + String(inc))
        require(close(raan, Float64(cases[b + 3]), 4e-6), "elements " + String(c) + ": raan " + String(raan))
        require(close(argp, Float64(cases[b + 4]), tol_angle), "elements " + String(c) + ": argp " + String(argp))
        require(close(nu, Float64(cases[b + 5]), tol_angle), "elements " + String(c) + ": nu " + String(nu))


def check_circular() raises:
    var radius = 7.0e6
    var speed = sqrt(_MU / radius)
    var n = speed / radius
    var period = 2.0 * _PI / n
    var te = _times(period, 8)
    var ops: List[Int] = [ASTRO_OP_KEPLER_PROPAGATE, ASTRO_OP_PROPAGATE_RK45, ASTRO_OP_PROPAGATE_RK4,
                          ASTRO_OP_PROPAGATE_LEAPFROG, ASTRO_OP_PROPAGATE_YOSHIDA4]
    var dts: List[Float64] = [0.0, 0.0, 10.0, 1.0, 20.0]
    var tols: List[Float64] = [100.0, 500.0, 500.0, 1000.0, 500.0]
    for k in range(len(ops)):
        var f = _floats(ASTRO_FORCE_TWO_BODY)
        if ops[k] == ASTRO_OP_KEPLER_PROPAGATE:
            f[F_PARAM] = _MU
        f[F_DT] = dts[k]
        var vo = List[Float32]()
        var r0: List[Float32] = [Float32(radius), Float32(0), Float32(0)]
        var v0: List[Float32] = [Float32(0), Float32(speed), Float32(0)]
        var ro = _propagate(ops[k], ASTRO_FORCE_TWO_BODY, r0^, v0^, te.copy(), f, vo)
        for i in range(len(te)):
            var t = Float64(te[i])
            var wx = radius * cos(n * t)
            var wy = radius * sin(n * t)
            require(close(ro[3 * i], wx, tols[k]) and close(ro[3 * i + 1], wy, tols[k]) and close(ro[3 * i + 2], 0.0, 1.0),
                    "operation " + String(ops[k]) + " off the circle at t = " + String(t) + ": (" + String(ro[3 * i])
                    + ", " + String(ro[3 * i + 1]) + ")")
    # an eccentric orbit returns to r0 after one period (the closed form)
    var a = 9.0e6
    var period_e = 2.0 * _PI * sqrt(a * a * a / _MU)
    var rx = Float32(0)
    var ry = Float32(0)
    var rz = Float32(0)
    var vx = Float32(0)
    var vy = Float32(0)
    var vz = Float32(0)
    coe_to_rv(Float32(a), Float32(0.3), Float32(0.7), Float32(1.0), Float32(2.0), Float32(0.4), Float32(_MU), rx, ry,
              rz, vx, vy, vz)
    var f = _floats(ASTRO_FORCE_TWO_BODY)
    f[F_PARAM] = _MU
    var vo = List[Float32]()
    var te1: List[Float32] = [Float32(period_e)]
    var r0: List[Float32] = [rx, ry, rz]
    var v0: List[Float32] = [vx, vy, vz]
    var ro = _propagate(ASTRO_OP_KEPLER_PROPAGATE, ASTRO_FORCE_TWO_BODY, r0^, v0^, te1^, f, vo)
    require(close(ro[0], Float64(rx), 100.0) and close(ro[1], Float64(ry), 100.0) and close(ro[2], Float64(rz), 100.0),
            "kepler_propagate must return to r0 after one period")


def check_j2() raises:
    var a = 6.778e6
    var inc = 51.6 * _PI / 180.0
    var rx = Float32(0)
    var ry = Float32(0)
    var rz = Float32(0)
    var vx = Float32(0)
    var vy = Float32(0)
    var vz = Float32(0)
    coe_to_rv(Float32(a), Float32(0.001), Float32(inc), Float32(1.0), Float32(0.5), Float32(0.0), Float32(_MU), rx, ry,
              rz, vx, vy, vz)
    var f = _floats(ASTRO_FORCE_J2)
    f[F_DT] = 30.0
    var vo = List[Float32]()
    var te: List[Float32] = [Float32(86400.0)]
    var r0: List[Float32] = [rx, ry, rz]
    var v0: List[Float32] = [vx, vy, vz]
    var ro = _propagate(ASTRO_OP_PROPAGATE_RK4, ASTRO_FORCE_J2, r0^, v0^, te^, f, vo)
    var a1 = Float32(0)
    var e1 = Float32(0)
    var i1 = Float32(0)
    var raan1 = Float32(0)
    var w1 = Float32(0)
    var nu1 = Float32(0)
    rv_to_coe(ro[0], ro[1], ro[2], vo[0], vo[1], vo[2], Float32(_MU), a1, e1, i1, raan1, w1, nu1)
    var n = sqrt(_MU / (a * a * a))
    var p = a * (1.0 - 0.001 * 0.001)
    var rate = -1.5 * n * _J2 * (_REQ / p) * (_REQ / p) * cos(inc)
    var want = rate * 86400.0
    var got = Float64(raan1) - 1.0
    require(close(Float32(got), want, 0.15 * (-want)), "J2 node regression " + String(got) + " rad/day, secular "
            + String(want))


def check_drag() raises:
    var a = 6.678e6
    var speed = sqrt(_MU / a)
    var period = 2.0 * _PI * a / speed
    var deltas = List[Float64]()
    for k in range(2):
        var f = _floats(ASTRO_FORCE_DRAG if k == 0 else ASTRO_FORCE_TWO_BODY)
        f[F_BC] = 0.01
        f[F_RHO0] = 2.0e-11
        f[F_H0] = 300000.0
        f[F_HSCALE] = 50000.0
        # rtol 1e-8 (lane astro-precision, 2026-12-03): at the default 1e-6 RK45's own truncation lowers a by about
        # 55 m over three orbits in float64 as well (SciPy's rule, 87 steps), so the no-drag bound tested the
        # tolerance, not the orbit; at 1e-8 float64 keeps a within 0.4 m and a float32 emulation of these steps
        # within about 5 m (220 steps), and drag still lowers a by about 170 m
        f[F_RTOL] = 1e-8
        var vo = List[Float32]()
        var te: List[Float32] = [Float32(3.0 * period)]
        var r0: List[Float32] = [Float32(a), Float32(0), Float32(0)]
        var v0: List[Float32] = [Float32(0), Float32(speed), Float32(0)]
        var ro = _propagate(ASTRO_OP_PROPAGATE_RK45, ASTRO_FORCE_DRAG if k == 0 else ASTRO_FORCE_TWO_BODY, r0^, v0^,
                            te^, f, vo)
        var a1 = Float32(0)
        var e1 = Float32(0)
        var i1 = Float32(0)
        var o1 = Float32(0)
        var w1 = Float32(0)
        var n1 = Float32(0)
        rv_to_coe(ro[0], ro[1], ro[2], vo[0], vo[1], vo[2], Float32(_MU), a1, e1, i1, o1, w1, n1)
        deltas.append(Float64(a1) - a)
    require(deltas[0] < -50.0, "drag must lower the semi-major axis, moved " + String(deltas[0]) + " m")
    require(deltas[1] > -50.0 and deltas[1] < 50.0, "without drag the semi-major axis moved " + String(deltas[1]) + " m")


def check_ballistic() raises:
    var te = _times(20.0, 10)
    var g = 9.80665
    var ops: List[Int] = [ASTRO_OP_PROPAGATE_RK4, ASTRO_OP_PROPAGATE_LEAPFROG]
    for k in range(2):
        var f = _floats(ASTRO_FORCE_BALLISTIC)
        f[F_DT] = 0.5
        var vo = List[Float32]()
        var r0: List[Float32] = [Float32(0), Float32(0), Float32(0)]
        var v0: List[Float32] = [Float32(100.0), Float32(0), Float32(100.0)]
        var ro = _propagate(ops[k], ASTRO_FORCE_BALLISTIC, r0^, v0^, te.copy(), f, vo)
        for i in range(len(te)):
            var t = Float64(te[i])
            require(close(ro[3 * i], 100.0 * t, 0.01) and close(ro[3 * i + 2], 100.0 * t - 0.5 * g * t * t, 0.01),
                    "operation " + String(ops[k]) + " off the parabola at t = " + String(t))
    var f = _floats(ASTRO_FORCE_BALLISTIC)
    f[F_BC] = 1e-3
    var vo = List[Float32]()
    var r0: List[Float32] = [Float32(0), Float32(0), Float32(0)]
    var v0: List[Float32] = [Float32(100.0), Float32(0), Float32(100.0)]
    var ro = _propagate(ASTRO_OP_PROPAGATE_RK45, ASTRO_FORCE_BALLISTIC, r0^, v0^, te.copy(), f, vo)
    require(Float64(ro[3 * 10]) < 2000.0 - 1.0, "drag must shorten the range")


def check_ensemble() raises:
    var te: List[Float32] = [Float32(0), Float32(600.0), Float32(1800.0)]
    var r3: List[Float32] = [Float32(7.0e6), Float32(0), Float32(0), Float32(0), Float32(7.2e6), Float32(1.0e5),
                             Float32(-6.9e6), Float32(5.0e5), Float32(2.0e5)]
    var v3: List[Float32] = [Float32(0), Float32(7546.0), Float32(0), Float32(-7400.0), Float32(0), Float32(900.0),
                             Float32(-300.0), Float32(-7500.0), Float32(400.0)]
    var ops: List[Int] = [ASTRO_OP_PROPAGATE_RK45, ASTRO_OP_PROPAGATE_RK4]
    for k in range(2):
        var f = _floats(ASTRO_FORCE_J2)
        f[F_DT] = 15.0
        var vo3 = List[Float32]()
        var ens = _propagate(ops[k], ASTRO_FORCE_J2, r3.copy(), v3.copy(), te.copy(), f, vo3)
        var r1: List[Float32] = [r3[6], r3[7], r3[8]]
        var v1: List[Float32] = [v3[6], v3[7], v3[8]]
        var vo1 = List[Float32]()
        var one = _propagate(ops[k], ASTRO_FORCE_J2, r1^, v1^, te.copy(), f, vo1)
        var tail = List[Float32]()
        for w in range(9):
            tail.append(ens[18 + w])
        require(same_words(tail, one), "operation " + String(ops[k]) + ": body 2 differs alone and in the ensemble")
        require(ens[0] == r3[0] and ens[1] == r3[1] and ens[2] == r3[2] and vo3[1] == v3[1],
                "operation " + String(ops[k]) + ": the output at t0 must be the initial state")


def _propagate_own(op: Int, var mus: List[Float32], var j2: List[Float32], var r0: List[Float32], var v0: List[Float32],
                   var te: List[Float32], f: List[Float64]) raises -> List[Float32]:
    """`_propagate` under J2 with mu one a body and J2 one for all, both arrays of the call (astro/plan.mojo A FORCE'S CONSTANTS
    BODY BY BODY); returns r."""
    var n = len(r0) // 3
    var t = len(te)
    var ro = List[Float32](length=n * 3 * t, fill=Float32(0))
    var vo = List[Float32](length=n * 3 * t, fill=Float32(0))
    var scratch = orbit_ivs_scratch(op) if astro_is_ivs(op) else ASTRO_WS
    var counts: List[Int] = [n * 3, n * 3, t, n * 3 * t, n * 3 * t, n * scratch]
    var strides: List[Int] = [3, 3, 0, 3 * t, 3 * t, scratch]
    var p = call_words(n, 3, 2, counts, strides, scratch)
    p[OW_T] = t
    p[OW_FORCE] = ASTRO_FORCE_J2
    p[OW_MAXIT] = 1000000
    p[OW_GIVEN] = (1 << F_MU) | (1 << F_J2)
    p[OW_EACH] = 1 << F_MU
    p[W_CNT + ASTRO_CONSTANTS_SLOT] = n + 1
    var a: List[Int] = [addr(r0), addr(v0), addr(te), addr(ro), addr(vo), addr(mus), addr(j2)]
    astro_native_words(op, a, p, f)
    astro_run_host(op, a, p, f)
    _ = len(r0)
    _ = len(v0)
    _ = len(te)
    _ = len(mus)
    _ = len(j2)
    _ = len(vo)
    return ro^


def check_own_constants() raises:
    """A body whose constants are its own has the words of the same body in a call that gives them as numbers."""
    var te: List[Float32] = [Float32(600.0), Float32(1800.0)]
    var r2: List[Float32] = [Float32(7.0e6), Float32(0), Float32(0), Float32(0), Float32(7.2e6), Float32(1.0e5)]
    var v2: List[Float32] = [Float32(0), Float32(7546.0), Float32(0), Float32(-7400.0), Float32(0), Float32(900.0)]
    var mus: List[Float32] = [Float32(_MU), Float32(1.01 * _MU)]
    var ops: List[Int] = [ASTRO_OP_PROPAGATE_RK4, ASTRO_OP_PROPAGATE_RK45]
    for k in range(2):
        var f = _floats(ASTRO_FORCE_J2)
        f[F_DT] = 15.0
        var j2: List[Float32] = [Float32(_J2)]
        var own = _propagate_own(ops[k], mus.copy(), j2^, r2.copy(), v2.copy(), te.copy(), f)
        f[F_MU] = Float64(mus[1])
        var r1: List[Float32] = [r2[3], r2[4], r2[5]]
        var v1: List[Float32] = [v2[3], v2[4], v2[5]]
        var vo = List[Float32]()
        var one = _propagate(ops[k], ASTRO_FORCE_J2, r1^, v1^, te.copy(), f, vo)
        var tail = List[Float32]()
        for w in range(6):
            tail.append(own[6 + w])
        require(same_words(tail, one), "operation " + String(ops[k]) + ": a body with its own mu differs from the call with it")
    # the methods that read the force's row at every evaluation: RK23, and LSODA, whose pivots stand behind the rows
    var ivs: List[Int] = [ASTRO_OP_PROPAGATE_RK23, ASTRO_OP_PROPAGATE_LSODA]
    var n = 2
    var t = len(te)
    for k in range(2):
        var plain = _floats(ASTRO_FORCE_J2)
        orbit_ivs_floats(ivs[k], plain, Float64(te[1]))
        var j2: List[Float32] = [Float32(_J2)]
        var own = _propagate_own(ivs[k], mus.copy(), j2^, r2.copy(), v2.copy(), te.copy(), plain)
        plain[F_MU] = Float64(mus[1])
        var ro = List[Float32](length=n * 3 * t, fill=Float32(0))
        var vo = List[Float32](length=n * 3 * t, fill=Float32(0))
        var scratch = orbit_ivs_scratch(ivs[k])
        var counts: List[Int] = [n * 3, n * 3, t, n * 3 * t, n * 3 * t, n * scratch]
        var strides: List[Int] = [3, 3, 0, 3 * t, 3 * t, scratch]
        var p = call_words(n, 3, 2, counts, strides, scratch)
        p[OW_T] = t
        p[OW_FORCE] = ASTRO_FORCE_J2
        p[OW_MAXIT] = 1000000
        var a: List[Int] = [addr(r2), addr(v2), addr(te), addr(ro), addr(vo)]
        astro_native_words(ivs[k], a, p, plain)
        astro_run_host(ivs[k], a, p, plain)
        _ = len(vo)
        var tail = List[Float32]()
        var one = List[Float32]()
        for w in range(6):
            tail.append(own[6 + w])
            one.append(ro[6 + w])
        require(same_words(tail, one), "operation " + String(ivs[k]) + ": a body with its own mu differs from the call with it")
    _ = len(r2)
    _ = len(v2)
    _ = len(te)


def run_checks() raises:
    check_own_constants()
    check_elements()
    check_circular()
    check_j2()
    check_drag()
    check_ballistic()
    check_ensemble()
    print("PASS astro orbits: elements, the circular closed form (Kepler, RK45, RK4, leapfrog, Yoshida 4), J2 node"
          + " regression, drag decay, the parabola, ensemble independence")
