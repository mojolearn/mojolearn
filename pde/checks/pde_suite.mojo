# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The PDE family (lane nf-pde, 2026-12-01; pde/) through RUN on this binary's column: the host column on the CPU
build; on the GPU build the device column, whose words must equal the host column's bit for bit. The oracles are
closed forms derived here, never another library:

    the tree rule: `pde_host_reduce` of 1000 words equals the check's own two-level fold of the stated pairs, word
        for word, and the float64 sum to float32 rounding
    heat, explicit: a periodic sine decays by the FTCS factor (1 - 4 r sin^2(k h / 2))^steps
    heat, conjugate gradients and Jacobi: a 2-D periodic mode decays by the backward-Euler factor; on a Neumann line
        the trapezoid mass is conserved; on a Dirichlet plate the edges hold the boundary value
    advection: upwind at Courant number 1 is a shift; Lax-Wendroff multiplies a 2-D mode by its amplification
        factor (cross term included)
    wave: a standing mode at rest is cos(n theta) sin(k x), cos(theta) = 1 - 2 s sin^2(k h / 2)
    shallow water: the lake at rest is exact; periodic mass is conserved; the fixed step's time is steps x dt
    spectral: Poisson of -sin x - 4 cos 2x is sin x + cos 2x; the heat factor exp(-D k^2 t); Burgers' equation
        against the Cole-Hopf solution
"""
from std.math import sin, cos, exp, acos
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from pde.pde_body import (
    PDE_BC_PERIODIC, PDE_BC_DIRICHLET, PDE_BC_NEUMANN, PDE_SW_PERIODIC, PDE_SW_WALL, PDE_RB, PDE_RED_SUM,
    PDE_TERM_SQ, pde_tree_combine, pde_dot_term,
)
from pde.pde_plan import (
    PdeRequest, PDE_OP_HEAT, PDE_OP_ADVECTION, PDE_OP_WAVE, PDE_OP_SHALLOW_WATER, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_OP_BURGERS_SPECTRAL, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI, PDE_HEAT_CG, PDE_ADV_UPWIND,
    PDE_ADV_LAX_WENDROFF, PDE_SW_FIXED, PDE_SW_ADAPTIVE, pde_request_heat, pde_request_advection, pde_request_wave,
    pde_request_shallow_water, pde_request_spectral, pde_request_heat_spectral, pde_request_burgers,
)
from pde.host.pde_host import pde_run_host, pde_host_reduce
from pde.device.pde_device import pde_run_device

comptime _PI = 3.14159265358979323846


def _addr(mut values: List[Float32]) -> Int:
    return Int(values.unsafe_ptr())


def _run(mut r: PdeRequest, n_out: Int, mut out0: List[Float32]) raises:
    """`r` on this binary's column into out0 (and, for the shallow-water request, its three planes and time, which
    the caller has addressed); on the GPU build out0 is also computed on the host column and compared word for
    word."""
    comptime if CPU_COLUMN_BUILD:
        pde_run_host(r)
    else:
        pde_run_device(r)
        var host = List[Float32](length=n_out, fill=Float32(-7))
        var h = r.copy()
        h.out0 = _addr(host)
        var o1 = List[Float32](length=n_out, fill=Float32(0))
        var o2 = List[Float32](length=n_out, fill=Float32(0))
        var ot = List[Float32](length=1, fill=Float32(0))
        if r.out1 != 0:
            h.out1 = _addr(o1)
            h.out2 = _addr(o2)
            h.out_t = _addr(ot)
        pde_run_host(h)
        assert_same_words[DType.float32](out0, host, "device vs host column, op " + String(r.op))
        _ = len(o1)
        _ = len(o2)
        _ = len(ot)


def _max_err(got: List[Float32], want: List[Float64]) -> Float64:
    var m = 0.0
    for i in range(len(want)):  # small-loop: the field's points
        var d = abs(Float64(got[i]) - want[i])
        if d > m:
            m = d
    return m


def _line(n: Int, length: Float64) -> List[Float64]:
    var x = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop: the grid
        x[i] = Float64(i) * length / Float64(n)
    return x^


def _f32(v: List[Float64]) -> List[Float32]:
    var y_out = List[Float32](length=len(v), fill=Float32(0))
    for i in range(len(v)):  # small-loop: the field's points
        y_out[i] = Float32(v[i])
    return y_out^


def _one(v: Float64) -> List[Float64]:
    var y_out: List[Float64] = [v]
    return y_out^


# ---------------------------------------------------------------- the tree rule


def test_tree_rule() raises:
    var n = 1000
    var a = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the words
        a[i] = Float32(sin(Float64(i) * 0.37) + 0.1)
    var ap = a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var got = pde_host_reduce(PDE_TERM_SQ, PDE_RED_SUM, ap, ap, n, 1, 1, n, 2, PDE_BC_PERIODIC, Float32(0))
    # the check's own fold of the stated pairs: blocks of PDE_RB, strides PDE_RB / 2 .. 1, then the block words
    var blocks = (n + PDE_RB - 1) // PDE_RB
    var part = List[Float32](length=PDE_RB, fill=Float32(0))
    for k in range(blocks):  # small-loop: the blocks
        var v = List[Float32](length=PDE_RB, fill=Float32(0))
        for t in range(PDE_RB):  # small-loop: the block's words
            if k * PDE_RB + t < n:
                var x = a[k * PDE_RB + t]
                v[t] = pde_dot_term(x, x, Float32(1))
        var w = PDE_RB // 2
        while w >= 1:
            for t in range(w):  # small-loop: the pairs
                v[t] = pde_tree_combine(PDE_RED_SUM, v[t], v[t + w])
            w = w // 2
        part[k] = v[0]
    var w2 = PDE_RB // 2
    while w2 >= 1:
        for t in range(w2):  # small-loop: the pairs
            part[t] = pde_tree_combine(PDE_RED_SUM, part[t], part[t + w2])
        w2 = w2 // 2
    require(got == part[0], "the reduction is not the stated tree: " + String(got) + " vs " + String(part[0]))
    var exact = 0.0
    for i in range(n):  # small-loop: the words
        exact += Float64(a[i]) * Float64(a[i])
    require(abs(Float64(got) - exact) < 1e-5 * exact, "the tree's sum is off: " + String(got))


# ---------------------------------------------------------------- heat


def test_heat_explicit_factor() raises:
    var n = 32
    var k = 3.0
    var d = 0.7
    var dt = 0.01
    var steps = 7
    var x = _line(n, 2.0 * _PI)
    var h = x[1]
    var u0 = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop: the grid
        u0[i] = sin(k * x[i])
    var src = _f32(u0)
    var y_out = List[Float32](length=n, fill=Float32(0))
    var r = PdeRequest(PDE_OP_HEAT, [n])
    r.steps = steps
    r.scheme = PDE_HEAT_EXPLICIT
    pde_request_heat(r, d, dt, _one(h), 0.0)
    r.in0 = _addr(src)
    r.out0 = _addr(y_out)
    _run(r, n, y_out)
    var rr = d * dt / (h * h)
    var s = sin(k * h / 2.0)
    var f = 1.0
    for _ in range(steps):  # small-loop: the steps
        f *= 1.0 - 4.0 * rr * s * s
    var want = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop: the grid
        want[i] = f * u0[i]
    require(_max_err(y_out, want) < 2e-5, "explicit heat: error " + String(_max_err(y_out, want)))
    _ = len(src)


def _heat_implicit(scheme: Int, iters: Int) raises:
    var n = 12
    var kx = 1.0
    var ky = 2.0
    var d = 1.0
    var dt = 0.05
    var steps = 3
    var x = _line(n, 2.0 * _PI)
    var h = x[1]
    var u0 = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop: the rows (y)
        for j in range(n):  # small-loop: the columns (x)
            u0[i * n + j] = cos(kx * x[j] + ky * x[i])
    var src = _f32(u0)
    var y_out = List[Float32](length=n * n, fill=Float32(0))
    var r = PdeRequest(PDE_OP_HEAT, [n, n])
    r.steps = steps
    r.iters = iters
    r.scheme = scheme
    var dx: List[Float64] = [h, h]
    pde_request_heat(r, d, dt, dx, 0.0)
    r.in0 = _addr(src)
    r.out0 = _addr(y_out)
    _run(r, n * n, y_out)
    var rr = d * dt / (h * h)
    var sx = sin(kx * h / 2.0)
    var sy = sin(ky * h / 2.0)
    var f = 1.0
    for _ in range(steps):  # small-loop: the steps
        f /= 1.0 + 4.0 * rr * (sx * sx + sy * sy)
    var want = List[Float64](length=n * n, fill=0.0)
    for i in range(n * n):  # small-loop: the grid
        want[i] = f * u0[i]
    require(_max_err(y_out, want) < 5e-5, "implicit heat, scheme " + String(scheme) + ": error "
            + String(_max_err(y_out, want)))
    _ = len(src)


def test_heat_implicit_factor() raises:
    _heat_implicit(PDE_HEAT_CG, 3)
    _heat_implicit(PDE_HEAT_JACOBI, 80)


def test_heat_neumann_mass_and_dirichlet_edges() raises:
    var n = 17
    var u0 = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the grid
        u0[i] = Float32(sin(Float64(i) * 1.3) + 0.2 * Float64(i % 3))
    var y_out = List[Float32](length=n, fill=Float32(0))
    var r = PdeRequest(PDE_OP_HEAT, [n])
    r.steps = 5
    r.iters = 40
    r.scheme = PDE_HEAT_CG
    r.bc = PDE_BC_NEUMANN
    pde_request_heat(r, 0.2, 1.0, _one(1.0), 0.0)
    r.in0 = _addr(u0)
    r.out0 = _addr(y_out)
    _run(r, n, y_out)
    var m0 = 0.0
    var m1 = 0.0
    for i in range(n):  # small-loop: the grid
        var w = 0.5 if (i == 0 or i == n - 1) else 1.0
        m0 += w * Float64(u0[i])
        m1 += w * Float64(y_out[i])
    require(abs(m1 - m0) < 1e-4, "Neumann mass moved: " + String(m0) + " -> " + String(m1))
    # Dirichlet plate: every edge point is the boundary value after any step
    var ny = 6
    var nx = 7
    var p0 = List[Float32](length=ny * nx, fill=Float32(1))
    var pout = List[Float32](length=ny * nx, fill=Float32(0))
    var q = PdeRequest(PDE_OP_HEAT, [ny, nx])
    q.steps = 2
    q.bc = PDE_BC_DIRICHLET
    q.scheme = PDE_HEAT_EXPLICIT
    var dx: List[Float64] = [1.0, 1.0]
    pde_request_heat(q, 0.1, 1.0, dx, 0.5)
    q.in0 = _addr(p0)
    q.out0 = _addr(pout)
    _run(q, ny * nx, pout)
    for i in range(ny):  # small-loop: the rows
        for j in range(nx):  # small-loop: the columns
            if i == 0 or j == 0 or i == ny - 1 or j == nx - 1:
                require(pout[i * nx + j] == Float32(0.5), "Dirichlet edge " + String(i) + "," + String(j))
    _ = len(u0)
    _ = len(p0)


# ---------------------------------------------------------------- transport


def test_upwind_shift_and_lax_wendroff_factor() raises:
    var n = 20
    var u0 = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the grid
        u0[i] = Float32(cos(Float64(i) * 0.9) + 0.3)
    var y_out = List[Float32](length=n, fill=Float32(0))
    var r = PdeRequest(PDE_OP_ADVECTION, [n])
    r.steps = 3
    r.scheme = PDE_ADV_UPWIND
    pde_request_advection(r, _one(1.0), 1.0, _one(1.0), 0.0)
    r.in0 = _addr(u0)
    r.out0 = _addr(y_out)
    _run(r, n, y_out)
    for i in range(n):  # small-loop: the grid
        require(abs(Float64(y_out[i]) - Float64(u0[(i - 3 + n) % n])) < 1e-5, "upwind shift at " + String(i))
    # Lax-Wendroff on a 2-D mode: Re(amp^steps e^{i(kx x + ky y)})
    var m = 16
    var x = _line(m, 2.0 * _PI)
    var h = x[1]
    var cy = -0.3
    var cx = 0.4
    var dt = 0.5 * h
    var nuy = cy * dt / h
    var nux = cx * dt / h
    var kx = 1.0
    var ky = 2.0
    var mode = List[Float64](length=m * m, fill=0.0)
    var phase = List[Float64](length=m * m, fill=0.0)
    for i in range(m):  # small-loop: the rows (y)
        for j in range(m):  # small-loop: the columns (x)
            phase[i * m + j] = kx * x[j] + ky * x[i]
            mode[i * m + j] = cos(phase[i * m + j])
    var src = _f32(mode)
    var lw = List[Float32](length=m * m, fill=Float32(0))
    var q = PdeRequest(PDE_OP_ADVECTION, [m, m])
    q.steps = 4
    q.scheme = PDE_ADV_LAX_WENDROFF
    var vel: List[Float64] = [cy, cx]
    var dx: List[Float64] = [h, h]
    pde_request_advection(q, vel, dt, dx, 0.0)
    q.in0 = _addr(src)
    q.out0 = _addr(lw)
    _run(q, m * m, lw)
    var sx = sin(kx * h)
    var sy = sin(ky * h)
    var are = 1.0 - (nux * nux * (1.0 - cos(kx * h)) + nuy * nuy * (1.0 - cos(ky * h))) - nux * nuy * sx * sy
    var aim = -(nux * sx + nuy * sy)
    # amp^4 by repeated complex products
    var pre = 1.0
    var pim = 0.0
    for _ in range(4):  # small-loop: the steps
        var t = pre * are - pim * aim
        pim = pre * aim + pim * are
        pre = t
    var want = List[Float64](length=m * m, fill=0.0)
    for i in range(m * m):  # small-loop: the grid
        want[i] = pre * cos(phase[i]) - pim * sin(phase[i])
    require(_max_err(lw, want) < 2e-5, "Lax-Wendroff: error " + String(_max_err(lw, want)))
    _ = len(u0)
    _ = len(src)


def test_wave_standing_mode() raises:
    var n = 40
    var steps = 30
    var h = _PI / Float64(n)
    var dt = 0.5 * h
    var u0 = List[Float64](length=n + 1, fill=0.0)
    for i in range(n + 1):  # small-loop: the grid
        u0[i] = sin(Float64(i) * h)
    var src = _f32(u0)
    var y_out = List[Float32](length=n + 1, fill=Float32(0))
    var r = PdeRequest(PDE_OP_WAVE, [n + 1])
    r.steps = steps
    r.bc = PDE_BC_DIRICHLET
    pde_request_wave(r, 1.0, dt, _one(h), 0.0)
    r.in0 = _addr(src)
    r.out0 = _addr(y_out)
    _run(r, n + 1, y_out)
    var s = (dt / h) * (dt / h)
    var sh = sin(h / 2.0)
    var theta = acos(1.0 - 2.0 * s * sh * sh)
    var want = List[Float64](length=n + 1, fill=0.0)
    for i in range(n + 1):  # small-loop: the grid
        want[i] = cos(Float64(steps) * theta) * u0[i]
    want[0] = 0.0
    want[n] = 0.0
    require(_max_err(y_out, want) < 1e-4, "wave: error " + String(_max_err(y_out, want)))
    _ = len(src)


# ---------------------------------------------------------------- shallow water


def _sw(ny: Int, nx: Int, bc: Int, adaptive: Bool, steps: Int, h0: List[Float32], hu0: List[Float32],
        hv0: List[Float32], mut h: List[Float32], mut hu: List[Float32], mut hv: List[Float32],
        mut t: List[Float32]) raises:
    var r = PdeRequest(PDE_OP_SHALLOW_WATER, [ny, nx])
    r.steps = steps
    r.bc = bc
    r.scheme = PDE_SW_ADAPTIVE if adaptive else PDE_SW_FIXED
    pde_request_shallow_water(r, 9.81, 1.0, 1.0, 0.0 if adaptive else 0.02, 0.45)
    r.in0 = Int(h0.unsafe_ptr())
    r.in1 = Int(hu0.unsafe_ptr())
    r.in2 = Int(hv0.unsafe_ptr())
    r.out0 = _addr(h)
    r.out1 = _addr(hu)
    r.out2 = _addr(hv)
    r.out_t = _addr(t)
    _run(r, ny * nx, h)


def test_shallow_water_rest_and_mass() raises:
    var ny = 6
    var nx = 9
    var c = ny * nx
    var flat = List[Float32](length=c, fill=Float32(2))
    var zero = List[Float32](length=c, fill=Float32(0))
    var h = List[Float32](length=c, fill=Float32(0))
    var hu = List[Float32](length=c, fill=Float32(1))
    var hv = List[Float32](length=c, fill=Float32(1))
    var t = List[Float32](length=1, fill=Float32(0))
    var bcs: List[Int] = [PDE_SW_PERIODIC, PDE_SW_WALL]
    for b in range(len(bcs)):  # small-loop: the boundaries
        _sw(ny, nx, bcs[b], True, 4, flat, zero, zero, h, hu, hv, t)
        for j in range(c):  # small-loop: the cells
            require(h[j] == Float32(2) and hu[j] == Float32(0) and hv[j] == Float32(0), "the lake moved")
        require(t[0] > Float32(0), "the adaptive step did not advance")
    var h0 = List[Float32](length=c, fill=Float32(0))
    var u0 = List[Float32](length=c, fill=Float32(0))
    var v0 = List[Float32](length=c, fill=Float32(0))
    for j in range(c):  # small-loop: the cells
        h0[j] = Float32(1.0 + 0.1 * sin(Float64(j) * 0.7))
        u0[j] = Float32(0.05 * cos(Float64(j) * 1.1))
        v0[j] = Float32(0.05 * sin(Float64(j) * 0.4))
    _sw(ny, nx, PDE_SW_PERIODIC, False, 5, h0, u0, v0, h, hu, hv, t)
    var m0 = 0.0
    var m1 = 0.0
    for j in range(c):  # small-loop: the cells
        m0 += Float64(h0[j])
        m1 += Float64(h[j])
    require(abs(m1 - m0) < 1e-3, "periodic mass moved: " + String(m0) + " -> " + String(m1))
    require(abs(Float64(t[0]) - 0.1) < 1e-6, "the fixed steps' time is " + String(t[0]))
    _ = len(flat)
    _ = len(zero)
    _ = len(h0)
    _ = len(u0)
    _ = len(v0)


# ---------------------------------------------------------------- spectral


def test_spectral_poisson_and_heat() raises:
    var n = 32
    var x = _line(n, 2.0 * _PI)
    var f = List[Float64](length=n, fill=0.0)
    var want = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop: the grid
        f[i] = -sin(x[i]) - 4.0 * cos(2.0 * x[i])
        want[i] = sin(x[i]) + cos(2.0 * x[i])
    var src = _f32(f)
    var y_out = List[Float32](length=n, fill=Float32(0))
    var r = PdeRequest(PDE_OP_POISSON_SPECTRAL, [n])
    pde_request_spectral(r, _one(2.0 * _PI))
    r.in0 = _addr(src)
    r.out0 = _addr(y_out)
    _run(r, n, y_out)
    require(_max_err(y_out, want) < 1e-5, "spectral Poisson: error " + String(_max_err(y_out, want)))
    # heat on a (4, 3, 5) box of side 2 pi: the mode cos(x0 + 2 x2) decays by exp(-D 5 t)
    var b0 = 4
    var b1 = 3
    var b2 = 5
    var box = List[Float64](length=b0 * b1 * b2, fill=0.0)
    var bwant = List[Float64](length=b0 * b1 * b2, fill=0.0)
    var d = 0.3
    var tt = 0.5
    for i in range(b0):  # small-loop: axis 0
        for j in range(b1):  # small-loop: axis 1
            for k in range(b2):  # small-loop: axis 2
                var v = cos(2.0 * _PI * Float64(i) / Float64(b0) + 2.0 * 2.0 * _PI * Float64(k) / Float64(b2))
                box[(i * b1 + j) * b2 + k] = v
                bwant[(i * b1 + j) * b2 + k] = v * exp(-d * 5.0 * tt)
    var bsrc = _f32(box)
    var bout = List[Float32](length=b0 * b1 * b2, fill=Float32(0))
    var q = PdeRequest(PDE_OP_HEAT_SPECTRAL, [b0, b1, b2])
    var lengths: List[Float64] = [2.0 * _PI, 2.0 * _PI, 2.0 * _PI]
    pde_request_heat_spectral(q, lengths, d, tt)
    q.in0 = _addr(bsrc)
    q.out0 = _addr(bout)
    _run(q, b0 * b1 * b2, bout)
    require(_max_err(bout, bwant) < 1e-5, "spectral heat: error " + String(_max_err(bout, bwant)))
    _ = len(src)
    _ = len(bsrc)


def test_spectral_burgers_cole_hopf() raises:
    var nu = 0.5
    var eps = 0.3
    var n = 64
    var dt = 1e-3
    var steps = 200
    var x = _line(n, 2.0 * _PI)
    var u0 = List[Float64](length=n, fill=0.0)
    var want = List[Float64](length=n, fill=0.0)
    var e1 = eps * exp(-nu * dt * Float64(steps))
    for i in range(n):  # small-loop: the grid
        u0[i] = 2.0 * nu * eps * sin(x[i]) / (1.0 + eps * cos(x[i]))
        want[i] = 2.0 * nu * e1 * sin(x[i]) / (1.0 + e1 * cos(x[i]))
    var src = _f32(u0)
    var y_out = List[Float32](length=n, fill=Float32(0))
    var r = PdeRequest(PDE_OP_BURGERS_SPECTRAL, [n])
    r.steps = steps
    pde_request_burgers(r, 2.0 * _PI, nu, dt)
    r.in0 = _addr(src)
    r.out0 = _addr(y_out)
    _run(r, n, y_out)
    require(_max_err(y_out, want) < 2e-3, "spectral Burgers: error " + String(_max_err(y_out, want)))
    _ = len(src)


def run_checks() raises:
    test_tree_rule()
    test_heat_explicit_factor()
    test_heat_implicit_factor()
    test_heat_neumann_mass_and_dirichlet_edges()
    test_upwind_shift_and_lax_wendroff_factor()
    test_wave_standing_mode()
    test_shallow_water_rest_and_mass()
    test_spectral_poisson_and_heat()
    test_spectral_burgers_cole_hopf()
