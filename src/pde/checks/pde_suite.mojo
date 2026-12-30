# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
    PdeRequest, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI, PDE_HEAT_CG, PDE_ADV_UPWIND,
    PDE_ADV_LAX_WENDROFF, PDE_OP_WAVE, PDE_OP_HEAT_BACKWARD, PDE_OP_ADVECTION_BACKWARD, PDE_OP_WAVE_BACKWARD,
)
from pde.pde_run import (
    pde_heat_plan, pde_advection_plan, pde_wave_plan, pde_shallow_water_plan, pde_spectral_plan, pde_burgers_plan,
)
from pde.host.pde_adjoint_host import pde_pull_host
from pde.host.pde_host import pde_run_host, pde_host_reduce
from pde.device.pde_adjoint import pde_pull_device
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
    var r = pde_heat_plan([n], d, dt, steps, _one(h), PDE_BC_PERIODIC, 0.0, PDE_HEAT_EXPLICIT, 0)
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
    var dx: List[Float64] = [h, h]
    var r = pde_heat_plan([n, n], d, dt, steps, dx, PDE_BC_PERIODIC, 0.0, scheme, iters)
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
    var r = pde_heat_plan([n], 0.2, 1.0, 5, _one(1.0), PDE_BC_NEUMANN, 0.0, PDE_HEAT_CG, 40)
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
    var dx: List[Float64] = [1.0, 1.0]
    var q = pde_heat_plan([ny, nx], 0.1, 1.0, 2, dx, PDE_BC_DIRICHLET, 0.5, PDE_HEAT_EXPLICIT, 0)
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
    var r = pde_advection_plan([n], _one(1.0), 1.0, 3, _one(1.0), PDE_BC_PERIODIC, 0.0, PDE_ADV_UPWIND)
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
    var vel: List[Float64] = [cy, cx]
    var dx: List[Float64] = [h, h]
    var q = pde_advection_plan([m, m], vel, dt, 4, dx, PDE_BC_PERIODIC, 0.0, PDE_ADV_LAX_WENDROFF)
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
    var r = pde_wave_plan([n + 1], 1.0, dt, steps, _one(h), PDE_BC_DIRICHLET, 0.0)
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
    var r = pde_shallow_water_plan([ny, nx], adaptive, 0.0 if adaptive else 0.02, 0.45, steps, 1.0, 1.0, 9.81, bc)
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
    var r = pde_spectral_plan(PDE_OP_POISSON_SPECTRAL, [n], _one(2.0 * _PI), 0.0, 0.0)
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
    var lengths: List[Float64] = [2.0 * _PI, 2.0 * _PI, 2.0 * _PI]
    var q = pde_spectral_plan(PDE_OP_HEAT_SPECTRAL, [b0, b1, b2], lengths, d, tt)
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
    var r = pde_burgers_plan([n], steps, 2.0 * _PI, nu, dt)
    r.in0 = _addr(src)
    r.out0 = _addr(y_out)
    _run(r, n, y_out)
    require(_max_err(y_out, want) < 2e-3, "spectral Burgers: error " + String(_max_err(y_out, want)))
    _ = len(src)


# ---------------------------------------------------------------- the backward operations (lane w1187)


def _pull(r: PdeRequest) raises:
    """A backward request on this binary's column; on the GPU build the host column's words must be the same ones."""
    comptime if CPU_COLUMN_BUILD:
        pde_pull_host(r)
    else:
        pde_pull_device(r)
        var n = r.size()
        var u = List[Float32](length=n, fill=Float32(-7))
        var v = List[Float32](length=n, fill=Float32(0))
        var q = List[Float32](length=r.rank * n, fill=Float32(-7))
        var e = List[Float32](length=1, fill=Float32(-7))
        var h = r.copy()
        h.out0 = _addr(u)
        if r.out1 != 0:
            h.out1 = _addr(v)
        h.out2 = _addr(q)
        h.out_t = _addr(e)
        pde_pull_host(h)
        assert_same_words[DType.float32](_at(r.out0, n), u, "backward, u0, op " + String(r.op))
        if r.out1 != 0:
            assert_same_words[DType.float32](_at(r.out1, n), v, "backward, v0")
        assert_same_words[DType.float32](_at(r.out2, r.rank * n), q, "backward, rates, op " + String(r.op))
        assert_same_words[DType.float32](_at(r.out_t, 1), e, "backward, boundary, op " + String(r.op))


def _at(address: Int, n: Int) -> List[Float32]:
    var words = List[Float32](capacity=n)
    words.extend(Span(unsafe_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), length=n))
    return words^


def _first_of(values: List[Float64], count: Int) -> List[Float64]:
    var kept = List[Float64]()
    for a in range(count):  # small-loop: the axes
        kept.append(values[a])
    return kept^


def _times(values: List[Float32], factor: Float32) -> List[Float32]:
    var scaled = values.copy()
    for i in range(len(scaled)):  # small-loop: the field's points
        scaled[i] = scaled[i] * factor
    return scaled^


def _request(op: Int, dims: List[Int], bc: Int, scheme: Int, iters: Int, number: Float64, edge: Float64) -> PdeRequest:
    """Three steps of the solver whose backward `op` is, its coefficient times `number`, the boundary's value `edge`."""
    var dx = _first_of([1.0, 1.25, 0.8], len(dims))
    if op == PDE_OP_HEAT_BACKWARD:
        return pde_heat_plan(dims, 0.4 * number, 0.25, 3, dx, bc, edge, scheme, iters)
    if op == PDE_OP_WAVE_BACKWARD:
        return pde_wave_plan(dims, 0.5 * number, 0.5, 3, dx, bc, edge)
    var each = _first_of([0.5 * number, -0.375 * number, 0.25 * number], len(dims))
    return pde_advection_plan(dims, each, 0.5, 3, dx, bc, edge, scheme)


def _loss(r: PdeRequest, varied: Bool, u: List[Float32], du: List[Float32], v: List[Float32], dv: List[Float32],
          k: List[Float32], dk: List[Float32], weights: List[Float32]) raises -> Float64:
    """The forward of request `r` from u + du, v + dv and k + dk, weighed: the loss, on this binary's column."""
    var n = len(u)
    var uu = u.copy()
    var vv = v.copy()
    var kk = k.copy()
    for i in range(n):  # small-loop: the field's points
        uu[i] = uu[i] + du[i]
        vv[i] = vv[i] + dv[i]
    for i in range(len(kk)):  # small-loop: the coefficient's points
        kk[i] = kk[i] + dk[i]
    var f = r.copy()
    var y_out = List[Float32](length=n, fill=Float32(0))
    f.in0 = _addr(uu)
    if f.op == PDE_OP_WAVE:
        f.in1 = _addr(vv)
    if varied:
        f.coefficient = _addr(kk)
        f.planes = len(kk) // n
    f.out0 = _addr(y_out)
    _run(f, n, y_out)
    var total = 0.0
    for i in range(n):  # small-loop: the field's points
        total += Float64(y_out[i]) * Float64(weights[i])
    _ = len(uu)
    _ = len(vv)
    _ = len(kk)
    return total


def _difference(op: Int, dims: List[Int], bc: Int, scheme: Int, iters: Int, varied: Bool, every: Int, roundings: Float64,
                fifth: Float64) raises:
    """The backward of 3 steps against central differences of the solve: in u0 (and v0) along a direction, in the coefficient
    or the solver's number, and in the boundary value. The loss is linear in the first and the last, so their differences are
    exact but for rounding.

    THE TOLERANCE, from the difference's own error. A central difference D(h) is off by h^2 L'''/6 + h^4 L'''''/120 + ..; with h
    = 1/32 and 1/16, (4 D(h) - D(2 h)) / 3 is off by 4 h^4 times the loss's fifth Taylor coefficient, at most `fifth` of the
    reach: the sum of the weights' sizes times 2, the greatest value of the fields. 3 explicit heat or upwind steps are a cubic in
    their number: 0 there. ROUNDING: a value after the steps is off by at most `roundings` halves of a unit in the last place
    of 2, so a loss by `roundings` 2^-24 of the reach, D(h) by 2 / (2 h) = 32 of those, D(2 h) by 16, and the combination by
    (4 * 32 + 16) / 3 = 48."""
    var n = 1
    for a in range(len(dims)):  # small-loop: the axes
        n *= dims[a]
    var rank = len(dims)
    var u = List[Float32](length=n, fill=Float32(0))
    var v = List[Float32](length=n, fill=Float32(0))
    var planes = 2 if op == PDE_OP_ADVECTION_BACKWARD and rank == 2 else 1  # (the plate's velocity: a field an axis)
    var k = List[Float32](length=planes * n, fill=Float32(0))
    var turn = List[Float32](length=planes * n, fill=Float32(0))  # the field's direction
    var g = List[Float32](length=n, fill=Float32(0))
    var way = List[Float32](length=n, fill=Float32(0))
    var reach = 0.0
    for i in range(n):  # small-loop: the field's points
        u[i] = Float32((i * 37 + 11) % 16) * Float32(0.125)
        v[i] = Float32((i * 29 + 5) % 16) * Float32(0.0625)
        g[i] = Float32((i * 23 + 7) % 16) * Float32(0.125) - Float32(1)
        way[i] = Float32((i * 19 + 2) % 8) * Float32(0.25) - Float32(1)
        reach += 2.0 * abs(Float64(g[i]))
    for i in range(planes * n):  # small-loop: the coefficient's points
        k[i] = Float32(0.5) + Float32((i * 13 + 3) % 8) * Float32(0.125)
        if op == PDE_OP_ADVECTION_BACKWARD and i % 3 == 1:
            k[i] = -k[i]
        turn[i] = Float32((i * 19 + 2) % 8) * Float32(0.25) - Float32(1)
    var tolerance = reach * (48.0 * roundings / 16777216.0 + 4.0 * fifth / 1048576.0)
    var dx = _first_of([1.0, 1.25, 0.8], rank)
    var speed = _first_of([0.5, -0.375, 0.25], rank)
    var gu = List[Float32](length=n, fill=Float32(0))
    var gv = List[Float32](length=n, fill=Float32(0))
    var gq = List[Float32](length=rank * n, fill=Float32(0))
    var ge = List[Float32](length=1, fill=Float32(0))
    var r = _request(op, dims, bc, scheme, iters, 1.0, 0.75)
    r.op = op
    r.in0 = _addr(u)
    if op == PDE_OP_WAVE_BACKWARD:
        r.in1 = _addr(v)
        r.out1 = _addr(gv)
    if varied:
        r.coefficient = _addr(k)
        r.planes = planes
    r.grad = _addr(g)
    r.every = every
    r.out0 = _addr(gu)
    r.out2 = _addr(gq)
    r.out_t = _addr(ge)
    _pull(r)
    # the solver's own number, by the chain the derivative rule writes (pde/rules_linear_steps.mojo)
    var by_number = 0.0
    var by_field = 0.0
    var by_u = 0.0
    var by_v = 0.0
    for a in range(rank):  # small-loop: the axes
        for i in range(n):  # small-loop: the field's points
            var at = (a * n if planes > 1 else 0) + i
            var c = Float64(k[at]) if varied else 1.0
            var t = Float64(turn[at])
            var q = Float64(gq[a * n + i])
            if op == PDE_OP_HEAT_BACKWARD:
                by_number += q * c * 0.4 * 0.25 / (dx[a] * dx[a])
                by_field += q * t * 0.4 * 0.25 / (dx[a] * dx[a])
            elif op == PDE_OP_WAVE_BACKWARD:
                var s = 0.5 * 0.5 / dx[a]
                by_number += q * c * c * 2.0 * s * s
                by_field += q * c * t * 2.0 * s * s
            else:
                by_number += q * c * speed[a] * 0.5 / dx[a]
                by_field += q * t * speed[a] * 0.5 / dx[a]
    for i in range(n):  # small-loop: the field's points
        by_u += Float64(gu[i]) * Float64(way[i])
        by_v += Float64(gv[i]) * Float64(way[i])
    var what = "op " + String(op) + " bc " + String(bc) + " scheme " + String(scheme) + " rank " + String(rank) + (
        " varied" if varied else "")
    var none = List[Float32](length=n, fill=Float32(0))
    var still = List[Float32](length=planes * n, fill=Float32(0))
    var back = _times(way, Float32(-1))
    var apart = 0.0
    for far in range(1, 3):  # small-loop: h = 1/32, then 1/16 (the docstring's combination)
        var h = Float64(far) / 32.0
        var up = _request(op, dims, bc, scheme, iters, 1.0 + h, 0.75)
        var down = _request(op, dims, bc, scheme, iters, 1.0 - h, 0.75)
        var slope = (_loss(up, varied, u, none, v, none, k, still, g) - _loss(down, varied, u, none, v, none, k, still, g)) / (2.0 * h)
        apart += slope * (4.0 / 3.0 if far == 1 else -1.0 / 3.0)
    require(abs(apart - by_number) < tolerance, what + ": the number's " + String(by_number) + " against " + String(apart))
    var high = _request(op, dims, bc, scheme, iters, 1.0, 1.75)
    var low = _request(op, dims, bc, scheme, iters, 1.0, -0.25)
    apart = (_loss(high, varied, u, none, v, none, k, still, g) - _loss(low, varied, u, none, v, none, k, still, g)) / 2.0
    require(abs(apart - Float64(ge[0])) < tolerance, what + ": the boundary's " + String(ge[0]) + " against " + String(apart))
    var here = _request(op, dims, bc, scheme, iters, 1.0, 0.75)
    apart = (_loss(here, varied, u, way, v, none, k, still, g) - _loss(here, varied, u, back, v, none, k, still, g)) / 2.0
    require(abs(apart - by_u) < tolerance, what + ": u0's " + String(by_u) + " against " + String(apart))
    if op == PDE_OP_WAVE_BACKWARD:
        apart = (_loss(here, varied, u, none, v, way, k, still, g) - _loss(here, varied, u, none, v, back, k, still, g)) / 2.0
        require(abs(apart - by_v) < tolerance, what + ": v0's " + String(by_v) + " against " + String(apart))
    if varied:
        apart = 0.0
        for far in range(1, 3):  # small-loop: h = 1/32, then 1/16
            var h = Float64(far) / 32.0
            var more = _times(turn, Float32(h))
            var less = _times(turn, Float32(-h))
            var slope = (_loss(here, varied, u, none, v, none, k, more, g) - _loss(here, varied, u, none, v, none, k, less, g)) / (2.0 * h)
            apart += slope * (4.0 / 3.0 if far == 1 else -1.0 / 3.0)
        require(abs(apart - by_field) < tolerance, what + ": the field's " + String(by_field) + " against " + String(apart))
    _ = len(u)
    _ = len(v)
    _ = len(k)
    _ = len(g)
    _ = len(gu)
    _ = len(gv)
    _ = len(gq)
    _ = len(ge)


def test_backwards_against_differences() raises:
    """Every scheme under every boundary, a constant coefficient and a field, on one, two and three axes.

    `roundings`, 3 steps: heat, upwind and Lax-Wendroff at most (an addition an axis and a few in its small term) 5 a step on three
    axes, 10 for Lax-Wendroff's nine terms, a stable step adding no more: 15 and 30. The sweeps, whose weights sum to 1, 3 of
    those a step: 45. The leapfrog's own error, about 6 a step (its values reach 3), is carried on as 1 + 2 + 3: 36, taken as 40.
    The solve is right to its condition (at most 4) times some ten units a step: 120.
    `fifth`, about the number t = 1: three Lax-Wendroff steps are at most (1 + 0.56 t + 0.32 t^2)^3, whose fifth coefficient there is
    0.4: 1. Three solved steps are (1 + x t)^-3 with x at most 1.8: 21 (x / (1 + x))^5 < 3. Three of three sweeps are a power series
    of sum at most 49 on the disc of radius 1 (Cauchy): 49. Three leapfrog steps are cos(3 p), sin(p / 2) = 0.614 t: the terms of
    the fifth derivative of the composed function, all taken with one sign, sum to 71 times 120."""
    var line: List[Int] = [5]
    var plate: List[Int] = [3, 4]
    var box: List[Int] = [3, 4, 3]
    for bc in range(3):  # small-loop: the boundaries
        for form in range(2):  # small-loop: a constant coefficient, then a field
            var varied = form == 1
            for which in range(3):  # small-loop: the grids
                var dims = line.copy() if which == 0 else (plate.copy() if which == 1 else box.copy())
                _difference(PDE_OP_HEAT_BACKWARD, dims, bc, PDE_HEAT_EXPLICIT, 1, varied, 0, 15.0, 0.0)
                _difference(PDE_OP_HEAT_BACKWARD, dims, bc, PDE_HEAT_JACOBI, 3, varied, 2, 45.0, 49.0)
                _difference(PDE_OP_HEAT_BACKWARD, dims, bc, PDE_HEAT_CG, 40, varied, 0, 120.0, 3.0)
                _difference(PDE_OP_ADVECTION_BACKWARD, dims, bc, PDE_ADV_UPWIND, 1, varied, 9, 15.0, 0.0)
                _difference(PDE_OP_WAVE_BACKWARD, dims, bc, 0, 1, varied, 1, 40.0, 71.0)
                if not varied:
                    _difference(PDE_OP_ADVECTION_BACKWARD, dims, bc, PDE_ADV_LAX_WENDROFF, 1, False, 0, 30.0, 1.0)


def test_backward_is_the_step_turned() raises:
    """On a periodic grid the transpose of a constant step is a step (pde/pde_rates.mojo): heat's gradient in u0 is heat of the
    gradient, advection's is the advection of the other velocity, word for word, the cross terms of two and three axes included.
    The weights are no binary fractions, so a sum taken in another order would show."""
    var plate: List[Int] = [5, 7]
    var box: List[Int] = [3, 4, 5]
    for which in range(2):  # small-loop: the grids
        var dims = plate.copy() if which == 0 else box.copy()
        var n = 35 if which == 0 else 60
        var u = List[Float32](length=n, fill=Float32(0))
        var g = List[Float32](length=n, fill=Float32(0))
        for i in range(n):  # small-loop: the field's points
            u[i] = Float32((i * 37 + 11) % 16) * Float32(0.1)
            g[i] = Float32((i * 23 + 7) % 16) * Float32(0.1) - Float32(0.7)
        for form in range(4):  # small-loop: explicit heat, 'cg', upwind, Lax-Wendroff
            var op = PDE_OP_HEAT_BACKWARD if form < 2 else PDE_OP_ADVECTION_BACKWARD
            var scheme = form if form != 1 else PDE_HEAT_CG
            if form >= 2:
                scheme = PDE_ADV_UPWIND if form == 2 else PDE_ADV_LAX_WENDROFF
            var r = _request(op, dims, PDE_BC_PERIODIC, scheme, 12, 1.0, 0.0)
            var turned = _request(op, dims, PDE_BC_PERIODIC, scheme, 12, 1.0 if form < 2 else -1.0, 0.0)
            var gu = List[Float32](length=n, fill=Float32(0))
            var gq = List[Float32](length=len(dims) * n, fill=Float32(0))
            var ge = List[Float32](length=1, fill=Float32(0))
            r.op = op
            r.in0 = _addr(u)
            r.grad = _addr(g)
            r.out0 = _addr(gu)
            r.out2 = _addr(gq)
            r.out_t = _addr(ge)
            _pull(r)
            var again = List[Float32](length=n, fill=Float32(0))
            turned.in0 = _addr(g)
            turned.out0 = _addr(again)
            _run(turned, n, again)
            assert_same_words[DType.float32](gu, again, "the step turned, form " + String(form) + " rank " + String(len(dims)))
            _ = len(gq)
            _ = len(ge)
        _ = len(u)
        _ = len(g)


def test_backward_keeps_what_it_is_told() raises:
    """The gradients are the same words whatever states are kept."""
    var n = 300
    var u = List[Float32](length=n, fill=Float32(0))
    var g = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the field's points
        u[i] = Float32((i * 37 + 11) % 16) * Float32(0.125)
        g[i] = Float32((i * 23 + 7) % 16) * Float32(0.125) - Float32(1)
    var first = List[Float32]()
    for every in range(6):  # small-loop: the distances between the kept states (0: the default)
        var gu = List[Float32](length=n, fill=Float32(0))
        var gv = List[Float32](length=n, fill=Float32(0))
        var gq = List[Float32](length=n, fill=Float32(0))
        var ge = List[Float32](length=1, fill=Float32(0))
        var r = pde_wave_plan([n], 0.8, 0.5, 7, _one(1.0), PDE_BC_DIRICHLET, 0.5)
        r.op = PDE_OP_WAVE_BACKWARD
        r.in0 = _addr(u)
        r.grad = _addr(g)
        r.every = every
        r.out0 = _addr(gu)
        r.out1 = _addr(gv)
        r.out2 = _addr(gq)
        r.out_t = _addr(ge)
        _pull(r)
        var words = gu.copy()
        words.extend(gv.copy())
        words.extend(gq.copy())
        words.extend(ge.copy())
        if every == 0:
            first = words^
        else:
            assert_same_words[DType.float32](words, first, "checkpoint_every " + String(every))
    _ = len(u)
    _ = len(g)


def run_checks() raises:
    test_backwards_against_differences()
    test_backward_is_the_step_turned()
    test_backward_keeps_what_it_is_told()
    test_tree_rule()
    test_heat_explicit_factor()
    test_heat_implicit_factor()
    test_heat_neumann_mass_and_dirichlet_edges()
    test_upwind_shift_and_lax_wendroff_factor()
    test_wave_standing_mode()
    test_shallow_water_rest_and_mass()
    test_spectral_poisson_and_heat()
    test_spectral_burgers_cole_hopf()
