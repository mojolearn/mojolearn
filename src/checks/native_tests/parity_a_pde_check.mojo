# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PDE cases the old Python test covered and no current check does (audit parity-tests E, chunk 6, 2026-12-09; from
e8b04101e1^ bindings/mojolearn/tests/test_pde_boundary.py). The other closed forms are in pde/checks/pde_suite.mojo.
Each case runs a typed plan (pde/pde_run.mojo) through RUN on the host column (pde/host/pde_host.mojo `pde_run_host`)
with the old test's numbers; the oracles are the old test's invariants and closed forms:

    0 explicit Neumann     17 points, D 0.2, dt 1, 5 FTCS steps (r = 0.2): the trapezoid mass (end weights 1/2) is
                           conserved to 1e-4 (the suite checks it for conjugate gradients only)
    1 3-D, per-axis dx     a unit impulse at (2, 3, 3) of a periodic 5 x 6 x 7 box, D 0.05, dt 1, 2 steps,
                           dx (1, 1, 0.5): the sum stays 1 to 1e-5 (periodic heat conserves it)
    2 heat, 0 steps, CG    the output is the field, word for word
    3 advection, 0 steps   the output is the field, word for word
    4 upwind, velocity -1  Courant number 1 backwards for 2 steps is the shift u0[(i + 2) mod n] (to 1e-5)
    5 extrap lake at rest  depth 2, zero momentum, adaptive step, 4 steps, bc 'extrap': h, hu, hv unchanged word for
                           word and the reported time > 0 (the suite checks periodic and wall)
    6 2-D Poisson, lengths an 8 x 12 periodic box of lengths (2, 3), f = sin(2 pi x / 3) cos(2 pi y / 2): the solution
                           is -f / k^2, k^2 = (2 pi / 3)^2 + (2 pi / 2)^2 (to 1e-5)

Every case is an independent unit across the host cores (`check_cases`).
"""
from std.math import sin, cos
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from pde.pde_body import PDE_BC_PERIODIC, PDE_BC_NEUMANN, PDE_SW_EXTRAP
from pde.pde_plan import PDE_OP_POISSON_SPECTRAL, PDE_HEAT_EXPLICIT, PDE_HEAT_CG, PDE_ADV_UPWIND
from pde.pde_run import pde_heat_plan, pde_advection_plan, pde_shallow_water_plan, pde_spectral_plan
from pde.host.pde_host import pde_run_host

comptime PARITY_PDE_CASES = 7
comptime _PI = 3.14159265358979323846


def _one(v: Float64) -> List[Float64]:
    var values: List[Float64] = [v]
    return values^


def _same_words(got: List[Float32], want: List[Float32], what: String) raises:
    require(len(got) == len(want), what + ": extent")
    for i in range(len(want)):  # small-loop: a few field points
        require(got[i] == want[i], what + ": point " + String(i) + " is " + String(got[i]) + ", want "
                + String(want[i]))


def _neumann_explicit_mass() raises:
    var n = 17
    var u0 = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the grid
        u0[i] = Float32(sin(Float64(i) * 0.9) - 0.3 * Float64(i % 4))
    var y_out = List[Float32](length=n, fill=Float32(0))
    var r = pde_heat_plan([n], 0.2, 1.0, 5, _one(1.0), PDE_BC_NEUMANN, 0.0, PDE_HEAT_EXPLICIT, 0)
    r.in0 = Int(u0.unsafe_ptr())
    r.out0 = Int(y_out.unsafe_ptr())
    pde_run_host(r)
    var m0 = 0.0
    var m1 = 0.0
    for i in range(n):  # small-loop: the grid
        var w = 0.5 if (i == 0 or i == n - 1) else 1.0
        m0 += w * Float64(u0[i])
        m1 += w * Float64(y_out[i])
    require(abs(m1 - m0) < 1e-4, "explicit Neumann mass moved: " + String(m0) + " -> " + String(m1))
    _ = len(u0)


def _heat_3d_per_axis() raises:
    var a = 5
    var b = 6
    var c = 7
    var u0 = List[Float32](length=a * b * c, fill=Float32(0))
    u0[(2 * b + 3) * c + 3] = 1.0
    var y_out = List[Float32](length=a * b * c, fill=Float32(-7))
    var dx: List[Float64] = [1.0, 1.0, 0.5]
    var r = pde_heat_plan([a, b, c], 0.05, 1.0, 2, dx, PDE_BC_PERIODIC, 0.0, PDE_HEAT_EXPLICIT, 0)
    r.in0 = Int(u0.unsafe_ptr())
    r.out0 = Int(y_out.unsafe_ptr())
    pde_run_host(r)
    var total = 0.0
    for i in range(a * b * c):  # small-loop: the box's 210 points
        total += Float64(y_out[i])
    require(abs(total - 1.0) < 1e-5, "periodic 3-D heat sum is " + String(total))
    _ = len(u0)


def _zero_steps(advection: Bool) raises:
    var n = 12
    var u0 = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the grid
        u0[i] = Float32(i)
    var y_out = List[Float32](length=n, fill=Float32(-7))
    if advection:
        var r = pde_advection_plan([n], _one(1.0), 0.1, 0, _one(1.0), PDE_BC_PERIODIC, 0.0, PDE_ADV_UPWIND)
        r.in0 = Int(u0.unsafe_ptr())
        r.out0 = Int(y_out.unsafe_ptr())
        pde_run_host(r)
    else:
        var r = pde_heat_plan([n], 1.0, 0.1, 0, _one(1.0), PDE_BC_PERIODIC, 0.0, PDE_HEAT_CG, 50)
        r.in0 = Int(u0.unsafe_ptr())
        r.out0 = Int(y_out.unsafe_ptr())
        pde_run_host(r)
    _same_words(y_out, u0, "advection, 0 steps" if advection else "heat CG, 0 steps")


def _upwind_backwards() raises:
    var n = 20
    var u0 = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop: the grid
        u0[i] = Float32(cos(Float64(i) * 0.7) - 0.2)
    var y_out = List[Float32](length=n, fill=Float32(0))
    var r = pde_advection_plan([n], _one(-1.0), 1.0, 2, _one(1.0), PDE_BC_PERIODIC, 0.0, PDE_ADV_UPWIND)
    r.in0 = Int(u0.unsafe_ptr())
    r.out0 = Int(y_out.unsafe_ptr())
    pde_run_host(r)
    for i in range(n):  # small-loop: the grid
        require(abs(Float64(y_out[i]) - Float64(u0[(i + 2) % n])) < 1e-5, "backward upwind shift at " + String(i))
    _ = len(u0)


def _extrap_lake() raises:
    var ny = 6
    var nx = 9
    var cells = ny * nx
    var flat = List[Float32](length=cells, fill=Float32(2))
    var zero = List[Float32](length=cells, fill=Float32(0))
    var h = List[Float32](length=cells, fill=Float32(0))
    var hu = List[Float32](length=cells, fill=Float32(1))
    var hv = List[Float32](length=cells, fill=Float32(1))
    var t = List[Float32](length=1, fill=Float32(0))
    var r = pde_shallow_water_plan([ny, nx], True, 0.0, 0.45, 4, 1.0, 1.0, 9.81, PDE_SW_EXTRAP)
    r.in0 = Int(flat.unsafe_ptr())
    r.in1 = Int(zero.unsafe_ptr())
    r.in2 = Int(zero.unsafe_ptr())
    r.out0 = Int(h.unsafe_ptr())
    r.out1 = Int(hu.unsafe_ptr())
    r.out2 = Int(hv.unsafe_ptr())
    r.out_t = Int(t.unsafe_ptr())
    pde_run_host(r)
    for j in range(cells):  # small-loop: the cells
        require(h[j] == Float32(2) and hu[j] == Float32(0) and hv[j] == Float32(0), "the extrap lake moved at "
                + String(j))
    require(t[0] > Float32(0), "the adaptive step did not advance")
    _ = len(flat)
    _ = len(zero)


def _poisson_2d_lengths() raises:
    var ny = 8
    var nx = 12
    var ly = 2.0
    var lx = 3.0
    var f = List[Float32](length=ny * nx, fill=Float32(0))
    var want = List[Float64](length=ny * nx, fill=0.0)
    var k2 = (2.0 * _PI / lx) * (2.0 * _PI / lx) + (2.0 * _PI / ly) * (2.0 * _PI / ly)
    for i in range(ny):  # small-loop: the rows (y)
        var y = Float64(i) * ly / Float64(ny)
        for j in range(nx):  # small-loop: the columns (x)
            var x = Float64(j) * lx / Float64(nx)
            var v = sin(2.0 * _PI * x / lx) * cos(2.0 * _PI * y / ly)
            f[i * nx + j] = Float32(v)
            want[i * nx + j] = -v / k2
    var y_out = List[Float32](length=ny * nx, fill=Float32(0))
    var lengths: List[Float64] = [ly, lx]
    var r = pde_spectral_plan(PDE_OP_POISSON_SPECTRAL, [ny, nx], lengths, 0.0, 0.0)
    r.in0 = Int(f.unsafe_ptr())
    r.out0 = Int(y_out.unsafe_ptr())
    pde_run_host(r)
    var worst = 0.0
    for i in range(ny * nx):  # small-loop: the grid
        var d = abs(Float64(y_out[i]) - want[i])
        if d > worst:
            worst = d
    require(worst < 1e-5, "2-D spectral Poisson with lengths (2, 3): error " + String(worst))
    _ = len(f)


def pde_case(unit: Int) raises:
    if unit == 0:
        _neumann_explicit_mass()
    elif unit == 1:
        _heat_3d_per_axis()
    elif unit == 2:
        _zero_steps(False)
    elif unit == 3:
        _zero_steps(True)
    elif unit == 4:
        _upwind_backwards()
    elif unit == 5:
        _extrap_lake()
    else:
        _poisson_2d_lengths()


def test_pde_parity_cases() raises:
    check_cases("parity_pde", PARITY_PDE_CASES, pde_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
