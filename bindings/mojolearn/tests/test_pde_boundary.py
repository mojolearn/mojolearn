# SPDX-License-Identifier: Apache-2.0
"""mojolearn.pde at the Python API boundary (lane nf-pde, 2026-12-01): what each solver admits, refuses and returns,
with closed forms derived here as the oracles (the discrete Fourier factor of each scheme on a periodic grid, the
exact spectral solutions, the Cole-Hopf solution of Burgers' equation, conservation and rest states). The kernels'
own numerical checks are native (pde/checks/pde_suite.mojo)."""
import math

import numpy as np
import pytest

from mojolearn import pde


def _a(r):
    a = np.asarray(r)
    assert a.dtype == np.float32, a.dtype
    return a


def _grid(n, length=2 * math.pi):
    return np.arange(n, dtype=np.float64) * (length / n)


# ---------------------------------------------------------------- heat


def test_heat_explicit_is_the_ftcs_factor():
    n, k, d, dt, steps = 32, 3, 0.7, 0.01, 7
    x = _grid(n)
    h = x[1] - x[0]
    r = d * dt / h ** 2
    u0 = np.sin(k * x).astype(np.float32)
    got = _a(pde.heat(u0, diffusivity=d, dt=dt, steps=steps, dx=h))
    factor = (1 - 4 * r * math.sin(k * h / 2) ** 2) ** steps
    np.testing.assert_allclose(got, factor * np.sin(k * x), atol=2e-5)


@pytest.mark.parametrize("method,iterations", [("cg", 2), ("jacobi", 60)])
def test_heat_implicit_is_the_backward_euler_factor(method, iterations):
    """A single Fourier mode is an eigenvector of the periodic operator: conjugate gradients solve each step in one
    iteration, Jacobi converges to the same factor."""
    n, k, d, dt, steps = 24, 2, 1.0, 0.05, 3
    x = _grid(n)
    h = x[1] - x[0]
    r = d * dt / h ** 2
    u0 = np.cos(k * x).astype(np.float32)
    got = _a(pde.heat(u0, diffusivity=d, dt=dt, steps=steps, dx=h, method=method, iterations=iterations))
    factor = (1.0 / (1 + 4 * r * math.sin(k * h / 2) ** 2)) ** steps
    np.testing.assert_allclose(got, factor * np.cos(k * x), atol=5e-5)


def test_heat_dirichlet_holds_the_boundary_value():
    u0 = np.random.default_rng(0).standard_normal((7, 9)).astype(np.float32)
    got = _a(pde.heat(u0, diffusivity=0.1, dt=1.0, steps=3, bc="dirichlet", bc_value=0.5))
    for edge in (got[0], got[-1], got[:, 0], got[:, -1]):
        assert np.all(edge == np.float32(0.5))


@pytest.mark.parametrize("method", ["explicit", "cg"])
def test_heat_neumann_conserves_the_trapezoid_mass(method):
    u0 = np.random.default_rng(1).standard_normal(17).astype(np.float32)
    w = np.ones(17)
    w[0] = w[-1] = 0.5
    got = _a(pde.heat(u0, diffusivity=0.2, dt=1.0, steps=5, bc="neumann", method=method, iterations=40))
    assert abs(np.dot(w, got.astype(np.float64)) - np.dot(w, u0.astype(np.float64))) < 1e-4


def test_heat_3d_and_per_axis_spacing():
    u0 = np.zeros((5, 6, 7), dtype=np.float32)
    u0[2, 3, 3] = 1.0
    got = _a(pde.heat(u0, diffusivity=0.05, dt=1.0, steps=2, dx=(1.0, 1.0, 0.5)))
    assert got.shape == (5, 6, 7)
    assert abs(float(got.sum(dtype=np.float64)) - 1.0) < 1e-5  # periodic: the sum is conserved


def test_zero_steps_returns_the_field():
    u0 = np.arange(12, dtype=np.float32)
    np.testing.assert_array_equal(_a(pde.heat(u0, diffusivity=1.0, dt=0.1, steps=0, method="cg")), u0)
    np.testing.assert_array_equal(_a(pde.advection(u0, 1.0, dt=0.1, steps=0)), u0)
    np.testing.assert_array_equal(_a(pde.wave(u0, speed=1.0, dt=0.1, steps=0)), u0)


# ---------------------------------------------------------------- transport


def test_upwind_with_courant_one_is_a_shift():
    u0 = np.random.default_rng(2).standard_normal(20).astype(np.float32)
    got = _a(pde.advection(u0, 1.0, dt=1.0, steps=3))
    np.testing.assert_allclose(got, np.roll(u0, 3), atol=1e-5)
    back = _a(pde.advection(u0, -1.0, dt=1.0, steps=2))
    np.testing.assert_allclose(back, np.roll(u0, -2), atol=1e-5)


def test_lax_wendroff_factor_in_2d():
    """The Lax-Wendroff amplification of a 2-D Fourier mode, cross term included."""
    n, kx, ky = 16, 1, 2
    y, x = np.meshgrid(_grid(n), _grid(n), indexing="ij")
    h = 2 * math.pi / n
    cx, cy, dt = 0.4, -0.3, 0.5 * h
    nux, nuy = cx * dt / h, cy * dt / h
    u0 = np.exp(1j * (kx * x + ky * y))
    sx, sy = math.sin(kx * h), math.sin(ky * h)
    gx, gy = 1 - math.cos(kx * h), 1 - math.cos(ky * h)
    amp = 1 - 1j * (nux * sx + nuy * sy) - (nux ** 2 * gx + nuy ** 2 * gy) - nux * nuy * sx * sy
    want = (amp ** 4 * u0).real
    got = _a(pde.advection(u0.real.astype(np.float32), (cy, cx), dt=dt, steps=4, dx=h, scheme="lax-wendroff"))
    np.testing.assert_allclose(got, want, atol=2e-5)


def test_wave_standing_mode():
    """sin(k x) at rest: the leapfrog solution is cos(n theta) sin(k x), cos(theta) = 1 - 2 s sin^2(k h / 2)."""
    n, k, c, steps = 40, 1, 1.0, 30
    x = np.arange(n + 1) * (math.pi / n)
    h = x[1] - x[0]
    dt = 0.5 * h
    s = (c * dt / h) ** 2
    u0 = np.sin(k * x).astype(np.float32)
    got = _a(pde.wave(u0, speed=c, dt=dt, steps=steps, dx=h, bc="dirichlet"))
    theta = math.acos(1 - 2 * s * math.sin(k * h / 2) ** 2)
    np.testing.assert_allclose(got, math.cos(steps * theta) * np.sin(k * x), atol=1e-4)


# ---------------------------------------------------------------- shallow water


@pytest.mark.parametrize("bc", ["periodic", "wall", "extrap"])
def test_lake_at_rest_stays_at_rest(bc):
    h = np.full((6, 9), 2.0, dtype=np.float32)
    z = np.zeros_like(h)
    rh, rhu, rhv, t = pde.shallow_water(h, z, z, steps=4, bc=bc)
    np.testing.assert_array_equal(_a(rh), h)
    np.testing.assert_array_equal(_a(rhu), z)
    np.testing.assert_array_equal(_a(rhv), z)
    assert t > 0.0


def test_shallow_water_conserves_mass_and_reports_time():
    rng = np.random.default_rng(3)
    h = (1.0 + 0.1 * rng.random((10, 12))).astype(np.float32)
    hu = (0.05 * rng.standard_normal((10, 12))).astype(np.float32)
    hv = (0.05 * rng.standard_normal((10, 12))).astype(np.float32)
    rh, _, _, t = pde.shallow_water(h, hu, hv, steps=5, dt=0.02)
    assert abs(float(np.asarray(rh, dtype=np.float64).sum()) - float(h.astype(np.float64).sum())) < 1e-3
    assert abs(t - 0.1) < 1e-6


# ---------------------------------------------------------------- spectral


def test_spectral_poisson_and_heat():
    x = _grid(32)
    u = _a(pde.spectral_poisson((-np.sin(x) - 4 * np.cos(2 * x)).astype(np.float32)))
    np.testing.assert_allclose(u, np.sin(x) + np.cos(2 * x), atol=1e-5)
    y, xx = np.meshgrid(_grid(8, 2.0), _grid(12, 3.0), indexing="ij")
    f = np.sin(2 * math.pi * xx / 3.0) * np.cos(2 * math.pi * y / 2.0)
    k2 = (2 * math.pi / 3.0) ** 2 + (2 * math.pi / 2.0) ** 2
    u2 = _a(pde.spectral_poisson(f.astype(np.float32), length=(2.0, 3.0)))
    np.testing.assert_allclose(u2, -f / k2, atol=1e-5)
    h = _a(pde.spectral_heat(np.sin(3 * x).astype(np.float32), diffusivity=0.2, t=0.5))
    np.testing.assert_allclose(h, math.exp(-0.2 * 9 * 0.5) * np.sin(3 * x), atol=1e-5)


def test_spectral_burgers_against_cole_hopf():
    """u = 2 nu eps e^{-nu t} sin x / (1 + eps e^{-nu t} cos x) solves u_t + u u_x = nu u_xx (Cole-Hopf)."""
    nu, eps, n, dt, steps = 0.5, 0.3, 64, 1e-3, 200

    def exact(t):
        x = _grid(n)
        e = eps * math.exp(-nu * t)
        return 2 * nu * e * np.sin(x) / (1 + e * np.cos(x))

    got = _a(pde.spectral_burgers(exact(0.0).astype(np.float32), viscosity=nu, dt=dt, steps=steps))
    np.testing.assert_allclose(got, exact(dt * steps), atol=2e-3)


# ---------------------------------------------------------------- device and refusals


def test_device_cpu_returns_the_same_words():
    u0 = np.random.default_rng(4).standard_normal((9, 8)).astype(np.float32)
    a = _a(pde.heat(u0, diffusivity=0.1, dt=1.0, steps=2, method="cg", iterations=3))
    b = _a(pde.heat(u0, diffusivity=0.1, dt=1.0, steps=2, method="cg", iterations=3, device="cpu"))
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


def test_other_dtypes_are_converted_once():
    u0 = np.random.default_rng(5).standard_normal(16)
    a = _a(pde.heat(u0, diffusivity=0.1, dt=1.0, steps=2))
    b = _a(pde.heat(u0.astype(np.float32), diffusivity=0.1, dt=1.0, steps=2))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("call,error", [
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=0.1, steps=1, bc="robin"), ValueError),
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=0.1, steps=1, method="rk4"), ValueError),
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=0.0, steps=1), ValueError),
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=float("nan"), steps=1), ValueError),
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=0.1, steps=-1), ValueError),
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=0.1, steps=True), TypeError),
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=0.1, steps=1, dx=(1.0, 2.0)), ValueError),
    (lambda: pde.heat(np.zeros((2, 8), np.float32), diffusivity=1.0, dt=0.1, steps=1), ValueError),
    (lambda: pde.heat(np.zeros((3, 3, 3, 3), np.float32), diffusivity=1.0, dt=0.1, steps=1), ValueError),
    (lambda: pde.heat(np.zeros(8, np.complex64), diffusivity=1.0, dt=0.1, steps=1), TypeError),
    (lambda: pde.heat(np.zeros(8, np.float32), diffusivity=1.0, dt=0.1, steps=1, method="cg", iterations=0),
     ValueError),
    (lambda: pde.advection(np.zeros(8, np.float32), 1.0, dt=0.1, steps=1, scheme="weno"), ValueError),
    (lambda: pde.wave(np.zeros(8, np.float32), speed=1.0, dt=0.1, steps=1, v0=np.zeros(9, np.float32)),
     ValueError),
    (lambda: pde.shallow_water(np.ones((4, 4), np.float32), np.zeros((4, 5), np.float32),
                               np.zeros((4, 4), np.float32), steps=1), ValueError),
    (lambda: pde.shallow_water(np.ones(8, np.float32), np.zeros(8, np.float32), np.zeros(8, np.float32), steps=1),
     ValueError),
    (lambda: pde.shallow_water(np.ones((4, 4), np.float32), np.zeros((4, 4), np.float32),
                               np.zeros((4, 4), np.float32), steps=1, bc="dirichlet"), ValueError),
    (lambda: pde.spectral_burgers(np.zeros((4, 4), np.float32), viscosity=0.1, dt=0.1, steps=1), ValueError),
    (lambda: pde.spectral_poisson(np.zeros(8, np.float32), length=0.0), ValueError),
])
def test_refusals(call, error):
    with pytest.raises(error):
        call()
