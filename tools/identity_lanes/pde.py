# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE PDE LANES (mojolearn.pde, lane nf-pde, 2026-12-01). Loaded after functions.py (id order), whose
# `_functions_*` helpers they call at run time. Each lane calls the public functions through `ml` with no device=
# (the harness's device-bound view passes it) and hands its digests to `_functions_resident` with the "scalar"
# form: the solvers take host buffers only, so the host-input call is the whole answer on both sides.
#
# LIGHT, DEDICATED FIXTURES (AGENTS.md "Verification has light fixtures"): grids of at most a few hundred points
# and a few steps, each code path reached once: every rank (1, 2, 3), every boundary code, every scheme, the
# reduction tree at one level (<= 256 words) and at two (a 17 x 20 grid, 340 words), the shallow-water fixed and
# adaptive steps and its three boundaries, the spectral solvers on a radix length, a Bluestein length (7) and a
# 3-D box. Values are bounded fixture columns (tanh) plus a hashed stream, so no fixture makes them constant.


def _pde_grid(X, shape, seed):
    """A float32 field of `shape` from the fixture (`_functions_mat` rows, reshaped)."""
    n = int(np.prod(shape))
    cols = 8
    rows = (n + cols - 1) // cols
    m = _functions_mat(X, rows, cols, seed).reshape(-1)[:n]
    return np.ascontiguousarray(m.reshape(shape))


@lane("fn-pde-heat")
def _(ml, X, yc, yr, Xh=None):
    """heat: explicit on a periodic line and a Dirichlet 2-D grid; Jacobi on a Neumann 2-D grid and a Dirichlet
    line (its boundary branch; lane cov-nf-d); conjugate gradients on a Dirichlet line, a Neumann 3-D box and a
    periodic 17 x 20 grid (340 words: the two-level reduction tree). Every call runs on both columns from the one
    body of pde/pde_body.mojo (host pde/host, device pde/device)."""
    line = _pde_grid(X, (12,), "fn-pde:line")
    plate = _pde_grid(X, (6, 5), "fn-pde:plate")
    slab = _pde_grid(X, (5, 6), "fn-pde:slab")
    rod = _pde_grid(X, (9,), "fn-pde:rod")
    box = _pde_grid(X, (4, 3, 5), "fn-pde:box")
    wide = _pde_grid(X, (17, 20), "fn-pde:wide")
    return _functions_resident(ml, "pde.heat", lambda p: dict(
        explicit_periodic=_functions_d(ml.pde.heat(p(line), diffusivity=0.4, dt=0.5, steps=3)),
        explicit_dirichlet=_functions_d(ml.pde.heat(p(plate), diffusivity=0.1, dt=0.5, steps=2, dx=(1.0, 0.8),
                                                    bc="dirichlet", bc_value=0.25)),
        jacobi_neumann=_functions_d(ml.pde.heat(p(slab), diffusivity=0.5, dt=1.0, steps=2, bc="neumann",
                                                method="jacobi", iterations=3)),
        jacobi_dirichlet=_functions_d(ml.pde.heat(p(rod), diffusivity=0.5, dt=1.0, steps=1, bc="dirichlet",
                                                  bc_value=0.5, method="jacobi", iterations=2)),
        cg_dirichlet=_functions_d(ml.pde.heat(p(rod), diffusivity=1.0, dt=0.5, steps=2, bc="dirichlet",
                                              bc_value=-0.5, method="cg", iterations=3)),
        cg_neumann_3d=_functions_d(ml.pde.heat(p(box), diffusivity=0.3, dt=1.0, steps=1, bc="neumann", method="cg",
                                               iterations=3)),
        cg_two_levels=_functions_d(ml.pde.heat(p(wide), diffusivity=0.2, dt=1.0, steps=1, method="cg",
                                               iterations=2))), form="scalar")


@lane("fn-pde-transport")
def _(ml, X, yc, yr, Xh=None):
    """advection: upwind with a positive velocity on a periodic line and with negative velocities on a Dirichlet
    2-D grid and on a Neumann line; Lax-Wendroff (cross terms) on a periodic 2-D grid and a Neumann 3-D box. wave:
    leapfrog on a Dirichlet line from rest, on a Neumann line and on a periodic 2-D grid with an initial velocity
    (the Neumann parts: lane cov-nf-d, every boundary code of each solver once)."""
    line = _pde_grid(X, (12,), "fn-pde:aline")
    plate = _pde_grid(X, (6, 7), "fn-pde:aplate")
    box = _pde_grid(X, (3, 4, 5), "fn-pde:abox")
    string = _pde_grid(X, (10,), "fn-pde:string")
    drum = _pde_grid(X, (5, 6), "fn-pde:drum")
    drum_v = _pde_grid(X, (5, 6), "fn-pde:drumv")
    return _functions_resident(ml, "pde.advection", lambda p: dict(
        upwind=_functions_d(ml.pde.advection(p(line), 0.7, dt=0.5, steps=3)),
        upwind_negative=_functions_d(ml.pde.advection(p(plate), (-0.4, -0.3), dt=1.0, steps=2, bc="dirichlet",
                                                      bc_value=0.1)),
        upwind_neumann=_functions_d(ml.pde.advection(p(string), -0.6, dt=0.5, steps=2, bc="neumann")),
        lax_wendroff=_functions_d(ml.pde.advection(p(plate), (0.3, -0.5), dt=1.0, steps=3, scheme="lax-wendroff")),
        lax_wendroff_3d=_functions_d(ml.pde.advection(p(box), (0.2, 0.3, -0.25), dt=1.0, steps=2, bc="neumann",
                                                      scheme="lax-wendroff")),
        wave_rest=_functions_d(ml.pde.wave(p(string), speed=1.0, dt=0.5, steps=4, bc="dirichlet")),
        wave_neumann=_functions_d(ml.pde.wave(p(line), speed=0.8, dt=0.5, steps=2, bc="neumann")),
        wave_velocity=_functions_d(ml.pde.wave(p(drum), speed=0.6, dt=0.5, steps=3, v0=p(drum_v)))), form="scalar")


@lane("fn-pde-shallow-water")
def _(ml, X, yc, yr, Xh=None):
    """shallow_water: a fixed step on a periodic 6 x 5 grid; the adaptive step behind a wall on a 7 x 6 grid; the
    adaptive step with extrapolated boundaries on a 17 x 16 grid (272 cells: the two-level maximum tree)."""
    def state(shape, seed):
        h = (1.0 + 0.2 * _pde_grid(X, shape, seed + ":h")).astype(np.float32)
        hu = (0.1 * _pde_grid(X, shape, seed + ":hu")).astype(np.float32)
        hv = (0.1 * _pde_grid(X, shape, seed + ":hv")).astype(np.float32)
        return h, hu, hv

    a = state((6, 5), "fn-pde:swa")
    b = state((7, 6), "fn-pde:swb")
    c = state((17, 16), "fn-pde:swc")
    return _functions_resident(ml, "pde.shallow_water", lambda p: dict(
        fixed_periodic=_functions_d(ml.pde.shallow_water(p(a[0]), p(a[1]), p(a[2]), steps=3, dt=0.05)),
        adaptive_wall=_functions_d(ml.pde.shallow_water(p(b[0]), p(b[1]), p(b[2]), steps=3, dx=0.5, dy=0.7,
                                                        bc="wall")),
        adaptive_extrap=_functions_d(ml.pde.shallow_water(p(c[0]), p(c[1]), p(c[2]), steps=2, cfl=0.3, grav=1.0,
                                                          bc="extrap"))), form="scalar")


@lane("fn-pde-spectral")
def _(ml, X, yc, yr, Xh=None):
    """spectral_poisson on a 12-point line, a Bluestein 7-point line and a (6, 8) box of lengths (2, 3);
    spectral_heat on a (4, 3, 5) box; spectral_burgers on a 16-point line (3 steps) and a 7-point line (one step,
    the Bluestein passes). Part `asym` (lane cov-nf-d, 2026-12-01) runs spectral_poisson and spectral_heat on fields
    built to be NOT symmetric under any axis reflection (the ramps 0, 1, .., n - 1 along a line and x + 2 y on a
    (6, 8) sheet): the arms coverage-pde-fft-conj-cpu / -gpu conjugate every complex output of the FFT pass pde
    calls (x_fft/host/fft_host.mojo `fft_host_pass`, x_fft/device/fft_device.mojo `fft_scatter_kernel`), which for
    a real field and the solvers' even multipliers returns the solution reflected along an axis; on a reflection-
    symmetric field that is the same field, on these ramps it differs, whatever the fixture data."""
    line = _pde_grid(X, (12,), "fn-pde:sline")
    odd = _pde_grid(X, (7,), "fn-pde:sodd")
    sheet = _pde_grid(X, (6, 8), "fn-pde:ssheet")
    box = _pde_grid(X, (4, 3, 5), "fn-pde:sbox")
    flow = _pde_grid(X, (16,), "fn-pde:sflow")
    ramp = np.arange(12, dtype=np.float32)
    ramp2 = np.ascontiguousarray((np.arange(6, dtype=np.float32)[:, None]
                                  + np.float32(2.0) * np.arange(8, dtype=np.float32)[None, :]).astype(np.float32))
    return _functions_resident(ml, "pde.spectral_poisson", lambda p: dict(
        poisson=_functions_d(ml.pde.spectral_poisson(p(line))),
        poisson_bluestein=_functions_d(ml.pde.spectral_poisson(p(odd), length=3.0)),
        poisson_2d=_functions_d(ml.pde.spectral_poisson(p(sheet), length=(2.0, 3.0))),
        heat_3d=_functions_d(ml.pde.spectral_heat(p(box), diffusivity=0.3, t=0.5)),
        burgers=_functions_d(ml.pde.spectral_burgers(p(flow), viscosity=0.1, dt=0.01, steps=3)),
        burgers_bluestein=_functions_d(ml.pde.spectral_burgers(p(odd), viscosity=0.2, dt=0.02, steps=1)),
        asym=_functions_d(ml.pde.spectral_poisson(p(ramp)), ml.pde.spectral_heat(p(ramp), diffusivity=0.3, t=0.5),
                          ml.pde.spectral_poisson(p(ramp2), length=(2.0, 3.0)))),
        form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-pde-heat", "fn-pde-transport", "fn-pde-shallow-water", "fn-pde-spectral")
