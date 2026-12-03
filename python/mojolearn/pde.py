# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Partial differential equation solvers on regular grids.

Finite differences on 1-D, 2-D and 3-D grids: `heat` (the diffusion equation, explicit, or implicit by a fixed
number of Jacobi or conjugate-gradient iterations per step), `advection` (first-order upwind or Lax-Wendroff) and
`wave` (leapfrog), each with periodic, Dirichlet or Neumann boundaries. A finite-volume solver of the 2-D
shallow-water equations, `shallow_water`, with Rusanov's flux and Clawpack's boundary names. Spectral solvers on the
periodic box through the discrete Fourier transform: `spectral_poisson`, `spectral_heat` (exact in time) and
`spectral_burgers` (pseudo-spectral, dealiased by the two-thirds rule).

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Fields are float32 arrays of the grid's shape (another real dtype is converted once). Every stencil sum is computed
in one stated order with no fused multiply-add, and every reduction (the conjugate-gradient inner products, the
shallow-water speed maximum) in one fixed tree, so a solve returns the same words on every device; results agree
with a float64 reference to float32 rounding of the scheme, not bit for bit.

Every function takes ``device=None | "gpu" | "cpu"``: None runs on this installation's device, "cpu" on the CPU,
"gpu" requires a GPU installation.

Examples
--------
>>> import numpy as np
>>> from mojolearn import pde
>>> x = np.linspace(0, 2 * np.pi, 64, endpoint=False, dtype=np.float32)
>>> u = np.asarray(pde.heat(np.sin(x), diffusivity=1.0, dt=0.001, steps=100, dx=x[1] - x[0]))
"""
from . import _backend as _pde_backend
from . import _native_family_bridge as _pde_bridge

__all__ = ["heat", "advection", "wave", "shallow_water", "spectral_poisson", "spectral_heat", "spectral_burgers"]

# The PDE bindings (the GPU image and its CPU identical image), connected once, at this module's import, never on a
# call. Every public function below is ONE native call of the door, `x_pde_call(op, args, context)`
# (bindings/pde_door.mojo): it reads the arguments, admits the fields and the device, and runs the solver.
_pde_bridge.connect_bindings("_mojolearn_x_pde")
_CONTEXT = _pde_bridge.shared_context()
# The spectral solvers' default period, 2 pi as a literal (the same double as 2 * math.pi; no Python math import).
_TWO_PI = 6.283185307179586


def _connect():
    # glue: the door of the selected tier's image, read once at import from the connection record
    record = _CONTEXT["family_binding_connections"]["_mojolearn_x_pde"][_pde_backend.default_mode()]
    if len(record) == 1:
        reason = record[0]

        def unavailable(*args):
            raise ImportError("mojolearn.pde needs the compiled _mojolearn_x_pde binding: " + reason)
        return unavailable
    return record[0].x_pde_call


_DOOR = _connect()

# The operation codes of the door (pde/pde_plan.mojo PDE_OP_*).
_HEAT = 1
_ADVECTION = 2
_WAVE = 3
_SHALLOW_WATER = 4
_SPECTRAL_POISSON = 5
_SPECTRAL_HEAT = 6
_SPECTRAL_BURGERS = 7


def heat(u0, *, diffusivity, dt, steps, dx=1.0, bc="periodic", bc_value=0.0, method="explicit", iterations=20,
         device=None):
    """Solve the heat (diffusion) equation ``u_t = diffusivity * laplacian(u)`` by finite differences.

    The Laplacian is the second-order central difference along every axis. ``method="explicit"`` takes
    forward-Euler steps (stable when ``diffusivity * dt * sum(1 / dx**2) <= 1/2``); ``"jacobi"`` and ``"cg"`` take
    backward-Euler steps (stable for any `dt`), solving each step's linear system by `iterations` Jacobi sweeps or
    conjugate-gradient iterations, a fixed count with no stopping test.

    Parameters
    ----------
    u0 : array of 1, 2 or 3 axes
        The initial field, at least 3 points on every axis.
    diffusivity : float
        The diffusion coefficient (py-pde's name), >= 0.
    dt : float
        The time step, > 0.
    steps : int
        The number of steps; the result is the field at ``steps * dt``.
    dx : float or sequence of float, default 1.0
        The grid spacing, one for every axis or one per axis.
    bc : {"periodic", "dirichlet", "neumann"}, default "periodic"
        The boundary condition on every face: periodic; the boundary points held at `bc_value`; or zero normal
        derivative (the mirrored ghost point).
    bc_value : float, default 0.0
        The Dirichlet boundary value.
    method : {"explicit", "jacobi", "cg"}, default "explicit"
        The time stepping and linear solver.
    iterations : int, default 20
        Jacobi sweeps or conjugate-gradient iterations per implicit step.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 field after `steps` steps, of the shape of `u0`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pde
    >>> u0 = np.zeros((32, 32), dtype=np.float32)
    >>> u0[16, 16] = 1.0
    >>> u = np.asarray(pde.heat(u0, diffusivity=0.2, dt=1.0, steps=10, method="cg"))
    """
    return _DOOR(_HEAT, (u0, diffusivity, dt, steps, dx, bc, bc_value, method, iterations, device), _CONTEXT)


def advection(u0, velocity, *, dt, steps, dx=1.0, bc="periodic", bc_value=0.0, scheme="upwind", device=None):
    """Solve the linear advection equation ``u_t + velocity . grad(u) = 0`` by finite differences.

    ``scheme="upwind"`` is the first-order upwind scheme (stable when ``sum(|velocity| * dt / dx) <= 1``);
    ``"lax-wendroff"`` the second-order Lax-Wendroff scheme, with the cross-derivative terms on 2-D and 3-D grids.

    Parameters
    ----------
    u0 : array of 1, 2 or 3 axes
        The initial field, at least 3 points on every axis.
    velocity : float or sequence of float
        The constant velocity, one per axis (a single number is used on every axis).
    dt : float
        The time step, > 0.
    steps : int
        The number of steps.
    dx : float or sequence of float, default 1.0
        The grid spacing.
    bc : {"periodic", "dirichlet", "neumann"}, default "periodic"
        The boundary condition (as for `heat`).
    bc_value : float, default 0.0
        The Dirichlet boundary value.
    scheme : {"upwind", "lax-wendroff"}, default "upwind"
        The difference scheme.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 field after `steps` steps.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pde
    >>> x = np.arange(100, dtype=np.float32)
    >>> u = np.asarray(pde.advection(np.exp(-0.01 * (x - 30) ** 2), 1.0, dt=0.5, steps=40,
    ...                              scheme="lax-wendroff"))
    """
    return _DOOR(_ADVECTION, (u0, velocity, dt, steps, dx, bc, bc_value, scheme, device), _CONTEXT)


def wave(u0, *, speed, dt, steps, dx=1.0, v0=None, bc="periodic", bc_value=0.0, device=None):
    """Solve the wave equation ``u_tt = speed**2 * laplacian(u)`` by the leapfrog scheme.

    The first step uses the initial velocity `v0` (zero when None) with a second-order Taylor step; every later
    step is ``u[n+1] = 2 u[n] - u[n-1] + (speed * dt)**2 * laplacian(u[n])``. Stable when
    ``speed * dt * sqrt(sum(1 / dx**2)) <= 1``.

    Parameters
    ----------
    u0 : array of 1, 2 or 3 axes
        The initial displacement, at least 3 points on every axis.
    speed : float
        The wave speed, >= 0.
    dt : float
        The time step, > 0.
    steps : int
        The number of steps.
    dx : float or sequence of float, default 1.0
        The grid spacing.
    v0 : array, optional
        The initial velocity, of the shape of `u0`.
    bc : {"periodic", "dirichlet", "neumann"}, default "periodic"
        The boundary condition (as for `heat`).
    bc_value : float, default 0.0
        The Dirichlet boundary value.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 displacement after `steps` steps.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pde
    >>> x = np.linspace(0, 1, 101, dtype=np.float32)
    >>> u = np.asarray(pde.wave(np.sin(np.pi * x), speed=1.0, dt=0.005, steps=100, dx=0.01, bc="dirichlet"))
    """
    return _DOOR(_WAVE, (u0, speed, dt, steps, dx, v0, bc, bc_value, device), _CONTEXT)


def shallow_water(h, hu, hv, *, steps, dt=None, cfl=0.45, dx=1.0, dy=1.0, grav=9.81, bc="periodic", device=None):
    """Solve the 2-D shallow-water equations by a finite-volume scheme.

    The state is the depth `h` and the momenta `hu` (along the second axis, x) and `hv` (along the first axis, y)
    on a grid of cells. Every step takes Rusanov's (local Lax-Friedrichs) flux at every face, the wave speed of a
    face being the larger of ``|u| + sqrt(grav * h)`` of its two cells; a dry cell (``h <= 0``) has velocity 0.

    Parameters
    ----------
    h, hu, hv : arrays of shape (ny, nx)
        The initial depth and momenta, at least 2 cells on each axis.
    steps : int
        The number of steps.
    dt : float, optional
        A fixed time step. When None every step takes ``dt = cfl * min(dx, dy) / s``, `s` the largest wave speed
        on the grid.
    cfl : float, default 0.45
        The Courant number of the adaptive step.
    dx, dy : float, default 1.0
        The cell sizes along x (the second axis) and y (the first axis).
    grav : float, default 9.81
        The gravitational acceleration (Clawpack's name).
    bc : {"periodic", "wall", "extrap"}, default "periodic"
        The boundary condition (Clawpack's names): periodic, a reflecting wall, or zero-order extrapolation
        (an outflow boundary).
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    h, hu, hv : mojolearn.Array
        The float32 state after `steps` steps.
    t : float
        The time reached.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pde
    >>> y, x = np.mgrid[0:64, 0:64].astype(np.float32)
    >>> h0 = 1.0 + 0.1 * np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / 20.0)
    >>> h, hu, hv, t = pde.shallow_water(h0, np.zeros_like(h0), np.zeros_like(h0), steps=50, bc="wall")
    """
    return _DOOR(_SHALLOW_WATER, (h, hu, hv, dt, cfl, steps, dx, dy, grav, bc, device), _CONTEXT)


def spectral_poisson(f, *, length=_TWO_PI, device=None):
    """Solve Poisson's equation ``laplacian(u) = f`` on the periodic box by the discrete Fourier transform.

    Each Fourier mode is divided by ``-|k|**2``; the zero mode is set to 0, so the result is the mean-free
    solution (for an `f` of nonzero mean it solves ``laplacian(u) = f - mean(f)``).

    Parameters
    ----------
    f : array of 1, 2 or 3 axes
        The right-hand side on the periodic grid (the points ``i * length / n``).
    length : float or sequence of float, default 2 pi
        The box length, one for every axis or one per axis.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 solution `u`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pde
    >>> x = np.linspace(0, 2 * np.pi, 32, endpoint=False, dtype=np.float32)
    >>> u = np.asarray(pde.spectral_poisson(-np.sin(x)))
    """
    return _DOOR(_SPECTRAL_POISSON, (f, length, device), _CONTEXT)


def spectral_heat(u0, *, diffusivity, t, length=_TWO_PI, device=None):
    """Solve the heat equation on the periodic box exactly in time: each Fourier mode decays by
    ``exp(-diffusivity * |k|**2 * t)``.

    Parameters
    ----------
    u0 : array of 1, 2 or 3 axes
        The initial field on the periodic grid.
    diffusivity : float
        The diffusion coefficient, >= 0.
    t : float
        The time, >= 0.
    length : float or sequence of float, default 2 pi
        The box length.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 field at time `t`.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pde
    >>> x = np.linspace(0, 2 * np.pi, 32, endpoint=False, dtype=np.float32)
    >>> u = np.asarray(pde.spectral_heat(np.sin(x), diffusivity=0.5, t=1.0))
    """
    return _DOOR(_SPECTRAL_HEAT, (u0, diffusivity, t, length, device), _CONTEXT)


def spectral_burgers(u0, *, viscosity, dt, steps, length=_TWO_PI, device=None):
    """Solve the viscous Burgers equation ``u_t + u u_x = viscosity * u_xx`` on the periodic line by the
    pseudo-spectral method.

    The nonlinear term is computed in physical space and dealiased by the two-thirds rule (the modes above
    ``n // 3`` are removed, from the initial field too); each step treats the nonlinear term explicitly and the
    viscous term implicitly (first-order implicit-explicit Euler).

    Parameters
    ----------
    u0 : 1-D array
        The initial field on the periodic grid, at least 2 points.
    viscosity : float
        The viscosity, >= 0.
    dt : float
        The time step, > 0.
    steps : int
        The number of steps.
    length : float, default 2 pi
        The period.
    device : {None, "gpu", "cpu"}, default None
        Where the computation runs.

    Returns
    -------
    mojolearn.Array
        The float32 field after `steps` steps.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn import pde
    >>> x = np.linspace(0, 2 * np.pi, 128, endpoint=False, dtype=np.float32)
    >>> u = np.asarray(pde.spectral_burgers(np.sin(x), viscosity=0.05, dt=0.001, steps=500))
    """
    return _DOOR(_SPECTRAL_BURGERS, (u0, viscosity, dt, steps, length, device), _CONTEXT)
