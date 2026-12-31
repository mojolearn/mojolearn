# Partial differential equations

The `mojolearn.pde` module advances a field in time on a regular grid. The finite-difference solvers work
in one, two or three dimensions with periodic, Dirichlet or Neumann boundaries; the spectral solvers work
on a periodic box.

| Equation | Function |
|---|---|
| Heat: `u_t = diffusivity * laplacian(u)` | `pde.heat` (explicit, or implicit by Jacobi or conjugate-gradient iterations), `pde.spectral_heat` (exact in time) |
| Advection: `u_t + velocity . grad(u) = 0` | `pde.advection` (upwind or Lax-Wendroff) |
| Wave: `u_tt = speed**2 * laplacian(u)` | `pde.wave` (leapfrog) |
| Shallow water, two dimensions | `pde.shallow_water` (finite volumes, fixed or adaptive time step) |
| Poisson: `laplacian(u) = f` | `pde.spectral_poisson` |
| Viscous Burgers, one dimension | `pde.spectral_burgers` (pseudo-spectral, dealiased) |

## One step of the heat equation

```python
import numpy as np
from mojolearn import pde

u0 = np.array([0.0, 1.0, 0.0])      # a spike on a periodic line of three cells
u = pde.heat(u0, diffusivity=1.0, dt=0.1, steps=1)
print(u)   # [0.1 0.8 0.1]
```

With `dx=1` the explicit step moves `diffusivity * dt / dx**2 = 0.1` of the spike to each neighbour. The
field is returned as float32, in the shape of `u0`.

`dx=` is the grid spacing, one number or one per axis. `bc="dirichlet"` holds the boundary at
`bc_value=`; `bc="neumann"` is the third choice. The explicit method is stable only for small time
steps; `method="cg"` or `method="jacobi"` takes an implicit step of any size with `iterations=`
iterations of the linear solver.

## A coefficient that differs from place to place

`pde.heat`, `pde.advection` and `pde.wave` take `coefficient=`, a field of the shape of `u0` that multiplies the diffusivity, the
velocity or the speed at each point. For heat a face between two points takes the mean of theirs, so nothing is lost:

```python
u = pde.heat([0.0, 4.0, 0.0], diffusivity=1.0, dt=0.25, steps=1, coefficient=[1.0, 2.0, 3.0])
print(u)   # [1.5 0.  2.5]
```

`pde.advection` takes a field with `scheme="upwind"`, the default.

## Gradients

In a recording session the solvers carry gradients to the field at the start and to the physical numbers: `diffusivity`,
`velocity`, `speed`, `coefficient`, `bc_value`, the viscosity of `pde.spectral_burgers` and `grav` of `pde.shallow_water`. They
are the exact gradients of the steps taken, so a conductivity can be learned from measured fields:

```python
from mojolearn import ops

s = ops.Session(record=True)
start = s.tensor(np.array([0.0, 1.0, 0.0], np.float32))
d = s.tensor(np.array([0.25], np.float32), requires_grad=True)
end = s.pde.heat(start, diffusivity=d, dt=1.0, steps=1)
s.backward(s.sum(s.mul(end, s.tensor(np.array([1.0, 0.0, 0.0], np.float32)))))
print(s.grad(d))   # [1.]: the first value is d (u1 - u0) + d (u2 - u0)
```

`pde.heat_backward`, `pde.advection_backward` and `pde.wave_backward` answer these gradients without a session, given the
gradient in the last field: in the field at the start, in the rate at every point and in the boundary value. `checkpoint_every=`
sets how many steps apart the states are kept; those between are computed again, and the answer is the same.
