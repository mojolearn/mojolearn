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
