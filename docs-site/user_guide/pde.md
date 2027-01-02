# Partial differential equations

The `mojolearn.pde` module advances a field in time on a regular grid. The finite-difference solvers work
in one, two or three dimensions with periodic, Dirichlet or Neumann boundaries; the spectral solvers work
on a periodic box. An equation that is not in the table is stated as a program and solved by `integrate.solve_ivp` (below).

| Equation | Function |
|---|---|
| Heat: `u_t = diffusivity * laplacian(u)` | `pde.heat` (explicit, or implicit by Jacobi or conjugate-gradient iterations), `pde.spectral_heat` (exact in time) |
| Advection: `u_t + velocity . grad(u) = 0` | `pde.advection` (upwind or Lax-Wendroff) |
| Wave: `u_tt = speed**2 * laplacian(u)` | `pde.wave` (leapfrog) |
| Shallow water, two dimensions | `pde.shallow_water` (finite volumes, fixed or adaptive time step) |
| Poisson: `laplacian(u) = f` | `pde.spectral_poisson` |
| Viscous Burgers, one dimension | `pde.spectral_burgers` (pseudo-spectral, dealiased) |
| Incompressible Navier-Stokes, two and three dimensions | `pde.navier_stokes_2d`, `pde.navier_stokes_3d` (pseudo-spectral, dealiased, a batch of flows a call) |
| Incompressible Navier-Stokes between walls or in a channel | `pde.navier_stokes_walls` (Chorin's projection on a staggered grid) |
| Compressible Euler; shallow water over a bed and on a turning earth | `pde.finite_volume` (Rusanov, HLL or HLLC fluxes; minmod, van Leer, superbee or WENO reconstruction) |
| A slightly compressible fluid by the lattice Boltzmann method | `pde.lattice_boltzmann` (D2Q9 BGK, walls by bounce-back, a force) |
| Reaction, diffusion and advection of several species | `pde.reaction_diffusion` (the reaction a saved program) |
| Darcy's flow through a medium of varying permeability | `pde.darcy` (finite volumes, preconditioned conjugate gradients, a batch of media a call) |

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

## An incompressible flow

`pde.navier_stokes_2d` follows the vorticity of a flow on a periodic box. A Taylor-Green vortex only decays, its energy by
`exp(-4 * viscosity * t)`:

```python
x = np.arange(16) * 2 * np.pi / 16
w0 = 2 * np.cos(x) * np.cos(x)[:, None]
flow = pde.navier_stokes_2d(w0, viscosity=0.5, dt=0.05, steps=10)
print(round(float(flow.energy), 4))   # 0.092: a fourth of exp(-1)
```

The answers are the vorticity, the velocity, the energy and the enstrophy. Axes before the last two are a batch: many flows, each with its
own viscosity if you give one for each, are stepped together. `forcing=` is a field that drives the flow at every time, and
`forcing_program=` a saved program of the time, a point's place and `args`. `pde.navier_stokes_3d` is the same solver for a velocity
of three parts.

`closure=` takes what a coarse grid leaves out: a saved program of the time, the velocity's gradient at a point (`du/dx, du/dy, dv/dx, dv/dy`)
and `args`, which answers a stress whose divergence is added. It can be a formula or a neural network, made by
`integrate.universal_equation(n_states=4, ...)` and `integrate.universal_program`, whose weights are `args` and are learned through the solver in a
recording Session.

`pde.reaction_diffusion` follows several species, `(species, ny, nx)`, that diffuse, react by a saved program of their values at a point and
are carried by a `velocity`. A reaction network is such a program: `reaction=optimize.UserObjective(kinetics.ReactionNetwork(...).to_program())`, its
rates in `args`. In all three the diffusion sets no bound on `dt`: `method="ETDRK4"` takes it exactly, `"ARK324L2SA"`
implicitly.

## An equation of your own

`pde.method_of_lines` takes any equation `u_t = program(t, terms)` and makes the system of ordinary differential equations of its values
at the nodes, which [`integrate.solve_ivp`](optimize.md) solves. The program is saved from `mojolearn.ops`; it takes the time and the terms
you name: `u`, the derivatives `u_x`, `u_xx`, `u_xy`, `laplacian`, and the nodes' places `x`, `y`, `z`. Here `u_t = u_xx / 2` between the
values 3 and 5:

```python
from mojolearn import integrate, ops, optimize

with ops.Session(record=False) as s:
    t, u_xx = s.full([1], 0.0), s.full([3], 0.0)
    s.capture(inputs=[t, u_xx], outputs=[s.mul(u_xx, s.full([1], 0.5))]).save("rate.prog")

equation = dict(program=optimize.UserObjective("rate.prog"), terms=["u_xx"], bounds=[0.0, 1.0], boundary=["dirichlet"])
pde.method_of_lines([0.25, 0.5, 0.75], boundary_values=[3.0, 5.0], path="lines.prog", **equation)
places = pde.method_of_lines_sparsity([0.25, 0.5, 0.75], **equation)
print(places.nnz)   # 7: a tridiagonal matrix

lines = optimize.UserObjective("lines.prog")
end = integrate.solve_ivp(lines, (0.0, 10.0), [0.0, 0.0, 0.0], method="BDF", t_eval=[10.0], jac_sparsity=places)
print(end.y[:, 0])   # close to [3.5 4. 4.5], the line between the two values
```

- `boundary=` is `'periodic'`, `'dirichlet'`, `'neumann'`, `'robin'` or `'open'`, one for all ends, one for each axis or one for each
  end. `boundary_program=` gives values that move with the time.
- `order=` is the accuracy of the derivatives, 2, 4, 6 or 8. The nodes need not be equally spaced.
- `flux=` adds `-div f(u)` in conservation form, by `scheme='upwind'`, `'upwind3'`, `'weno5'` or `'central'`; `u_x-` and `u_x+` are the
  derivatives from one side by the same schemes.
- `n_components=` is the number of unknowns at a node.

Inputs of the program behind its terms take the numbers of `solve_ivp`'s `args`, and a recorded solve carries gradients to them and to
the start.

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
`pde.navier_stokes_2d_vjp`, `pde.navier_stokes_3d_vjp` and `pde.reaction_diffusion_vjp` do so for the flows, so a viscosity or a reaction's
numbers can be found from what was observed.
