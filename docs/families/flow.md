# The flows of `mojolearn.pde` (`src/flow/`; lane S15, 2027-01-01; written, not compiled, not run)

| public name | equation | transpose |
|---|---|---|
| `pde.navier_stokes_2d` | `w_t + u . grad w = nu lap w + g`, the vorticity of a plane flow | `pde.navier_stokes_2d_vjp` |
| `pde.navier_stokes_3d` | `u_t + u . grad u = -grad p + nu lap u + f`, `div u = 0` | `pde.navier_stokes_3d_vjp` |
| `pde.reaction_diffusion` | `u_s' = D_s lap u_s - c . grad u_s + R_s(t, u, args)` | `pde.reaction_diffusion_vjp` |

Periodic boxes, float32, a batch a call. The unit is `flow`, the table `mojolearn.flow.functions.v1`.

## One integrator

In Fourier space the diffusion is a number a mode, `z = -rate |k|^2 dt`, and a step of either method is four evaluations of the rest of the equation,
N, added with weights that are functions of z. `src/flow/mode_table.mojo` makes the 14 weights of every mode once; `src/flow/mode_steps.mojo`
steps with them and knows neither the method nor the equation. An equation is a `FlowRight`: N and its transpose.

- `ETDRK4` (Cox and Matthews): phi_1 .. phi_3 by the series of phi_4 for |z| < 1 and by division from there on. `integrate.solve_ivp`'s method of that
  name sums a contour, which serves a matrix too.
- `ARK324L2SA` (Kennedy and Carpenter): its implicit stages are solved a mode, by the coefficients that `solve_ivp`'s method reads
  (`src/stiff/ark_table.mojo`).

The steps have one length. What bounds it is N: both methods are stable on the imaginary axis to about 2.8 and 1.7 of `dt |u| |k|`.

## The incompressible equations, one body for two axes and for three

The state is the velocity's coefficients; a vorticity is turned into them by one cell, which holds the Poisson solve of the streamfunction. The
products' trace is a gradient, which the projection takes out, so 2 products are transformed on two axes and 5 on three. Two real fields go through
one complex transform. Modes with `3 |m| >= n` are dropped, the strict two-thirds rule: then no product of two kept modes returns as a kept
one, and the equation in space keeps the energy (and on two axes the enstrophy) exactly.

## Gradients

The exact derivative of the steps taken (`mode_steps.mojo` THE TRANSPOSE). Every `checkpoint_every`-th state is kept, by default every k-th with k the
square root of the steps; those between are made again. The gradient in the viscosity reads a second table, the weights' slopes, and is not
carried where it is not asked. In a recording Session every answer of the flows has its gradient, by one call of the transpose.

## Where the data live

An array lent on the device is read there and the answers then stay there. One number a given array comes home, the word that says whether it is finite
(and not negative). A step moves nothing.

## Precision

The transforms are float32: a field errs by some 1e-6 of its 2-norm a pair of them, and a flow of many steps adds these as its equation lets them grow. In a
turbulent flow nearby starts part exponentially, and so do their gradients.

## Tests

`src/core/schema/verify_lanes.d/pde_flow_s15.json`, closed forms worked by hand; fifteen faults in `src/flow/sabotage/`.
