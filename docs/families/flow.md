# The flows of `mojolearn.pde` (`src/flow/`; lane S15, 2027-01-01; written, not compiled, not run)

| public name | equation | transpose |
|---|---|---|
| `pde.navier_stokes_2d` | `w_t + u . grad w = nu lap w + g`, the vorticity of a plane flow | `pde.navier_stokes_2d_vjp` |
| `pde.navier_stokes_3d` | `u_t + u . grad u = -grad p + nu lap u + f`, `div u = 0` | `pde.navier_stokes_3d_vjp` |
| `pde.reaction_diffusion` | `u_s' = D_s lap u_s - c . grad u_s + R_s(t, u, args)` | `pde.reaction_diffusion_vjp` |
| `pde.navier_stokes_walls` | `navier_stokes_2d`'s and `_3d`'s equations in a box or a channel | `pde.navier_stokes_walls_vjp` |
| `pde.finite_volume` | `U_t + div F(U) = S`, a gas or the shallow water | `pde.finite_volume_vjp` |
| `pde.lattice_boltzmann` | `g_q = f_q - w (f_q - E_q) + S_q`, D2Q9 BGK with Guo's force (`src/flow/lattice.mojo`) | `pde.lattice_boltzmann_vjp` |
| `pde.darcy` | `-div(k grad p) = s` | `pde.darcy_vjp` |

float32, or float64 with `dtype='float64'` ("Precision" below), a batch a call. The unit is `flow`, the table `mojolearn.flow.functions.v2`.

## Darcy's flow and the box solver

`src/flow/box_poisson.mojo` solves Poisson's equation on a box of cells outright, with periodic, open (the value 0) or closed (no flow) sides an axis: the
library's Fourier passes between four cells that make them cosine and sine transforms. `src/flow/darcy.mojo` is conjugate gradients on finite volumes
with harmonic means, preconditioned by it, so the iterations grow with the square root of the permeability's greatest over its least and not with the
grid: some 7 sqrt(greatest / least) for `tol = 1e-6`, 14 at a ratio of 4. Its gradient is one more solve. A solve that ends above `tol` warns. `multigrid_solve` is
not used inside: it takes one matrix and makes its hierarchy on the host, where a batch of media has a matrix each.

## Walls

`src/flow/walls.mojo` is Chorin's projection on Harlow and Welch's staggered grid, two axes or three, in a box, a channel or a periodic box. Its central
differences are written once an edge, so their transpose is a sum over the same edges; the pressure is the box solver's, exact for the matrix div grad
of these differences.

## Conservation laws

`pde.finite_volume` is the compressible Euler equations (one to three axes) and the shallow water (one or two) by one engine, `src/flow/volumes.mojo`, over the
formulas of `src/flow/fluxes.mojo`: the limiters and WENO at the faces, the Rusanov, HLL and HLLC fluxes. The formulas are written over
`src/flow/dual.mojo`'s numbers, which carry derivatives where the transpose asks for them, so a flux and its derivative are one text. Still water over any
bed stays still, to the bit where float32 holds the depths and the bed. `gamma`, `gravity` and `coriolis` are arrays of one number or one a member, with gradients.
`pde.shallow_water`, a flat bed with the cells' own values and a step by the CFL number, keeps its own kernel; a verify test holds the two to the same step.
WENO's numbers are `src/mol/weno5_numbers.mojo`, which `pde.method_of_lines` reads too.

What each scheme here keeps exactly and what to its order, and how `integrate.invariant_drift` sums a field over its cells to see it, is the table of
docs/families/invariants.md.

## One integrator for the periodic flows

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

A `closure` is a saved program of the velocity's gradient at a point that answers a stress; it is taken off the products where they stand, so its divergence
costs no transform of its own. `integrate.universal_equation` with as many states as the gradient has numbers makes a network of that form.

## Gradients

The exact derivative of the steps taken (`mode_steps.mojo` THE TRANSPOSE), walked back by `march.mojo`. Every `checkpoint_every`-th state is kept, by default every k-th with k the
square root of the steps; those between are made again. The gradient in the viscosity reads a second table, the weights' slopes, and is not
carried where it is not asked. In a recording Session every answer of the flows has its gradient, by one call of the transpose. Each transpose is that of its own
discretization (discretize, then differentiate). The physical numbers all have gradients: viscosities, diffusivities, `gamma`, `gravity`, `coriolis`, the walls' velocities.
`dt` has none: it is the scheme's number and not the flow's, and how an answer moves with it is the scheme's error. The box's `length` has none of its own: an equation
on another box is the same one with its velocities and viscosities scaled, whose gradients say it.

## Where the data live

An array lent on the device is read there and the answers then stay there. One number a given array comes home, the word that says whether it is finite
(and not negative); of `finite_volume` two or three more, whether the density, the pressure or the depth and the system's number are in their range, and of `density0` one. A
step moves nothing. `darcy` brings home one number a member every fourth iteration, which says who still moves, and two at the end.

## Precision

In float32, the default, a field errs by some 1e-6 of its 2-norm a pair of transforms, and a flow of many steps adds these as its equation lets them grow. In a
turbulent flow nearby starts part exponentially, and so do their gradients. `dtype='float64'` takes every step, sum and answer in float64, with the same bits on
every device, of every function here and of its transpose, and the numbers of a program as they were written; in a recording session the gradients of such a call
are float64 where an array it is given is a float64 tensor. It is one body over the word (`src/pkpd/width_steps.mojo`), chosen once a call in
`src/flow/flow_entry.mojo`. Arrays of float32, float64 and whole numbers are taken; one that is not of the call's word is
converted once, where it lies (`src/core/given_words.mojo`), and in a resident scope once for all its calls.

## Tests

`src/core/schema/verify_lanes.d/pde_*_s15.json` and, in float64, `flow_float64_w1471.json`, closed forms worked by hand, and rows of `src/core/schema/property_tests.tsv` (the order from two
sizes, the adjoint identity, Taylor remainders); the faults they must catch are in `src/flow/sabotage/`.
