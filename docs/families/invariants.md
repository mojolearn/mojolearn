# Conserved quantities along a solution (`integrate.invariant_drift`)

`src/sensitivity/drift.mojo`, `drift_cells.mojo`, `rules_drift.mojo` (unit `sensitivity`, table `mojolearn.sensitivity.drift.v1`; lane w1469, 2027-01-02;
written, not compiled, not run). Schema: `src/core/schema/functions/integrate_invariants.json`.

| public name | what it answers |
|---|---|
| `integrate.invariant_drift` | quantities at every saved time, their drift from the first one, that over each quantity's size, the largest drift, and with `tol` a refusal |
| `integrate.invariant_drift_vjp` | its gradient in the states, `args` and the weights |
| `integrate.system_conserve`, `system_conserved` | quantities declared on an equation system, and the linear ones its equations keep (docs/families/equations.md) |

**One function, no door a family.** It reads the states a solver answered. No solver holds a switch for it, so a solve that asks nothing does nothing more. What a
family brings is its quantity, in a form it has already:

| family | the quantity | what is kept, and how well |
|---|---|---|
| `mechanics.solve_hamiltonian` | its `hamiltonian`, a program of (t, q, p, args): the same object, the same `args` | the energy: not exactly, but its error stays bounded, of the order of the method in the step (1, 2, 3, or 4, 6, 8); leapfrog keeps q^2 (1 - h^2/4) + p^2 of an oscillator exactly, so its energy moves by at most h^2/4 of itself. An energy that depends on time is not conserved. Linear momenta of a potential of differences: to rounding |
| `kinetics.ReactionNetwork` | `weights=net.structure().conservation_laws` | counts of a jump process (`time_axis=0`): exactly. Rate equations by any solver of `integrate`: to rounding, whatever `rtol` |
| `integrate.EquationSystem` | `model.to_program('conserved')` of `compile(conserved=True)` | the linear quantities found: to rounding, by every Runge-Kutta and multistep method; a declared nonlinear one (an energy): to the solver's tolerance, growing with time |
| `dae.solve_dae` | weights or a program | linear quantities to rounding where Newton's iteration ends; what a constraint hides, by `index_reduction` |
| `coupling.solve_coupled` | `weights` over the joined state, `time_axis=-1` | what one side gives and the other takes: exactly (to rounding) where the amount Q passes once, as a state of the one side and a `step` of the other; where a flux is sampled, to the order of the windows: first |
| `pde.navier_stokes_2d`, `_3d` | `grid_axes`; the answers `energy` and `enstrophy`, one number a time, need no quantity at all | the mean velocity (3d) and the mean vorticity (2d): to the transforms' rounding. Without viscosity and forcing the equation in space keeps the energy, and on two axes the enstrophy, exactly, so they move by the time step's error alone, order 4 with `ETDRK4` and 3 with `ARK324L2SA` |
| `pde.reaction_diffusion` | `grid_axes`, with weights that the reaction keeps | each species' sum without a reaction, and the sums a reaction keeps: to the transforms' rounding |
| `pde.finite_volume` | `grid_axes`; each field is a density | mass, momentum and energy of a gas, mass and momentum of shallow water over a flat bed: to rounding in a periodic box, since what a cell loses its neighbour gains. Between walls the mass and a gas' energy. The energy of shallow water is no field of it, and falls at a jump |
| `pde.lattice_boltzmann` | `grid_axes`; the density, and a program rho u | the mass: to rounding; the momentum too in a periodic box without forcing |
| `pde.navier_stokes_walls` | `grid_axes`, a program \|u\|^2 / 2 | the divergence is 0 to rounding and momentum along a periodic axis changes by the walls' friction alone; the energy is not kept exactly: the steps are of first order |

**The numbers.** All sums are float64 words on every column, in blocks of 2^k terms with (2^k)^2 at least their count, the blocks' sums one after another: one order
everywhere. y widens exactly, so the drift is the solution's and not the sum's. THE SIZE of a quantity is the largest, over the times, of the sum of the
magnitudes of what it adds up: |w_i y_i| of weights, the cells of a grid, the value itself of a program at one point. A momentum of two parts that cancel is then
measured by the parts. `relative` is the drift over that size, 0 where nothing moved.

**The launches.** One over the points (a cell of a time of a trajectory) for a program; one over the quantities at every time for their sums, and one more
where a sum has more than one block; one or two over blocks of times for the sizes; one for the drifts; one or two for the largest. No loop on the host
over times, trajectories or cells. With `tol` the first quantity beyond it and its time are found on the device too, and three numbers come home.

**The gradient.** Through `values` and `drift`, one call of the transpose: of a program a reverse sweep for each quantity of each point, of weights the
weights. `relative`, `max_drift` and `scale` hold a largest number over the times and are refused in words.

**What is not here.** A program that calls functions of the library is refused: a quantity is written from a Session's operations. A quantity that needs
neighbouring cells (the energy of a vorticity field) is no density; `navier_stokes_2d` answers that one itself.

Tests: `core/schema/verify_lanes.d/drift_w1469.json`, `equations_w1469.json`; fault arms `sensitivity/sabotage/w1469_*.patch`, `equations/sabotage/w1469_*.patch`.
