# Conserved quantities along a solution (`integrate.invariant_drift`)

`src/sensitivity/drift.mojo`, `drift_cells.mojo`, `rules_drift.mojo` (unit `sensitivity`, table `mojolearn.sensitivity.drift.v1`; lane w1469, 2027-01-02;
written, not compiled, not run). Schema: `src/core/schema/functions/integrate_invariants.json`.

| public name | what it answers |
|---|---|
| `integrate.invariant_drift` | quantities at every saved time, their drift from the first one, that over each quantity's size, the largest drift, and with `tol` a refusal |
| `integrate.invariant_drift_vjp` | the gradient of any one of these answers, `of` names it, in the states, `args` and the weights |
| `integrate.system_conserve`, `system_conserved` | quantities declared on an equation system, and the linear ones its equations keep (docs/families/equations.md) |

**One function, no door a family.** It reads the states a solver answered. No solver holds a switch for it, so a solve that asks nothing does nothing more. What a
family brings is its quantity, in a form it has already. The last column is what each scheme is made to keep. "To rounding" means that what the scheme adds in one place it takes
off in another, by the same number, so that only the rounding of each step is left, and adds up over the steps: some 1e-7 of the quantity's parts a step in float32. "Of an
order" means that the quantity moves with the scheme's error, and less for a smaller step:

| family | the quantity | what the scheme is made to keep, and how well |
|---|---|---|
| `mechanics.solve_hamiltonian` | its `hamiltonian`, a program of (t, q, p, args): the same object, the same `args` | the energy: not exactly, but with equal steps its error stays bounded, of the order of the method in the step (1, 2, 3, or 4, 6, 8); leapfrog keeps q^2 (1 - h^2/4) + p^2 of an oscillator to rounding, so its energy moves by at most h^2/4 of its largest value. An energy that depends on time is not conserved. Linear momenta of a potential of differences: to rounding |
| `kinetics.ReactionNetwork` | `weights=net.structure().conservation_laws` | counts of a jump process (`time_axis=0`): exactly. Rate equations by any solver of `integrate`: to rounding, whatever `rtol` |
| `integrate.EquationSystem` | `model.to_program('conserved')` of `compile(conserved=True)` | the linear quantities found: to rounding, by every Runge-Kutta and multistep method; a declared nonlinear one (an energy): to the solver's tolerance, growing with time |
| `dae.solve_dae` | weights or a program | a linear quantity that the equations keep: to the rounding of the linear systems solved, whatever Newton's tolerance, since each of its iterations keeps it; a constraint: to Newton's tolerance, and one that an index above 1 hides by `index_reduction` |
| `coupling.solve_coupled` | `weights` over the joined state, `time_axis=-1` | what one side gives and the other takes: to rounding where the amount Q passes once, as a state of the one side and a `step` of the other; where a flux is sampled, to the order of the windows: first |
| `pde.navier_stokes_2d`, `_3d` | `grid_axes`, over the states of several calls put one after another; the answers `energy` and `enstrophy` of the calls, one after another, need no quantity at all | the mean velocity (3d, without forcing): to the transforms' rounding; the mean vorticity (2d) is 0. The products are taken of the modes under the two-thirds rule's bound and read there alone, so without viscosity, forcing and closure the equation in space keeps the energy of those modes, and on two axes their enstrophy; they move by the time step's error, of order 4 with `ETDRK4` and 3 with `ARK324L2SA`, and the transforms' rounding. The modes of the start above the bound are left out of every answer: measure from a state that was answered |
| `pde.reaction_diffusion` | `grid_axes`, with weights that the reaction keeps | each species' sum without a reaction, and the sums a reaction keeps: to the transforms' rounding |
| `pde.finite_volume` | `grid_axes`; each field is a density | without forcing, mass, momentum and energy of a gas, mass of shallow water over any bed, and its momentum over a flat one without `coriolis`: to rounding in a periodic box, with every `flux` and `reconstruction`, since a face has one flux, which one cell loses and its neighbour gains, and a limiter changes that flux and not the sum. Between walls the mass and a gas' energy; the walls take momentum. The energy of shallow water is no field of it, and falls at a jump |
| `pde.lattice_boltzmann` | `grid_axes`; the density, and a program rho u | the mass: to rounding, walls or none; the momentum too in a periodic box without forcing |
| `pde.navier_stokes_walls` | `grid_axes`, a program \|u\|^2 / 2 | the divergence: 0 to the rounding of the pressure's solve. Momentum along a periodic axis changes by the walls' friction and the forcing alone. The energy: with an error of first order in the step |

**The numbers.** All sums are float64 words on every column, in blocks of 2^k terms with (2^k)^2 at least their count, the blocks' sums one after another: one order
everywhere. y widens exactly, so the drift is the solution's and not the sum's. THE SIZE of a quantity is the largest, over the times, of the sum of the
magnitudes of what it adds up: |w_i y_i| of weights, the cells of a grid, the value itself of a program at one point. A momentum of two parts that cancel is then
measured by the parts. Times at which a quantity is not finite do not count for its size. `relative` is the drift over that size, 0 where nothing moved, so a quantity that is 0
throughout divides nothing by 0.

**The launches.** One over the points (a cell of a time of a trajectory) for a program; one over the quantities at every time for their sums, and one more
where a sum has more than one block; one or two over blocks of times for the sizes; one for the drifts; one or two for the largest. No loop on the host
over times, trajectories or cells. With `tol` the first quantity beyond it and its time are found on the device too, and three numbers come home.

**The gradient.** Of every answer but the names, one call of the transpose: of a program a reverse sweep for each quantity of each point, of weights the
weights. `max_drift` and `scale` are the number of the first time at which it is the largest and have that one's derivative, where another overtakes it a jump; a magnitude
has the sign's, 0 at 0. For `relative`, `max_drift` and `scale` the values are made again in the call, once. A relative drift of a quantity that is 0 throughout has no derivative
and is refused.

**What is not here.** A program that calls functions of the library is refused: a quantity is written from a Session's operations. A quantity that needs
neighbouring cells (the energy of a vorticity field) is no density; `navier_stokes_2d` answers that one itself.

Tests: `core/schema/verify_lanes.d/drift_w1469.json`, `equations_w1469.json`; fault arms `sensitivity/sabotage/w1469_*.patch`, `equations/sabotage/w1469_*.patch`.
