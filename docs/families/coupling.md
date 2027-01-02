# Coupled problems

`mojolearn.coupling` (`src/coupling`, unit `coupling`, lane S16, 2027-01-01; written, not compiled, not run).

| Function | Answer |
|---|---|
| `solve_coupled(first, second, y0, t, args, ...)` | two saved programs advanced in windows, exchanging at their ends: `y`, `interface`, `iterations`, `converged` |
| `solve_coupled_vjp(...)` | its gradient in `y0`, `args`, `read0` and the stored numbers of the transfers and of the participants' matrices |
| `coupled_program(first, second, n_first, n_second, n_args, ...)` | both rates and the exchange as one saved right-hand side |
| `transfer_matrix(points, cells, to_points, to_cells, ...)` | the csr matrix that carries a field between meshes |
| `transfer_matrix_vjp(points, cells, to_points, grad)` | its gradient in both meshes' points |

A participant is never a solver written here: it is a caller's program, of `mojolearn.ops`, of `pde.method_of_lines`, or a step of its own.

## The coupled problem

Participant `i` has a state `u_i`, reads `r_i` and writes `w_i`, its state where its program answers nothing more. `r_1 = T_1 w_2`,
`r_2 = T_2 w_1`. In a window of length `h` between two times of `t` it takes its substeps, and reads in them, at the part `s` of the window,
`r^k + s (z - r^k)` (`waveform='linear'`) or `z` (`'constant'`), `r^k` the reads at the start and `z` those at the end. One pass makes of a guess
`z` the reads `H(z)` that come out.

| Scheme | The unknown `z` | Solved |
|---|---|---|
| `parallel-explicit` | `(r_1, r_2)` | one pass from `z = r^k` |
| `serial-explicit` | `r_1`; the second reads what the first has just written | one pass |
| `parallel-implicit`, `serial-implicit` | the same | `z = H(z)` |
| `lie`, `strang` | none: one state, `P_2(h) P_1(h)` or `P_1(h/2) P_2(h) P_1(h/2)` | one pass |

### A participant with matrices

Kind `'linearly-implicit'` (lane w1461): `M u' = L u + f(t, u, r, args)`, `f` the program, `L` and `M` given beside it as `first_linear`, `first_mass`,
`second_linear`, `second_mass`, sparse or dense (`src/coupling/implicit.mojo`). A substep is the linearly implicit Euler step

    (M - h L) u+ = M u + h f(t + h, u, r at its end, args),

of first order, backward Euler in everything but what `f` makes of `u`. `M - h L` has the union of both's places (`src/stiff/structure.mojo`) and is factored
by the sparse LU of the linear algebra unit through `src/stiff/iteration_matrix.mojo`: analysed once a call, its numbers made again where
`h` changes, so windows of one length cost one factorization and a pass one solve a substep. The members of a batch have one matrix: it is factored once and solved
for all of them together (`ITER_SOLVE_MANY`). No n x n array is made. A row without an entry in `M` is an equation
without a time, a quasi-static elasticity for one, and `M` may have no entry at all; where neither matrix has one in a row, or `M - h L` is singular, the call is refused; a state may so hold a copy of what it reads, `0 = -c + r`, and the matrices a coupling carries between two fields then
stand in `L` and `M`, sparse, and not in the program (`recipes/coupled_thermoelastic_bar`). What the program writes is made at the state after the step.

Back, with `lam` the gradient in `u+`: `(M - h L)^T mu = lam`, `u` gets `M^T mu + h (df/du)^T mu`, a number of `L` at `(i, j)` gets `h mu_i u+_j` and one of `M`
`mu_i (u_j - u+_j)` (`matrix_gradients=True`; in a recorded call where the data asks it).

A flux given to one side and a value to the other (Dirichlet and Neumann) are two programs, one of which writes its flux.

CONSERVATION. What is written is taken at a window's end, so a flux is a sample, and two participants of different steps do not gain and lose the same.
The amount that has passed is exact instead: the one side has it as a state, `Q' = flux`, and writes it; the other, of kind `step`, keeps the `Q` of its last
step and takes up the difference. Its differences add up to `Q` at the window's end less `Q` at its start whatever the line between, so the sum of both
is kept to rounding for any steps and any scheme that passes `Q` once (`identity.s16.conserved-window`). `integrate.invariant_drift` with
`time_axis=-1` and a weight for each number of the joined state says how well it was (docs/families/invariants.md).

## THE ACCELERATION

With `z_j` what pass `j` was given and `r_j = H(z_j) - z_j`, a window has settled where, for each participant's reads apart,
`|r_j| <= max(atol, rtol |H(z_j)|)`; `rtol` counts as 1e-6 at least, float32's rounding. Until then

- `constant`: `z_(j+1) = z_j + w r_j`, `w` the relaxation;
- `aitken` (Irons and Tuck, Int. J. Numer. Meth. Eng. 1, 1969; Kuettler and Wall, Comput. Mech. 43, 2008): the same with
  `w_j = w_(j-1) (1 - <r_j, r_j - r_(j-1)> / |r_j - r_(j-1)|^2)`;
- `IQN-ILS` (Degroote, Bathe and Vierendeels, Comput. Struct. 87, 2009; Anderson's acceleration): `z_(j+1) = H(z_j) - sum_k c_k dH_k` with the `c`
  that make `|r_j - sum_k c_k dr_k|` least over the last `history` differences. For a linear `H` of `m` unknowns, `m` at most `history`, pass `m + 2` settles.

The first pass of a window is always followed by the relaxed step. Dot products and the small system are float64 words; in them each participant's
reads are measured in units of their size in the pass at hand, the larger of `|r_j|` and `|H(z_j)|`, so that a displacement beside a temperature counts
as much. (The size in the window's first pass will not do: a participant at rest answers 0 there, and its reads would count in their own units ever
after.) The products are therefore kept apart by participant. The normal equations are eliminated from the newest difference back, and one whose part
outside those before it is at most `filter_limit` of its length is left out.

`optimize.root(method='anderson')` solves the same least squares for a problem that one thread holds whole, in that thread's scratch; here the iterate lies
across the device's threads and the products are launches, so the two share this statement and no code.

Every member of a batch has its own iterate, history and verdict. One that has settled is not moved by the passes of the others.

## Gradients

A window backward has `lam_y` and `lam_r`, the gradient in the states and in the reads at its end. At `r* = H(r*; p)` the implicit function theorem gives

    mu = (dH/dr)^T mu + (dy/dr)^T lam_y + lam_r,      gradient in p = (dH/dp)^T mu + (dy/dp)^T lam_y

`p` the state and reads at the start, `args` and the transfers. It is solved by the same iteration with the same acceleration, a pass one transposed
pass of the window. Nothing of the forward iteration is kept but its last reads. An explicit window is the chain rule: one transposed pass.

## One program

`coupled_program` sets both programs in one (`src/mol/record.mojo` writes it), the exchange between them, and answers the joined rate. What one side
writes must not depend on what it reads at that time, on one side at least: a loop in the exchange is an equation, which is refused by name.
It is a function and no scheme of `solve_coupled`, because as a program it goes to every integrator and to the root finders.

`kind='form'` joins two weak forms on one mesh in the same way, for `fem.solve` (docs/families/fem.md): with `(f0_i, f1_i)` the coefficients of form `i`, which
reads the other's value and gradient at the point, the joined program answers the rows of both, and `spaces=[[k1, n_first], [k2, n_second]]` makes the block system

    K = (K_11 K_12; K_21 K_22),     K_ij the slopes of form i in field j,

assembled, factored or iterated on by `fem.solve`; its adjoint is the one transposed solve of `fem.solve_vjp`. `part='diagonal'` puts 0 for what a form reads of
the other: `diag(K_11, K_22)` for forms linear in it, the `preconditioner_program` of an iteration. A form has no time and no windows, and the joined program goes to every
function of `fem` that takes one; so this too is `coupled_program`'s and no scheme of `solve_coupled`. Two materials that meet inside a mesh are one field, whose
form reads the cell's material in `fields`: the value and the flux are then continuous by the space and by the form.

## Between meshes

`linear`: row `i` holds the hat functions of the source cell that target point `i` lies in, its barycentric coordinates in float64. Of several cells the
one the point is most inside of counts, the first of equals. Outside every cell the point takes the field at the mesh's closest point, which lies in one
of a cell's faces, edges or vertices: the foot of the perpendicular where that lies in the part, and of those the nearest. (Barycentric coordinates do
not say which cell is near: they count in cells' sizes, so beside a graded mesh the large cell behind the small ones would win.) `outside='error'`
refuses a point whose distance is more than `2^-22` of the largest coordinate at hand, float32's rounding.

The cells are sorted by their least `x`. The search goes outward from the point's place in that order on both sides and ends on a side where the cells
left are farther along `x` alone than the best one found, for a point outside as for one inside; a cell's box is asked before the cell.

`projection`: `M_ij = integral phi_i psi_j` over the common part of both meshes. A target simplex is cut by the `d + 1` half-spaces of a source
simplex, each cut dividing every piece into simplices (the staircase division of a prism), and the product of two linear functions is integrated
exactly on each. Row `i` is divided by the integral of `phi_i` (`lumped=True`), so that `sum_i m_i (T u)_i = integral u` to rounding. With
`lumped=False` the caller solves with the target's own mass matrix.

The transpose of the `linear` matrix from the target to the source carries loads: its columns sum to 1, so their total stays. The nearest
vertex is `neighbors.NearestNeighbors(n_neighbors=1).kneighbors_graph`, and the matrix between two grids is `sparse.kron` of two lines'.

## What runs where

Programs are evaluated in stages over the members on the device (`src/stiff/program.mojo`), as the spread stiff solver evaluates them, and so are the
transfers, the dot products and the iterates. The host reads a pass' verdict, how many members are still open, one number for every 1024 of them. The states and reads of every window are kept for the
answer; a gradient keeps the substeps of the window it is in and no others.

## Limits

Two participants; three are two, one of them a program made by `coupled_program`. float32 states. Windows are given, not chosen by an error
estimate; `solve_ivp` on `coupled_program` chooses them. The transfers take simplices. `transfer_matrix` carries gradients in the points for
`linear` alone: a projection's entries are integrals over pieces whose number and corners change as a vertex crosses the other mesh's sides, and where the two
meshes share a vertex or a side, as matching meshes do, the one-sided slopes differ. `projection` takes no `outside` and `linear` no `lumped=False`.

## Tests

`coupling_w1461.json` (`identity.w1461.*`): a participant with sparse matrices beside the same with dense ones, windows of two lengths, a batch, a mass without an entry, gradients in the
matrices' numbers, refusals; its fault arms in block `# ---- lane w1461`.
`src/core/schema/verify_lanes.d/coupling_s16.json` (`identity.s16.*`): every scheme, acceleration, kind and waveform at numbers worked by hand, the
count of passes, three differences on three unknowns, numbers of different size, a quantity kept over windows of several steps, members that settle apart,
both transfers in one, two and three dimensions and outside a mesh, gradients against the closed form of each window, refusals. Rows of
`property_tests.tsv`: `splitting-lie` and `splitting-strang` (first and second order), `coupled-lagging` and `coupled-staggered` (the explicit schemes, first
order), `coupled-window` (the joined trapezoidal rule, second order), `coupled-exchange` (the adjoint identity through two transfers), `coupled-strength` (a Taylor remainder through an implicit window), `coupled-monolithic` (an implicit window beside the block system of the two forms).
Fault arms: block `# ---- lane S16` of `tools/identity_lanes/coverage_sabotage.tsv`. Recipes: `coupled_thermoelastic_bar`, `split_reaction_diffusion`, `split_advection_diffusion`.
