# Continuation and bifurcations

`mojolearn.integrate.continuation` and `bifurcation_point` (`src/continuation`, unit `continuation`, lane S18 and its audit S18a, 2027-01-01; written,
not compiled, not run).

| Function | Answer |
|---|---|
| `continuation(fun, y0, args, parameter, *, kind, parameter2, period, tangent0, method, predictor, direction, ds, dsmin, dsmax, max_steps, p_min, p_max, tol, max_corrections, detect, tol_point, tol_stability, solver, nev, gmres_rtol, gmres_restart, gmres_maxiter, eigs_ncv, eigs_maxiter, ode_method, rtol, atol)` | branches of equilibria, of periodic orbits, or of folds and Hopf points in two parameters; their stability; the bifurcations on them |
| `bifurcation_point(fun, y0, args, parameter, *, kind, period, tol, max_corrections)` | a fold or a Hopf point near a guess, its normal form's coefficient, and its derivatives in `args` |

`fun` is `solve_ivp`'s program `f(t, y, args)`, read at `t = 0`.

## The equations

The unknowns of a problem are the state `u`, then a frequency or a period, then the parameters that move, the one that counts along the branch last.

| Kind | Equations |
|---|---|
| `equilibrium` | `f(u, p) = 0` |
| `periodic_orbit` | `phi_T(u) - u = 0` and the phase `f(Z) . (u - Z) / \|f(Z)\| = 0`, `Z` the predicted state |
| `fold` | `f = 0`, `g = 0` with `[J b; c' 0] (v, g) = (0, 1)` |
| `hopf` | the same with `J - i w`, `g` a complex number |

`g` is 0 exactly where the matrix is singular, and `dg = -w' (dJ) v` with the solution `w` of the transposed system (Griewank and Reddien 1984;
Govaerts 2000): one pullback of the product `J v`, four for a Hopf point. `b` and `c` move to the null vectors each time.

An orbit's `phi_T(u)` and its derivatives in `u`, `T` and `args` are one call of `integrate.forward_sensitivity` over `dz/ds = T f`, `z = (u, T, args)`,
`s` from 0 to 1, so that orbits of other periods share a batch. The derivative in `u` is the monodromy matrix, whose eigenvalues are the Floquet
multipliers. Shooting, not collocation: `solve_bvp` takes one problem a call, with a mesh of its own each time, and its conditions read the two ends and the
unknown numbers, so neither the distance along a branch, a sum over the whole orbit, nor a batch of branches can be stated to it.

## Following a branch

Keller's pseudo-arclength: the corrected point lies on the plane `d . (y - Z) = 0`, `d` the tangent or the secant of the prediction, so the matrix
`[G_y; d']` is regular at a fold. The correction and the tangent are two solves with one factorization of it. The tangent is turned so that its product with
the last one is above 0. With `method='natural'` `d` is the parameter's axis. A step is doubled where three corrections or fewer were enough and halved
where six or more were, or where the correction failed. A branch that passes an end of the parameter's range ends on it.

Every branch of a call takes a round together: the systems (a thread a column), one elimination a thread, and what follows from it. Each has a step
and an end of its own. Every eighth round the host reads one number for each 256 branches, how many go on; it decides no number of the answer.

What follows from a correction is decided apart from the vectors it moves (`cells_step.mojo`: `ct_stands`, `ct_goes_on`, `ct_cut_stands`, `ct_cut_next`
say how, `ct_moved` moves number i). A small problem's thread does both.

**A large state** (`solver='krylov'`). The bordered system is solved by blocks, two solves with `J` by `sparse.linalg.gmres` over
`operator_jacobian`'s products. Every step is a launch of a thread a number of the state (`cells_large.mojo`): `f` in float64 and its slope by the stages
of its program, sums in runs of 256 (a program's own long sums in runs of 4096) whose sums are added in order, one thread that decides, and the vectors
moved. The eigenvalues are the `nev` of the largest real parts by `sparse.linalg.eigs`. Where they do not converge the branch is answered all the same:
those points have NaN and -1, and `message` counts them. The sign of a determinant is not known, so branch points are not looked for and no normal form is
made; `message` says so.

## Stability

A direction is unstable past a bound `b`, stable below `-b`, and undecided between (`n_unstable`, `n_undecided`), with

`b = tol_stability + tol + (n 2^-23 + tol) |A|`

`A` is the Jacobian, or the monodromy matrix, `|A|` the root of its squares' sum. The point is known to `tol` of 1 and its size, and `A` to about as much of
1 and its own; the eigenvalues that float32 rotations answer are those of a matrix within `n 2^-23 |A|`. An orbit's `tol` is `4 rtol` at the least. With
`'krylov'`, a basis of `m` vectors and the residual `eigs` stops at give `(m + 8 nev) 2^-23`, and `|A|` is the mean size of a row, read off one product
with a vector of signs.

**An orbit's own multiplier** is the one of the direction `q = f(u) / |f(u)|`, the derivative of the return in the period, not the one whose value is
nearest to 1. With `P = I - q q'` the matrix `P M P` has the other multipliers of `M` and a 0 for it; those are counted, and `q' M q` is answered in its
place. At a Hopf point, from which orbits start, nothing moves and both multipliers are 1: undecided.

## What lies between two points

| Found | Test | Located by |
|---|---|---|
| fold | the tangent's last number changes its sign | cuts, then the defining system |
| Hopf point | two more or fewer unstable directions, and the complex pairs change in number or in how many are unstable | the defining system |
| branch point | `det [G_y; t']` changes its sign | cuts |
| period doubling | the count of multipliers below -1 changes by an odd number | cuts on `det (M + I)` |

A cut is a plane across the chord between the two points, its place by false position (the Illinois rule, every fourth a bisection), until it moves by less
than `tol_point`: 10 `tol`, or 1e-4 with `'krylov'`. From a point that is given with `tangent0` the first interval has no test for a branch point: there the
determinant is 0 itself. The eigenvalues are `linalg.eigvals`' float32 ones of all points in one call; everything else of an equilibrium is float64.

**Normal forms** (Kuznetsov, sections 5.4 and 10.2): `a = p . B(q, q) / 2` of a fold, the first Lyapunov coefficient of a Hopf point, with `|q| = 1` and
`p^H q = 1`. `B` and `C` come from the program of `J v` by its own tangent and pullback, in float64, but with the program's constants as float32 rounds
them, 6e-8 of each. Another scaling of `q` scales `l1` by `|q|^2`.

**Switching.** At a branch point the tangents solve `psi . G_yy(t, t) = 0` in the null space of `G_y`; `point_direction` is the one that is not the
branch's. At a Hopf point it is the real part of `q`, at a period doubling the vector that the monodromy matrix turns over. Given as `tangent0`, with the
point as `y0` and `args`, it starts the other branch.

## Gradients

`bifurcation_point` answers `dy`, `dparameter` and `dperiod`, `-G_x^-1 G_args`, and its rule (23660) is one product with them: `y`, `parameter` and
`period` carry gradients to `args`. `continuation` has no rule: where its points stand is the step control's choice.

## Limits

An orbit holds at most 127 numbers of state, period and `args` together: the derivatives of `m` numbers in one another are `m (m + 1)` values of one
equation, whose program has a copy for each column and at most 16384 values (`integrate.forward_sensitivity`). Two bifurcations of one kind inside one
step cancel each other. A program that calls functions of the library is refused. The marks of the intervals, one number for each step of each branch, come
to the host once a call, as how many points are found decides the answers' shapes.

## Tests

`src/core/schema/verify_lanes.d/continuation_s18.json` (`identity.s18.*`), every number by hand; the row `fold-parameter` of
`src/core/schema/property_tests.tsv`; fault arms in the block `# ---- lane S18` of `tools/identity_lanes/coverage_sabotage.tsv`.
