# Continuation and bifurcations

`mojolearn.integrate.continuation` and `bifurcation_point` (`src/continuation`, unit `continuation`, lane S18, 2027-01-01; written, not compiled, not
run).

| Function | Answer |
|---|---|
| `continuation(fun, y0, args, parameter, *, kind, parameter2, period, tangent0, method, predictor, direction, ds, dsmin, dsmax, max_steps, p_min, p_max, tol, max_corrections, detect, tol_stability, solver, nev, ode_method, rtol, atol)` | branches of equilibria, of periodic orbits, or of folds and Hopf points in two parameters; their stability; the bifurcations on them |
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
multipliers. `solve_bvp`'s collocation is not used: its conditions see the two ends of one problem, neither a distance along a branch nor a batch.

## Following a branch

Keller's pseudo-arclength: the corrected point lies on the plane `d . (y - Z) = 0`, `d` the tangent or the secant of the prediction, so the matrix
`[G_y; d']` is regular at a fold. With `method='natural'` `d` is the parameter's axis. A step is doubled where three corrections or fewer were enough and
halved where six or more were, or where the correction failed. A branch that passes an end of the parameter's range ends on it.

Every branch of a call takes a round together: the systems (a thread a column), one elimination a thread, and what follows from it. Each has a step
and an end of its own. The host reads one number every eighth round, how many go on; it decides no number of the answer.

`solver='krylov'` solves the bordered system by blocks, two solves with `J` by `sparse.linalg.gmres` over `operator_jacobian`'s products, and takes the
eigenvalues of the largest real parts from `sparse.linalg.eigs`. The sign of a determinant is not known then, so branch points are not looked for.

## What lies between two points

| Found | Test | Located by |
|---|---|---|
| fold | the tangent's last number changes its sign | cuts, then the defining system |
| Hopf point | two more or fewer unstable directions, a complex pair beside the axis | the defining system |
| branch point | `det [G_y; t']` changes its sign | cuts |
| period doubling | the count of multipliers below -1 changes by an odd number | cuts on `det (M + I)` |

A cut is a plane across the chord between the two points, its place by false position (the Illinois rule, every fourth a bisection). The eigenvalues are
`linalg.eigvals`' float32 ones of all points in one call; everything else of an equilibrium is float64.

**Normal forms** (Kuznetsov, sections 5.4 and 10.2): `a = p . B(q, q) / 2` of a fold, the first Lyapunov coefficient of a Hopf point, with `|q| = 1` and
`p^H q = 1`. `B` and `C` come from the program of `J v` by its own tangent and pullback. Another scaling of `q` scales `l1` by `|q|^2`.

**Switching.** At a branch point the tangents solve `psi . G_yy(t, t) = 0` in the null space of `G_y`; `point_direction` is the one that is not the
branch's. At a Hopf point it is the real part of `q`, at a period doubling the vector that the monodromy matrix turns over. Given as `tangent0`, with the
point as `y0` and `args`, it starts the other branch.

## Gradients

`bifurcation_point` answers `dy`, `dparameter` and `dperiod`, `-G_x^-1 G_args`, and its rule (23660) is one product with them: `y`, `parameter` and
`period` carry gradients to `args`. `continuation` has no rule: where its points stand is the step control's choice.

## Limits

An orbit holds at most 127 numbers of state, period and `args` together (`integrate.forward_sensitivity`'s 16384). Two bifurcations of one kind inside
one step cancel each other. A multiplier is as good as the integration, so `tol_stability` is to be above `rtol` there. A program that calls functions of
the library is refused. With `'krylov'` `f` is evaluated by one thread.

## Tests

`src/core/schema/verify_lanes.d/continuation_s18.json` (`identity.s18.*`), every number by hand; the row `fold-parameter` of
`src/core/schema/property_tests.tsv`; fault arms in the block `# ---- lane S18` of `tools/identity_lanes/coverage_sabotage.tsv`.
